"""Six multimodal fake-news detectors, re-implemented on the shared frozen features (see features.py).

Every model maps a batch dict to (logits (B, 2), auxiliary loss). Encoders the papers used (VGG-19, word2vec,
ResNet-34, ...) are replaced by the shared BERT-base / ResNet-50 features so that only the detection architecture
differs; layer sizes follow the papers where they give them.

  eann      Wang et al., KDD 2018: text-CNN + image FC, event discriminator behind gradient reversal.
  spotfake  Singhal et al., BigMM 2019: BERT [CLS] and image vector, two FC layers each, concatenated.
  mvae      Khattar et al., WWW 2019: Bi-LSTM text + image FC -> shared latent (VAE) that reconstructs both.
  mcan      Wu et al., Findings ACL 2021: spatial + frequency (DCT) image branch, stacked text-image co-attention.
  cafe      Chen et al., WWW 2022: aligned unimodal spaces, ambiguity = symmetric KL between unimodal latent
            distributions, weighting unimodal vs cross-modal (outer product) features.
  fndclip   Zhou et al., ICME 2023: BERT/ResNet + CLIP features per modality, CLIP-similarity-weighted fused
            feature, modality-wise attention.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

NEEDS = {
    "eann": ("tokens", "mask", "pooled"),
    "spotfake": ("cls", "pooled"),
    "mvae": ("tokens", "mask", "pooled"),
    "mcan": ("tokens", "mask", "regions", "dct"),
    "cafe": ("tokens", "mask", "pooled"),
    "fndclip": ("cls", "pooled", "clip_txt", "clip_img"),
}
LR = {"eann": 1e-3, "spotfake": 5e-4, "mvae": 1e-3, "mcan": 1e-4, "cafe": 1e-3, "fndclip": 1e-3}


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.lam * grad, None


def masked_mean(x, mask):
    m = mask[..., None].float()
    return (x * m).sum(1) / m.sum(1).clamp(min=1.0)


class TextCNN(nn.Module):
    """Kim-style CNN over token states: max over valid positions of each window size, then FC."""

    def __init__(self, dim, filters, sizes, out):
        super().__init__()
        self.convs = nn.ModuleList(nn.Conv1d(dim, filters, k) for k in sizes)
        self.fc = nn.Linear(filters * len(sizes), out)

    def forward(self, x, mask):
        x = (x * mask[..., None]).transpose(1, 2)
        pooled = []
        for conv in self.convs:
            k = conv.kernel_size[0]
            h = conv(x) if x.shape[2] >= k else x.new_zeros(x.shape[0], conv.out_channels, 1)
            valid = mask[:, k - 1:] if x.shape[2] >= k else mask.new_zeros(x.shape[0], 1)
            h = h.masked_fill(~valid[:, None, :], float("-inf")).max(2).values
            pooled.append(F.relu(torch.where(torch.isinf(h), torch.zeros_like(h), h)))
        return F.relu(self.fc(torch.cat(pooled, 1)))


class EANN(nn.Module):
    def __init__(self, dt, dv, events, hidden=32):
        super().__init__()
        self.text = TextCNN(dt, 20, (1, 2, 3, 4), hidden)
        self.image = nn.Sequential(nn.Linear(dv, hidden), nn.ReLU())
        self.detector = nn.Sequential(nn.Linear(2 * hidden, 2 * hidden), nn.LeakyReLU(), nn.Linear(2 * hidden, 2))
        self.discriminator = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.LeakyReLU(), nn.Linear(hidden, max(events, 2)))

    def forward(self, b, event=None, progress=0.0, **_):
        f = torch.cat([self.text(b["tokens"], b["mask"]), self.image(b["pooled"])], 1)
        logits = self.detector(f)
        if event is None or not self.training:
            return logits, logits.new_zeros(())
        lam = 2.0 / (1.0 + math.exp(-10.0 * progress)) - 1.0
        return logits, F.cross_entropy(self.discriminator(GradReverse.apply(f, lam)), event)


class SpotFake(nn.Module):
    def __init__(self, dt, dv, drop=0.4):
        super().__init__()
        self.text = nn.Sequential(nn.Linear(dt, 768), nn.ReLU(), nn.Dropout(drop), nn.Linear(768, 32), nn.ReLU())
        self.image = nn.Sequential(nn.Linear(dv, 1024), nn.ReLU(), nn.Dropout(drop), nn.Linear(1024, 32), nn.ReLU())
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(64, 35), nn.ReLU(), nn.Dropout(drop), nn.Linear(35, 2))

    def forward(self, b, **_):
        logits = self.head(torch.cat([self.text(b["cls"]), self.image(b["pooled"])], 1))
        return logits, logits.new_zeros(())


class MVAE(nn.Module):
    def __init__(self, dt, dv, z=32):
        super().__init__()
        self.lstm = nn.LSTM(dt, 32, batch_first=True, bidirectional=True)
        self.text = nn.Linear(64, 32)
        self.image = nn.Sequential(nn.Linear(dv, 1024), nn.ReLU(), nn.Linear(1024, 32))
        self.mu, self.logvar = nn.Linear(64, z), nn.Linear(64, z)
        self.decode = nn.Sequential(nn.Linear(z, 64), nn.ReLU())
        self.rec_text = nn.Linear(64, dt)
        self.rec_image = nn.Sequential(nn.Linear(64, 1024), nn.ReLU(), nn.Linear(1024, dv))
        self.head = nn.Sequential(nn.Linear(z, 64), nn.ReLU(), nn.Linear(64, 2))

    def forward(self, b, **_):
        lengths = b["mask"].sum(1).clamp(min=1).cpu()
        _, (h, _) = self.lstm(pack_padded_sequence(b["tokens"], lengths, batch_first=True, enforce_sorted=False))
        t = torch.tanh(self.text(torch.cat([h[0], h[1]], 1)))
        v = torch.tanh(self.image(b["pooled"]))
        joint = torch.cat([t, v], 1)
        mu, logvar = self.mu(joint), self.logvar(joint).clamp(-10, 10)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar) if self.training else mu
        d = self.decode(z)
        rec = F.mse_loss(self.rec_text(d), masked_mean(b["tokens"], b["mask"])) + F.mse_loss(self.rec_image(d), b["pooled"])
        # KL averaged over the latent dimensions: summed (weight 32x larger) it collapses the posterior on these
        # features and the detector predicts one class (validation accuracy 0.48 on Weibo-21; averaged: 0.85).
        kl = -0.5 * torch.mean(1 + logvar - mu ** 2 - logvar.exp())
        return self.head(z), rec + kl


class CoAttention(nn.Module):
    """x attends to y (multi-head), then a feed-forward block; residuals and layer norm."""

    def __init__(self, d, heads=8, drop=0.1):
        super().__init__()
        self.att = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.ReLU(), nn.Dropout(drop), nn.Linear(4 * d, d))
        self.n1, self.n2, self.drop = nn.LayerNorm(d), nn.LayerNorm(d), nn.Dropout(drop)

    def forward(self, x, y, y_mask=None):
        a, _ = self.att(x, y, y, key_padding_mask=None if y_mask is None else ~y_mask)
        x = self.n1(x + self.drop(a))
        return self.n2(x + self.drop(self.ff(x)))


class MCAN(nn.Module):
    def __init__(self, dt, dv, bins=32, d=256, layers=2):
        super().__init__()
        self.text, self.spatial = nn.Linear(dt, d), nn.Linear(dv, d)
        self.freq = nn.Sequential(nn.Linear(bins, d), nn.ReLU(), nn.Linear(d, d))
        self.visual = CoAttention(d)
        self.t2v = nn.ModuleList(CoAttention(d) for _ in range(layers))
        self.v2t = nn.ModuleList(CoAttention(d) for _ in range(layers))
        self.head = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Dropout(0.1), nn.Linear(d, 2))

    def forward(self, b, **_):
        t, m = self.text(b["tokens"]), b["mask"]
        v = self.visual(self.spatial(b["regions"]), self.freq(b["dct"]))
        for a, c in zip(self.t2v, self.v2t):
            t, v = a(t, v), c(v, t, m)
        logits = self.head(torch.cat([masked_mean(t, m), v.mean(1)], 1))
        return logits, logits.new_zeros(())


def mlp(dims, drop=0.0, norm=True):
    layers = []
    for i, (a, c) in enumerate(zip(dims[:-1], dims[1:])):
        layers.append(nn.Linear(a, c))
        if i < len(dims) - 2:
            layers += ([nn.BatchNorm1d(c)] if norm else []) + [nn.ReLU()] + ([nn.Dropout(drop)] if drop else [])
    return nn.Sequential(*layers)


class CAFE(nn.Module):
    def __init__(self, dt, dv, d=64, z=2):
        super().__init__()
        # similarity (alignment) module, trained only by the cosine matching loss
        self.align_text = nn.Sequential(TextCNN(dt, 32, (1, 2, 4, 8), 128), mlp([128, 64, d]))
        self.align_image = mlp([dv, 256, 128, d])
        # detection module
        self.uni_text = nn.Sequential(TextCNN(dt, 32, (1, 2, 4, 8), 128), mlp([128, d, d]))
        self.uni_image = mlp([dv, 256, d, d])
        self.enc_text, self.enc_image = mlp([d, d, 2 * z], norm=False), mlp([d, d, 2 * z], norm=False)
        self.cross = nn.Sequential(nn.Linear(d * d, d), nn.BatchNorm1d(d), nn.ReLU())
        self.head = mlp([3 * d, d, 2], drop=0.0)

    @staticmethod
    def dist(params):
        mu, sigma = params.chunk(2, 1)
        return torch.distributions.Independent(torch.distributions.Normal(mu, F.softplus(sigma) + 1e-7), 1)

    def forward(self, b, y=None, **_):
        at = self.align_text[1](self.align_text[0](b["tokens"], b["mask"]))
        av = self.align_image(b["pooled"])
        aux = at.new_zeros(())
        if self.training and y is not None:
            real = (y == 0).nonzero().flatten()
            if len(real) > 1:  # matched vs shuffled real image-text pairs (cosine embedding loss, margin 0.2)
                t, v = at[real], av[real]
                shuffled = v.roll(1, 0)
                target = torch.cat([torch.ones(len(real)), -torch.ones(len(real))]).to(t.device)
                aux = F.cosine_embedding_loss(torch.cat([t, t]), torch.cat([v, shuffled]), target, margin=0.2)
        at, av = at.detach(), av.detach()
        p_t, p_v = self.dist(self.enc_text(at)), self.dist(self.enc_image(av))
        z_t, z_v = p_t.rsample(), p_v.rsample()
        skl = torch.sigmoid(((p_t.log_prob(z_t) - p_v.log_prob(z_t)) + (p_v.log_prob(z_v) - p_t.log_prob(z_v))) / 2)
        t_uni = self.uni_text[1](self.uni_text[0](b["tokens"], b["mask"]))
        v_uni = self.uni_image(b["pooled"])
        corr = self.cross(torch.bmm(at[:, :, None], av[:, None, :]).flatten(1))
        w_uni, w_corr = (1 - skl)[:, None], skl[:, None]
        return self.head(torch.cat([w_uni * t_uni, w_uni * v_uni, w_corr * corr], 1)), aux


class FNDCLIP(nn.Module):
    def __init__(self, dt, dv, dc, d=64):
        super().__init__()
        self.text = mlp([dt + dc, 256, d], drop=0.2)
        self.image = mlp([dv + dc, 256, d], drop=0.2)
        self.fused = mlp([2 * dc, 256, d], drop=0.2)
        self.similarity = nn.BatchNorm1d(1, affine=False)  # standardised CLIP similarity
        self.attention = nn.Sequential(nn.Linear(3, 3), nn.ReLU(), nn.Linear(3, 3), nn.Sigmoid())
        self.head = mlp([d, d, 2], drop=0.2)

    def forward(self, b, **_):
        ct, cv = F.normalize(b["clip_txt"], dim=1), F.normalize(b["clip_img"], dim=1)
        t = self.text(torch.cat([b["cls"], ct], 1))
        v = self.image(torch.cat([b["pooled"], cv], 1))
        sim = torch.sigmoid(self.similarity((ct * cv).sum(1, keepdim=True)))
        m = self.fused(torch.cat([ct, cv], 1)) * sim
        x = torch.stack([t, v, m], 1)
        w = self.attention(x.mean(2))
        logits = self.head((x * w[..., None]).sum(1))
        return logits, logits.new_zeros(())


def build(name: str, feats, events: int = 2) -> nn.Module:
    dt = feats["tokens"].shape[2] if "tokens" in feats else feats["cls"].shape[1]
    dv = feats["pooled"].shape[1] if "pooled" in feats else feats["regions"].shape[2]
    if name == "eann":
        return EANN(dt, dv, events)
    if name == "spotfake":
        return SpotFake(dt, dv)
    if name == "mvae":
        return MVAE(dt, dv)
    if name == "mcan":
        return MCAN(dt, dv, feats["dct"].shape[2])
    if name == "cafe":
        return CAFE(dt, dv)
    if name == "fndclip":
        return FNDCLIP(dt, dv, feats["clip_txt"].shape[1])
    raise ValueError(f"unknown model {name!r}; choose from {sorted(NEEDS)}")
