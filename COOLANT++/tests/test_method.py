"""The equations, checked against independent loop implementations."""
import math

import pytest
import torch

from coolantpp.concept_bank import ConceptBank
from coolantpp.gcru import GCRU
from coolantpp.losses import (assignment_mse, compute_losses, gate_regularizer, jensen_shannon,
                              reconstruction, symmetric_kl)
from helpers import tiny_inputs, tiny_model


def kl(p, q):
    return sum(a * math.log(a / b) for a, b in zip(p, q))


def softmax(xs):
    m = max(xs)
    ex = [math.exp(x - m) for x in xs]
    return [e / sum(ex) for e in ex]


@pytest.mark.parametrize("normalize", ["none", "unit"])
def test_eq1_eq2_concept_bank(normalize):
    torch.manual_seed(0)
    bank = ConceptBank(5, 4, tau=0.07, normalize=normalize)
    e = torch.randn(3, 4)
    P = bank.prototypes
    if normalize == "unit":
        e, P = e / e.norm(dim=1, keepdim=True), P / P.norm(dim=1, keepdim=True)
    out = bank(e)
    P = P.tolist()
    for i, row in enumerate(e.tolist()):
        alpha = softmax([sum(a * b for a, b in zip(row, p)) / 0.07 for p in P])
        rec = [sum(alpha[k] * P[k][j] for k in range(5)) for j in range(4)]
        assert out.alpha[i].tolist() == pytest.approx(alpha, abs=1e-4)
        assert out.reconstruction[i].tolist() == pytest.approx(rec, abs=1e-4)


def test_eq3_eq4_and_alternatives():
    a, b = [0.7, 0.2, 0.1], [0.1, 0.3, 0.6]
    la, lb = torch.tensor([a]).log(), torch.tensor([b]).log()
    assert symmetric_kl(la, lb).item() == pytest.approx(kl(a, b) + kl(b, a), abs=1e-5)
    m = [(x + y) / 2 for x, y in zip(a, b)]
    assert jensen_shannon(la, lb).item() == pytest.approx((kl(a, m) + kl(b, m)) / 2, abs=1e-5)
    assert assignment_mse(la, lb).item() == pytest.approx(
        sum((x - y) ** 2 for x, y in zip(a, b)) / 3, abs=1e-6)
    for f in (symmetric_kl, jensen_shannon, assignment_mse):
        assert f(la, la).item() == pytest.approx(0, abs=1e-6)
    # Eq. (4) is a squared norm (sum over d), not a mean over d.
    assert reconstruction(torch.zeros(1, 4), torch.full((1, 4), 2.0)).item() == 16


def test_consistency_is_finite_for_saturated_assignments():
    la = torch.log_softmax(torch.tensor([[500.0, 0.0, -500.0]]), -1).requires_grad_()
    lb = torch.log_softmax(torch.tensor([[-500.0, 0.0, 500.0]]), -1)
    loss = symmetric_kl(la, lb).sum()
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(la.grad).all()


def test_eq12_gate_regularizer():
    uniform = torch.full((1, 3), 1 / 3).log()
    assert gate_regularizer(uniform, 0.5).item() == pytest.approx(-0.5 * math.log(3), abs=1e-6)
    g = [0.5, 0.3, 0.2]
    want = sum((x - 1 / 3) ** 2 for x in g) + 0.5 * sum(x * math.log(x) for x in g)
    assert gate_regularizer(torch.tensor([g]).log(), 0.5).item() == pytest.approx(want, abs=1e-6)
    one_hot = torch.log_softmax(torch.tensor([[60.0, 0.0, 0.0]]), -1)
    assert gate_regularizer(one_hot, 0.5).item() == pytest.approx(2 / 3, abs=1e-5)


@pytest.mark.parametrize("normalize", ["none", "unit"])
def test_model_wires_normalization(normalize):
    _, model = tiny_model(normalize=normalize)
    out = model.eval()(**tiny_inputs())
    is_unit = [torch.allclose(e.norm(dim=-1), torch.ones(6), atol=1e-5)
               for e in (out.e_v, out.e_t)]
    assert is_unit == [normalize == "unit"] * 2


def test_eq6_to_eq9_gcru():
    torch.manual_seed(0)
    unit = GCRU(dim=4, num_concepts=3, hidden=8, descriptor_dim=5, dropout=0.3).eval()
    ev, et = torch.randn(2, 4), torch.randn(2, 4)
    av, at = torch.softmax(torch.randn(2, 3), -1), torch.softmax(torch.randn(2, 3), -1)
    out = unit(ev, et, av, at)
    assert out.gate.sum(-1).tolist() == pytest.approx([1, 1], abs=1e-6)
    for i in range(2):
        h = torch.relu(unit.interaction(torch.cat([ev[i], et[i], ev[i] * et[i]])))
        sim = (av[i] @ at[i]) / (av[i].norm() * at[i].norm())
        c = torch.cat([unit.mlp_v(torch.cat([ev[i], av[i], sim[None]])),
                       unit.mlp_t(torch.cat([et[i], at[i], sim[None]])), unit.mlp_f(h)])
        g = torch.softmax(unit.gate(c), -1)
        assert torch.allclose(out.gate[i], g, atol=1e-5)
        assert torch.allclose(out.r[i], g[0] * ev[i] + g[1] * et[i] + g[2] * h, atol=1e-5)


def test_eq13_total():
    cfg, model = tiny_model(lambda_ca=0.2, lambda_rf=0.1, lambda_reg=0.1, beta=0.5)
    label = torch.tensor([0, 1, 0, 1, 1, 0])
    out = model.eval()(**tiny_inputs())
    total, t = compute_losses(out, label, cfg)
    want = t["cls"] + 0.2 * (t["cc"] + 0.1 * t["rf"]) + 0.1 * t["reg"]
    assert total.item() == pytest.approx(want.item(), abs=1e-5)
    probs = torch.softmax(out.logits, -1)[torch.arange(6), label]
    assert t["cls"].item() == pytest.approx(-probs.log().mean().item(), abs=1e-5)
    stage1, _ = compute_losses(out, label, cfg, alignment_only=True)
    assert stage1.item() == pytest.approx((t["cc"] + 0.1 * t["rf"]).item(), abs=1e-5)


def grads(model):
    return {n for n, p in model.named_parameters()
            if p.grad is not None and p.grad.abs().sum() > 0}


def test_every_trainable_tensor_gets_a_gradient():
    """The original COOLANT code cuts the text branch with .long(); this must not happen here."""
    cfg, model = tiny_model()
    total, _ = compute_losses(model.train()(**tiny_inputs()),
                              torch.tensor([0, 1, 0, 1, 1, 0]), cfg)
    total.backward()
    missing = {n for n, p in model.named_parameters() if p.requires_grad} - grads(model)
    assert missing == set()


def test_random_concepts_are_frozen_and_stage1_ignores_the_head():
    cfg, model = tiny_model(concept_bank="random")
    total, _ = compute_losses(model(**tiny_inputs()), torch.tensor([0, 1, 0, 1, 1, 0]), cfg)
    total.backward()
    assert not any(n.startswith("bank") for n in grads(model))

    cfg, model = tiny_model()
    total, _ = compute_losses(model(**tiny_inputs()), torch.tensor([0, 1, 0, 1, 1, 0]), cfg,
                              alignment_only=True)
    total.backward()
    got = grads(model)
    assert any(n.startswith("bank") for n in got) and any(n.startswith("text") for n in got)
    assert not any(n.startswith(("gcru", "classifier")) for n in got)


def test_prediction_does_not_depend_on_the_batch():
    """In the original code the transformer attends across the batch dimension."""
    _, model = tiny_model()
    model.eval()
    x = tiny_inputs()
    full = model(**x).logits
    for i in range(6):
        alone = model(**{k: v[i:i + 1] for k, v in x.items()}).logits
        assert torch.allclose(full[i], alone[0], atol=1e-5)


def test_prediction_does_not_depend_on_padding():
    _, model = tiny_model()
    model.eval()
    x = tiny_inputs()
    pad = torch.zeros(6, 4, dtype=torch.long)
    y = dict(x, input_ids=torch.cat([x["input_ids"], pad], 1),
             attention_mask=torch.cat([x["attention_mask"], pad], 1))
    assert torch.allclose(model(**x).logits, model(**y).logits, atol=1e-5)


def test_frozen_encoder_stays_in_eval_mode():
    _, model = tiny_model(freeze_text=True)
    model.train()
    assert not model.text.training and model.visual.training and model.classifier.training
