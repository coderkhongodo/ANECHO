# Kết quả ANECHO (26/11/2026, vast RTX 4090)

## Quy tắc so sánh
- Mọi phương pháp dùng cùng encoder: ResNet-50 (ImageNet-V1) và BERT-base (`bert-base-chinese` cho Weibo, `bert-base-uncased` cho Twitter).
- Mọi phương pháp chọn epoch trên **cùng một validation không trùng tiếng vọng** (10% nhóm tiếng vọng của tập train; Twitter: theo sự kiện),
  50 epoch, patience 10. COOLANT++ là bản tái hiện của chúng tôi (`normalize=unit`, `backbone_lr=2e-5`); COOLANT là bản gốc đã sửa (`fixed`).
- Thiết kế ANECHO được chọn trên 3 fold phát triển dựng **chỉ từ bài train** (`manifest_echo_dev*.jsonl`, không trùng tiếng vọng).
  Lưu ý trung thực: trước khi chốt, chúng tôi đã xem một điểm test của ANECHO (bản train trên toàn bộ train, 91.33).
- ANECHO tất định; "3 seed" của nó là 3 lần giữ lại 10% nhóm tiếng vọng khác nhau (`val_seed` 0, 1, 2).
- Sáu baseline thêm (`../BASELINES`): EANN, SpotFake, MVAE, MCAN, CAFE, FND-CLIP, cài lại trên cùng đặc trưng đóng băng
  BERT-base + ResNet-50 (FND-CLIP thêm Chinese-CLIP), cùng validation, 50 epoch, patience 10, seed 1–3. MVAE: KL lấy trung bình
  theo chiều ẩn (cộng dồn thì sụp về một lớp; quyết định dựa trên validation). CAFE lấy mẫu phân phối ẩn cả khi dự đoán
  (như mã gốc); seed lấy mẫu khi dự đoán được cố định để checkpoint nạp lại cho đúng dự đoán, và CAFE được chạy lại
  (lượt cũ lấy mẫu theo trạng thái ngẫu nhiên đang chạy: 87.61 / 86.33, giữ ở `BASELINES/outputs/_superseded/`).

## Bảng chính: hai tập Weibo, 9 phương pháp (TB ± độ lệch chuẩn qua 3 lần)

Cột cuối: ANECHO − phương pháp, bootstrap theo bài (gộp 3 + 3 lần), KTC 95%. Mọi KTC và p của ANECHO với các phương pháp
trên hai tập Weibo dùng cùng một quy trình: 3.000 lần lấy mẫu lại, một bộ sinh seed 0, theo thứ tự trong
`runs/scripts/all_metrics.py`. `runs/scripts/verify_tables.py` tính lại mọi bảng trong file này từ logit đã lưu và so từng số.

**Weibo-17 (1.996 bài test)**

| Phương pháp | Acc | Macro-F1 | F1 giả | F1 thật | AUROC | ANECHO hơn |
|---|---|---|---|---|---|---|
| EANN (KDD'18) | 86.52±1.35 | 86.49 | 85.89 | 87.08 | 94.42 | +5.26 [+4.21, +6.31] |
| CAFE (WWW'22) | 86.92±1.49 | 86.88 | 86.37 | 87.40 | 94.77 | +4.86 [+3.82, +5.91] |
| SpotFake (BigMM'19) | 87.07±1.26 | 87.07 | 86.97 | 87.17 | 94.31 | +4.71 [+3.56, +5.88] |
| MVAE (WWW'19) | 87.41±0.25 | 87.40 | 87.24 | 87.56 | 94.31 | +4.38 [+3.37, +5.34] |
| MCAN (ACL-F'21) | 88.61±0.44 | 88.60 | 88.35 | 88.86 | 95.56 | +3.17 [+2.25, +4.11] |
| COOLANT (MM'23) | 88.86±0.45 | 88.86 | 88.76 | 88.96 | – | +2.92 (theo số TB) |
| Mạng nền (BERT+ResNet+tuyến tính) | 89.95±0.53 | 89.94 | 89.99 | 89.89 | 95.91 | +1.84 [+0.98, +2.76] |
| COOLANT++ (Sci Rep'26) | 90.56±0.48 | 90.56 | 90.50 | 90.62 | 96.48 | +1.22 [+0.28, +2.14] |
| FND-CLIP (ICME'23) | 90.61±0.34 | 90.61 | 90.65 | 90.57 | 96.67 | +1.17 [+0.00, +2.32] |
| **ANECHO** | **91.78±0.22** | **91.78** | **91.73** | **91.84** | **97.18** | – |
| ANECHO + COOLANT++ | 92.32±0.21 | 92.32 | 92.35 | 92.29 | 97.52 | – |

**Weibo-21 (1.158 bài test; cột "Mới" = 841 bài không có tiếng vọng trong train)**

| Phương pháp | Acc | Macro-F1 | F1 giả | F1 thật | AUROC | Acc mới | ANECHO hơn (toàn test) |
|---|---|---|---|---|---|---|---|
| SpotFake | 85.95±2.33 | 85.87 | 85.13 | 86.62 | 93.89 | 84.90 | +6.13 [+4.78, +7.54] |
| MVAE | 87.10±0.78 | 87.00 | 85.87 | 88.14 | 93.91 | 84.82 | +4.98 [+3.74, +6.25] |
| CAFE | 87.54±0.78 | 87.49 | 86.79 | 88.19 | 95.15 | 85.37 | +4.55 [+3.22, +5.90] |
| EANN | 87.56±0.96 | 87.51 | 86.74 | 88.27 | 95.08 | 85.53 | +4.52 [+3.20, +5.87] |
| MCAN | 88.31±1.18 | 88.20 | 87.03 | 89.37 | 94.73 | 86.96 | +3.77 [+2.53, +5.12] |
| COOLANT | 89.98±0.15 | 89.93 | 89.23 | 90.64 | 94.80 | 87.79 | +2.10 [+0.83, +3.45] |
| FND-CLIP | 90.07±0.43 | 89.96 | 88.93 | 91.00 | 95.94 | 88.55 | +2.01 [+0.78, +3.25] |
| Mạng nền | 90.33±0.17 | 90.21 | 89.14 | 91.28 | 95.91 | 88.82 | +1.76 [+0.72, +2.82] |
| COOLANT++ | 90.79±1.00 | 90.69 | 89.77 | 91.61 | 96.85 | 89.26 | +1.30 [+0.17, +2.48] |
| **ANECHO** | **92.08±0.36** | **92.00** | **91.17** | **92.83** | **97.64** | **90.57** | – |
| ANECHO + COOLANT++ | 92.75±0.09 | 92.68 | 92.01 | 93.36 | 97.94 | 91.24 | – |

Trên phần "mới" của Weibo-21, ANECHO hơn mọi baseline có ý nghĩa (p ≤ 0.017) trừ COOLANT++ (+1.31 [−0.16, +2.73], p = 0.075).
FND-CLIP là baseline mạnh nhất ngoài COOLANT++ dù dùng thêm encoder CLIP; ANECHO hơn nó +1.17 (p = 0.047) và +2.01 (p = 0.001).

## Weibo, test chính thức (1.996 bài)

| Phương pháp | Accuracy (TB 3 lần) | Từng lần | Macro-F1 |
|---|---|---|---|
| COOLANT (MM'23) | 88.86 | 89.38 / 88.58 / 88.63 | 88.86 |
| Mạng nền (encoder COOLANT++ + một lớp tuyến tính) | 89.95 ± 0.53 | 89.93 / 90.48 / 89.43 | 89.94 |
| COOLANT++ (Sci Rep 2026, tái hiện) | 90.56 ± 0.48 | 90.08 / 91.03 / 90.58 | 90.56 |
| **ANECHO** | **91.78 ± 0.22** | 92.03 / 91.68 / 91.63 | 91.78 |
| ANECHO ghép COOLANT++ (validation seed 0) | 92.32 ± 0.21 | 92.08 / 92.48 / 92.38 | 92.32 |

ANECHO − COOLANT++ = **+1.22 điểm**, bootstrap theo bài (gộp 3 lần) KTC 95% [+0.28, +2.14], p = 0.007.
Theo cặp từng lần: +1.95 [+0.80, +3.11], +0.65 [−0.55, +1.90], +1.05 [−0.15, +2.25].
Bài báo COOLANT++ báo 92.3; chúng tôi không tái lập được số đó với cùng quy tắc validation.

### Ablation (test chính thức, TB 3 lần giữ lại)

| Biến thể | Accuracy | So với đầy đủ |
|---|---|---|
| ANECHO đầy đủ | 91.78 | – |
| Học bằng bỏ từng bài (leave-one-out thường) | 89.40 | **−2.39** [−3.29, −1.50] |
| Nhóm ngẫu nhiên cùng cỡ với nhóm tiếng vọng | 89.28 | −2.51 |
| Không học: trọng số bằng nhau | 90.73 | **−1.05** [−1.65, −0.48] |
| Bỏ nhân tích chữ x ảnh | 91.73 | −0.05 |
| Bỏ ảnh | 90.43 | **−1.35** [−2.00, −0.73] |
| Bỏ n-gram ký tự | 91.03 | −0.75 |
| Bỏ các tầng BERT trên chữ gốc | 91.08 | −0.70 |
| Bỏ BERT trên chữ bỏ định dạng | 91.73 | −0.05 |
| Bỏ thống kê văn phong | 91.63 | −0.15 |
| Chỉ BERT | 90.08 | −1.70 |
| Chỉ n-gram ký tự | 84.08 | −7.70 |
| Chỉ ảnh | 73.00 | −18.79 |

Đọc bảng: cái quyết định là **bỏ nguyên nhóm tiếng vọng khi học** (bỏ từng bài hay bỏ nhóm ngẫu nhiên cùng cỡ đều mất ~2.4 điểm) và
**có học trọng số** (+1.05). Ảnh đóng góp +1.35 ở ANECHO, trong khi mạng tinh chỉnh gần như không dùng được ảnh (trên fold phát triển,
chỉ-chữ ngang đa phương thức). Nhân tích, chữ bỏ định dạng và văn phong không đóng góp đáng kể; có thể bỏ để đơn giản hóa.

## Weibo, fold phát triển (chỉ bài train; 3 fold không trùng tiếng vọng)

| Phương pháp | Accuracy | Số lượt |
|---|---|---|
| COOLANT (fixed) | 92.97 | 1 (fold 0) |
| COOLANT++ | 93.71 | 6 |
| Mạng nền | 94.26 | 6 |
| ANECHO (train bỏ 10% validation) | 94.91 | tất định |
| ANECHO, bỏ từng bài | 93.85 | tất định |
| ANECHO, trọng số bằng nhau | 94.41 | tất định |

## Twitter (MediaEval 2016), test chính thức (1.117 bài, 104 ảnh, 25 sự kiện mới)

Validation theo sự kiện cho mọi phương pháp. Đoán toàn "giả" được 57.56.

| Phương pháp | Accuracy (TB) | Từng lần | Macro-F1 | AUROC |
|---|---|---|---|---|
| COOLANT | 52.25 | 50.76 / 49.78 / 56.22 | 50.03 | – |
| COOLANT++ (lượt 1) | 56.85 | 53.09 / 58.28 / 59.18 | 55.24 | – |
| COOLANT++ (lượt 2, cùng lệnh, giữ logit) | 60.70 | 57.12 / 59.98 / 65.00 | 59.77 | 0.691 |
| ANECHO (echo, cap 10) | 57.06 | 42.70 / 68.67 / 59.80 | 54.06 | 0.725 |
| ANECHO, bỏ nguyên sự kiện* | 45.39 | 49.06 / 42.97 / 44.14 | 35.49 | 0.695 |
| ANECHO, bỏ từng bài* | 56.10 | 49.42 / 63.65 / 55.24 | 55.34 | 0.719 |

\* Phân tích làm sau khi đã thấy dòng ANECHO; không dùng để chọn cấu hình.

ANECHO − COOLANT++ (lượt 2) = −3.64 điểm. Bootstrap theo bài cho [−5.73, −1.52], nhưng nhãn gán theo **ảnh** nên đơn vị độc lập
là 104 ảnh; bootstrap theo cụm ảnh cho [−13.36, +4.87], p = 0.41: **không có khác biệt có ý nghĩa**. COOLANT++ chạy lại cùng
lệnh, cùng seed mà lệch 3.85 điểm so với lượt 1, tức nhiễu giữa các lượt lớn ngang mọi khác biệt giữa phương pháp.

Vì sao Twitter không phân biệt được phương pháp:
- Test chỉ có 104 ảnh; `attacks_paris` (288 bài) và `fuji_lenticular` (176) chiếm 41% số bài. Train có 15 sự kiện, `sandy` chiếm 74%.
- Kết quả phụ thuộc vào sự kiện nào bị giữ làm validation: lần 0 của ANECHO bỏ ra 10 sự kiện toàn tin giả, nên chỉ bắt 7.8% tin giả.
- Phát triển bằng bỏ lần lượt từng sự kiện trong 15 sự kiện train (`outputs/loeo/full`, 13.763 bài, 379 ảnh): accuracy 57.6, AUROC 0.511,
  AUROC theo ảnh 0.493. Không có tín hiệu xuyên sự kiện để thiết kế, nên chúng tôi không chỉnh ANECHO cho Twitter.

## Weibo-21 có ảnh, test chính thức (1.158 bài)

Dữ liệu: split chính thức MDFEND (train + val → train, test → test), ảnh lấy qua MCFEND (`COOLANT++/tools/prepare_weibo21.py`);
train 4.810 bài (2.254 giả), test 1.158 (517 giả). Khác Weibo-17, 27% bài test có tiếng vọng trong train, nên báo thêm phần test
**không tiếng vọng** (841 bài, `data/weibo21/test_echofree_ids.txt`, chốt trước mọi kết quả, không dùng nhãn).
Mọi phương pháp: validation 10% không trùng tiếng vọng, 50 epoch, patience 10. ANECHO dùng nguyên cấu hình Weibo, không chỉnh gì.

| Phương pháp | Toàn test (TB) | Từng lần | Không tiếng vọng | AUROC |
|---|---|---|---|---|
| COOLANT | 89.98 | 89.81 / 90.07 / 90.07 | 87.79 | 0.948 |
| Mạng nền | 90.33 | 90.33 / 90.50 / 90.16 | 88.82 | 0.959 |
| COOLANT++ | 90.79 | 91.45 / 89.64 / 91.28 | 89.26 | 0.969 |
| **ANECHO** | **92.08** | 92.49 / 91.97 / 91.80 | **90.57** | **0.976** |
| ANECHO ghép COOLANT++ (validation seed 0) | 92.75 | 92.66 / 92.75 / 92.83 | – | – |

ANECHO − COOLANT++ (gộp 3 + 3 lần): toàn test **+1.30** [+0.17, +2.48], p = 0.021; không tiếng vọng +1.31 [−0.16, +2.73], p = 0.075.
ANECHO − COOLANT: +2.10 [+0.83, +3.45] (không tiếng vọng +2.77); ANECHO − mạng nền: +1.76 [+0.72, +2.82] (+1.74).

### Ablation (TB 3 lần giữ lại; so với bản đầy đủ, KTC 95% bootstrap theo bài)

| Biến thể | Toàn test | Không tiếng vọng |
|---|---|---|
| ANECHO đầy đủ | 92.08 | 90.57 |
| Bỏ từng bài (leave-one-out) | −0.03 [−0.55, +0.43] | +0.16 |
| Nhóm ngẫu nhiên cùng cỡ | −0.03 | +0.16 |
| Không học: trọng số bằng nhau | −0.55 [−1.38, +0.29] | −0.32 |
| Bỏ nhân tích chữ x ảnh | −0.03 | −0.12 |
| Bỏ ảnh | **−1.61** [−2.62, −0.66] | **−2.26** [−3.45, −1.11] |
| Bỏ n-gram ký tự | −0.60 | −0.04 |
| Bỏ các tầng BERT trên chữ gốc | −0.26 | −0.63 |
| Bỏ BERT trên chữ bỏ định dạng | −0.12 | −0.12 |
| Bỏ thống kê văn phong | −0.20 | −0.24 |
| Chỉ BERT / chỉ n-gram / chỉ ảnh | 89.06 / 89.44 / 82.41 | 87.16 / 86.44 / 81.81 |

Đọc bảng: ở Weibo-21, bỏ nhóm tiếng vọng khi học **không** đóng góp (khác Weibo-17: +2.4). Lý do nằm ở dữ liệu train: Weibo-17 có
nhiều nhóm tiếng vọng lớn và lệch nhãn (nhóm ≥ 10 bài: 98% giả), Weibo-21 gần như toàn bài đơn lẻ (chỉ 137 bài trong nhóm ≥ 10,
56% giả), nên bỏ nhóm và bỏ từng bài là như nhau. Phần thắng ở đây đến từ ảnh (+1.6) và học trọng số nhiều nhân.

## Mọi độ đo (TB ± độ lệch chuẩn mẫu qua 3 lần; "giả" là lớp dương)

Tính lại từ dự đoán đã lưu (`runs/scripts/verify_tables.py`); COOLANT trên Weibo-17 không lưu logit nên không có AUROC.

**Weibo-17 (1.996 bài)**

| Phương pháp | Acc | Macro-F1 | P giả | R giả | F1 giả | P thật | R thật | F1 thật | AUROC |
|---|---|---|---|---|---|---|---|---|---|
| COOLANT | 88.86±0.45 | 88.86±0.45 | 89.72±0.50 | 87.83±1.37 | 88.76±0.54 | 88.05±1.12 | 89.89±0.67 | 88.96±0.37 | – |
| Mạng nền | 89.95±0.53 | 89.94±0.53 | 89.76±2.11 | 90.33±3.69 | 89.99±0.84 | 90.35±3.03 | 89.56±2.72 | 89.89±0.25 | 95.91±0.28 |
| COOLANT++ | 90.56±0.48 | 90.56±0.48 | 91.24±0.89 | 89.80±1.73 | 90.50±0.57 | 89.94±1.47 | 91.33±1.11 | 90.62±0.40 | 96.48±0.25 |
| **ANECHO** | **91.78±0.22** | **91.78±0.22** | **92.54±0.27** | 90.93±0.55 | **91.73±0.24** | 91.05±0.48 | **92.64±0.31** | **91.84±0.20** | **97.18±0.09** |
| ANECHO + COOLANT++ | 92.32±0.21 | 92.32±0.21 | 92.17±0.38 | 92.53±0.78 | 92.35±0.24 | 92.48±0.70 | 92.10±0.47 | 92.29±0.18 | 97.52±0.04 |

**Weibo-21, toàn test (1.158 bài)**

| Phương pháp | Acc | Macro-F1 | P giả | R giả | F1 giả | P thật | R thật | F1 thật | AUROC |
|---|---|---|---|---|---|---|---|---|---|
| COOLANT | 89.98±0.15 | 89.93±0.16 | 85.78±0.28 | **92.97±0.81** | 89.23±0.23 | **93.93±0.63** | 87.57±0.39 | 90.64±0.09 | 94.80±0.18 |
| Mạng nền | 90.33±0.17 | 90.21±0.14 | 89.48±2.54 | 88.91±2.96 | 89.14±0.22 | 91.16±1.99 | 91.47±2.63 | 91.28±0.36 | 95.91±0.09 |
| COOLANT++ | 90.79±1.00 | 90.69±0.94 | 89.42±4.25 | 90.33±3.18 | 89.77±0.66 | 92.22±2.14 | 91.16±4.37 | 91.61±1.23 | 96.85±0.12 |
| **ANECHO** | **92.08±0.36** | **92.00±0.36** | **90.85±0.85** | 91.49±0.39 | **91.17±0.36** | 93.10±0.26 | **92.56±0.79** | **92.83±0.36** | **97.64±0.08** |
| ANECHO + COOLANT++ | 92.75±0.09 | 92.68±0.09 | 90.57±0.24 | 93.49±0.30 | 92.01±0.10 | 94.61±0.22 | 92.15±0.24 | 93.36±0.08 | 97.94±0.03 |

**Weibo-21, phần không tiếng vọng (841 bài)**

| Phương pháp | Acc | Macro-F1 | F1 giả | F1 thật | AUROC |
|---|---|---|---|---|---|
| COOLANT | 87.79±0.18 | 87.31±0.17 | 84.84±0.17 | 89.78±0.18 | 93.05±0.40 |
| Mạng nền | 88.82±0.62 | 88.17±0.49 | 85.41±0.28 | 90.93±0.72 | 94.73±0.08 |
| COOLANT++ | 89.26±1.62 | 88.68±1.48 | 86.16±1.29 | 91.21±1.66 | 95.70±0.10 |
| **ANECHO** | **90.57±0.45** | **90.01±0.46** | **87.66±0.52** | **92.37±0.39** | **96.63±0.09** |
| ANECHO + COOLANT++ | 91.24±0.07 | 90.79±0.06 | 88.75±0.07 | 92.83±0.07 | 96.96±0.05 |

Trong các phương pháp đơn lẻ, ANECHO dẫn ở accuracy, macro-F1, F1 hai lớp và AUROC trên cả hai tập. Ngoại lệ: COOLANT có recall giả
(và precision thật) cao nhất trên Weibo-21 vì nó nghiêng về đoán "giả" (precision giả chỉ 85.8). Độ lệch chuẩn của ANECHO nhỏ
hơn COOLANT++ 2–3 lần.

## Kiểm tra tái lập (26/11/2026)

- **Chạy lại từ đầu** (`runs/scripts/r2.sh`, `r3.sh`): ANECHO 9 lượt (3 tập × 3 lần giữ lại) và sáu baseline 36 lượt
  (2 tập × 6 × 3 seed), so với các lượt đã báo cáo: **45/45 trùng từng bit** (logit lệch tối đa 0, không đổi dự đoán nào).
  Báo cáo: `runs/repro_check.out`.
- **Nạp lại checkpoint** (`outputs_repro/**/model.pt`, `runs/scripts/check_checkpoints.py`): tính lại logit test từ
  checkpoint và bộ đệm đặc trưng: **45/45 trùng từng bit**. Báo cáo: `runs/checkpoint_check.out`. Lần kiểm tra đầu phát hiện
  CAFE lấy mẫu khi dự đoán nên checkpoint không tái tạo được; đã cố định seed lấy mẫu và chạy lại CAFE (xem quy tắc so sánh).
- **Tính lại bảng** từ logit đã lưu (`runs/scripts/verify_tables.py`, chỉ cần numpy + scikit-learn): **527/527 số** trong file
  này khớp. Lần chạy đầu phát hiện 5 số lệch ở chữ số cuối (tính từ giá trị đã làm tròn), đã sửa.
- Mọi file kéo về máy local (dữ liệu, nguồn Weibo-21, bộ đệm đặc trưng ANECHO, output) trùng checksum với máy GPU.
- Không tái lập từng bit được: COOLANT, COOLANT++ và mạng nền tinh chỉnh encoder; checkpoint lượt chính thức không còn. Logit
  của chúng còn đủ để tính lại mọi bảng, nhưng train lại sẽ chỉ trong biên nhiễu giữa các lượt.

## Các hướng đã thử và loại
STRATA (tương tác, p-value hoán vị), SCION (ghép chủ đề), HONEST (thầy ngoài chủ đề), ECHO (giảm trọng số bài lặp: −0.84 điểm trên fold
phát triển), các cách ghép bằng chứng vào mạng (offset, joint). Xem README trong từng folder.
