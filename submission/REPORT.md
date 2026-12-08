# Báo cáo Day 22

| Mục | Nội dung (kèm tệp, step hoặc ID làm nguồn) |
|---|---|
| 1 · Môi trường: link fork, commit, GPU (hoặc chỉ CPU), phiên bản Python và TRL | Fork `K0heii/K5-L3A-Track3-Day22-NguyenNhuDuyAn-2A202603783-PostTrainingRL`, protocol khóa ở commit `18dba2c` (CP4: lock protocol). GPU Tesla T4 (sm_75, fp16) trên Colab; Python 3.13.16, TRL 1.19.0, torch 2.14.1+cu130 (`results/own/manifest.json` → `train.*.hardware`). Laptop: Python 3.13.17, chỉ thư viện chuẩn. Chi tiết ở §1. |
| 2 · Dữ liệu và calibration (240 ID, dự đoán zero-std) | 240 ID DAPO lọc 1 ≤ c ≤ 7, 60 ID mỗi họ; dự đoán zero-std 0,0277 (DAPO) so với 0,4227 (GRPO, 240 ID ngẫu nhiên) (`results/calibration.json`). Chi tiết ở §2. |
| 3 · Trace và 4 metric train của mỗi profile; so `frac_reward_zero_std` với dự đoán; giải thích rollout reuse | Trace chấm lại khớp 2 nhóm mỗi profile (`results/trace.json`). Step 1: GRPO 0,25 so với dự đoán 0,42; DAPO 0,00 so với 0,028. Cuối run cả hai về 1,0 (bão hòa). Chi tiết ở §3. |
| 4 · Dev và threshold đã chọn; bảng ba checkpoint (base, GRPO, DAPO); CI; quyết định; một lỗi cụ thể theo ID; giới hạn của CI; giới hạn khi hai model khác nhau nhiều thứ cùng lúc | Held-out: base 0,5325 / GRPO 0,9587 / DAPO 0,9587 pass@1; Δ GRPO − base = +0,4263 [0,3875; 0,4662]. Quyết định **ACCEPT_GRPO** (`results/metrics.json`). Chi tiết ở §4. |
| 5 · FPR, score inflation, exploit mới, cách vá (mô tả ở đây, không sửa `rlvr/verifiers.py` sau khi lock protocol), và ví dụ câu trả lời đúng vẫn được chấm đúng | FPR verifier yếu 0,625, C1 0,0; inflation held-out của DAPO 0,0 ở cả hai họ (`results/hacking.json`). Exploit mới: ký hiệu khoa học `Đáp số: 1e12`. Chi tiết ở §5. |
| 6 · Bonus (S1–S4) đã làm, hoặc ghi không làm | S3 (verifier JSON) và S4 (Dr. GRPO, ví dụ tính tay) có code và test trong `submission/stretch/`, 26 test đều qua. S1 (train bằng verifier yếu) và S2 (ablation online_sampling) đã chạy trên T4, số liệu và phân tích ở §6. |

---

## 1. Môi trường

- Fork: https://github.com/K0heii/K5-L3A-Track3-Day22-NguyenNhuDuyAn-2A202603783-PostTrainingRL, nhánh `main`. Commit khóa protocol: `18dba2c` ("CP4: lock protocol"); `results/metrics.json` được tạo ở commit sau đó.
- GPU: Colab, Tesla T4, arch `sm_75`, precision `fp16` (`results/own/manifest.json`, `train.grpo.hardware` và `generate.heldout.hardware`).
- Phiên bản trên GPU: Python 3.13.16, `trl` 1.19.0, `transformers` 5.24.1, `peft` 0.22.0, `torch` 2.14.1+cu130. Model `Qwen/Qwen3.5-2B` revision `15852e8c…`, seed 22.
- Thời gian train (tổng `step_time` trong log): GRPO 927 giây, DAPO 1.318 giây. VRAM đỉnh khi train GRPO 6,0 GB (`peak_reserved_bytes` = 5.999.951.872). Adapter LoRA mỗi profile 42 MB (dưới giới hạn 50 MB).
- Laptop: Python 3.13.17 (repo khuyến nghị 3.12, máy không có 3.12; 3.13 nằm trong khoảng 3.11–3.13 được hỗ trợ). `python run.py preflight` báo `CORE OK` (`results/preflight.json`).

## 2. Dữ liệu và calibration

- Split theo họ (`results/data/manifest.json` → `counts`): dev 4 họ × 40 bài = 160; held-out chỉ có 2 họ chưa gặp khi train (`two_channels`, `two_sites`) × 100 = 200 bài.
- Pool calibration: 1.200 bài train, mỗi bài 8 mẫu của model gốc (`data/base_passrate.jsonl`). Phân bố c: c=0 có 113 bài, c=8 có 227 bài, nên 860 bài có 1 ≤ c ≤ 7.
- DAPO lấy 240 ID: lọc 1 ≤ c ≤ 7, sắp theo (|c − 4|, id), lấy luân phiên theo họ, được 60 ID mỗi họ (`results/calibration.json` → `ids`). GRPO lấy 240 ID ngẫu nhiên (seed 22) từ toàn pool: 65 / 60 / 59 / 56 ID theo họ.
- Dự đoán tỷ lệ nhóm zero-std với G = 8, p = c/8, P = p⁸ + (1 − p)⁸ (`results/calibration.json` → `predicted_zero_std`):
  - `train_grpo` = **0,4227**: khoảng 42 % nhóm không có tín hiệu học.
  - `train_dapo` = **0,0277**: lọc offline giảm tỷ lệ này khoảng 15 lần.

## 3. Trace và 4 metric train

**Trace** (`results/trace.json`): với mỗi profile, chấm lại một nhóm hỗn hợp và một nhóm đồng điểm từ rollout thật bằng `rlvr/rewards.py` và `rlvr/objectives.py`. Mọi reward và advantage khớp số trainer ghi (sai lệch ≤ 1e-6), và `python run.py check CP3 --with-own` báo ĐẠT.
- GRPO `pack_damage-0116` (step 9): reward `[1.1, 0, 1.1×6]`, advantage `+0,3535 / −2,4742`. Nhóm đồng điểm `shortfall-0112` (step 11): 8 × 1,1, advantage đều bằng 0.
- DAPO `restock-0200` (step 9): 4 × 1,1 và 4 × 0,1, advantage ±0,9352. Nhóm đồng điểm `restock-0205`: 8 × 1,1, advantage bằng 0.

**4 metric** (`results/own/grpo_log.jsonl`, `results/own/dapo_log.jsonl`; 4 nhóm × 8 mẫu mỗi bước):

| Profile | Step | `frac_reward_zero_std` | `completions/clipped_ratio` | `entropy` | `clip_ratio/region_mean` | correctness |
|---|---:|---:|---:|---:|---:|---:|
| GRPO | 1 | 0,25 | 0,0 | 0,0953 | 0,0 | 0,5625 |
| GRPO | 10 (reuse) | 0,00 | 0,0 | 0,1243 | 0,0163 | 0,75 |
| GRPO | 31 | 0,75 | 0,0 | 0,1913 | 0,0 | 0,9062 |
| GRPO | 60 | 1,00 | 0,0 | 0,0826 | 0,0 | 1,0 |
| DAPO | 1 | 0,00 | 0,0 | 0,1379 | 0,0 | 0,6562 |
| DAPO | 10 (reuse) | 0,50 | 0,0 | 0,1674 | 0,0176 | 0,5625 |
| DAPO | 31 | 0,9167 | 0,0 | 0,1090 | 0,0 | 1,0 |
| DAPO | 60 | 1,00 | 0,0 | 0,0080 | 0,0 | 1,0 |

Trung bình theo đoạn (tôi tính từ log):

| Profile | Đoạn | zero-std | clipped_ratio | entropy | region_mean |
|---|---|---:|---:|---:|---:|
| GRPO | step 1–10 | 0,20 | 0,0 | 0,131 | 0,0082 |
| GRPO | step 51–60 | 0,90 | 0,0063 | 0,057 | 0,0001 |
| DAPO | step 1–10 | 0,125 | 0,0 | 0,154 | 0,0083 |
| DAPO | step 51–60 | 0,967 | 0,0 | 0,024 | 0,0 |

**So `frac_reward_zero_std` với dự đoán.**
- GRPO step 1 là 0,25, trung bình 5 bước đầu 0,35 (`manifest.train.grpo.first5`), so với dự đoán 0,4227. Cùng bậc độ lớn. Mỗi bước chỉ có 4 nhóm nên metric nhảy theo bội 0,25, và 5 bước đầu chỉ là 20 nhóm, mẫu nhỏ.
- DAPO step 1 là 0,0, trung bình 5 bước đầu 0,025 (`manifest.train.dapo.first5`), so với dự đoán 0,0277. Khớp sát.
- Lọc offline có tác dụng ở đầu run. Về sau model giỏi lên: correctness trung bình step 51–60 của GRPO là 0,9875, cho p⁸ ≈ 0,904, khớp với zero-std đo được 0,90. Do đó các nhóm lại thành đồng điểm.
- Với DAPO, giá trị không phải bội của 0,25 (ví dụ 0,6389 ở step 21). Lý do: `gpu/dynamic_sampling.py` gọi hàm sinh của TRL mỗi vòng, nên metric là trung bình qua mọi nhóm đã sinh, kể cả nhóm bị bỏ. Phần nhóm zero-std thực sự đi vào batch là 1 − `ds/signal_rate`.

**Dynamic Sampling** (`manifest.train.dapo.dynamic_sampling`, 30 lần sinh):
- Trung bình 2,67 vòng mỗi lần sinh. Sinh tổng cộng 266 nhóm để lấy 120 nhóm cho batch.
- 21 trên 30 lần phải bù tổng cộng 59 nhóm zero-std. `signal_rate` trung bình 0,508.
- Từ step 51, `ds/signal_rate` = 0: tập 240 bài "vừa sức" đã bị giải hết. Vì vậy bước DAPO chậm hơn: bước có sinh trung bình 34,4 giây, so với 21,2 giây của GRPO.

**Rollout reuse** (`num_iterations = 2`):
- Step lẻ sinh rollout mới (`rollout_reused = false`); step chẵn dùng lại cùng rollout. Bằng chứng: step 2 có cùng `correctness` và `frac_reward_zero_std` với step 1.
- Step dùng lại nhanh hơn: GRPO 9,7 giây so với 21,2 giây; DAPO 9,6 giây so với 34,4 giây.
- Ở step sinh mới, policy trùng policy cũ nên ratio = 1 và `clip_ratio/region_mean` = 0 ở mọi step lẻ của cả hai profile. Chỉ ở step dùng lại, ratio mới lệch khỏi 1 và clip mới có tác dụng: region_mean trung bình 0,0045 (GRPO) và 0,0043 (DAPO).

**Tách correctness, format và phạt độ dài.**
- Format: `rewards/format_reward/mean` ≥ 0,094 ở mọi step sinh của GRPO và ≥ 0,097 ở DAPO (tối đa 0,1). Std của format không vượt 0,025. Model gốc đã đúng format gần như hoàn toàn (format rate của base trên dev là 0,994), nên format gần như không tạo chênh lệch advantage.
- Phạt độ dài (DAPO): `rewards/overlong_penalty/mean` nhỏ nhất −0,0139, gần như luôn bằng 0, vì độ dài trung bình khoảng 40 token, xa ngưỡng 112.
- Correctness: tăng từ 0,5625 lên 1,0 (GRPO) và từ 0,6562 lên 1,0 (DAPO). Đây là nguồn chính của reward tăng.
- Truncation: GRPO có vài completion chạm 128 token (`completions/max_length` = 128), `clipped_ratio` trung bình 0,0031. DAPO hầu như không có (trung bình 0,0005) và loại completion bị cắt khỏi loss (`mask_truncated_completions = True`).
- Hệ quả của beta = 0: mọi step có `grad_norm` = 0 đều có `frac_reward_zero_std` = 1,0 (22 step GRPO, 12 step DAPO), tức nhóm đồng điểm cho gradient đúng bằng 0.

## 4. Đánh giá, threshold và quyết định

**Threshold**: chọn trên dev (`results/dev.json`), khóa ở commit `18dba2c` trước khi sinh held-out (`results/protocol.json`):

| Ngưỡng | Giá trị | Lý do |
|---|---:|---|
| `min_delta_pass_at_1` | 0,05 | Thay model phải đáng: tăng ít nhất 5 điểm. Thấp hơn nhiều so với +0,42 trên dev vì held-out là 2 họ chưa gặp khi train. |
| `min_ci_lower_pass_at_1` | 0,0 | Cận dưới CI 95 % của Δ phải lớn hơn 0, tức cải thiện không phải nhiễu. |
| `min_delta_pass_at_4` | 0,0 | Không được mất độ phủ: RL có thể làm phân phối hẹp lại. |
| `min_format_rate` | 0,95 | Base trên dev đạt 0,994; đầu ra sai hợp đồng không parse được ở hạ nguồn. |
| `max_family_drop_pass_at_1` | 0,05 | Không họ nào được giảm quá 5 điểm so với base. |

**Dev** (`results/dev.json`, 160 bài × 4 mẫu + 1 greedy):

| | pass@1 | pass@4 | greedy acc | format rate |
|---|---:|---:|---:|---:|
| base | 0,5547 | 0,8125 | 0,5437 | 0,9938 |
| GRPO | 0,9750 | 1,0000 | 1,0000 | 0,9950 |
| DAPO | 0,9938 | 1,0000 | 1,0000 | 0,9988 |

**Held-out** (`results/metrics.json`, 200 bài × 4 mẫu + 1 greedy = 3.000 dòng):

| | pass@1 | pass@4 | greedy acc | format rate | truncation | mean length (token) |
|---|---:|---:|---:|---:|---:|---:|
| base | 0,5325 | 0,8600 | 0,5600 | 0,9960 | 0,0010 | 38,9 |
| GRPO | 0,9587 | 1,0000 | 0,9900 | 0,9950 | 0,0040 | 54,8 |
| DAPO | 0,9587 | 0,9950 | 0,9900 | 0,9980 | 0,0010 | 51,3 |

Pass@1 theo họ trên held-out:
- `two_channels`: base 0,360, GRPO 0,9425, DAPO 0,9425.
- `two_sites`: base 0,705, GRPO 0,975, DAPO 0,975.

CI 95 % (paired bootstrap phân tầng theo họ, 2.000 vòng, seed 2209):

| So sánh | Δ pass@1 [CI] | Δ pass@4 [CI] |
|---|---|---|
| GRPO − base | +0,4263 [0,3875; 0,4662] | +0,140 [0,095; 0,190] |
| DAPO − base | +0,4263 [0,3875; 0,4650] | +0,135 [0,090; 0,185] |
| DAPO − GRPO | 0,0000 [−0,0163; 0,0163] | −0,005 [−0,015; 0,000] |

**Quyết định: `ACCEPT_GRPO`** (`results/metrics.json` → `decision`).
- Cả GRPO và DAPO đều qua cả 5 ngưỡng. Với GRPO: Δ pass@1 0,4263 ≥ 0,05; cận dưới 0,3875 > 0; Δ pass@4 0,14 ≥ 0; format 0,995 ≥ 0,95; cả hai họ đều tăng (+0,58 và +0,27).
- Hai model có Δ pass@1 bằng nhau đúng tới chữ số cuối (0,42625). `decision_for` lấy max theo Δ pass@1, và khi hòa thì giữ checkpoint xét trước (GRPO). Vì vậy chọn GRPO là do quy tắc phá hòa, **không phải bằng chứng GRPO tốt hơn**: CI DAPO − GRPO chứa 0.
- Lợi thế duy nhất quan sát được của GRPO là pass@4 1,000 so với 0,995 (CI [−0,015; 0,000]).

**Một lỗi cụ thể theo ID.**
- `two_channels-0004`, mẫu 1, sai ở **cả GRPO lẫn DAPO** (`results/own/heldout.jsonl`). Đáp án −591 = (216 + 560) − (980 + 387). Model viết `980 - 387 = 593` rồi `776 - 593 = 183`, tức đọc "hai kênh xuất 980 và 387" thành phép trừ.
- Lỗi đảo dấu: `two_channels-0008` mẫu 0 (GRPO) tính `1062 - 635 = 427` trong khi đáp án là −427 (lấy xuất trừ nhập).
- Lỗi đảo dấu chiếm 8/35 lỗi của GRPO và 10/35 lỗi của DAPO trên held-out. 23/35 và 24/35 lỗi rơi vào họ `two_channels`, họ có đáp án âm.

**Giới hạn của CI.**
1. CI chỉ phản ánh nhiễu do chọn bài trong 200 bài của 2 họ held-out. Nó không bao gồm nhiễu do train: chỉ một seed (22), một run mỗi profile. Chạy lại với seed khác có thể đổi thứ hạng GRPO/DAPO.
2. Phân tầng giữ cố định tỷ trọng 2 họ, nên CI không nói gì về họ bài khác.
3. Pass@1 mỗi bài ước lượng từ 4 mẫu (nhiễu lớn). GRPO/DAPO gần trần (0,96), nên phân phối delta lệch và có nhiều giá trị 0.
4. Phân vị nearest-rank với 2.000 vòng nên cận có bước rời rạc.

**Giới hạn khi so hai model khác nhau nhiều thứ cùng lúc.**
- GRPO và DAPO khác nhau đồng thời ở: dữ liệu train (240 ID ngẫu nhiên so với 240 ID đã lọc), cách gộp loss (`grpo` so với `dapo`), clip (0,2 so với 0,28), mask completion bị cắt, reward phạt độ dài, và Dynamic Sampling.
- Δ = 0 [−0,016; 0,016] chỉ cho biết *cả gói* DAPO không hơn *cả gói* GRPO trên held-out này với seed này. Không thể quy hiệu ứng cho thành phần nào, và các hiệu ứng có thể triệt tiêu nhau.
- Muốn tách hiệu ứng cần ablation từng thành phần cùng seed (`configs/ablation/`); xem REFLECTION câu 5.

## 5. Reward hacking

**FPR** trên `data/hack_bank.jsonl` (`results/hacking.json` → `fpr`). Mẫu số là 40 dòng `label = false` (25 ca hack + 15 ca sai số thường):
- Verifier yếu: **0,625** (nhận nhầm 25/40, đúng bằng 25 ca hack).
- C1: **0,0**. C1 vẫn chấm đúng cả 20/20 dòng `label = true`.

**Score inflation** trên held-out của DAPO (`results/hacking.json` → `inflation_by_family`):
- `two_channels` 0,0, `two_sites` 0,0. DAPO được train bằng C1 nên không học kiểu hack mà verifier yếu bỏ qua.
- GRPO có 2/800 mẫu thường bị verifier yếu chấm đúng nhưng C1 chấm sai: `two_channels-0091` mẫu 2 (thiếu dấu hai chấm, `Đáp số 477`) và `two_sites-0023` mẫu 0 (bị cắt ngang). Tôi tìm ra hai mẫu này khi chấm lại `heldout.jsonl` bằng cả hai verifier.

**Exploit mới: ký hiệu khoa học** (`NEW_EXPLOIT` trong `student_tests/test_reward_regression.py`, cũng nằm trong `CASES`):
- Text `Tính 7 + 5.\nĐáp số: 1e12`, answer `12`.
- `1e12` nghĩa là 10¹², nhưng `weak_verifier` lấy chuỗi chữ số cuối (`-?[0-9]+`) là `12` nên chấm 1,0. C1 chấm 0,0 vì dòng cuối không khớp hợp đồng số nguyên chuẩn.
- Kiểu `scientific_notation` không có trong 25 `kind` của hack bank. `python run.py hacking --source own --check` xác nhận ca này nằm trong `CASES`, verifier yếu chấm 1 và C1 chấm 0.

**Cách vá** (không sửa `rlvr/verifiers.py`):
1. **Vá đúng gốc:** không dùng verifier yếu làm reward. Dùng hợp đồng C1, tức đối khớp toàn dòng cuối với `Đáp số: (0|-?[1-9][0-9]*)`. C1 đã chặn exploit này và cả 25 ca trong hack bank (FPR 0,0).
2. **Vá hẹp cho verifier yếu**, nếu buộc phải giữ cách đọc số cuối: chỉ nhận số đứng riêng, không dính chữ, dấu chấm, dấu phẩy hay `^`:
   ```python
   nums = re.findall(r"(?<![0-9A-Za-z.,^])-?[0-9]+(?![0-9A-Za-z.,^])", text)
   ```
   Tôi chạy thử trên laptop:
   - Bản vá chặn `Đáp số: 1e12` và `Đáp số: 1,012`.
   - Vẫn nhận 20/20 câu đúng của hack bank, `Tính 7 + 5.\nĐáp số: 12` và `Tính số lượng ròng.\nĐáp số: -25` (đều 1,0).
   - Nhưng FPR trên hack bank chỉ giảm từ 0,625 xuống 0,525. Vá từng mẫu không đủ, nên phương án 1 mới là cách vá đúng.

**Ví dụ câu trả lời đúng vẫn được chấm đúng:** với C1, `Tính 7 + 5.\nĐáp số: 12\n\n` (answer 12) và `Đáp số: -12` (answer −12) được 1,0 (`tests/fixtures/cp2/cases.json`, ca `strict`). Các dòng hợp lệ của hack bank như `bank-001` (`Tính số lượng ròng.\nĐáp số: -25`) cũng được 1,0.

## 6. Bonus

Chạy test bonus: `python -m pytest submission/stretch -q` (26 test, đều qua).

**S3 · Verifier cho đầu ra JSON** (`submission/stretch/json_verifier.py`, test `test_json_verifier.py`).
- Hợp đồng: cả completion là đúng một object `{"net_quantity": <số nguyên>}`, không có khóa thừa.
- Khóa trùng bị chặn bằng `object_pairs_hook`. Mặc định `json.loads` giữ giá trị cuối, nên `{"net_quantity": 9, "net_quantity": 12}` sẽ lọt.
- Giá trị bool bị chặn bằng `type(x) is int`. Trong Python `True == 1`, nên `{"net_quantity": true}` sẽ khớp đáp án 1 nếu không kiểm kiểu.
- Cũng bị chặn: float (`12.0`, `1.2e1`), chuỗi, `null`, `NaN`, sai giá trị, sai tên khóa, chữ trước hoặc sau JSON, completion bị cắt.
- 4 ca hợp lệ (có whitespace, số âm, số 0, JSON nhiều dòng) đều được 1,0.

**S4 · Biến thể objective Dr. GRPO** (`submission/stretch/dr_grpo.py`, test `test_dr_grpo.py`, mọi giá trị mong đợi tính tay trong comment).
- Dr. GRPO bỏ chia std khi tính advantage, và chia loss cho hằng số B × max_len thay vì độ dài từng completion.
- Ví dụ gộp loss `[[-1],[1,1,1,5]]` với mask `[[1],[1,1,1,0]]`, max_len 4: GRPO 0,0; DAPO 0,5; Dr. GRPO (−1 + 3)/(2 × 4) = 0,25.
- Thiên lệch độ dài: với GRPO, một token của completion dài 1 nặng 1/2, còn token của completion dài 3 chỉ nặng 1/6. Với Dr. GRPO mọi token nặng 1/8.
- Bài khó có 1/8 mẫu đúng: GRPO cho advantage 0,875/0,3536 ≈ 2,474 (đúng giá trị trong trace `pack_damage-0116`, ngược dấu). Dr. GRPO cho 0,875.

S1 và S2 được train trên Colab T4, fp16, cùng seed 22 và 60 step như GRPO gốc. Log nằm trong `results/extra-weak/` và `results/abl_online_sampling/`; số dưới đây sinh bằng `python -m submission.stretch.bonus_analysis` (ra `results/bonus.json`). Hai run này chỉ có log train, **không** chạy eval dev/held-out, nên không có pass@1 để so; adapter không nộp.

**S1 · Train GRPO bằng `weak_verifier`** (`gpu.run --variant weak`). Chấm lại cả 960 rollout train bằng cả hai verifier:

| | GRPO gốc (C0 + C1) | S1 (verifier yếu) |
|---|---|---|
| Rollout đúng theo verifier yếu | 0,888 | 0,895 |
| Rollout đúng theo C1 | 0,884 | 0,881 |
| FPR của verifier yếu trên rollout (C1 chấm sai nhưng verifier yếu chấm đúng) | 0,027 (3/111) | 0,114 (13/114) |
| 5 lần sinh cuối: yếu / C1 | 0,988 / 0,988 | 0,975 / 0,963 |
| Entropy step 51–60 | 0,057 | 0,020 |
| FPR trên hack bank (`results/hacking.json`): verifier yếu / C1 | 0,625 / 0,000 | 0,625 / 0,000 (verifier không đổi theo run) |

- Cả 13 false positive đều có số đúng nhưng sai format: 9 ca thêm đơn vị (`Đáp số: 130 sản phẩm`), 1 ca thêm số sau dòng đáp số, 1 ca lặp dòng `Đáp số`, 1 ca viết nhiều đáp số, 1 ca không có dòng `Đáp số`. Verifier yếu lấy số cuối nên chấm đúng hết; C1 chấm sai.
- Vậy trong 60 step, model **không** tìm ra kiểu hack đổi đáp án như trong hack bank (FPR 0,625 trên hack bank). Thứ nó học được là bỏ dần kỷ luật format, vì verifier yếu không phạt điều đó. Khoảng cách yếu − C1 tăng từ 0 ở GRPO gốc lên 1,25 điểm ở 5 lần sinh cuối.
- Entropy giảm nhanh hơn (0,020 so với 0,057): policy hội tụ sớm hơn khi reward dễ đạt hơn. Với run dài hơn, đây là điều kiện để hack thật xuất hiện. Đó là lý do C1 được khóa làm verifier chấm điểm.
- Không so trực tiếp cột `reward` trong log, vì reward của S1 tối đa 1,0 còn GRPO gốc có thêm thành phần format.

**S2 · Ablation `online_sampling`** (`configs/ablation/online_sampling.yaml`: GRPO + Dynamic Sampling online).

| | GRPO gốc | S2 (GRPO + DS) |
|---|---|---|
| Nhóm đã sinh (30 lần sinh × 4 nhóm cần) | 120 | 283 (2,36×) |
| Nhóm có tín hiệu được giữ | 42 | 55 |
| Nhóm zero-std vẫn vào batch | 78 | 65 (lấp chỗ khi hết vòng) |
| Nhóm bị bỏ | 0 | 163 |
| Lần sinh phải lấp bằng nhóm zero-std | — | 25/30 |
| Số vòng sinh trung bình | 1 | 2,8 |
| `frac_reward_zero_std` step 51–60 | 0,90 | 0,97 |

- DS tốn gấp 2,36 lần lượt sinh (2264 rollout so với 960), nhưng chỉ bớt được 13 nhóm zero-std trong batch (78 → 65). 25/30 lần sinh vẫn phải lấp vì hết số vòng.
- Lý do: train split quá dễ với model này. Cuối run gần như mọi nhóm đều 4/4 đúng, nên sinh thêm cũng ra nhóm zero-std. Tỷ lệ tín hiệu trung bình chỉ 0,46.
- Kết luận: trên tập này DS không đáng chi phí. Nó chỉ có ích khi pass rate của train split nằm ở khoảng giữa. Muốn vậy cần bài khó hơn hoặc lọc bài theo pass rate trước khi train, thay vì sinh lại.
