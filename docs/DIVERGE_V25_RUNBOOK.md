# DIVERGE V2.5 — Vast.ai end-to-end runbook

Pipeline mới: `tools/diverge_v25.py`. Mọi job dùng format `python <file>.py <config>.yaml`. Full execution chạy trên Vast/Linux; local chỉ verification tổng hợp nhỏ. Không cần checkpoint lịch sử.

## Cohort được đăng ký

| Thành phần | Số lượng / lịch |
| --- | --- |
| Benchmark | Mirage main; MM-Health challenge |
| Paired seeds | 7, 13, 42, 44, 46, 57, 73, 89, 101, 137 |
| Arms | PR, PR_TEXT, AFFINE, EVIDENCE_ONLY, SCALAR, GATE |
| Model đầu ra | 2 × 10 × 6 = **120** |
| Shared warm-up | **20**; mỗi warm-up base tối đa 4 epoch + evidence tối đa 2 epoch |
| Joint continuations | **120**; tối đa 6 epoch mỗi nhánh |
| Small common-snapshot heads | Scalar và metric gate fit trên representation PR đã khóa; 40 head fits, không thêm 40 bản encoder |

Tổng giới hạn training chính: 20 × (4 + 2 + 6 × 6) = **840 epoch**, cộng auxiliary fitting, head fitting và evaluation. Đây không phải 120 lượt training độc lập trọn 12 epoch. Early stopping có thể giảm số epoch thực tế. Với epoch 30 giây, phần 840 epoch là khoảng 7 giờ; với 50 giây là khoảng 11 giờ 40 phút, **chưa gồm** fitting, checkpoint I/O, numerical references, inference và reporting.

PR là incumbent vision-recipient. PR_TEXT cung cấp training support cho text-recipient. AFFINE đổi objective; EVIDENCE_ONLY, SCALAR, GATE là pipeline controls. Mọi joint branch bắt đầu từ cùng base/evidence warm-up của seed đó. Warm-up được chọn theo PR geometry readout, đúng hành vi evidence-stage selection J1 hiện hữu. Đây là thiết kế common-warmup mới; không gọi các nhánh là khôi phục checkpoint V2 hoặc các warm-up được chọn độc lập theo từng recipe.

## 1. Cập nhật và giải nén

Chạy trong repo trên Vast. `/workspace/DIVERGE` là đường dẫn ở instance đã dùng trong phiên trước.

```bash
cd /workspace/DIVERGE
git pull origin main
export DIVERGE_REMOTE_EXECUTION=vast

pip install -r requirements-v25.txt

# Bundle gốc chứa Mirage và MM-Health; không cần checkpoint cũ.
python data_unzip.py config/data_download_v25.yaml

# Chỉ in roster, không load encoder hoặc dispatch training.
python tools/diverge_v25.py config/v25_jobs/plan.yaml

# Prepare canonical data, audit membership và tạo proposal exclusions label-blind.
python tools/diverge_v25.py config/v25_jobs/prepare_data.yaml
```

YAML `data_download_v25.yaml` chọn bundle Mirage/MM-Health và cache ZIP tại `outputs/downloads/v25/data.zip`. Lệnh `python data_unzip.py` không có YAML vẫn giữ default meme bundle của repo; dùng lệnh có YAML ở trên cho V2.5.

Nếu raw/prepared data đã có, downloader kiểm tra bytes trước khi tái dùng; preparer giữ kiểm tra schema/cleaning hiện hành. Không chuyển train/validation/test trái protocol. Với Health, đề xuất loại endpoint train/validation ưu tiên thấp hơn của các cross-split overlap, giữ nguyên toàn bộ test và thứ tự ID. Findings mới sau proposal phải được review lại; không tự mở rộng exclusions.

Kiểm tra output và các file:

```text
outputs/DIVERGE_V25/mechanistic_final_v25_1/data_request.json
outputs/DIVERGE_V25/mechanistic_final_v25_1/<dataset>/membership/proposal.json
outputs/DIVERGE_V25/mechanistic_final_v25_1/<dataset>/membership/original_overlap.csv
```

Các lệnh dưới biểu thị phê duyệt của researcher sau khi đọc đúng request. Templates luôn được tạo với `accept: false`; tool không tự chấp thuận.

```bash
# Phê duyệt membership views đã in; chưa cấp quyền training/test inference.
sed -i 's/accept: false/accept: true/' outputs/DIVERGE_V25/mechanistic_final_v25_1/approve_data.yaml
python tools/diverge_v25.py outputs/DIVERGE_V25/mechanistic_final_v25_1/approve_data.yaml

# Có thể giải phóng riêng ZIP tải về sau canonical preparation đã thành công.
# Job chỉ xóa outputs/downloads/v25/data.zip; kiểm tra lại hashes trước khi xóa.
python tools/diverge_v25.py config/v25_jobs/release_download.yaml

# Populate đúng pinned pretrained cache trên Vast nếu thiếu; không chạy training.
python tools/diverge_v25.py config/v25_jobs/bootstrap.yaml

# Fresh role allocation, audit lại sau exclusions, khóa registry và power sensitivity.
python tools/diverge_v25.py config/v25_jobs/prepare.yaml
```

## 2. Review thiết kế rồi phê duyệt

Root chung:

```text
/workspace/DIVERGE/outputs/DIVERGE_V25/mechanistic_final_v25_1
```

Trước dispatch, xem `registration.json`, `access_request.json` và hai file `<dataset>/perturbation_review.json`. Preview chỉ dùng tối đa tám training examples, gồm masked-observation previews. Masking bảo vệ boundaries, cue lexicon, capitalized và numeric spans theo tokenizer offsets. Label preservation vẫn là giả định có review, không phải bảo đảm trên mọi mẫu; controlled occlusion không đồng nhất natural domain shift.

Registry ghi rõ:

- 120 model mới, 20 warm-up và các fitting jobs nhỏ; source/config/environment/data hashes.
- Model selection, policy selection và audit nằm trong các group-disjoint roles của official train.
- Sáu primary contrasts, exact two-sided sign-flip, Holm, SESOI và power sensitivity. Mười seed không tự bảo đảm power 80,00%; independent confirmation chưa được cấp quyền.
- Test Mirage/Health đã xem: các hypotheses mới là retrospective. Không đổi recipe, alpha, threshold hoặc chọn recipient theo test.

```bash
# Phê duyệt registry training và giả định perturbations đã review.
sed -i 's/accept: false/accept: true/' outputs/DIVERGE_V25/mechanistic_final_v25_1/approve_training.yaml
python tools/diverge_v25.py outputs/DIVERGE_V25/mechanistic_final_v25_1/approve_training.yaml

# Cấp quyền conditional retrospective test inference cho đúng roster.
# Mỗi seed vẫn phải qua training/parity/auxiliary/numerical gates trước test forward.
sed -i 's/accept: false/accept: true/' outputs/DIVERGE_V25/mechanistic_final_v25_1/approve_access.yaml
python tools/diverge_v25.py outputs/DIVERGE_V25/mechanistic_final_v25_1/approve_access.yaml

# Kiểm tra CUDA, pinned cache và dung lượng cần thiết.
python tools/diverge_v25_vast.py config/v25_jobs/preflight.yaml
```

`diverge_v25_vast.py` dùng compiler TorchScript của PyTorch đang cài để import DeBERTa khi API `torch.jit.script` đã bị gỡ. Launcher kiểm tra hàm position bucketing đã được biên dịch và chạy đúng trên một tensor nhỏ, sau đó gọi preflight chuẩn với registry và approvals hiện có. Dùng launcher này cho `preflight` và `run_all` trên PyTorch 2.16 với Transformers 4.57.6.

Conditional access được review trước cohort để có thể stream theo seed trong disk hữu hạn. Nó ràng buộc source, roster, inputs và các gate bắt buộc; không giả định model đã qualified. Trước test của mỗi seed, `test_access.json` mới ràng buộc sáu completion hashes thực tế, policy lock và numerical receipt. Test dataset/forward của seed chỉ được tạo sau bước này.

Nếu storage blocked: xem `preflight.json`. Có thể chạy `release_download.yaml` nếu còn acquisition ZIP. Không xóa nguyên `outputs`, pretrained cache, prepared data hay các bundle còn dependency. Source/config đã đăng ký là immutable; không sửa YAML để tiếp tục một protocol khác trong cùng namespace.

## 3. Chạy toàn bộ thực nghiệm

Nên chạy trong tmux hiện có. Chạy một controller, không mở hai lệnh `run_all` đồng thời.

```bash
# Shared warm-up → 6 joint branches → fit/lock policies → references/gates
# → audit + authorized tests → seed report/ZIP → retire expired controls → next seed.
# Sau đủ 20 seed units: verify → six-contrast statistics → figures/report → final ZIP.
python tools/diverge_v25_vast.py config/v25_jobs/run_all.yaml
```

Thứ tự dataset là Mirage rồi Health. Có tqdm ở training/auxiliary fitting, encoder panels, readouts, numerical references, shared-group bootstrap và verification. Classification reports được in cho selected clean/stress validation của từng stage/output bundle; epoch logs của J1 hiện hữu vẫn giữ nguyên.

GPU/CPU:

- Encoder training và inference bắt buộc CUDA; geometric kernels giữ FP32, references FP64.
- Full training effective batch size giữ 32; train/eval microbatch được auto-calibrate theo VRAM và paired qua các joint branches của seed.
- `max_workers: 6`, `max_cpu_threads: 8`; worker thực tế còn phụ thuộc CPU affinity/quota và pool budget, được in trong DataLoader logs.
- Head fitting dùng cached embeddings, batch 32 và tối đa sáu epoch/head, giữ class-weight policy của J1 và chọn best head trên model-selection development. Encoder/native model đóng băng trong fitting này. Đây không phải freeze encoder trong J1.

Raw panels được encode lại khi input corruption thay đổi. Embeddings clean không dùng thay cho corrupted input. Các scalar/gate common-snapshot heads fit bằng fit role, dùng cùng full-information features và giữ nguyên PR state. Controls train riêng vẫn được báo riêng.

Numerical budget: 16 label-blind development cases cho mỗi declared geometry policy; hiện 11 policies/seed = 176 cases/seed, 3.520 cases toàn cohort. Dùng đúng reference, finite-difference, derivative, box và objective-gap tolerances V2. Unqualified references được giữ; derivative/gap/rank failures chặn test. Unqualified matching/strength controls không biến thành qualified bằng cách bỏ seed hoặc nới ngưỡng.

## 4. Resume và tình huống dừng

Trong terminal khác có thể xem tiến độ metadata mà không tranh writer lock:

```bash
python tools/diverge_v25.py config/v25_jobs/status.yaml
```

```bash
cd /workspace/DIVERGE
export DIVERGE_REMOTE_EXECUTION=vast
python tools/diverge_v25_vast.py config/v25_jobs/run_all.yaml
```

Checkpoint resume ở epoch boundary. Warm-up và completed branches có binding đúng được tái dùng; seed đã export/verify được bỏ qua. Source/config/data/environment thay đổi sẽ bị chặn. Nếu đổi environment hoặc recipe, cần protocol/consent mới thay vì sửa receipt cũ.

Nếu lần chạy trước dừng ở `RecipientModel` thiếu `frozen_representation`, cập nhật `main` rồi chạy lại `run_all.yaml` bằng launcher trên. V2.5 dùng `PilotModel` với mặc định J1 để khớp giao diện `run_stage`. Pipeline đối chiếu đúng cặp phiên bản nguồn trong manifest bản sửa, ghi `stage_source_continuation.json` và dùng lại registry, approvals và preflight đã qua. File này đi cùng provenance của bản export.

Nếu đánh giá dừng ở `Immutable cohort record differs` cho `validation_audit__both_shift.json`, cập nhật `main` và chạy lại cùng `run_all.yaml`. Mỗi manifest `both_shift` được ghi theo hai mức nhiễu đã khóa cho seed. Pipeline giữ các manifest cũ, dùng lại checkpoint đã hoàn tất và đối chiếu các partition đã ghi khi tiếp tục đánh giá dở. Receipt `panel_source_continuation.json` liên kết bản sửa với registry và approvals hiện có.

Resume best/last được xóa sau inference bundle + reload parity + completion. Warm-up/fork auxiliary state được giữ tới khi sáu nhánh hoàn tất. Control bundles chỉ được xóa sau mọi dependent inference, numerical checks, per-seed report và ZIP read-back verification. PR bundles và common-snapshot control heads được giữ để replay các phân tích chính. Retirement có intent record để tiếp tục sau crash, không xóa PR hoặc datasets.

Một matching failure có thể dẫn tới primary contrast `inconclusive`; đây là kết quả được giữ. Một runtime failure/missing partition thì là `incomplete` và phải sửa/resume, không ghi thành kết quả khoa học âm. Không tự thêm seed sau khi xem p-value.

## 5. Kiểm tra và export riêng

`run_all` đã gọi các bước này khi hoàn tất; các lệnh dưới dùng để kiểm tra lại hoặc tạo lại báo cáo từ outputs đã có, không train lại.

```bash
python tools/diverge_v25.py config/v25_jobs/verify.yaml
python tools/diverge_v25.py config/v25_jobs/report.yaml
python tools/diverge_v25.py config/v25_jobs/export.yaml
```

Kết quả dành để download:

```text
/workspace/DIVERGE/outputs/DIVERGE_V25/mechanistic_final_v25_1/exports/DIVERGE_V25_results_only.zip
```

Trong ZIP: `V25_results_only/report/` chứa `report.md`, `summary.json`, `native_scores.csv`, `training_readout.csv`, `primary_contrasts.csv`, full metrics, training lineage registry và SVG/PNG figures. Các thư mục dataset/seed chứa raw prediction Parquet, policy locks, calibration/readout diagnostics, FP64 archives/references và receipts. Không chứa checkpoint hoặc training directories.

Thư mục report trên server:

```text
/workspace/DIVERGE/outputs/DIVERGE_V25/mechanistic_final_v25_1/report
```

`LOCAL_IMPLEMENTATION_READY` lấy từ source-bound local test evidence. `REMOTE_EXECUTION_COMPLETE` xác nhận đủ outputs thực tế. `REMOTE_EXPERIMENT_VERIFIED` chỉ đạt khi numerical/matching/strength gates của **retrospective study này** đủ; không thay flags của các cohort cũ. `INDEPENDENT_CONFIRMATORY_VERIFIED` và Phase C vẫn false. Superiority được quyết định riêng theo six-contrast family, hiệu ứng/CI và criteria đã khóa; hoàn tất chạy không tự tạo superiority.

Raw metrics giữ precision gốc; các bảng/figures trình bày rates với hai chữ số thập phân và phần trăm. NLL/cost/counts giữ đơn vị riêng. AUROC từ probabilities và ranking-AUROC từ raw margins được lưu riêng để nhận diện numerical saturation khi temperature scaling tạo probabilities 0/1.

## Local implementation verification

Chỉ lệnh này dành cho local:

```bash
python tools/verify_v25_local.py config/v25/local.yaml
```

Giới hạn: hai synthetic tensor pairs, batch hai, tối đa tám fixture records, hai optimizer updates, hai tiny FP64 cases. Không real dataset, pretrained download, full-model experiment hoặc historical prediction replay. Evidence: `docs/verification/v25_local.json` và `v25_local.txt`.
