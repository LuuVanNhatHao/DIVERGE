# DIVERGE V2 — Hateful Memes và MAMI: external gọn

Roster đã được researcher chọn: **PR, AFFINE, EVIDENCE_ONLY × 5 seeds `[7,13,42,44,46]` cho mỗi benchmark**. Tổng 30 model, chạy tuần tự. Đây là fresh training trên từng benchmark với recipe V2/J1 đã chốt; không phải zero-shot transfer từ checkpoint Mirage và không phải cohort core ablations.

Giữ dim 256, 2 classes, 3 prototypes/class, rank 16, 10 solver steps, vision recipient, directed utility, coupling off, base/evidence/joint tối đa 4/2/6 epoch. AFFINE chỉ thay objective thành affine-class; EVIDENCE_ONLY dùng calibrated-evidence readout, không chạy geometric correction. Không triển khai V3/learned recipient selector. Source/runtime và input manifests được khóa trong registration; resume không tự thay thế run đã hoàn tất.

## 1. Dọn dung lượng trên Vast

Chỉ chạy khi các thí nghiệm Mirage/Health cũ đã dừng và kết quả cần thiết đã tải về như trong phiên này. Khối này xóa **weights/checkpoint của hai benchmark cũ** và hai dataset cũ. Giữ reports, raw predictions, approval receipts, source code và `outputs/pretrained_cache`. Không xóa cả `outputs/`.

```bash
cd /workspace/DIVERGE

for directory in \
  /workspace/DIVERGE/outputs/experiments/mirage_news \
  /workspace/DIVERGE/outputs/experiments/mm_health
do
  if [ -d "$directory" ]; then
    find "$directory" -type f \
      \( -name '*.pt' -o -name '*.pth' -o -name '*.safetensors' \) \
      -print -delete
  fi
done

rm -rf -- /workspace/DIVERGE/data/Mirage-news /workspace/DIVERGE/data/MM-Health
rm -f -- /workspace/DIVERGE/data.zip
python -m pip cache purge
df -h /workspace/DIVERGE
```

Nếu cache pip đã rỗng, tiếp tục các bước sau. Preflight sẽ tính nhu cầu thực tế từ cached architecture shapes cho 15 model của benchmark đang chạy, một working set có atomic-write reserve, 24 GiB free reserve và phần kết quả/ZIP. Dung lượng đã chiếm bởi benchmark trước được phản ánh trong free disk; không lấy tổng cohort Mirage lịch sử làm chi phí mới.

## 2. Cập nhật và giải nén cả hai benchmark

```bash
cd /workspace/DIVERGE
git pull origin main

# Chỉ cần nếu đây là environment mới/chưa cài requirements.
# python -m pip install -r requirements.txt

# Cho phép các job đầy đủ chỉ trên máy Vast, không dùng biến này trên máy local.
export DIVERGE_REMOTE_EXECUTION=vast

# Link Drive mới 1YGP0LQXVG4TG5RM4W76tEW2bOo7DjbPC: data_diverge.zip.
# Giải nén outer bundle, sau đó giải nén MAMI_data.zip thành images/CSV gốc.
python data_unzip.py

# Cache đã có thì không tải lại; đây là thao tác được phép trên Vast.
python tools/cache_pretrained.py config/diverge_mirage_news.yaml
```

Đích sau giải nén:

```text
/workspace/DIVERGE/data/Hateful-Memes/train.jsonl
/workspace/DIVERGE/data/Hateful-Memes/dev_unseen.jsonl
/workspace/DIVERGE/data/Hateful-Memes/test_unseen.jsonl
/workspace/DIVERGE/data/Hateful-Memes/test_seen.jsonl
/workspace/DIVERGE/data/Hateful-Memes/img/
/workspace/DIVERGE/data/MAMI/MAMI_data.zip
/workspace/DIVERGE/data/MAMI/training/training.csv
/workspace/DIVERGE/data/MAMI/training/<id>.jpg
/workspace/DIVERGE/data/MAMI/test/Test.csv
/workspace/DIVERGE/data/MAMI/test/<id>.jpg
/workspace/DIVERGE/data/MAMI/annotations/data/test-00000-of-00001.parquet
```

`data_unzip.py` chỉ lấy thành phần dataset đã khai báo; bỏ cache và `.download_rejected`. File có sẵn chỉ được tái sử dụng nếu bytes trùng, không overwrite dữ liệu khác. Outer ZIP tải xuống nằm trong `outputs/downloads/meme_external/` và được xóa sau khi cả hai bộ đã giải nén/xác minh xong. Inner MAMI ZIP giữ làm source provenance. Gọi lại lệnh sẽ kiểm tra receipts/file hashes và tái sử dụng dữ liệu đã hoàn tất. Không chạy `scripts/prepare_data.py config/mirage_news.yaml` cho hai bộ mới.

Archive Drive thực tế có hai lớp đóng gói: `data_diverge/Hateful-Memes.zip` và `data_diverge/MAMI.zip`. Extractor hỗ trợ cả cấu trúc này và các thư mục dataset trực tiếp. Hai ZIP con trong bundle hiện tại dùng ZIP_STORED nên được đọc tại vị trí gốc trong outer ZIP, không tạo thêm bản sao 4,2 GB/1,9 GB trên disk. Với wrapper ZIP được nén lại, extractor dùng file tạm riêng, kiểm tra disk/readback và dọn file tạm khi hoàn tất hoặc lỗi. Mọi thành phần được kiểm tra trước khi cài vào dataset; giữ nguyên các gate pinned annotations, MAMI archive hash, path safety, CRC và không overwrite dữ liệu khác.

Nếu bản cũ báo `Bundle lacks ...; no extraction performed`, giữ ZIP đã tải và chạy:

```bash
git pull origin main && \
python data_unzip.py config/data_download_external_memes.yaml && \
ls -lh data/Hateful-Memes/train.jsonl
```

Sau khi giải nén thành công mới chạy `prepare.yaml`, approval và training. Dùng `&&` để dừng chuỗi khi có lỗi; không xóa outer ZIP để thử tải lại.

Bundle Mirage/Health cũ vẫn có thể gọi rõ bằng `python data_unzip.py config/data_download.yaml`; lệnh không đối số hiện trỏ đến hai meme datasets theo yêu cầu mới.

## 3. Hateful Memes — 15 model

Chạy lần lượt; chỉ sang bước kế khi bước trước thành công.

```bash
# Xem roster và metric; chưa tải model/chưa training.
python tools/diverge_meme.py config/diverge_meme_jobs/hateful_memes/plan.yaml

# Prepare, decode/hash và audit groups/overlap; tạo registry bất biến.
python tools/diverge_meme.py config/diverge_meme_jobs/hateful_memes/prepare.yaml

# Đọc request_training.json trong cùng thư mục trước khi chấp nhận.
sed -i 's/accept: false/accept: true/' outputs/experiments/hateful_memes/diverge_v2/hateful_memes_pr_external_15_v1/approve_training.yaml
python tools/diverge_meme.py outputs/experiments/hateful_memes/diverge_v2/hateful_memes_pr_external_15_v1/approve_training.yaml

# Preflight -> 15 model tuần tự -> reload/parity -> FP64/derivatives.
# Kết thúc bằng request đánh giá; chưa chạy test.
python tools/diverge_meme.py config/diverge_meme_jobs/hateful_memes/run_training.yaml

# Chỉ chạy sau khi run_training trả về training_models_verified: 15.
# Đọc request_evaluation.json trước khi chấp nhận.
sed -i 's/accept: false/accept: true/' outputs/experiments/hateful_memes/diverge_v2/hateful_memes_pr_external_15_v1/approve_evaluation.yaml
python tools/diverge_meme.py outputs/experiments/hateful_memes/diverge_v2/hateful_memes_pr_external_15_v1/approve_evaluation.yaml

# Test native -> kiểm tra coverage/hash -> metrics/report -> ZIP -> retire controls.
python tools/diverge_meme.py config/diverge_meme_jobs/hateful_memes/run_evaluation.yaml
```

Selection: mean clean/stress **AUROC** trên official `dev_unseen` (540 mẫu). Threshold vẫn fit Macro-F1 trên đúng development inputs, không dùng test. Official train 8.500 mẫu được group-partition cho fit/reliability/calibration và phần audit nội bộ; phần audit đó không chọn checkpoint Hateful. Primary endpoint: clean AUROC trên `test_unseen` (2.000 mẫu). `test_seen` (1.000 mẫu) và stress là secondary, không pool hai test splits để tăng giả tạo cỡ mẫu.

Nguồn annotation gốc được pin từ `neuralcatcher/hateful_memes@d201c488dc7024623d1ecbcc987b3f132c4c2e12`; ảnh từ snapshot `limjiayi/hateful_memes_expanded@9fe4913f7ee6c9a1ddd8f26e5eacbfb3d263782b`. Không dùng train annotations mở rộng của image mirror. Bài benchmark xác định AUROC và cấu trúc benign confounders: [Kiela et al., 2021](https://proceedings.mlr.press/v133/kiela21a/kiela21a.pdf).

## 4. MAMI Subtask A — 15 model

Sau khi Hateful xuất kết quả/retire controls xong, chạy benchmark thứ hai.

```bash
python tools/diverge_meme.py config/diverge_meme_jobs/mami/plan.yaml
python tools/diverge_meme.py config/diverge_meme_jobs/mami/prepare.yaml

sed -i 's/accept: false/accept: true/' outputs/experiments/mami/diverge_v2/mami_pr_external_15_v1/approve_training.yaml
python tools/diverge_meme.py outputs/experiments/mami/diverge_v2/mami_pr_external_15_v1/approve_training.yaml

# 15 model + numerical verification; dừng trước test.
python tools/diverge_meme.py config/diverge_meme_jobs/mami/run_training.yaml

sed -i 's/accept: false/accept: true/' outputs/experiments/mami/diverge_v2/mami_pr_external_15_v1/approve_evaluation.yaml
python tools/diverge_meme.py outputs/experiments/mami/diverge_v2/mami_pr_external_15_v1/approve_evaluation.yaml

python tools/diverge_meme.py config/diverge_meme_jobs/mami/run_evaluation.yaml
```

Original train 10.000 mẫu được chia thành các role theo group. Mean clean/stress development Macro-F1 chọn checkpoint; official test 1.000 mẫu chỉ mở sau approval riêng. Không sử dụng `devDataset.jsonl` nằm trong archive như một independent dev set. Input chỉ là ảnh gốc + `Text Transcription`; không dùng `description`, `problem` hoặc subtype labels làm feature. Không chạy Subtask B. Phân biệt hai task trong [Fersini et al., 2022](https://aclanthology.org/2022.semeval-1.74.pdf).

ZIP gốc được pin từ `anewstunlp/MAMI_data@ebcb19a12ff8519cab5fd02a985fbb9c9396e8c0`. `Test.csv` gốc không có nhãn; adapter đối chiếu ID và normalized original text với Parquet `sergiomadrid/mami@ba2c23188702db6e3a1fbaa6d79accf8410c285f`. Prepare chỉ đọc cột ID/text; cột label chỉ đọc trong inference sau approval. Nguồn nhãn này vẫn là **community mirror**, chưa được chứng nhận official gold hoặc positive-class provenance độc lập. Approval ghi rõ phạm vi đó. Có thể hoàn thành native descriptive comparison với nguồn nhãn đã khai báo, nhưng không gọi đây là Phase C confirmatory hoặc tự đánh dấu gold verified.

## 5. Tiến trình, kiểm tra và resume

Training dùng auto CUDA train/eval batch calibration, effective batch 32, gradient accumulation tự chọn, AMP theo GPU, pinned memory, prefetch 2 và worker pools theo CPU affinity. Workers/loader = `min(16, floor((available_cpus - cpu_threads)/3))`, threads tối đa 8. Batch/worker thực tế nằm trong log và `runs/<run_id>/stages/<stage>/resolved_runtime.json`; không khẳng định một batch cố định trước khi probe trên GPU. Cả ba arm dùng cùng batch/accumulation plan của PR cùng seed ở mỗi stage. Early stopping vẫn có thể làm số epoch/update khác nhau; không tuyên bố compute/capacity/correction-magnitude matching.

Có tqdm cho model/epoch/batch/threshold/audit và sklearn classification report clean/stress từng epoch. `run_training` không mở official test. Nếu SSH ngắt, tiến trình còn chạy trong tmux thì kết nối lại session đó. Nếu tiến trình đã dừng, gọi lại đúng YAML job; completed run được hash-verify rồi bỏ qua, run dở resume từ epoch checkpoint. Writer lock ngăn hai job cùng protocol ghi đồng thời.

Các lệnh sau tách riêng các bước đã có trong `run_training`, dùng khi cần kiểm tra/tiếp tục:

```bash
python tools/diverge_meme.py config/diverge_meme_jobs/hateful_memes/verify_training.yaml
python tools/diverge_meme.py config/diverge_meme_jobs/hateful_memes/numerics.yaml
python tools/diverge_meme.py config/diverge_meme_jobs/hateful_memes/prepare_evaluation.yaml

python tools/diverge_meme.py config/diverge_meme_jobs/mami/verify_training.yaml
python tools/diverge_meme.py config/diverge_meme_jobs/mami/numerics.yaml
python tools/diverge_meme.py config/diverge_meme_jobs/mami/prepare_evaluation.yaml
```

Mỗi benchmark cần 160 development frozen problems: 2 geometry arms × 5 seeds × 16 label-blind samples. Dùng nguyên FP64 tolerances và literal gradient/Hessian checks của Phase B. Thiếu coverage, derivative failures hoặc negative objective gaps chặn test approval. Residual-unqualified references được giữ nguyên, có số lượng trong request để review; không đổi tolerance, không đổi status thành pass, không coi 10 bước unrolled là nghiệm hội tụ chắc chắn. Không thêm cohort matching/control ablations.

Exact multimodal pairs giữa train/selection/test chặn registration. Shared text hoặc shared image được đếm riêng, không tự loại benign confounders bằng rule MM-Health. Group isolation bên trong train giữ nguyên thuật toán; source IDs thiếu và bounded train near-duplicate coverage được công bố. Các check này không chứng minh zero global leakage hay exhaustive cross-split near-duplicate absence.

## 6. Download kết quả, không kèm training weights

Sau mỗi `run_evaluation` thành công:

```text
/workspace/DIVERGE/outputs/experiments/hateful_memes/diverge_v2/hateful_memes_pr_external_15_v1/exports/hateful_memes_results_only.zip
/workspace/DIVERGE/outputs/experiments/mami/diverge_v2/mami_pr_external_15_v1/exports/mami_results_only.zip
```

ZIP gồm `report/summary.json`, `summary.csv`, `metrics.csv`, `paired_contrasts.csv`, `report.md`, raw test predictions, thresholds, audits, approvals, numerical archives và provenance metadata. Không chứa weights hoặc cây thư mục training; stage history/metadata nhỏ được làm phẳng trong `provenance/models/`. Rates trong Markdown là hai số thập phân, dấu phẩy và `%`; CSV/JSON giữ raw numeric precision để phân tích. NLL và Brier không gắn đơn vị phần trăm.

Khi final bundle + reload/parity + completion đã xác minh, xóa `best.pt` và `last.pt` của run. Khi báo cáo và ZIP đã xác minh, xóa 10 inference control bundles của benchmark; giữ 5 PR bundles cho đối chiếu sau này. Giữ mọi reports/predictions/receipts. Thiếu bundle chỉ được coi là retired hợp lệ khi có đúng receipt liên kết export; không tự train lại.

## 7. Trạng thái local và remote

```bash
# Chỉ synthetic fixtures local, không dữ liệu thật/pretrained weights.
python tools/verify_meme_local.py config/diverge_meme_local.yaml
```

Evidence: `docs/verification/diverge_meme_local.json` và log cạnh đó. Suite dùng hai tensor pairs, batch 2, một optimizer update trong lần smoke hoàn chỉnh; tối đa tám fixture records, bốn tiny FP64 references. Lifecycle/report/export fixtures không phải kết quả thí nghiệm.

`LOCAL_IMPLEMENTATION_READY` là nguồn đã tích hợp và test nhỏ đã qua. Tải bundle, full preparation/audit, real encoder parity, 30 model, remote numerical references và test evaluation vẫn phải chạy trên Vast. `REMOTE_NATIVE_OUTPUTS_VERIFIED` chỉ có sau đầy đủ native outputs/hash checks. `REMOTE_EXPERIMENT_VERIFIED` và independent-confirmatory status không được tự bật khi provenance official gold còn chưa xác minh. Không suy luận geometry-specific superiority từ artifact completeness hoặc native-model ranking.

Thời gian main epochs tối đa: 15 × 12 = 180 epoch/benchmark, 360 epoch cho cả hai. Nếu đo được 30 s/main epoch thì riêng main loops khoảng 3 giờ cho cả hai; phải cộng auxiliary refits, validation, checkpoint I/O, preparation, numerical checks và test inference. Đây không phải ETA end-to-end đã đo trên Vast.
