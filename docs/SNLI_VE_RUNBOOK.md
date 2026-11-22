> Current CLI: use one YAML argument. Run `python scripts/audit_snli_ve.py config/snli_ve.yaml`; audit paths/options are in its `audit` section. The multi-argument commands below are historical records. Experiment planning now uses a single controller YAML through `scripts/experiments.py`; see EXPERIMENTS.md.

# Chạy benchmark 3 — SNLI-VE Parquet

Cấu hình chính: `config/snli_ve.yaml`. Đã chỉnh theo dữ liệu thật người dùng
cung cấp ngày 19/11/2026, không dùng đường dẫn JSONL của bản cập nhật trước.

Cập nhật 20/11 theo yêu cầu: tắt gradient checkpointing, cố định train
microbatch 32 và accumulation 2, effective batch 64. Run mới là
`parquet_b64_no_checkpoint_seed42_v2`; checkpoint của run batch32 trước đó
không được dùng làm exact resume cho cấu hình này.

`config/snli_ve_b64_no_checkpoint.yaml` chứa cùng thiết lập train và dùng
`data/SNLI-VE` ngay trong repo, khớp layout `/workspace/BMRGA/data/SNLI-VE`
đang dùng trên server. Cấu hình chính vẫn giữ layout sibling `../data/SNLI-VE`.

## Layout và input

```text
D:/task-November/
  BMRGA-Net/
    config/snli_ve.yaml
    scripts/run.py
  data/SNLI-VE/
    train-00000-of-00149.parquet ... train-00148-of-00149.parquet
    validation-00000-of-00006.parquet ... validation-00005-of-00006.parquet
    test-00000-of-00005.parquet ... test-00004-of-00005.parquet
```

Trên máy train khác, giữ quan hệ `repo/` và `data/` là hai thư mục sibling,
hoặc sửa rõ `storage_root`, `root`, `raw_dir`, `parquet_dir` và các path
`prepared_*`/`image_dir`/`prepare_log` trong YAML. Tất cả path tương đối được
resolve từ repo root, không phụ thuộc thư mục shell khi import code.

Ảnh đã nằm trong Parquet. Không cần tải lại Flickr30k, không đưa textual
`premise` vào model. Input duy nhất là ảnh và `hypothesis`. Nhãn chuẩn hóa:
0 = entailment, 1 = neutral, 2 = contradiction. Prediction dùng argmax.

## Ngoại lệ được phát hiện trong release

Full image audit đọc mọi image occurrence và decode toàn bộ 31.783 filename
đã phát hiện **một ảnh dùng lại giữa train và test** dưới hai ID khác nhau:
train `2851198725.jpg` và test `3050606344.jpg`. Hai ảnh trùng bytes nguồn,
pixel RGB và JPEG sau chuẩn hóa. Có 14 train rows và 15 test rows liên quan;
không có hypothesis nguyên văn chung giữa hai phía.

Cấu hình chính giữ nguyên official split membership/counts và khai báo đúng
cặp split, hai image ID, source SHA256 và processed JPEG SHA256 trong
`allowed_image_content_overlaps`. Đây là ngoại lệ có định danh cụ thể; không
tắt strict pair/source-ID checks hoặc cho phép overlap chưa biết. Integrity
report phải ghi `image_ids_disjoint: true` và
`exact_image_content_disjoint: false`, kèm các annotation counts bị ảnh hưởng.
Không mô tả run này là image-content-disjoint hoặc leak-free. Nếu cần một
thực nghiệm loại overlap, đó phải là protocol riêng được ghi rõ, không được
trộn điểm vào kết quả official split.

Audit đầy đủ vẫn báo strict content-disjoint check **failed**, đúng với dữ
liệu. Ngoại lệ explicit giúp pipeline thực thi giao thức giữ nguyên release,
không làm kết luận audit ấy biến thành true. Xem
[SNLI_VE_LOCAL_AUDIT.md](SNLI_VE_LOCAL_AUDIT.md).

## Recipe đầu tiên

| Cấu hình | Giá trị |
|---|---|
| Seed / run | 42 / `parquet_b64_no_checkpoint_seed42_v2` |
| Epoch tối đa | 5 |
| Chọn checkpoint | Validation accuracy, mode max |
| Early stopping | Patience 2, min_delta 0.0005 |
| Class weights / threshold search | `null` / disabled |
| Backbone/head learning rate | 2e-5 / 3e-4 |
| Train microbatch / accumulation | 32 / 2, cố định |
| Effective batch | 64 |
| Gradient checkpointing | Tắt |
| Precision | AMP auto tại encoder, geometry FP32 |
| Model | DeBERTa-v3-base + SigLIP 2 base 224, projection 256 |
| Geometry | Rank 16, K=3, 10 projected-gradient steps |
| Text max length | 256; chưa suy diễn từ word length rằng 128 đủ tokenizer |
| Worker mỗi pool | Tối đa 2; tránh nhân bản manifest lớn vào nhiều Windows worker |

Đây là recipe khởi đầu được định trước, chưa được khẳng định tối ưu. Khoảng
16.548 train microbatches/epoch, tương ứng 8.274 optimizer updates/epoch;
tối đa 41.370 updates nếu chạy đủ 5 epoch và
không có AMP skipped update. Chưa thể đổi số này thành giờ chạy khi chưa đo
phần cứng. Scheduler và resume khóa planned horizon; muốn tăng epochs sau pilot
phải tạo run mới theo giao thức đã định, không sửa rồi gọi là exact resume.

## Một lệnh end to end

Dùng Python/PyTorch có CUDA khả dụng trên máy train. Từ repo root, kiểm tra
dependencies/hardware trước; chạy từng lệnh và chỉ đi tiếp nếu lệnh trước qua:

```powershell
Set-Location D:\task-November\BMRGA-Net
python -m pip install -r requirements.txt
python scripts/check_env.py config/snli_ve.yaml
python scripts/run.py config/snli_ve.yaml
```

`run.py` chạy prepare nếu thiếu → train → validation/checkpoint selection →
test của best checkpoint. Train cố định 32 × 2 = 64; validation và test vẫn
tự hiệu chỉnh microbatch theo GPU. Test không được dùng để tune threshold
hoặc chọn epoch.

Trên server đang có dữ liệu/preparation dưới `data/SNLI-VE`, dừng run cũ bằng
Ctrl+C rồi lấy riêng cấu hình mới để giữ các sửa đổi đường dẫn trong YAML cũ:

```bash
git fetch origin main
git show origin/main:config/snli_ve_b64_no_checkpoint.yaml > config/snli_ve_b64_no_checkpoint.yaml
python scripts/run.py config/snli_ve_b64_no_checkpoint.yaml
```

Preparation được tái sử dụng khi data snapshot khớp; không cần giải nén hoặc
chuẩn bị lại. Run v2 bắt đầu train mới với scheduler tính theo batch64. Epoch
tqdm vẫn hiện 16.548 microbatches; log runtime phải ghi `train=32 x
accumulation=2` và `effective=64`. Learning rate và số epoch được giữ nguyên.

Trên Linux/Vast, vào repo root tương ứng rồi dùng cùng ba lệnh Python.
Môi trường Windows dùng để cập nhật hiện có PyTorch CPU; preflight sẽ dừng
full training tại đây trước khi giả vờ đã chạy GPU. Preprocessing riêng không
cần GPU và có thể chạy trước trên máy chứa dữ liệu.

## Chạy từng stage

```powershell
python scripts/prepare_data.py config/snli_ve.yaml
python scripts/train.py config/snli_ve.yaml
python scripts/evaluate.py config/snli_ve.yaml
```

`prepare_data.py` chỉ dùng khi chưa có preparation hoàn tất. Nếu đã prepare
thành công, chạy `run.py` để reuse theo snapshot; không gọi lại prepare để ghi
đè. Workflow tự resume epoch-boundary khi có `last.pt` tương thích. Không sửa
cấu hình/source/data giữa các lần resume.

Preparation lưu dưới `../data/SNLI-VE/prepared_parquet_v1/`. Nó lưu mỗi ảnh một
lần theo image ID, giữ đầy đủ 565.286 annotation rows; các ảnh/hypothesis trùng
và conflicting labels được audit, không loại bỏ âm thầm. Không cache visual
embeddings qua optimizer steps vì vision encoder đang được fine-tune.

## Artifact sau full run

```text
outputs/snli_ve/parquet_b64_no_checkpoint_seed42_v2/
  best.pt
  last.pt
  train_history.csv
  training.log
  evaluation/
    evaluation_manifest.yaml
    evaluation_config.yaml
    summary.csv
    predictions_test.csv
    confusion_matrix_test.csv
```

Đọc test `accuracy`, `macro_f1`, `class_0_f1_score` đến `class_2_f1_score` trong
summary. `roc_auc_ovr` nếu đủ ba lớp là multiclass AUC, không phải binary AUC.
`decision_rule=argmax`, `threshold_applied=false`; numeric threshold 0.5 là
sentinel compatibility không tham gia quyết định ba lớp.

Prediction export có `group_image_id`. Mọi bootstrap cho SNLI cần gom các
hypothesis cùng ảnh thành một cluster; không coi 17.901 test rows là 17.901
ảnh độc lập. Xem `docs/PREDICTION_COMPARISON.md`.

Summary ghi thêm `data_image_overlap_policy=documented_exact_image_content`
và `configured_image_overlap_exceptions=1` cho cấu hình chính. Đây là provenance
của ngoại lệ được khai báo, không phải tuyên bố content-disjoint.

## Ablation cùng benchmark

Sau lượt full đầu tiên, tạo suite giữ cùng dữ liệu và ngân sách:

```powershell
python scripts/experiments.py plan config/snli_ve.yaml --preset main --output outputs/experiments/snli_ve_main_v1 --seeds 42 123 2026
python scripts/experiments.py execute outputs/experiments/snli_ve_main_v1
python scripts/experiments.py summarize outputs/experiments/snli_ve_main_v1
```

Lệnh này tạo 39 training runs độc lập. Để ưu tiên câu hỏi cơ chế có thể dùng
`--only full text_only static no_preservation independent conditional_gating cross_attention`
trong lệnh plan: 7 cấu hình × 3 seed. Điểm so sánh lấy từ evaluation thực sự,
không lấy các số literature làm kết quả của model hiện tại.

Biên bản kiểm chứng: [SNLI_VE_VERIFICATION.md](SNLI_VE_VERIFICATION.md).
