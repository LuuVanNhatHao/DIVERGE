# Research pipeline verification - 21 November 2026

**Historical shared-pipeline verification.**

The following records predate the reliability-aware core redesign. Current
core verification, numerical outcomes and logs are in
[CORE_VERIFICATION.md](CORE_VERIFICATION.md).

Final scope: CPU fixtures/synthetic mathematics only. No pretrained weights or
benchmarks downloaded; no full-data preparation, training or evaluation. Exactly
one end-to-end training epoch used four train and four validation examples with
batch size two. Research evaluation used two examples per named test split.
The fixture encoder isolates the pipeline; it is not pretrained validation.

| Executed check group | Actual unittest result |
|---|---|
| Geometry/QP/ablations/fusion/mechanism/degradation/design-statistics/research-integration/benchmark-pipeline | 64 tests, 141.716s, OK |
| Experiment-suite/policy/retention/workflow/test-only-CSV/tokenizer-dependencies/metrics-IO | 84 tests, 135.267s, OK (skipped=1) |
| Selected test-only-CSV one-epoch training/checkpoint/resume | 1 test, 18.566s, OK |
| In-memory syntax compilation | 93 Python source/script/test files, PASS |
| Package import audit | All 46 package modules imported, PASS; no model construction |
| YAML production preservation | Original top-level scientific sections semantically equal to HEAD dfccfd6; null smoke limits in both canonical YAMLs, PASS |

These groups contain **149 tests: 148 passed and one skipped**. The skip is
Windows symlink creation privilege (WinError 1314); it is not GPU validation.
Initial parallel Python imports exhausted the local paging file (WinError 1455).
Checks were rerun sequentially, without changing the operating system or packages.
A new separable-reference test exposed rejection of valid empty hinge rows; the
reference validation was corrected and the complete final research group passed.
A focused rerun of the same research-integration case passed in 27.381s after
adding the disabled-statistics guard. It verifies that a disabled statistics
stage writes no seed-statistics files, including when only `enabled: false` is
declared. This repeated case is not another distinct test or training epoch.

The actual checks ran through a temporary standard-library unittest wrapper,
which combined named permanent test modules in one Python process and persisted
its output across tool interruptions. The wrapper and raw temporary logs were
removed after documenting the outcomes. Its invocations were:

```text
python -B <temporary>/run_checks.py <temporary>/final-research-regressions test_geometry.py test_qp_reference.py test_ablations.py test_fusion_controls.py test_mechanism.py test_robustness_degradation.py test_experiment_design_statistics.py test_research_integration.py test_benchmark_pipeline.py
python -B <temporary>/run_checks.py <temporary>/protocol-regressions test_experiment_suite.py test_experiment_policy.py test_checkpoint_retention.py test_workflow.py test_test_only_csv.py test_tokenizer_dependencies.py test_metrics_io.py
python -B <temporary>/run_checks.py <temporary>/training-smoke-final @test_training_engine.TrainingEngineTests.test_test_only_csv_one_epoch_keeps_checkpoint_history_and_resume
```

For reproducibility, an individual module can be run through the permanent
standard unittest interface, for example:

```bash
python -B -m unittest discover -s tests -p test_mechanism.py -v
```

Do not repeatedly run the entire historical suite for local integration: several
historical tests each contain their own training epoch. The selected training
case above is the only end-to-end epoch executed in this update.

The research evaluation smoke used production BMRGANet/geometry and the genuine
checkpoint/evaluation/retention paths with test-only encoders. It verified five
direct sklearn test reports before summary serialization; base/adapted outputs;
mean-relation validation reference without labels; a whole-split nonself donor
mapping; solver 0/1/2 plus float64 reference; five raw corruption kinds; metrics,
dataset-statistics and seed-statistics outputs. Altered research evidence blocked
all checkpoint deletion; restored evidence allowed best/last retirement with a
hash-bound inventory. The paired seed/bootstrap tests use tiny explicit score
fixtures and make no benchmark performance claim. Public-entrypoint tests
materialized exactly 31 runs for both YAMLs and checked optional-study plans,
preflight failures and reuse/tamper guards without starting their trainings.

Dependency metadata audit: Python 3.10.0; torch 2.8.0 CPU, Transformers 4.48.3,
SciPy 1.15.2, sklearn 1.6.1, NumPy 1.26.4, PyYAML 6.0.2, Pillow 11.3.0,
PyArrow 25.0.0, tqdm 4.67.1, SentencePiece 0.2.2, protobuf 6.33.6.
Transformers is below the production >=4.49,<5 range and gdown is missing;
other installed declared requirements satisfy their ranges. No dependencies
were installed. GPU/BF16/Blackwell, pinned model loading and full research-budget
runtime/VRAM remain unverified. The smaller pair's published metadata/revisions
were checked only; no pretrained validation is inferred from fixture tests.

Existing user results were not modified. SHA256 values remained:

- summary.csv: `25dc9df9c849940c8d38b0fe5872a311dcbd0b784d0e7ee1d79ac9868e9e7c94`
- aggregate.csv: `2acd15c4db11596ecabd2336aeade4c48963c0cb6f0c3e3438e4484efcc3d3d7`

Remaining gates and exact Vast commands are in [STATUS.md](STATUS.md).
Historical verification below retains its original date and scope.

---

# Kiểm chứng bản cập nhật nghiên cứu — 19/11/2026

Thư mục làm việc: `D:\task-November\BMRGA-Net`. Commit nền trước thay đổi:
`46db4d1`. Môi trường: Python 3.10.0, PyTorch 2.8.0+cpu, CUDA không khả dụng.

## Regression và tích hợp

```powershell
python -m unittest discover -s tests -v
```

Kết quả cuối:

```text
Ran 227 tests in 37.326s
OK (skipped=2)
```

225 tests pass; 2 skip do không có CUDA và Windows không cho tạo symlink bằng
quyền hiện tại. Bộ kiểm thử trước cập nhật có 177 tests; bản cập nhật bổ sung
50 tests và giữ các kiểm tra toán học của solver cũ.

Các kiểm chứng mới gồm:

- Năm baseline fusion chạy forward/backward với backbone architecture nhỏ thực
  từ Transformers; gradient, masking, token sensitivity và optimizer grouping.
- Unimodal không nạp tower thừa; cross-attention dùng token sequences thật;
  kiểm tra padding invariance và thay đổi prediction khi token hợp lệ đổi.
- SNLI-VE: JSONL/alias image-ID, sentence2-only, split mapping, bounded reads,
  leakage ảnh/ID/content, annotation retention và label-conflict audit.
- Một luồng SNLI-VE ba lớp đầy đủ: prepare → production BMRGANet/geometry →
  một epoch → evaluate → xác minh completed workflow resume. Chỉ thay bộ nạp
  pretrained weights bằng fixture cục bộ; không download model.
- Kế hoạch ablation 39 run, hash/config tampering, seed pairing, thiếu dữ liệu,
  mean/sample SD/delta, no-joint dedup, solver và sensitivity interactions.
- Live checksum của checkpoint/test text/ảnh trước khi skip hoặc xác nhận run;
  giữ execution ledger khi tái sử dụng, tránh hai writer đồng thời.
- Calibration/Wilson với ví dụ tính được độc lập; actual solver diagnostics và
  profiling artifacts qua evaluation; RNG/module flags được giữ sau profiling.
- Tránh tái dùng profiling khác batch/warmup/repetition hoặc khác phần cứng;
  giữ trainable parameter budget theo cấu hình train lưu trong checkpoint.
- So sánh prediction ghép theo split/ID, probability/threshold/class consistency,
  input pair hash, group coverage, cluster bootstrap đối chiếu row resampling,
  multiclass F1 đối chiếu sklearn, và điều kiện áp dụng exact McNemar.

`python -m compileall -q src scripts` và `git diff --check` đều qua. Kiểm tra AST
trong suite xác nhận các module thực thi không rỗng, không chứa
`NotImplementedError`, và dependency trực tiếp đều được khai báo. SciPy được
thêm rõ vào requirements cho phép kiểm định binomial chính xác.

CLI `plan` và `summarize` được chạy trên cả ba dataset với fixture plan; báo cáo
đúng 0 run đo khi chưa train và giữ `TBD`. Không lấy điểm từ tài liệu để điền
vào kết quả.

## Smoke test trên dữ liệu MiRAGeNews thật

Đọc footer các labeled shards trong `D:\task-November\data\Mirage-news` cho kết
quả: train **10.000**, validation **2.500**, mỗi test split **500**. Generic
unlabelled `test-*` không được tính. Đây là số hàng nguồn, không phải integrity
audit toàn bộ nội dung.

Đã chạy entrypoint production với YAML giới hạn 2 mẫu/split và batch đọc Parquet
bằng 2 để giữ nhỏ bộ nhớ:

```powershell
python scripts/prepare_data.py outputs/research_update_verification/mirage_real_data_smoke.yaml
```

Kết quả: **14 mẫu** qua 7 split; ảnh JPEG, normalized JSONL, provenance snapshot
và integrity report được xuất thành công. Hai hàng đầu mỗi split đều mang nhãn
fake; mẫu smoke này không đại diện phân bố lớp và không dùng để train/đánh giá
hiệu năng. Raw inputs không bị sửa.

Artifact nằm tại:

```text
D:/task-November/data/Mirage-news/prepared_research_update_smoke_20261119/
  train.jsonl
  validation.jsonl
  test1_nyt_mj.jsonl ... test5_cnn_sdxl.jsonl
  images/
  preparation_config.yaml
  integrity_report.yaml
  preparation.log
```

Thư mục smoke tách khỏi full preparation; snapshot chứa sample limit nên workflow
không thể tái dùng nó như dữ liệu đầy đủ. Raw MM-Health hiện có ở sibling
`../data/MM-Health`; SNLI-VE hiện trống.

## Phần chưa đo

Chưa chạy full benchmark training, chưa có kết quả ablation nhiều seed,
SNLI-VE accuracy, GPU latency/VRAM hoặc near-duplicate audit. Các tests và smoke
trên xác nhận tính đúng của triển khai trong phạm vi đã chạy; không xác nhận
novelty thắng baseline hay chất lượng của pretrained checkpoint trên GPU.
