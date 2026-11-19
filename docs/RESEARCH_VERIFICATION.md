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
