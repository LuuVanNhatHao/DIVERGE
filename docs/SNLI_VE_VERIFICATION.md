> Current CLI: use one YAML argument. Run `python scripts/audit_snli_ve.py config/snli_ve.yaml`; audit paths/options are in its `audit` section. The multi-argument commands below are historical records. Experiment planning now uses a single controller YAML through `scripts/experiments.py`; see EXPERIMENTS.md.

# Kiểm chứng SNLI-VE Parquet — hoàn tất 20/11/2026

Kết quả cuối sau adapter Parquet, full audit và ngoại lệ có định danh:

```text
python -m unittest discover -s tests -v
Ran 253 tests in 40.020s
OK (skipped=2)
```

**251 pass**, 2 skip do thiếu CUDA và quyền tạo symlink Windows. Bao gồm 15
Parquet tests, 9 JSONL tests, 8 audit tests và 3 exception-config tests. Parquet
tests chạy prepare → production BMRGANet/geometry → train → evaluate → resume
bằng backbone fixture nhỏ, không giả làm pretrained benchmark. Compile và
`git diff --check` qua. Sai split/ID/source SHA/processed SHA, alias chưa khai
báo và exact paired leakage đều bị từ chối; annotation counts giữ đúng 14/15.

Đã audit **565.286 rows / 160 shards**, hash mọi image occurrence với tổng
78.368.588.353 expanded embedded bytes, decode đủ 31.783 filename; so sánh
encoded SHA, RGB SHA và normalized JPEG92 SHA. Chỉ một ảnh train/test trùng
nội dung dưới hai ID; không có corrupt image hay filename đổi bytes.

Strict content-disjoint audit **không qua** và kết luận vẫn giữ nguyên sau
khi main configuration thêm ngoại lệ. Main giữ official membership/counts,
báo `exact_image_content_disjoint: false`; không gọi dữ liệu leak-free.

Artifact portable trong repo:

- [SNLI_VE_AUDIT.json](SNLI_VE_AUDIT.json): full metadata/image audit và provenance.
- [SNLI_VE_KNOWN_OVERLAP.json](SNLI_VE_KNOWN_OVERLAP.json): đủ 29 source annotations.
- [SNLI_VE_LOCAL_AUDIT.md](SNLI_VE_LOCAL_AUDIT.md): diễn giải và số liệu.

Tái audit raw release từ repo root, chọn thư mục output chưa tồn tại:

```powershell
python scripts/audit_snli_ve.py ../data/SNLI-VE --output outputs/snli_ve_audit_repeat --verify-all-images
```

Audit độc lập trả exit code 1 do content alias đã ghi nhận, không phải lỗi
parsing. Main preparation dùng ngoại lệ chính xác để giữ nguồn công bố.

Production preparation đã qua trên **96 mẫu thật**, 32/split, đủ ba lớp:
train 11/10/11; validation 11/12/9; test 11/10/11. Manifests và ảnh nằm tại
`../data/SNLI-VE/prepared_parquet_smoke32_v1/`, tách khỏi full preparation.

Đã kiểm tra thêm đúng 29 annotation thật của content alias qua image writer,
record validator và `cross_split_check` production. Kết quả ghi image IDs
disjoint=true, content disjoint=false, affected counts train14/test15. Biên bản:
`outputs/snli_ve_local_verification/known_overlap_verification.json`; hai ảnh
ở `../data/SNLI-VE/known_overlap_verification_v1/`.

Raw inputs không bị sửa. Chưa chạy full preparation, pretrained GPU training
hay tạo SNLI-VE benchmark score. Môi trường cập nhật có PyTorch 2.8.0+cpu,
CUDA không khả dụng. Cấu hình và lệnh chạy: [SNLI_VE_RUNBOOK.md](SNLI_VE_RUNBOOK.md).
