> Current CLI: use one YAML argument. Run `python scripts/audit_snli_ve.py config/snli_ve.yaml`; audit paths/options are in its `audit` section. The multi-argument commands below are historical records. Experiment planning now uses a single controller YAML through `scripts/experiments.py`; see EXPERIMENTS.md.

# Audit SNLI-VE Parquet tại workspace — 19/11/2026

Nguồn kiểm tra: `D:\task-November\data\SNLI-VE`. Đây là release Parquet có ảnh
nhúng, không phải bộ JSONL kèm thư mục Flickr30k mà adapter ban đầu yêu cầu.
Đã đọc **toàn bộ 565.286 hàng metadata trong 160 shards**, hash toàn bộ image
occurrences và decode hoàn chỉnh **31.783 filename ảnh khác nhau**. Audit phát
hiện **một nhóm ảnh giống hệt giữa train và test dưới hai filename khác nhau**;
đây là phát hiện ảnh hưởng trực tiếp tới cấu hình leakage checks.

Artifact máy đọc được:
`outputs/snli_ve_audit_20261119_v3/audit.json`. Báo cáo v2 là giai đoạn metadata
và 9 ảnh lấy mẫu; v3 bổ sung full image verification. Mỗi shard được ghi đường dẫn,
kích thước, mtime, số hàng/row groups và SHA256 footer. Lần chạy này không bật
whole-file SHA256; footer hash không chứng minh toàn bộ image bytes bất biến.

## Cấu trúc và tính đầy đủ

Mỗi shard có năm cột: `image`, `filename`, `premise`, `hypothesis`, `label`.
`image` là struct chứa `bytes` và `path`; `filename` là Flickr image ID dạng
`<numeric ID>.jpg`. Schema và metadata ClassLabel khớp trên **tất cả 160 shards**:
**0 = entailment, 1 = neutral, 2 = contradiction**. Label được kiểm tra là integer
hợp lệ trên mọi hàng; các trường văn bản đều là chuỗi không rỗng.

Không có original `pairID` trong release này. Provenance đúng cho từng hàng là
tên shard + chỉ số hàng zero-based; không nên giả tạo `pairID` của JSONL gốc.
`premise` là caption văn bản và chỉ phục vụ audit; visual entailment phải đưa
**ảnh + hypothesis** vào mô hình. Nếu ghép `premise` vào text encoder thì bài
toán đã biến thành có thêm textual-premise supervision và kết quả không còn là
cùng điều kiện SNLI-VE image-premise benchmark.

| Split | Shards | Hàng | Entailment | Neutral | Contradiction | Filename ảnh khác nhau |
|---|---:|---:|---:|---:|---:|---:|
| Train | 149 | 529.527 | 176.932 | 176.045 | 176.550 | 29.783 |
| Validation | 6 | 17.858 | 5.959 | 5.960 | 5.939 | 1.000 |
| Test | 5 | 17.901 | 5.973 | 5.964 | 5.964 | 1.000 |

Tên shards khai báo đủ toàn bộ index, không thiếu hoặc trộn tổng shard. Số
hàng khớp card README cục bộ. Ba lớp gần cân bằng; class weighting theo nghịch
đảo tần suất hầu như không mang lại lý do thiết kế rõ ràng cho benchmark này.

Các file Parquet có tổng **5.182.744.377 bytes**, khoảng **4,827 GiB**. README
cục bộ ghi dataset size logic khoảng 79,30 GB; không được diễn giải đó là dung
lượng cần ghi ra cho ảnh đã xử lý. Có tổng **31.783 filename ảnh khác nhau**;
pipeline nên lưu một ảnh xử lý cho mỗi image ID và giữ đầy đủ tất cả các hàng
hypothesis, tránh tạo hàng trăm nghìn bản ảnh lặp.

## Phụ thuộc mẫu và integrity giữa split

Không có filename ảnh trùng giữa train/validation, train/test hoặc
validation/test. Không có cặp **filename + hypothesis nguyên văn** chung giữa
các split. Tuy nhiên, full image verification phát hiện nội dung ảnh giống hệt
ở train và test dưới hai filename khác nhau; không thể đồng nhất image-ID
disjointness với image-content disjointness.

| Phía | Filename | Shard | Hàng zero-based | Số annotations |
|---|---|---|---|---:|
| Train | `2851198725.jpg` | `train-00005-of-00149.parquet` | 3222–3235 | 14 |
| Test | `3050606344.jpg` | `test-00003-of-00005.parquet` | 3480–3494 | 15 |

Ảnh giống hệt theo cả ba kiểm tra: encoded JPEG bytes, decoded RGB pixels sau
EXIF transpose, và JPEG đã chuẩn hóa đúng policy của preparation (RGB, quality
92). SHA256 source bytes là
`7ef81daf8301f6a76888ffcacc1d3100df6a66f8a8defecee6fb566011f4afdb`;
SHA256 JPEG chuẩn hóa là
`02bc62be559170f983052003c953cf619952f1d3ca0d22a16e850df974ce658d`.

14 train hypotheses và 15 test hypotheses của nhóm này **không có chuỗi
hypothesis nguyên văn chung**. Đây là image-only overlap, không phải phát hiện
trùng exact image–hypothesis pair. Artifact
`outputs/snli_ve_audit_20261119_v3/known_overlap_annotations.json` liệt kê toàn
bộ 29 source rows để đối chiếu.

Một protocol giữ release phải khai báo ngoại lệ chính xác và báo cáo ảnh trùng;
không tắt kiểm tra toàn cục. Cấu hình benchmark hiện tại chọn **giữ toàn bộ
membership của release**, kèm ngoại lệ có đúng hai image IDs, hai splits và
source/processed SHA256 đã được audit. Preparation vẫn phải báo
`exact_image_content_disjoint: false`, liệt kê overlap, và từ chối mọi content
overlap khác; không được gắn nhãn "leak-free" cho run này.

Một protocol clean là thí nghiệm khác: bỏ 14 hàng train sẽ còn 529.513 train,
giữ nguyên validation và test. Lựa chọn này chỉ được nêu để phân biệt phương
pháp; audit không tự xóa rows hoặc thay raw data.

Một ảnh có nhiều hypotheses là cấu trúc cốt lõi của dữ liệu:

| Split | Hàng/ảnh trung bình | Median | P95 | Max |
|---|---:|---:|---:|---:|
| Train | 17,780 | 15 | 27 | 75 |
| Validation | 17,858 | 15 | 27 | 63 |
| Test | 17,901 | 15 | 39 | 63 |

17.901 lượt test tương ứng 1.000 image premises; chúng không phải 17.901 ảnh
độc lập. Khi so sánh hai model, bootstrap nên resample theo image ID, giữ toàn
bộ hypotheses của ảnh cùng nhóm. Khoảng tin cậy Bernoulli đơn giản trên từng
hàng sẽ bỏ qua phụ thuộc này.

Có hypothesis nguyên văn lặp giữa split:

| Cặp split | Hypothesis khác nhau chung | Số hàng ở split bên phải mang hypothesis chung |
|---|---:|---:|
| Train / Validation | 2.626 | 3.073 / 17.858 (17,21%) |
| Train / Test | 2.676 | 3.093 / 17.901 (17,28%) |
| Validation / Test | 448 | 699 / 17.901 (3,90%) |

Hypothesis lặp với ảnh khác không tự động là leakage của cặp image–hypothesis.
Tuy nhiên, nó làm baseline hypothesis-only trở thành control rất quan trọng:
accuracy cao chưa chứng minh mô hình sử dụng ảnh để giải quan hệ ngữ nghĩa.

## Annotation lặp và label conflicts

Các nhóm dưới đây được xác định bởi **filename + hypothesis nguyên văn**.
Full image pass xác minh mọi lần lặp của một filename có cùng source image
bytes; ảnh thuộc cùng filename do đó cũng có cùng processed pixels. Không loại
hàng hoặc đổi nhãn trong audit.

| Split | Nhóm cặp metadata lặp | Hàng bổ sung sau hàng đầu | Nhóm nhãn xung đột | Tổng hàng trong nhóm xung đột | Hàng nhãn thiểu số |
|---|---:|---:|---:|---:|---:|
| Train | 1.294 | 1.359 | 150 | 325 | 162 |
| Validation | 36 | 38 | 5 | 12 | 7 |
| Test | 38 | 39 | 4 | 9 | 5 |

Giữ annotation dưới source-row IDs riêng là cách bảo toàn release. Tự dedup,
majority vote hoặc sửa label sẽ tạo protocol khác và thay số mẫu chính thức.
Các hàng nhãn thiểu số là số lỗi tối thiểu không thể tránh bởi predictor xác
định cho cùng input, vì full image pass đã xác nhận pixel-equivalence trong
từng filename. Riêng test có ít nhất 5 lỗi annotation không thể thỏa mãn đồng
thời bằng một nhãn xác định; đây không phải phép dự đoán hiệu năng thực tế.

Một predictor chỉ nhìn image ID và được phép chọn majority
label tối ưu trên chính các hàng đang đo cũng chỉ đạt **34,0316% test**. Đây là
oracle thống kê theo filename, không phải baseline được train hoặc kết quả
đánh giá mô hình. Nó minh họa rằng ảnh một mình không quyết định nhãn quan hệ;
hypothesis phải tham gia prediction.

## Độ dài văn bản và shortcut có thể có

Độ dài dưới đây đếm từ bằng whitespace, **không phải DeBERTa subword tokens**.

| Split | Hypothesis mean | Median | P95 | Max | Premise mean |
|---|---:|---:|---:|---:|---:|
| Train | 7,425 | 7 | 13 | 56 | 12,906 |
| Validation | 7,349 | 7 | 13 | 40 | 12,817 |
| Test | 7,395 | 7 | 13 | 48 | 12,899 |

Hypothesis train có trung bình **6,639** từ ở entailment, **8,272** ở neutral và
**7,368** ở contradiction. Khác biệt này là dấu hiệu thống kê rằng text-only
có thể khai thác annotation style; nó không phải phép đo mức độ bias hoặc hiệu
năng hypothesis-only. Cần train control để định lượng. Tất cả text metadata
được quét là ASCII; một số hypothesis chỉ có một ký tự, được giữ vì là hàng
nguồn hợp lệ thay vì tự sửa theo heuristic.

Text length 256 là lựa chọn bảo thủ và giữ tương đồng với các benchmark khác.
Đổi xuống 64/128 có thể giảm chi phí, nhưng chỉ số từ ở trên không thay thế
audit tokenizer thật; không nên tuyên bố không truncation dựa vào word count.

## Phạm vi ảnh đã kiểm tra

Đã decode 3 ảnh mỗi split: hàng đầu của các shards đầu, giữa và cuối được chọn
đều theo index. Cả 9 ảnh đều JPEG RGB, image path khớp filename và decode đầy
đủ; kích thước quan sát từ 333–500 pixels theo mỗi chiều. Đây là convenience
sample xác định, không đại diện ngẫu nhiên cho toàn bộ ảnh.

Sau giai đoạn sample, đã chạy thêm `--verify-all-images` trên toàn bộ nguồn:

- **565.286 image occurrences** đều được hash, tương ứng **78.368.588.353 bytes**
  ảnh mở rộng qua các annotation rows.
- **31.783 filename/byte identities** đều decode đầy đủ; không phát hiện ảnh
  lỗi, image path sai filename hoặc cùng filename nhưng đổi encoded bytes.
- Có **31.782 encoded hashes**, **31.782 decoded RGB hashes**, và **31.782
  processed JPEG hashes** khác nhau. Chênh lệch một là nhóm train/test nêu trên.
- Width ảnh thực tế nằm trong **164–500 pixels**, height trong **112–500 pixels**
  xét toàn bộ splits; mỗi ảnh được EXIF transpose rồi convert RGB khi so sánh.

`full_image_verification.passed` là **false**, vì strict content-disjointness
không được thỏa mãn. Không có lỗi decode hoặc source filename inconsistency.
Ba issue categories (encoded/RGB/processed) là ba bằng chứng của cùng một nhóm
overlap, không phải ba nhóm độc lập. Không trích xuất hoặc sửa source images.

Đây là exact equality audit; near-duplicate và tương tự ngữ nghĩa/perceptual
chưa được tìm kiếm. Metadata pass vẫn không đọc ảnh; full image pass là bước
riêng với bounded batches và ghi scope tường minh trong JSON.

## Chạy lại audit

Từ repository root:

```powershell
python scripts/audit_snli_ve.py ../data/SNLI-VE --output outputs/snli_ve_audit_new
python scripts/audit_snli_ve.py ../data/SNLI-VE --output outputs/snli_ve_full_audit_new --verify-all-images --image-samples-per-split 0
```

Mỗi output phải mới; lệnh thứ hai quét cả ảnh và trả exit code 1 khi phát hiện
overlap đã mô tả. Có thể thêm `--hash-files` để stream SHA256 toàn bộ source
bytes; `--image-samples-per-split 0` chỉ quét metadata. Source files không bị
ghi lại. `audit.json` lưu exact scope và limitations để report không bị hiểu
là full visual integrity certification.

Kiểm thử CLI/module dùng Parquet tổng hợp: **8 tests pass**; bao gồm label-order
sai, missing/mixed shards, metadata conflicts, cross-split image-ID overlap,
whole-file checksums, output exclusivity, và kiểm tra rằng full metadata path
không đọc image column khi sampling tắt. Các kiểm tra ảnh đầy đủ bao gồm source
byte inconsistency, corrupt image và cross-split encoded/RGB/processed-image
overlaps, đồng thời xác nhận source không bị ghi lại.
