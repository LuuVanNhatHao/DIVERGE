# Phân tích tài liệu và bản cập nhật nghiên cứu BMRGA

Ngày đối chiếu: **19/11/2026**. Nguồn: tài liệu người dùng cung cấp
`BMRGA_Net_Research.docx`, phiên bản 1.0 ngày 18/11/2026, cùng mã nguồn trong
repo. Nội dung tài liệu được xem là dữ liệu nghiên cứu để phân tích; yêu cầu
thực hiện là cập nhật repo và hoàn thiện các ablation chính.

## Kết luận phân tích

Lõi BMRGA đã có bài toán thích nghi metric liên kết, preservation dạng soft
penalty, trust box và projected-gradient unrolling. Khoảng trống lớn của bản
repo trước cập nhật là khả năng kiểm chứng câu chuyện nghiên cứu: các control
hình học đã tồn tại nhưng chưa có đầy đủ baseline fusion cùng backbone, bộ
chạy thí nghiệm nhiều seed và adapter cho benchmark visual entailment.

Hai bộ kết quả trong tài liệu chỉ là quan sát một seed theo giao thức được mô
tả. Các CSV gốc và checkpoint tương ứng không được cung cấp trong lần cập nhật
này; điểm số trong tài liệu không được nhập thành kết quả mới của repo. Không
có chứng cứ mới về SOTA hay lợi ích thực nghiệm của novelty sau khi chỉ chạy
unit/integration tests.

## Các phần đã triển khai

| Phần nghiên cứu | Mã thực thi / artifact |
|---|---|
| Table 4: kiểm soát backbone và fusion | `model.fusion_mode`: text-only, image-only, concat MLP, late fusion, cross-attention và full BMRGA |
| Table 5: cơ chế hình học | Static, independent, hai hướng thích nghi, no preservation, no relation, conditional gating, full; không đếm `no_joint` thêm lần nữa |
| Table 7: số bước và chi phí solver | Preset `solver`: static được train riêng và 5/10/20/30/50 bước; residual từ evaluation và profiling forward có warmup |
| Table S3: sensitivity | Grid từng tham số, tương tác trust radius × preservation và rank × số prototypes, loại cấu hình trùng |
| SNLI-VE / Table 3 | Adapter JSONL chính thức, Flickr30k, ba nhãn, `sentence2` là hypothesis; audit ảnh và ID giữa split |
| Table 6 và S4 | Summary test theo split, class precision/recall/F1/support, confusion counts, loss, probability và prediction export |
| Table S1 | Giữ audit exact-pair hiện tại; SNLI bổ sung image-ID và identical-image checks; đếm nhãn, ảnh và provenance nguồn |
| Table S2 | Mean/sample-SD theo seed, delta theo seed ghép cặp, Wilson khi phù hợp và công cụ cluster bootstrap/McNemar có điều kiện |
| Table 1–3: so sánh literature | Không tự động trộn số công bố khác supervision/protocol vào bảng đo thực tế; cần đối chiếu nguồn trước khi đưa vào paper |

## Baseline có logic thực

Text-only và image-only chỉ khởi tạo encoder/projection đang dùng. Concatenation
là MLP học có GELU và dropout. Late fusion trung bình logits từ hai classifier
được train cùng loss. Cross-attention dùng pooled query của mỗi modality để
attend toàn bộ token sequence của modality còn lại; mask bỏ padding text, có
residual và LayerNorm trước classifier. Không dùng attention một token có
softmax luôn bằng một.

Các head có chung contract với BMRGA: logits, scalar regularizer và diagnostics.
Optimizer giữ learning rate của head. `parameters_head` là số tham số thực của
classification/geometry head; `parameters_geometry` bằng không cho baseline
phi hình học. Projection thuộc encoder và được tính trong tổng tham số. Các
baseline fusion không được mô tả là đồng FLOPs hay đồng số tham số. Conditional
metric gating tiếp tục giữ đúng active head parameter budget với full BMRGA.

## Tái lập ablation

Preset main chứa **39 run**: 13 cấu hình độc lập, mỗi cấu hình dùng seed
42/123/2026. Mỗi run có YAML đầy đủ, thư mục riêng và checksum. `plan.json`
khóa nội dung kế hoạch và cấu hình; `execution.json` ghi từng lần chạy, trạng
thái và lỗi. Test dùng checkpoint/threshold đã chọn trên validation. Resume
vẫn phải qua kiểm tra dữ liệu, optimizer, RNG và source/runtime của engine.

`aggregate.csv`, `report.json`, `report.md` lấy dữ liệu từ evaluation hoàn tất,
kiểm tra protocol/config/fingerprint và giữ `TBD` nếu chưa đo. Sample SD dùng
`n−1`; một seed không có SD. Delta là **variant − full** trên những seed thực sự
ghép cặp. MiRAGe OOD là trung bình bốn split trong từng seed rồi mới tổng hợp
qua seed, không pool các lượt xuất hiện của real articles thành mẫu độc lập.

Xem [EXPERIMENTS.md](EXPERIMENTS.md) cho lệnh chạy và các grid cụ thể.

## Chẩn đoán và kiểm định

Evaluation giữ diagnostics thật từ forward của toàn bộ test: displacement,
preservation, feasibility, stationarity, relation và thay đổi thứ hạng.
`mean_projected_residual` phục vụ so sánh convergence với số bước. Static và
gating không xuất convergence giả cho một solver không chạy.

Profiling dùng batch đã preprocess và chuyển lên device, warmup rồi đo forward
có synchronize CUDA. Artifact ghi batch thực tế, input shapes, dtype/device,
TF32, từng lần đo và memory. Nó không bao gồm đọc đĩa, tokenization, backward
hay optimizer. CPU không xuất số VRAM giả. Khi so sánh cần giữ cùng GPU, batch
size và policy số học.

`argmax_ece_15` dùng 15 bin confidence của argmax từ xác suất thô, độc lập với
threshold binary đã tune. `multiclass_brier` là tổng squared error trên các
lớp, trong [0,2]; `binary_brier` dùng xác suất lớp dương, trong [0,1]. Các chỉ
số này không thực hiện calibration fit trên test.

Wilson chỉ mô tả biến thiên Bernoulli trong một split theo giả thiết độc lập,
không đo uncertainty qua seed hoặc shift. Evaluation bỏ Wilson cho SNLI với
ảnh lặp và cho exact pair trùng trong split. Công cụ so sánh prediction hỗ trợ
bootstrap theo nhóm; MiRAGe nhiều split và SNLI cần grouping rõ ràng. Xem
[PREDICTION_COMPARISON.md](PREDICTION_COMPARISON.md).

## Giới hạn kết quả và bước thực nghiệm

Môi trường cập nhật có PyTorch CPU, không có CUDA khả dụng. Raw MiRAGeNews và
MM-Health có ở thư mục sibling `../data`; thư mục SNLI-VE hiện chưa có annotations
và ảnh. YAML mặc định vẫn dùng `data/` trong repo cho layout máy train hiện có;
muốn dùng dữ liệu sibling phải đổi rõ toàn bộ các path liên quan trong YAML.
Các kiểm thử dùng dữ liệu tổng hợp nhỏ và backbone fixture để kiểm chứng hành
vi thực của pipeline, không tạo điểm benchmark.

Chưa có kết quả train mới cho 39 run, latency GPU hay SNLI-VE. Audit near-duplicate,
ảnh/text đơn modality trùng với biến thể khác và label correction không được
thực hiện bởi exact-pair/image-byte checks. Các phân tích này cần dữ liệu thực
và giao thức riêng; không suy diễn từ kết quả unit test. MM-Health tiếp tục
ghi rõ custom `clean_exact_pairs_v1`, original/original, first image.

Trên máy train có dữ liệu, dùng các lệnh trong README để materialize, execute
và summarize từng suite. Mỗi solver configuration phải được train riêng;
không tắt solver sau train rồi gắn nhãn là static baseline.
