# Nhận định nghiên cứu về benchmark 3: SNLI-VE

Đối chiếu ngày 19/11/2026. Bản này phân biệt dữ kiện nguồn công bố, quan sát
mã nguồn, và khuyến nghị chưa được xác nhận bằng training. Số liệu audit local
cụ thể nằm trong `SNLI_VE_LOCAL_AUDIT.md`; không thay thế audit bằng thống kê
trong paper.

## Nhận định chính

Audit ảnh local xác nhận một ngoại lệ thực: train `2851198725.jpg` và test
`3050606344.jpg` trùng encoded bytes, RGB và JPEG92 dù image ID khác. 14 train
rows và 15 test rows dùng ảnh này, không có hypothesis chung. Vì vậy
image-ID-disjoint không chứng minh content-disjoint. Run chính giữ nguyên
release với ngoại lệ khai báo bằng hai ID và hash; kết quả phải ghi rõ ngoại
lệ. Audit độc lập vẫn báo strict content disjointness thất bại; dữ liệu và
annotation không được sửa để làm audit xanh.

Phát hiện này áp dụng cho bản Parquet đang có. Chưa đối chiếu ảnh Flickr và
mapping nguyên bản ngoài release này để xác định alias xuất phát từ dữ liệu
gốc hay quá trình conversion; không quy kết nguyên nhân từ chỉ một hash match.

SNLI-VE là benchmark bổ sung có giá trị cho BMRGA vì nó chuyển từ phát hiện
real/fake sang quan hệ ngữ nghĩa: ảnh phải đủ chứng cứ để khẳng định hypothesis,
bác bỏ hypothesis, hoặc chưa đủ chứng cứ cho cả hai. Một ảnh có nhiều hypothesis
tạo tình huống phù hợp để thử tính thích nghi theo cặp mẫu. Đây là cơ sở chọn
benchmark, chưa phải bằng chứng BMRGA sẽ cải thiện. Định nghĩa visual entailment
và cách xây dữ liệu từ SNLI/Flickr30k được trình bày trong
[paper của Xie et al.](https://arxiv.org/abs/1901.06706).

Tôi đánh giá đây là phép thử quan trọng hơn việc bổ sung thêm một tập phân loại
tin giả tương tự: nó tạo cơ hội phát hiện giới hạn của geometric coupling. Nếu
full BMRGA thắng static nhưng không thắng gating hoặc cross-attention, kết luận
phải giới hạn ở lợi ích của conditional transformation so với static. Nếu nó
chỉ thắng image-only nhưng thua hypothesis-only, chưa thể coi là thành công
multimodal.

## Những yếu tố có thể khiến kết quả bị hiểu sai

Nguồn tác giả báo cáo 529.527/17.858/17.901 cặp cho train/dev/test, tương ứng
29.783/1.000/1.000 ảnh; các lớp gần cân bằng. Nhiều quan sát cùng ảnh không phải
nhiều hình ảnh độc lập. Nguồn cũng ghi nhận 20/217 cặp kiểm tra thủ công có
nhãn sai, phần lớn ở neutral. Đây là mẫu kiểm tra của tác giả, không phải tỷ lệ
nhãn sai đã đo trên bản local. Các correction của e-SNLI-VE thay đổi giao thức
và cần được báo cáo riêng. Không bỏ neutral hoặc sửa nhãn theo test để tăng
điểm benchmark ba lớp hiện tại.
[Nguồn: repository SNLI-VE chính thức](https://github.com/necla-ml/SNLI-VE).

Hypothesis có thể chứa dấu hiệu của quá trình gán nhãn. Gururangan et al. cho
thấy một classifier chỉ đọc hypothesis đạt khoảng 67% trên SNLI, nhờ các hiện
tượng như phủ định và mức độ cụ thể của câu. Đây là kết quả literature trên
SNLI, không phải kết quả DeBERTa/BMRGA đã đo trên bản SNLI-VE hiện tại. Vì
SNLI-VE kế thừa hypothesis, đây là lý do phải chạy hypothesis-only control,
không phải lý do suy ra một mức điểm cụ thể cho model mới.
[Nguồn: Annotation Artifacts in Natural Language Inference Data](https://aclanthology.org/N18-2017/).

Chính paper SNLI-VE, Table 3, cũng báo cáo hypothesis-only đạt 66,68% validation
và 66,71% test accuracy. Hai số lịch sử này minh họa shortcut trong task đích,
không phải mức sàn hay dự báo cho DeBERTa hiện tại.
[Nguồn: paper SNLI-VE, §5.1 và Table 3](https://arxiv.org/pdf/1901.06706).

Trường `premise` dạng text trong bản Parquet là caption dùng khi tạo SNLI; đưa
nó vào input sẽ làm thay đổi bài toán. Model chỉ được nhận `image` và
`hypothesis`. `filename` dùng để nhận diện ảnh, không làm text feature. Parquet
không có `pairID` gốc thì ID dòng nguồn phải được mô tả đúng là shard/row,
không giả làm published pair ID.

## Giới hạn kiến trúc BMRGA cần kiểm nghiệm

Quan sát trực tiếp code: full model lấy pooled representation của mỗi encoder,
project xuống 256 chiều rồi tối ưu metric rank 16 quanh các prototypes. Với ba
lớp và K=3 có chín anchors; relation trong anchor-distance space có kích thước
9×9. Solver không trực tiếp tìm đối tượng, gán vai trò chủ thể/tân ngữ hay
align các vùng ảnh với từ.

Do đó, tôi nghi ngờ một số quan hệ vị trí, đếm hoặc tương tác giữa đối tượng
có thể khó hơn đối với đường full BMRGA so với cross-attention dùng token
sequences. Nếu thông tin đã bị giảm khi resize 224 và pooling, việc thay metric
không đảm bảo khôi phục được thông tin đó. Đây là giả thuyết dựa trên cấu trúc,
cần error analysis thực tế. Nó không phủ nhận khả năng của backbone: SigLIP 2
được công bố cải thiện semantic understanding, localization và dense features;
repo hiện sử dụng một đường đọc pooled features cụ thể của backbone ấy.
[Nguồn: SigLIP 2](https://arxiv.org/abs/2502.14786),
[model card Google](https://huggingface.co/google/siglip2-base-patch16-224).

Một rủi ro riêng của preservation trong code là baseline winner được chọn mà
không biết true label. Một nhánh tự tin nhờ lexical shortcut vẫn có thể được
chọn để bảo vệ margin. Trên neutral, nơi thiếu chứng cứ là bản chất của lớp,
confidence không đồng nghĩa với đúng. Vì thế ablation `no_preservation` cần
được ưu tiên, theo dõi selection fraction, margin violation, rank changes và
F1 theo từng lớp; không mô tả soft penalty như bảo đảm giữ đúng prediction.

## Công thức chạy đầu tiên được đề xuất

| Thành phần | Khuyến nghị | Lý do |
|---|---|---|
| Input | Ảnh + hypothesis, ba nhãn [entailment, neutral, contradiction] | Đúng visual-entailment task |
| Chọn checkpoint | Validation accuracy, max | Khớp metric so sánh chính; vẫn xuất macro-F1/per-class |
| Threshold | Tắt search; argmax ba lớp | Không có một binary decision threshold phù hợp |
| Class weights | `null` | Phân bố nguồn gần cân bằng; tránh thêm thay đổi không cần thiết |
| Ngân sách ban đầu | 5 epochs, patience 2, min_delta 0.0005 | Một cấu hình pilot rõ ràng, chưa được coi là optimum |
| Optimizer | Backbone LR 2e-5, head LR 3e-4, weight decay 0.01 | Giữ recipe hiện tại để cô lập benchmark change |
| Global batch | 32; microbatch/accumulation auto | Giữ số mẫu mỗi optimizer update khi phần cứng đổi |
| Numerics | AMP auto cho encoder, geometry FP32; checkpointing bật | Kiểm soát bộ nhớ và giữ đường solver hiện tại |
| Geometry | r16, K3, 10 bước, các hệ số hiện tại | Chưa tune theo test; dùng ablation để kiểm định |
| Text length | Giữ 256 nếu chưa có audit tokenizer; cân nhắc 128 sau audit | Số từ ngắn không đảm bảo số subword token ngắn |

Các hyperparameter này là khuyến nghị thực dụng, không phải kết quả tối ưu hóa
trên validation. Với effective batch 32 và 529.527 mẫu, khoảng 16.548 optimizer
updates/epoch; năm epochs có tối đa 82.740 updates, còn 12 epochs có 198.576.
Con số là ngân sách theo mẫu; không thể suy ra thời gian/VRAM khi chưa đo GPU.
Nếu cuối pilot validation vẫn cải thiện, một horizon dài hơn cần là run mới với
lịch scheduler được định trước; không sửa epochs rồi gọi đó là exact resume.
Chọn checkpoint bằng overall validation accuracy là giao thức được đề xuất
cho run BMRGA này, không mô tả là sao chép nguyên bản training protocol của EVE;
paper gốc còn xét per-class accuracy khi chọn checkpoint cuối.

Trong train end-to-end, không cache visual embeddings để tái dùng qua optimizer
steps vì vision encoder đang thay đổi. Có thể deduplicate ảnh đã giải mã/lưu
theo image ID mà vẫn giữ toàn bộ image–hypothesis rows.

## Bộ bằng chứng tối thiểu để bảo vệ kết luận

Chạy cùng seed và ngân sách: full, hypothesis-only, static, no preservation,
independent, conditional gating và token cross-attention. Sau pilot, dùng
42/123/2026 cho những cấu hình so sánh đã định trước. Báo cáo validation-selected
test accuracy, macro-F1, per-class F1, số tham số và chi phí đo thực. Accuracy
và macro-F1 gần nhau là điều có thể kỳ vọng khi lớp cân bằng, không phải lý do
bỏ class-wise analysis.

So sánh prediction cần bootstrap theo image ID, giữ cùng các hypothesis của ảnh
trong một cluster. Không dùng binomial CI hoặc row-level McNemar như thể mọi
hypothesis độc lập. Một control hoán đổi ảnh có seed cố định có thể giúp đo mức
phụ thuộc modality, nhưng phải xem là phép perturbation chứ không coi nhãn gốc
của cặp đã bị thay ảnh là ground truth mới.

Một kết quả thuyết phục là lợi ích full model lặp lại qua seed, tồn tại so với
các conditional controls, và được giải thích bằng phân tích lỗi có ảnh cụ thể.
Một điểm test đơn lẻ cao chưa xác nhận metric adaptation là nguyên nhân.
