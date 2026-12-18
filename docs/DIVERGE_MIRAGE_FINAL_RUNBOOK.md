# Hoàn tất official Mirage cho recipe PR cuối — 25 model

Các cohort Mirage core 65 run và direction 45 run đã có official ID/OOD. Closure
A/B cuối chỉ chấm development selection/audit, chưa chấm năm split chính thức.
Các bundle Mirage đã bị người dùng xóa để giải phóng disk, nên không thể chỉ chạy
inference từ kết quả CSV. Nhánh này phục hồi đúng năm cấu hình A/B đã đăng ký:
PR, AFFINE, FIXED, SCALAR, GATE × seeds 7, 13, 42, 44, 46 = **25 model mới**.

Đây là bản phục hồi cần thiết do mất weights, không phải thêm architecture grid.
Không chạy lại core 65 hay direction 45, không thay recipe sau kết quả MM-Health.
Các baseline V1/STATIC/EVIDENCE_ONLY/LOCAL/DIRECT_LOGIT thuộc cohort core cũ hoặc
external, không được tự gọi là đã train theo final PR trong cohort mới 25 model.
Đối chiếu thêm năm baseline đó theo final protocol sẽ là scope bổ sung, không
phải các run bị thiếu của registry A/B hiện có.

Mirage đã được xem nên kết quả hoàn tất này vẫn **exploratory**. Nhánh mới không
biến benchmark cũ thành independent confirmatory validation hoặc xác lập superiority.

## Trước khi chạy

Giữ lại metadata nhỏ của `geometric_value_ab_v1` và `pts1_paired_joint_v1`, gồm
registration, recipe lock, data roles và verification/report receipts. Quy trình
chỉ đọc các metadata này; không cần khôi phục best/last hay bundle cũ. Giữ cache
encoders đã dùng cho MM-Health. Không cài lại môi trường hoặc tải lại weights.

Tất cả lệnh dưới chạy trên Vast, từ `/workspace/DIVERGE`.

```bash
cd /workspace/DIVERGE
git pull origin main

# Xem đúng 25 model và phạm vi ID/OOD; chưa training.
python tools/diverge_mirage_final.py config/diverge_mirage_final_jobs/plan.yaml
```

Nếu cần disk, lệnh sau chỉ retire **45 control inference bundles MM-Health** sau
khi kiểm tra final native verification và full results-only ZIP. Nó giữ năm PR
bundles Health, raw predictions, reports, approvals và dataset. Đây là chức năng
retention hiện có của external pipeline, không sửa qualification hoặc xóa kết quả.

```bash
python tools/diverge_mirage_final.py config/diverge_mirage_final_jobs/release_health_controls.yaml
```

Nếu full Health ZIP bị xóa trước đó, khôi phục/export nó bằng external pipeline
trước khi retire. Retirement sẽ dừng khi không còn đủ bằng chứng; không nới gate.

```bash
# Chỉ cần khi full results-only ZIP Health không còn trên Vast.
python tools/diverge_external_resolution.py config/diverge_external_resolution_jobs/export_results.yaml
```

## Khôi phục dữ liệu Mirage

`restore_data` dùng lại `data.zip` nếu có; chỉ khi archive không có mới tải original
bundle trên Vast. Chỉ các entry `data/Mirage-news/` được giải nén. Không giải nén
thêm MM-Health, không ghi đè file khác bytes. Giữ nguyên Google Drive ID từ
`config/data_download.yaml` và original preprocessing YAML.

```bash
# Phục hồi riêng raw Mirage đã xóa.
python tools/diverge_mirage_final.py config/diverge_mirage_final_jobs/restore_data.yaml

# Tạo lại prepared Mirage theo original data contract.
python scripts/prepare_data.py config/mirage_news.yaml

# Kiểm tra đúng train IDs/labels/groups cũ; audit overlap label-blind và tạo registry.
python tools/diverge_mirage_final.py config/diverge_mirage_final_jobs/prepare.yaml
```

Nếu dữ liệu Mirage đã được phục hồi và prepared đầy đủ đúng source, có thể bắt
đầu từ `prepare.yaml`. Prepare kiểm tra full train 10.000, năm test × 500 và các
digest của role allocation cũ. Không chia lại dữ liệu, không loại sample theo
prediction/test outcome. Khi dữ liệu không khớp, quy trình dừng để phục hồi source.

## Phê duyệt training và chạy đến trước official test

Registry và approval YAML được tạo cụ thể trước training. Đọc registry/approval
vừa in; hai trường researcher/rationale đã có tên nghiên cứu hiện tại và phạm vi
25 run. Việc đổi accept là bước chấp thuận của người chạy, không auto-approval.

```bash
sed -i 's/accept: false/accept: true/' outputs/experiments/mirage_news/diverge_v2/mirage_final_pr_25_v1/approve_training.yaml

python tools/diverge_mirage_final.py outputs/experiments/mirage_news/diverge_v2/mirage_final_pr_25_v1/approve_training.yaml

# Preflight CUDA/cache/storage → train 25 → native/matched development/audit
# → FP64 reference/derivative verification → tạo yêu cầu official test, rồi dừng.
python tools/diverge_mirage_final.py config/diverge_mirage_final_jobs/run_development.yaml
```

Recipe giữ nguyên J1 original, full encoder/projector training, base/evidence/joint
caps 4/2/6; early stopping gốc. PR và controls cùng joint batch/accumulation plan
theo seed. CUDA, precision, auto batch và CPU workers kế thừa đúng reference runtime
đã khóa. Không thêm local smoke restriction vào các run thực trên Vast.

Chỉ fit main model trên `fit`; CAR/utility/calibration trên các train roles gốc;
checkpoint/threshold trên development selection. Matching chỉ dùng development
và original tolerance. Audit và official test không được fit bất kỳ thông số nào.

Tqdm hiển thị run/epoch/batch. Sau mỗi completion được xác minh bundle + native
parity, best/last của cả ba stage được retire. Giữ 25 inference bundles đến hết
official evaluation/report. Không xóa unfinished checkpoint hoặc dependency PR.

## Official test → verification → báo cáo và ZIP chỉ kết quả

`run_development` in đường dẫn `approve_evaluation.yaml` cùng numerical/matching
coverage và SHA của các snapshot. Kiểm tra yêu cầu cụ thể rồi chấp thuận:

```bash
sed -i 's/accept: false/accept: true/' outputs/experiments/mirage_news/diverge_v2/mirage_final_pr_25_v1/approve_evaluation.yaml

python tools/diverge_mirage_final.py outputs/experiments/mirage_news/diverge_v2/mirage_final_pr_25_v1/approve_evaluation.yaml

# Chấm đủ năm split, giữ mọi threshold/amplitude đã khóa, verify saved outputs,
# tính bảng theo split/seed/OOD contrasts và tự xuất results-only ZIP.
python tools/diverge_mirage_final.py config/diverge_mirage_final_jobs/run_evaluation.yaml
```

Official test loader/model chỉ được tạo sau exact-snapshot authorization. Có
native và attempted-matched outputs, clean/stress, own/shared/fixed thresholds,
own-base correction/harm, MF1, accuracy, AUROC, NLL, Brier, ECE và sklearn per-class
reports. Mỗi raw output được kiểm tra softmax/threshold/decision/input/group keys;
matched output phải qua cached/canonical parity; state model giữ nguyên.

Primary metric: mean **clean MF1 của bốn OOD split cho mỗi seed**, rồi mean/sample
SD qua năm seed. NYT–MJ là ID, không vào mean OOD. Giữ nguyên bốn contrasts
PR–AFFINE/FIXED/SCALAR/GATE, two-sided exact sign-flip và Holm; năm cặp có p hai
phía nhỏ nhất 6,25%. Không đổi sang one-sided hoặc thêm seed sau khi xem test.

Ba iterative arms × năm seed × original 16 frozen development cases = 240 cases
khi đủ panel. Coverage và zero derivative failures là gate bắt buộc trước test;
unqualified reference cases được giữ và giới hạn reference claims, như protocol
external. Mọi matching failure được giữ; strict matched interpretation cần đủ
5/5 seed trong contrast. Không nới residual, derivative hoặc matching tolerances.

`native_outputs_verified=true` phân biệt với `REMOTE_EXPERIMENT_VERIFIED`: strict
flag chỉ true nếu tất cả required matching/reference criteria cũng đạt. Một bảng
native hoàn tất không tự trở thành geometry-specific superiority hoặc SOTA.

Tải file:

```text
/workspace/DIVERGE/outputs/experiments/mirage_news/diverge_v2/mirage_final_pr_25_v1/exports/mirage_final_PR_results_only.zip
```

ZIP chứa raw predictions, classification reports, score/contrast tables, metadata
và verification receipts; không có checkpoint hoặc training directories. Bảng
Markdown cuối dùng định dạng `95,66%`; CSV vẫn giữ full precision để phân tích.

## Resume và thời gian

Chạy lại đúng job bị ngắt. Hoàn thành trong namespace mới được xác minh rồi bỏ
qua; epoch-boundary resume của J1 được dùng cho stage chưa xong. Partial official
panels cũng resume theo receipt, không chọn lại threshold/matching theo test.
Không sửa các YAML đã đăng ký hoặc source sau khi bắt đầu cohort.

Với epoch trung bình 50 giây, cap 25 × 12 epoch tương đương khoảng **4 giờ 10 phút
chỉ cho phần epoch**. Dự trù tổng khoảng **5–8 giờ** với aux fitting, ghi checkpoint,
FP64 và native/matched official evaluation; early stopping và I/O làm thời gian
thực tế thay đổi. Data download/prepare phụ thuộc network/storage, tính riêng.

Các lệnh kiểm tra/xuất lại:

```bash
python tools/diverge_mirage_final.py config/diverge_mirage_final_jobs/verify.yaml
python tools/diverge_mirage_final.py config/diverge_mirage_final_jobs/export.yaml
```

## Bằng chứng local và phần chờ Vast

```bash
python tools/verify_mirage_final_local.py config/diverge_mirage_final_local.yaml
```

Kiểm tra bounded: hai sample giả lập, batch ≤2, zero optimizer steps, không tải
pretrained weights và không xử lý real dataset. Kiểm tra roster, exact consent,
test guard trước loader/model, numerical/derivative coverage gate, native/matched
parity với tiny PR, không test fitting, resume, ID exclusion, selective extraction
và checkpoint-free export. Frozen external/native source inventory giữ nguyên.
Có 10 local checks pass, gồm cả đường report/export bằng snapshot metadata giả
lập; không được tính các snapshot giả lập thành experimental runs. Đã đối chiếu
44 dependency files của A/B lock gốc từ metadata hiện có và runtime/config hiện
tại khớp hoàn toàn registration A/B đã xuất.

Local pass chỉ có nghĩa **LOCAL_IMPLEMENTATION_READY**. Chuỗi 25 run thực, audit
dữ liệu toàn bộ, FP64, official test và báo cáo phải chạy trên Vast trước khi có
kết quả mới. Không có số liệu experimental mới được tạo ở local.
