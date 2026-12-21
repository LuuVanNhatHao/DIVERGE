# DIVERGE V3 — pilot chọn mức hiệu chỉnh dựa trên evidence

Pilot kiểm tra một giả thuyết. Trên cùng checkpoint PR, một policy dự báo lợi ích của correction có thể cải thiện evidence readout và hạn chế các trường hợp đúng→sai. Nguồn là bản V2.5 đã hoàn tất trên Mirage và MM-Health. Mỗi benchmark dùng đủ 10 seed đã đăng ký. Scope thực thi là development lấy từ official train. Phase C cần một protocol độc lập và approval riêng sau khi khóa recipe.

## Phương pháp của pilot

- Giữ vision làm recipient. Dùng PR-DGO với 10 bước solver và hai mức nhân dịch chuyển metric `0.5` và `1.0`. Giữ evidence là một hành động riêng. Ở mức dịch chuyển bằng 0, công thức hình học của V2 trả về geometric base.
- Tạo ứng viên affine, scalar và metric gate trên cùng checkpoint PR. Scalar và metric gate dùng lại head đã fit trong V2.5. Mỗi họ có cùng hai mức hiệu chỉnh và cùng lớp policy. Correction hình học giữ nguyên trust box và mask recipient. Scalar điều tiết dịch chuyển logit.
- Dùng evidence class margin, base margins, estimated reliability, evidence disagreement và transfer gate làm features khả dụng trước solver. Với mỗi action, fit ridge regression cho điểm `1[repair] − λ · 1[harm]` so với evidence đã khóa. `λ = 1` trong pilot. Policy chọn action có điểm cao nhất với thứ tự tie cố định. Khi điểm chưa vượt ngưỡng đã khóa, trả về evidence.
- Tách các nhóm của `policy_selection` V2.5 thành ba phần bằng seed cố định. Phần đầu fit temperature/bias và ngưỡng evidence. Phần thứ hai fit ridge. Phần thứ ba chọn ngưỡng gate. Mỗi họ correction dùng cùng calibration đã fit trên action full cho cả half/full. Tất cả action cùng checkpoint dùng ngưỡng số của evidence đã hiệu chỉnh. EVIDENCE_ONLY đã train riêng được báo cáo với ngưỡng gốc và một ngưỡng fit bằng ngân sách tương đương.
- Chọn ngưỡng gate trên mức preservation đã đăng ký **98,00%**. Gate có thể trả về evidence toàn bộ panel nếu phần selection thiếu lỗi base hoặc chưa có lợi ích dương đủ điều kiện. Confidence gate chọn một mức hiệu chỉnh và ngưỡng uncertainty theo cùng mục tiêu selection. Pilot tính preservation, ECR, số sửa sai và số làm sai trên audit sau khi khóa policy.
- Đối chiếu phân bố độ dịch logit đã calibration so với cùng evidence fallback. Dùng dung sai **10,00%** và năm phân vị đã đăng ký trong V2.5. Báo riêng trạng thái support trên selection và quan sát trên audit. Pilot báo hiệu ứng theo seed và trạng thái đủ điều kiện để thảo luận. Phase C và kết luận superiority phụ thuộc protocol xác nhận sau này.

## Đầu vào và phạm vi

Chạy tiếp trên instance Vast có thư mục `outputs/DIVERGE_V25/mechanistic_final_v25_1`, toàn bộ bundle `PR__seed_*/evaluation_bundle.pt`, `seeds/*/controls/heads.pt`, predictions và receipt đã hoàn thành. Cần dữ liệu Mirage/MM-Health đã prepare và pinned encoder cache sẵn có. ZIP results-only của V2.5 chỉ chứa kết quả, thiếu bundle `.pt` để chạy lại các ứng viên. Nếu bundle đã được chuyển ra ngoài instance, khôi phục đúng file đã sao lưu về namespace gốc trước khi chạy.

Pilot tái dùng các readout đã có và chỉ forward các ứng viên còn thiếu trên `policy_selection` và `validation_audit`. Encoder và checkpoint cố định suốt pilot. Runtime CUDA, cho phép tối đa 6 DataLoader worker và 8 CPU thread theo V2.5. Việc tính trước các ứng viên phục vụ đánh giá policy. Chi phí latency triển khai cần một phép đo riêng.

## Chạy đầu-cuối trên Vast.ai

Từ repo đang giữ kết quả V2.5, cập nhật code và in roster rồi tạo registry cùng YAML approval.

```bash
cd /workspace/DIVERGE &&
git pull --ff-only origin main &&
export DIVERGE_REMOTE_EXECUTION=vast &&
python tools/diverge_v3.py config/v3_jobs/plan.yaml &&
python tools/diverge_v3.py config/v3_jobs/prepare.yaml
```

Review registry và đường dẫn approval được lệnh trên in ra. Khi đồng ý với phạm vi pilot development, dùng block sau để xác nhận và chạy. Chuỗi lệnh dừng ở lỗi đầu tiên.

```bash
sed -i 's/accept: false/accept: true/' outputs/DIVERGE_V3/evidence_correction_pilot_v3_1/approve_pilot.yaml &&
python tools/diverge_v3.py outputs/DIVERGE_V3/evidence_correction_pilot_v3_1/approve_pilot.yaml &&
python tools/diverge_v3.py config/v3_jobs/run_all.yaml
```

`run_all` kiểm tra CUDA và môi trường tương thích V2.5 khi còn seed chờ chạy. Mỗi seed khóa policy trước bước audit và ghi receipt sau khi lưu các phân vùng dự đoán. Nếu dừng giữa chừng, chạy lại cùng lệnh. Seed có receipt hợp lệ được dùng lại. Seed có policy lock tiếp tục audit với cùng policy.

```bash
python tools/diverge_v3.py config/v3_jobs/status.yaml
python tools/diverge_v3.py config/v3_jobs/verify.yaml
```

`run_all` tự gọi verify và tạo báo cáo. `verify` đọc lại các receipt và zip kết quả. ZIP đầy đủ tại `/workspace/DIVERGE/outputs/DIVERGE_V3/evidence_correction_pilot_v3_1/exports/DIVERGE_V3_pilot_results_only.zip`. Đầu ra gồm kết quả clean/stress theo seed, các so sánh ghép cặp, bảng matching, policy lock, dự đoán audit và registry.

## Quyết định sau pilot

Kiểm tra lợi ích so với evidence đã calibration, EVIDENCE_ONLY riêng, PR cố định và confidence gate. Đối chiếu số sai→đúng, đúng→sai và coverage trên cả hai benchmark. So sánh PR với affine, scalar và gate tại các điểm có support. Nếu policy chọn mức hiệu chỉnh có lợi ích đủ ổn định, đó là cơ sở để đăng ký lần kiểm chứng tiếp theo. Adaptive recipient và đổi training recipe cần bằng chứng bổ sung. Phase C sử dụng test chưa được dùng để chọn recipe, alpha hoặc ngưỡng.

## Bằng chứng local

Các kiểm thử trong `tests/test_diverge_v3.py` dùng tensor và dòng kết quả tổng hợp nhỏ. Chúng kiểm tra candidate giữ mask recipient, tách nhóm dữ liệu, khóa policy trước audit và xác minh lại export. Bằng chứng buộc theo hash source ở `docs/verification/v3_pilot_local.json`. Việc đánh giá trên dữ liệu thật thuộc lần chạy trên Vast.
