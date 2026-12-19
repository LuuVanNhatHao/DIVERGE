# Hateful Memes — đánh giá sớm PR__seed_7

Luồng này được bổ sung theo yêu cầu xem test sau run đầu đã hoàn tất. Chỉ dùng checkpoint PR seed 7 đã xong **base → evidence → joint**, có completion/bundle/reload parity hợp lệ. Không train lại, không fit threshold hoặc calibration trên test. Đây là diagnostic một run; không thay thế cohort 15 model, không phải bằng chứng nhiều seeds hay confirmatory.

Tool/config mới nằm ngoài source inventory đã khóa của cohort. Các file source/config của controller 15 model giữ nguyên bytes để những run đã hoàn tất và checkpoint đang resume không bị invalidated.

## 1. Dừng training để giải phóng GPU

Nếu `run_training` đang chạy tiếp AFFINE hoặc run khác, nhấn **Ctrl+C** trong terminal training sau khi PR__seed_7 đã hoàn tất. Không xóa checkpoint. Sidecar lấy cùng writer lock của cohort nên không chạy đồng thời với training trên GPU đã auto-calibrate memory.

```bash
cd /workspace/DIVERGE
git pull origin main
export DIVERGE_REMOTE_EXECUTION=vast
```

## 2. Xem kết quả development đã lưu

Lệnh này đọc scores/qualification của ba stage; không mở test hoặc khởi tạo encoder.

```bash
python tools/meme_run_test.py config/meme_run_test_inspect.yaml
```

`base 1/4` chỉ là epoch đầu của stage đầu. Sidecar sẽ từ chối đánh giá một stage trung gian như thể đó là final run.

## 3. Đăng ký và phê duyệt diagnostic test sớm

Prepare kiểm tra đúng bundle, calibration/CAR/utility, data provenance và **16 development frozen problems** lấy theo cùng label-blind policy. FP64 reference, finite differences, literal gradient/Hessian tolerances và negative-gap criteria giữ nguyên. Những reference residual chưa qualified được giữ và ghi trong request để review, như protocol gốc. Chưa có official test inference ở bước prepare.

```bash
python tools/meme_run_test.py config/meme_run_test_prepare.yaml
```

Đọc request được tạo tại:

```text
/workspace/DIVERGE/outputs/experiments/hateful_memes/diverge_v2/hateful_memes_pr_external_15_v1/early_test_PR_seed7_v1/request.json
```

Sau khi chấp nhận đúng phạm vi một model, clean `test_unseen`, threshold đã khóa trên development:

```bash
sed -i 's/accept: false/accept: true/' outputs/experiments/hateful_memes/diverge_v2/hateful_memes_pr_external_15_v1/early_test_PR_seed7_v1/approve.yaml

python tools/meme_run_test.py outputs/experiments/hateful_memes/diverge_v2/hateful_memes_pr_external_15_v1/early_test_PR_seed7_v1/approve.yaml

python tools/meme_run_test.py config/meme_run_test_evaluate.yaml
```

Đánh giá **2.000 mẫu test_unseen, clean**, in sklearn classification report, AUROC/Macro-F1/Accuracy, và so adapted/base readout trên cùng PR checkpoint, cùng threshold. Không chạy các model còn lại, `test_seen` hoặc stress trong sidecar. Marker test access được ghi trước khi dựng test loader; lỗi hoặc resume vẫn giữ lịch sử đã mở test.

Nếu dùng kết quả test này để đổi recipe/chọn cấu hình/dừng nghiên cứu theo điểm test, cần ghi Hateful là exploratory cho quyết định đó; không gọi lại cùng test là dữ liệu độc lập cho recipe mới. Recipe và gate đầy đủ của registry hiện tại vẫn giữ nguyên; early approval không cấp quyền full-cohort evaluation.

## 4. Kết quả và resume training

```text
/workspace/DIVERGE/outputs/experiments/hateful_memes/diverge_v2/hateful_memes_pr_external_15_v1/early_test_PR_seed7_v1/evaluation/summary.json
/workspace/DIVERGE/outputs/experiments/hateful_memes/diverge_v2/hateful_memes_pr_external_15_v1/early_test_PR_seed7_v1/evaluation/predictions.csv
```

Sau khi xem diagnostic, tiếp tục đúng registry cũ bằng:

```bash
python tools/diverge_meme.py config/diverge_meme_jobs/hateful_memes/run_training.yaml
```

Run PR seed 7 đã hoàn tất được verify và bỏ qua. Run dở tiếp tục theo epoch checkpoint hiện có. Sidecar không xóa model bundle và không sửa bất kỳ run completion hay approval của controller gốc. Khi export toàn bộ kết quả sau này, thư mục early-test nằm trong inventory để lịch sử exposure không bị mất.

## 5. Local evidence

```bash
python tools/verify_meme_run_test_local.py config/meme_run_test_local.yaml
```

Chỉ hai synthetic tensor pairs, batch 2, hai tiny FP64 references, **0 optimizer steps**, không dữ liệu thật hoặc pretrained weights. Evidence nằm tại `docs/verification/meme_run_test_local.json`; kiểm tra source cohort hiện tại vẫn trùng nguyên trạng bản đã khóa. Test thật và numerical panel 16 mẫu vẫn phải chạy trên Vast.
