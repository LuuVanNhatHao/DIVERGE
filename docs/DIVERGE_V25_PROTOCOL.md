# V2.5 — Mechanistic Identification and Controlled Validation

Implementation specification cho cohort mới trong `config/v25/study.yaml`. Historical V2 kernels, recipes, cohorts và scientific failures giữ nguyên. Source mới: `src/diverge_v25`; CLI: `python tools/diverge_v25.py <job>.yaml`.

## Thiết kế training

Hai dataset Mirage/MM-Health, mười paired seeds, sáu joint policies: PR vision, PR text, AFFINE vision, EVIDENCE_ONLY, SCALAR và GATE. Mỗi dataset/seed có một warm-up base/evidence chung, chọn theo PR như evidence-stage selection của J1. Sáu branches nhận đúng cùng encoder, projectors, geometry, local heads, calibration và auxiliary optimizer/RNG handoff. Child recipe buffer và control head initialization được giữ đúng loại; không sửa checkpoint guard để nhận variant sai.

Đây là paired common-warmup/joint-policy experiment. Nó kiểm soát initialization/history nhưng không được gọi là tái tạo các independently selected V2 warm-ups. Joint schedule, losses, auxiliary fitting, threshold selection và numerical kernels V2 giữ nguyên. Recipe-specific original native results vẫn thuộc cohort lịch sử riêng.

## Data roles và access

Group-aware official-train roles giữ fit, reliability_fit và calibration A/B; development được chia thành model selection, policy selection và validation audit. Không dùng audit để fit heads, calibrators, thresholds, severity hoặc alpha. Official splits không bị chuyển vai trò. Health membership amendment dùng exact reported cross-split witnesses với priority test > validation > train, cần researcher review và fresh audit; test membership/order không đổi. Mirage material overlap bị chặn để review.

Image/text/source signatures được xác minh trước training. Controlled text attention occlusion giữ special/boundary tokens, cue lexicon, capitalized/numeric spans; image views dùng Gaussian blur. Researcher review training-only previews trước training consent. Label-preservation là assumption của observation-degradation experiment, không phải proof semantic preservation. Không đánh đồng controlled perturbations với natural OOD.

Mirage/Health test đã được xem, nên hypotheses mới là retrospective. Source/roster/input-bound conditional access consent có trước streaming execution; actual completion/parity/auxiliary/policy/numerical receipts được kiểm tra và ghi trước từng seed test forward. Không có Phase C authorization.

## Sáu primary contrasts

| ID | Dataset | Endpoint và controls |
| --- | --- | --- |
| C1 | Mirage | Recipient × shift interaction D, MF1 trung bình bốn OOD domains; trung bình hai trained-recipient policies trong mỗi seed; strength và output-dose controlled |
| C2 | Health | Interaction như C1 trên test Health |
| C3 | Mirage | PR − affine, ECR tại operating points chọn trên policy selection cho preservation target 98,00%; common PR snapshot/base/threshold, output-dose distribution control |
| C4 | Mirage | PR − common-snapshot scalar/gate control được chọn trên policy selection theo cùng constraint; ECR |
| C5 | Health | Geometry plug-in E/G − evidence E/E, MF1; cùng E-trained state, mọi required module được trained/qualified, threshold fitting riêng cùng policy-selection budget |
| C6 | Mirage | Native utility − fixed transfer, ECR với preservation/dose controls như C3 |

C1/C2: D = [M(v,Sv)−M(t,Sv)]−[M(v,St)−M(t,St)]. Principal severity pair chọn theo local unimodal-head degradation, không theo recipient score. Có condition strength crossover/gap controls cho cả PR và PR_TEXT. Native recipient diagnostics luôn được lưu; primary matched interaction cần toàn bộ matching/strength support của mười seed. Both-recipient readout là sensitivity ngoài native recipient policies, không phải một policy both được train mới.

C3/C4/C6: ECR pooled trên base-error set của bốn OOD splits trong mỗi seed; không gọi đó là MF1 decomposition. So sánh hai bên phải có cùng input IDs/views/labels và base logits. Alpha fit trong [0,1] trên selection, khóa trước audit/test. Các bracket tìm nghiệm cục bộ không giả định dose hay performance đơn điệu toàn cục. Không extrapolate ngoài observed grid/support.

Preservation targets 95,00% và 99,00%, K sweeps 0/1/5/10/20/50/100, amplitudes tại K10/K20 và các donor interventions là secondary diagnostics. Held-out ECR và actual preservation được báo cùng nhau; selection target không bảo đảm held-out preservation chạm target. Không chọn lại alpha theo test labels hoặc nối đường cong test thành một learned policy.

Output-dose matching dùng centered-logit norm mean và quantiles 10/25/50/75/90, cùng tolerance 10,00% và floor 1e−8, cần overlap dương của central quantile support. Nó không thay thế strict latent matching của cohorts cũ, không phải per-example signed-margin matching. Weight L2 được version riêng khỏi legacy weight MAE. Scalar/evidence latent displacement là NA.

Legacy anchor displacement dùng đúng unscaled coefficient `q × delta` per modality của V2. Norm anchor-logit `j × delta` có temperature scaling được lưu riêng, không đổi tên hoặc dùng thay legacy anchor units. `delta_anchor_l2` tổng hợp hai modality từ các legacy norms; các per-modality legacy values vẫn có trong raw exports.

Recipient interaction dùng chung mean-dose budget cho cả bốn recipient × selected-shift cells trong mỗi trained snapshot và kiểm tra cross-shift distribution support. Operating points đã tìm được vẫn được đánh giá nếu qualification fail, gắn nhãn attempted/unqualified; chúng không đi vào qualified primary inference. Không xóa kết quả thất bại khỏi báo cáo.

Common-snapshot scalar/gate heads dùng cùng full-information features, native PR encoder/state đóng băng, chỉ fit role labels, giữ class-weight policy, batch 32 và sáu epoch budget. Best head được chọn trên model-selection development; policy selection chỉ chọn operating points/calibration và strongest control sau đó. Chúng là additional head fitting, không phải inference-only controls hoặc exact capacity match. Các independently joint-trained SCALAR/GATE/AFFINE/EVIDENCE branches cung cấp pipeline comparisons riêng, không gộp với common-snapshot effects. EVIDENCE_ONLY giữ prototype-derived features và geometry base losses; tên này chỉ final evidence readout, không phải xóa toàn bộ geometry representation.

## Donor/readout diagnostics

Uniform donor message chỉ thay outgoing donor distribution; recipient evidence và base logits giữ nguyên. Shuffle-fixed-gate giữ native gate; shuffle-recomputed-gate thay donor context và tính lại gate. Cả hai dùng full-panel deterministic derangements, không self-pair hoặc test labels. Khi transfer/coupling off, donor-only change không được đổi recipient output.

Calibrated-evidence, geometry và base readouts có raw và policy-selection calibrated NLL/AUROC/Brier/ECE/MF1, common threshold và own-threshold sensitivity. Positive temperature+bias không đổi ranking AUROC. Margin association fits chỉ là descriptive, không chứng minh causal double-counting. Four-cell training/readout table là adapted common-warmup design, không ghép các panels của cohort cũ.

## Numerical và thống kê

Mỗi seed: 16 hash-selected development cases × 11 declared geometry policies = 176 references. Dùng original FP64 solver, literal finite-difference/autograd gradient/Hessian, original residual/box/objective-gap tolerances. Task-spectrum audit dùng FP64 task-only Hessian per recipient/free subspace, không clip rank và không cộng proximal để suy diễn task rank. Rank > 1 không chứng minh predictive necessity ở binary output.

Derivative/gap/rank failures chặn test forward. Unqualified residual references được giữ theo gate policy hiện hữu; chúng chặn strict verification claims. Matching failure làm contrast inconclusive; không drop seed hoặc nới criterion.

Exact two-sided sign-flip và Holm giữ đủ sáu hypotheses, missing/unqualified contrast nhận p=1 trong multiplicity accounting, không thế bằng contrast thuận lợi. Đơn vị training randomness là seed; các recipient policies/views không tạo thêm independent seeds. Shared source/content group resampling qua mọi seed/view và hierarchical seed resampling cung cấp hai loại CI. Observed content groups không chứng minh exhaustive source coverage hoặc generalization tới mọi unseen domain.

SESOI: 1,00 điểm % MF1 và 2,00 điểm % ECR theo contrast. Target planning power 80,00% được giữ. Power sensitivity không giả empirical variance hoặc hứa mười seed đủ power; nó không mở independent confirmation. Không tăng seed tự động hoặc optional stopping theo p-value.

## Retention và completion

Best/last chỉ xóa sau inference bundle, canonical reload parity và completion. Warm-up và auxiliary fork giữ tới khi mọi branch xong. Controls hết dependency chỉ được retire sau per-seed report, raw outputs, references và results-only ZIP read-back. PR bundles và common heads giữ cho replay; global statistics chỉ phụ thuộc raw outputs đã khóa. Retirement intent hỗ trợ crash recovery. Không xóa data/artifacts lịch sử để chạy pipeline.

Completion, strict verification và hypothesis support là các trạng thái riêng. Negative qualified results là kết quả hợp lệ; unqualified contrast vẫn chưa support claim. V2.5 kết thúc khi toàn bộ contrasts đã đăng ký có kết luận và limitations, không tự khởi động V3 hoặc một search vòng tiếp.

Runbook: [DIVERGE_V25_RUNBOOK.md](DIVERGE_V25_RUNBOOK.md). Local evidence: [verification/v25_local.json](verification/v25_local.json).
