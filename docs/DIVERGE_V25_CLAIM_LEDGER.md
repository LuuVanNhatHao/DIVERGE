# V2.5 claim ledger

Trạng thái lúc handoff: **LOCAL_IMPLEMENTATION_READY** theo local test receipt; **REMOTE_EXPERIMENT_VERIFIED chưa có**. Bảng này không chứa kết quả V2.5 thật. Báo cáo remote sẽ xuất effect, CI, p, qualification và reasons cho từng contrast.

| Claim | Contrast / bằng chứng cần | Trạng thái trước remote |
| --- | --- | --- |
| Recipient preference thay đổi theo shift sau controls | C1/C2, strength/degradation và dose support, hai trained-recipient policies | Pending |
| PR objective có giá trị vượt affine tại controlled output dose | C3, cùng PR snapshot/base | Pending |
| PR optimization vượt strong feed-forward correction trong thiết kế đã khóa | C4 và common-head fit provenance; native pipeline controls riêng | Pending |
| Geometry readout có ích trên evidence-trained state | C5; valid trained plug-in, matched fitting role/budget | Pending |
| Learned utility có lợi vượt fixed transfer tại comparable dose | C6; donor-only interventions hỗ trợ | Pending |
| Higher task rank tạo predictive superiority | Rank alone không đủ; cần các contrast predictive tương ứng | Không được mặc định |
| Evidence bị causal double-counting | Margin regression không đủ chứng minh | Không được mặc định |
| V2.5 được confirm độc lập hoặc Phase C đã mở | Untouched data, verified provenance, powered design và consent riêng | Chưa được cấp quyền |

Nếu một contrast thiếu matching, strength support, reference qualification hoặc complete seed coverage, giữ `inconclusive`/`not-testable` với lý do; không tự đổi thành supported hoặc equivalent. Không dùng historical B8/D8 score thuận lợi để thay final cohort bất lợi. Giữ các kết quả V2 và meme diagnostic đã quan sát trong evidence ledger riêng.
