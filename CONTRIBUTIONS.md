# Đóng góp

Bản ghi các đóng góp của đề tài, kèm **mức độ mới** và **bằng chứng hiện có**.
Phân tầng thật, không gộp chung — vì khi viết bài, một đóng góp được nâng quá
tầm sẽ bị reviewer bắt trước khi mình kịp tự nhận.

Ba mức dùng xuyên suốt:

| mức | nghĩa |
|---|---|
| **MỚI** | cơ chế chưa có trong tài liệu, hoặc chỉ tồn tại được trong CAPE |
| **VẬN DỤNG** | kỹ thuật đã có, mang sang bài toán mới và hiệu chỉnh cho nó |
| **PHÁT HIỆN** | không phải cơ chế, mà là một kết quả thực nghiệm ngược trực giác |

Trạng thái: ✅ đã đo · ⏳ đã cài, chưa đo · ⬜ chưa làm

---

## 1 · Bài toán và bộ dữ liệu — MỚI ✅

Few-shot **Category-Agnostic Pose Estimation cho nhân vật hoạt hình nhân hoá**,
với một bộ khung 21 keypoint dùng chung (`character_with_ears`) cho mọi nhân
vật, gồm cả tai và đuôi.

Chưa có ai làm. MP-100 — benchmark chuẩn của CAPE — toàn động vật và đồ vật
thật. Nhân vật hoạt hình vi phạm gần hết giả định của pose estimation: tỉ lệ cơ
thể phi giải phẫu, biến dạng squash-and-stretch, đầu to bất thường, phong cách
vẽ đổi theo từng studio.

Kèm theo là một pipeline dữ liệu hoàn chỉnh: `yt-dlp` → `ffmpeg` → lọc mờ/trùng
→ lọc nhân vật bằng CLIP → CVAT → YOLO → COCO → merge. Tám nhân vật.

**Ở journal ứng dụng, đây là đóng góp, không phải phần phụ.** Một bài toán mới
có dữ liệu thật và pipeline chạy được chính là thứ ESWA/KBS tính điểm.

---

## 2 · Bộ lọc đồng thuận support-ensemble — MỚI ✅

Đóng góp **mới nhất về mặt cơ chế** trong cả đề tài.

Self-training thông thường lọc pseudo-label bằng **softmax confidence**. Cách
đó có một điểm yếu đã biết: mạng tự tin một cách sai lầm, và sai lầm đó được
khuếch đại qua từng vòng (confirmation bias).

Đề tài không làm vậy. Với mỗi frame chưa nhãn, chạy lại model **N lần với N tập
support con khác nhau** bốc từ 5 ảnh support, rồi **chỉ giữ keypoint nào mà mọi
tập con đều đặt vào cùng một chỗ**.

> **Vì sao mẹo này chỉ tồn tại được trong CAPE:** chỉ CAPE mới có support set để
> mà resample. Một classifier thường không có gì để bốc lại. Cơ chế này gắn
> chặt với cấu trúc bài toán — đúng kiểu đóng góp mà reviewer applied chấp nhận.

**Bằng chứng:** 0.874 PCK@0.05 trên phần nhãn được giữ lại — nhãn máy gần bằng
nhãn tay.

> ⚠️ Con số này đo trước khi `run_eval` dính lỗi unpack. Lỗi đã sửa
> (`22b1896`) nhưng **chưa chạy lại trên GPU**. Phải đo lại trước khi đưa vào
> bài.

---

## 3 · Phát hiện: self-training **thay thế** test-time adaptation — PHÁT HIỆN ✅

Đây là kết quả mạnh nhất, và cũng là thứ dễ bị chính mình coi nhẹ nhất.

Trực giác nói hai kỹ thuật thích nghi sẽ **cộng dồn**. Số liệu nói ngược lại.

| | PCK@0.05 | @0.1 | @0.2 | EPE |
|---|---|---|---|---|
| base | 0.435 | 0.677 | 0.861 | 32.01 |
| base + TTA | 0.520 | 0.758 | 0.933 | 24.01 |
| self-train r1 | 0.610 | 0.803 | 0.955 | 20.74 |
| r1 + TTA | 0.592 | 0.852 | 0.969 | 18.55 |
| **self-train r2** | **0.619** | **0.865** | **0.969** | **18.12** |
| r2 + TTA | 0.587 | 0.821 | 0.955 | 19.87 |

Đóng góp của TTA đi **đơn điệu về phía âm**: +0.085 trên base → lẫn lộn ở r1 →
âm trên cả bốn chỉ số ở r2.

Tổng mức tăng của self-training: **+0.184 PCK@0.05**.

**Cách phát biểu trong bài:** *self-training supersedes test-time adaptation;
they do not compose.* Nhiều bài được nhận chỉ nhờ một phát hiện ngược trực giác
có ablation sạch.

> ⚠️ **Confound chưa khử.** r2 vừa có thêm kiến thức Goofy vừa có thêm epoch —
> hai thứ đang dính chặt. Thí nghiệm quyết định: train 20 epoch **không có**
> pseudo-label Goofy rồi test TTA. Đó là E2b. Reviewer sẽ hỏi đúng câu này.

---

## 4 · Gộp shot nhận biết tập hợp — MỚI ⏳

PoseAnything gốc gộp K ảnh support bằng **trung bình cộng**. Nếu một trong 5
ảnh bị che mất keypoint, vector rác đó vẫn được tính ngang hàng.

Đề tài đi qua hai bước:

**`attn`** — chấm điểm học được cho từng shot, shot vô hình bị mask trước
softmax. ✅ đã đo.

**`attn_set`** — nhận ra rằng `attn` chấm điểm **từng shot cô lập**, nên nó
không thể biết shot nào đang bất đồng với K−1 shot còn lại. Cho bộ chấm điểm
xem thêm độ lệch của shot so với trung bình trên các shot nhìn thấy. ⏳ chưa đo.

> **Đây là chỗ bài báo có luận điểm thay vì có danh sách.** Sau `attn_set`, bộ
> gộp shot và bộ lọc pseudo-label **thực thi cùng một nguyên lý**, ở hai tầng:
>
> *Support-set redundancy is a confidence signal. We exploit it inside the
> model (shot aggregation) and outside it (pseudo-label filtering).*

Giá: `Linear(C,1)` → `Linear(2C,1)`, **+768 tham số**. Zero-init nên khởi đầu
bằng đúng masked mean.

Nếu đo xong mà **không** cải thiện: báo cáo đúng như vậy, giữ `attn`, bỏ luận
điểm hợp nhất. Một ô âm vẫn thuộc về bảng.

---

## 5 · SupCon trên định danh keypoint — VẬN DỤNG ✅

SupCon (Khosla, NeurIPS 2020) là kỹ thuật có sẵn. Cái mới là **chọn nhãn**:
dùng **chỉ số keypoint (0–20)** làm nhãn lớp, hợp lệ vì mọi nhân vật dùng chung
một bộ khung.

Hiệu quả: kéo "mũi của Tom" lại gần "mũi của Jerry", đẩy "mũi" xa "tai". Model
buộc phải học **khái niệm mũi nói chung**, không phải mũi của từng nhân vật —
đúng thứ cần khi gặp nhân vật chưa từng thấy.

---

### Bảng ablation (source split, 1 seed)

| | AUC | EPE | PCK@0.05 | @0.1 | @0.2 | mPCK |
|---|---|---|---|---|---|---|
| mean (baseline) | 0.9216 | 36.25 | 0.7198 | 0.8944 | 0.9651 | 0.9010 |
| attn | 0.9246 | 33.46 | 0.7454 | 0.9104 | 0.9700 | 0.9111 |
| attn + SupCon | 0.9265 | 30.99 | **0.7658** | 0.9088 | 0.9713 | **0.9165** |

EPE là tín hiệu sạch nhất: **36.25 → 33.46 → 30.99**, giảm 14.5%, đơn điệu.
Chỗ gợn duy nhất là PCK@0.1, SupCon thấp hơn `attn` 0.0016 — nhiễu ở một seed.

Còn thiếu ô **mean + SupCon** để bảng thành 2×2 đầy đủ, và hai ô `attn_set`.

> ⚠️ Bảng này đo trên **nhân vật nguồn**, khác loại bằng chứng với bảng Goofy
> (nhân vật held-out). Phải ghi rõ trong bài; gộp hai loại lại là mời reviewer
> phát hiện trước mình.

---

## 6 · Test-time adapter — VẬN DỤNG ✅, đề nghị **hạ xuống baseline**

TENT (ICLR 2021) chỉ cập nhật các hệ số affine của normalisation. Đề tài vận
dụng sang CAPE và tận dụng một điểm riêng của giao thức: **support set vốn đã
có nhãn tại thời điểm test**, nên fit được bằng leave-one-shot-out mà không cần
nhãn của query.

**48.7k / 58.7M = 0.08% tham số.**

**Đề nghị:** hạ nó từ "đóng góp" xuống "baseline so sánh".

Lý do: số liệu ở mục 3 cho thấy TTA **hại** sau khi self-train. Một bài khoe 4
đóng góp mà một cái tự chứng minh là không hiệu quả thì đọc như lúng túng. Một
bài khoe 3 và **so sánh với** TENT-style TTA thì đọc như tự tin. Đổi cách kể,
không tốn thêm thí nghiệm nào — đã chạy rồi.

---

## 7 · Công cụ và khả năng tái lập — VẬN DỤNG ✅

Không phải đóng góp khoa học, nhưng là thứ quyết định bài có tái lập được không.

- `train_pseudo.sh` — chạy nhiều vòng self-training, tham số hoá theo nhân vật,
  có `CURRICULUM` (mỗi vòng chỉ nhận phần frame rõ nhất rồi mở rộng dần) và
  `TEACHER_ADAPTER` (A/B xem thầy có nên được adapt không)
- `merge_coco.py --rank-by` — giữ pseudo-label **điểm cao nhất** thay vì bốc
  ngẫu nhiên. Sửa một lỗi thật: lần chạy `balanced` của Goofy sinh 490 nhãn rồi
  vứt 340 cái bằng tung đồng xu, và `random.shuffle` có thể vứt luôn 5 ảnh
  support gán tay
- `tools/split_category.py` — tách một category COCO thành nhiều, bằng mắt, hai
  pass. Khớp theo `(file_name, trọng tâm keypoint)` chứ không theo annotation id
- `generate_pseudo.py` — guard chặn trường hợp bộ lọc vô hiệu trong im lặng

---

## Trạng thái bằng chứng — đọc phần này trước khi gửi bài

Điểm yếu của đề tài **không phải ít đóng góp**, mà là **bằng chứng hẹp**:

| vấn đề | hiện tại | cần |
|---|---|---|
| số nhân vật unseen | **1** (Goofy) | ≥ 3 |
| số seed | **1** | 10, báo mean ± std |
| confound TTA | chưa khử | E2b |
| ô ablation | 3/6 | 6/6 |

**Tin tốt:** `train_merged.py` để category 6 ngoài `VALID_CLASS_IDS`, nên
**Mickey và Minnie là nhân vật held-out thật sự**. Sau khi tách, dùng được ngay
làm unseen thứ hai và thứ ba cho bảng base/TTA — **không cần** cào thêm frame.

Phần self-training cho Mickey/Minnie thì chưa: chỉ có 91 frame chưa nhãn so với
614 của Goofy, và 33 frame chứa cả hai nhân vật.

---

## Đề nghị khung kể cho bài

Đừng cố thêm đóng góp thứ năm. Dồn vào **hai trụ**:

1. **Bộ lọc đồng thuận support-ensemble** — cơ chế mới, chỉ CAPE làm được
2. **Self-training thay thế TTA** — phát hiện ngược trực giác, có ablation

Hạ `attn` / SupCon / adapter xuống thành *"thành phần đã hiệu chỉnh"*, rồi dồn
toàn bộ sức còn lại vào E1 (Mickey + Minnie), E3 (10 seed), E2b (khử confound).

Làm xong ba cái đó, bài từ **một case study** thành **một phát hiện**. Đóng góp
không đổi — **độ tin cậy** đổi.
