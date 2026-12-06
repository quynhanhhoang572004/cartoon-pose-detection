# Nhật ký thay đổi phương pháp

Ghi lại các thay đổi ở mức **phương pháp** (không phải sửa lặt vặt): đổi cái gì,
vì sao, ở đâu, kiểm chứng ra sao. Mỗi mục đủ để viết thẳng vào báo cáo.

Thí nghiệm cần chạy nằm ở [EXPERIMENTS.md](EXPERIMENTS.md). File này trả lời
"đã đổi gì trong model", file kia trả lời "cần đo gì".

---

## 2026-12-06 · Set-aware shot attention (`keypoint_agg='attn_set'`)

### Vấn đề

Bộ lọc pseudo-label trong `generate_pseudo.py` chạy trên một nguyên lý:

> Chạy lại cùng một query với **N tập support con khác nhau**. Keypoint nào mà
> mọi tập con đều đặt vào cùng một chỗ thì đáng tin; chỗ nào chúng bất đồng thì
> vứt.

Nhưng bộ gộp shot **bên trong model** lại không dùng nguyên lý đó. Code cũ
(`keypoint_agg='attn'`) chấm điểm từng shot một cách cô lập:

```python
score = self.shot_attn(emb).squeeze(-1)      # shot_attn = Linear(C, 1)
```

`shot_attn` chỉ nhìn thấy embedding của **một** shot tại một thời điểm. Nó học
được "feature trông thế này thì đáng tin", nhưng **không thể** biết rằng một
shot đang bất đồng với K−1 shot còn lại. Mà loại bỏ outlier chính là việc cần
làm khi 1 trong 5 frame support bị che mất keypoint.

Hệ quả cho bài báo: bốn đóng góp không chia sẻ nguyên lý nào, đọc thành một
danh sách mẹo vặt rời rạc.

### Thay đổi

Thêm chế độ `keypoint_agg='attn_set'`. Bộ chấm điểm được cho xem thêm **độ lệch
của shot so với các shot khác**:

```python
mu = (emb * w).sum(0, keepdim=True) / w.sum(0, keepdim=True).clamp(min=1.0)
score = self.shot_attn(torch.cat([emb, emb - mu], dim=-1)).squeeze(-1)
```

`shot_attn` đổi từ `Linear(C, 1)` thành `Linear(2C, 1)` — thêm **768 tham số**.

Một chi tiết quan trọng: `mu` là trung bình **chỉ trên các shot nhìn thấy
keypoint đó**. Nếu dùng mean thường, một shot bị che (embedding vô nghĩa) sẽ
kéo lệch mốc tham chiếu, khiến mọi shot còn lại trông như kẻ lạc đàn — hỏng
đúng thứ đang cố sửa.

Vẫn zero-init, nên lúc khởi tạo output bằng đúng masked mean, y hệt `attn`.
Nghĩa là A/B so với `attn` là sạch: hai nhánh xuất phát từ cùng một điểm.

Chế độ `attn` cũ **giữ nguyên**, nên ablation đã chạy vẫn tái lập được.

### Vì sao điều này đáng kể hơn con số

Sau thay đổi, bộ gộp shot và bộ lọc pseudo-label **thực thi cùng một nguyên
lý**, ở hai tầng khác nhau. Method section đổi từ danh sách bốn mẹo thành một
luận điểm:

> *Support-set redundancy is a confidence signal. We exploit it inside the
> model (shot aggregation) and outside it (pseudo-label filtering).*

Đó là khác biệt giữa một luận điểm và một danh sách.

### Vị trí trong code

| | |
|---|---|
| `PoseAnything_ours/models/models/keypoint_heads/head.py` | khai báo chế độ, lớp `shot_attn`, zero-init, toán tử `_aggregate_shots` |
| `PoseAnything_ours/configs/cartoon/train_merged_attnset.py` | ablation: attn_set, không SupCon |
| `PoseAnything_ours/configs/cartoon/train_merged_attnset_supcon.py` | phương pháp đầy đủ: attn_set + SupCon |
| `PoseAnything_ours/configs/cartoon/graph_agg.py` | cập nhật chú thích đầu file |

### Kiểm chứng

Test rút thẳng hàm `_aggregate_shots` ra khỏi `head.py` bằng AST (không cần cài
mmpose), nên nó kiểm tra **đúng code đang chạy**, không phải bản chép:

```
1. zero-init == masked mean      max|diff| = 2.38e-07
2. finite output                 True          (keypoint vô hình ở mọi shot)
3. permutation invariant         max|diff| = 1.79e-07
4. attn      shot-0 SCORE dịch 0.0000  khi shot 1 thành outlier
4. attn_set  shot-0 SCORE dịch 1.2867  khi shot 1 thành outlier
5. nhánh 'mean' và nhánh K==1 vẫn chạy
```

Dòng 4 là bằng chứng cho toàn bộ luận điểm.

**Bẫy khi viết test:** phải so **điểm thô trước softmax**, không so trọng số sau
softmax. Softmax ghép chung mọi shot qua mẫu số, nên khi shot 1 đổi thì trọng số
của shot 0 ở `attn` cũng dịch (đo được 0.0496) — đó là chuẩn hoá lại, không phải
nhận biết. Lần đầu viết test mình đo nhầm chỗ này và kết luận sai.

### Bẫy khi chạy

Checkpoint huấn luyện bằng `attn` **không load được** vào `attn_set`:
`shot_attn.weight` đổi từ `[1, 768]` sang `[1, 1536]`. Phải xuất phát từ cùng
backbone pretrained như các ô ablation khác, không phải từ checkpoint `attn`.

### Chưa trả lời

Chưa biết `attn_set` có cải thiện hay không — chưa train. Xem **E6b** trong
`EXPERIMENTS.md`. Nếu không cải thiện thì báo cáo đúng như vậy và giữ `attn`;
luận điểm hợp nhất chỉ đáng nêu khi số liệu đỡ được nó.

---

## 2026-12-06 · Hai lỗi trong `generate_pseudo.py`

### Lỗi 1 — `run_eval` crash

`pseudo_for_frame` từng được đổi để trả về **3** giá trị thay vì 2 (thêm
`spread`, dùng tính `pseudo_score`). Có **3 chỗ gọi**, chỉ 2 chỗ được cập nhật.
Chỗ bị sót nằm trong `run_eval`:

```python
pts, visible = pseudo_for_frame(...)      # ValueError: too many values to unpack
```

`run_eval` chính là chế độ `--eval` — chế độ đo **chất lượng pseudo-label** so
với nhãn tay, tức nơi sinh ra con số **0.874 PCK@0.05 trên phần giữ lại**.
Đang crash, chưa đo lại được.

Sửa: nhận 3 giá trị, bỏ `spread` vì `run_eval` không xếp hạng frame.

*Tìm ra bằng đối chiếu các chỗ gọi hàm, chưa chạy lại trên GPU để xác nhận.*

### Lỗi 2 — bộ lọc vô hiệu trong im lặng

Default là `--shots 5`. Support pool của Goofy đúng **5 frame**.
`rng.sample(pool, 5)` từ pool 5 phần tử trả về **đúng 5 frame đó, chỉ khác thứ
tự**. Phép gộp shot thì bất biến với hoán vị → cả N subset cho dự đoán y hệt →
`spread = 0` ở mọi keypoint → **giữ lại toàn bộ**, và báo coverage 100% như thể
đó là tin vui.

Kết quả đã chạy **không bị ảnh hưởng**: `train_pseudo.sh` ghi đè `--shots 3`,
cho `C(5,3) = 10` subset khác nhau. Nhưng ai chạy script trực tiếp theo default
sẽ dính.

Sửa: thêm guard, dừng hẳn kèm hướng dẫn khi `shots >= len(pool)` và
`n_subsets > 1`.

---

## 2026-12-06 · Ghi nhận: Mickey và Minnie là nhân vật unseen

Không phải thay đổi code, nhưng là điều cần nhớ khi lập bảng kết quả.

`train_merged.py` đặt `VALID_CLASS_IDS = [1, 2, 3, 4, 5]` — category 6 bị **cố ý
loại khỏi training** vì khi đó Mickey và Minnie còn lẫn trong cùng một category.

Sau khi tách (mickey=6, minnie=8), **cả hai đều là held-out thật sự**, cùng tư
cách với Goofy=7. Nghĩa là có thể dùng ngay làm nhân vật unseen thứ hai và thứ
ba cho bảng chính, **không cần** frame chưa nhãn — chỉ cần protocol 5-shot:
base và base+TTA.

Phần self-training thì chưa chạy được:

| | Goofy | Mickey | Minnie |
|---|---|---|---|
| ảnh có nhãn | 39 | 59 | 43 |
| frame chưa nhãn | 614 | 91 | *(chung 91)* |

91 frame, sau lọc còn khoảng 20 — quá ít. Thêm nữa **33 frame chứa cả hai nhân
vật**, mà pipeline pseudo-label giả định mỗi frame một nhân vật. Hai việc này là
nội dung E0.
