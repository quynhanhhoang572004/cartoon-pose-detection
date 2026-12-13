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

---

## 2026-12-06 · Chốt vị trí của TTA trong pipeline

Không phải thay đổi code — là một kết luận về cách bố trí, rút ra từ bảng Goofy.
Ghi lại vì nó quyết định phương pháp được kể như thế nào trong bài.

### Kết luận

**TTA là công cụ thu hẹp khoảng cách miền. Còn khoảng cách thì dùng, hết
khoảng cách thì thôi.**

Biến số quyết định **không phải** "vòng thứ mấy", mà là **model đã biết nhân
vật đó đến đâu**. Hai quan sát độc lập cùng chỉ về kết luận này:

- TTA trên nhân vật model **đã học** (Tom, Jerry, Bugs...) cho mức tăng **~0**
- TTA trên Goofy ở round 0 cho **+0.085**, ở round 2 cho **âm trên cả bốn chỉ số**

Khoảng cách lớn thì TTA cứu được. Khoảng cách đã bị self-training lấp thì 20
bước gradient trên đúng 5 ảnh chỉ còn là overfit vào 5 frame đó.

### TTA tính theo TỪNG NHÂN VẬT, không theo cả mô hình

Cách hiểu "TTA chỉ dùng được lần đầu" là **sai**. Thêm một nhân vật mới chưa
self-train thì TTA lại hữu ích, y như Goofy round 0.

### Quy tắc quyết định

```
Nhân vật này có nhiều frame CHƯA NHÃN không?
├─ Có    → self-train. Không TTA ở cuối.
└─ Không → TTA. Đó là tất cả những gì có.
```

Mickey/Minnie đang ở nhánh dưới: 91 frame chưa nhãn, không đủ self-train. Với
hai nhân vật này **TTA vẫn là công cụ đúng** — và chạy chúng cũng là một lần
kiểm chứng lại quy tắc trên ở nhân vật khác Goofy.

### TTA vẫn nằm trong pipeline, ở ba chỗ

Đây là chỗ dễ hiểu nhầm thành "đã bỏ TTA". Không hề:

1. **Thầy trước khi chấm nhãn** — `TEACHER_ADAPTER=1` là mặc định trong
   `train_pseudo.sh:171`. Mỗi vòng, model được TTA **trước** khi đi gán nhãn
   614 frame. Thầy giỏi hơn → nhãn sạch hơn. Đang chạy thật, mỗi vòng.
2. **Nhánh dự phòng** cho nhân vật thiếu frame chưa nhãn (Mickey, Minnie).
3. **Baseline so sánh** trong bài.

Thứ duy nhất bị bỏ: **dán TTA vào sau khi đã self-train xong rồi mới
inference** — đúng dòng `r2 + TTA`, dòng duy nhất đi lùi trong bảng.

### Phát biểu đúng cho bài

> *Self-training supersedes test-time adaptation; they do not compose.*

**Không** phát biểu thành *"TTA chỉ dùng được một lần"* — quá rộng so với bằng
chứng. Kết luận chỉ đúng trong phạm vi **cùng một miền**. Nếu 5 ảnh support mới
đến từ phân bố khác hẳn (Goofy trong phim vẽ theo phong cách khác) thì về lý
thuyết lại xuất hiện khoảng cách mới — nhưng dữ liệu hiện tại **không** cho
thấy điều đó, nên đừng đưa vào bài.

### Hai điều chưa kiểm chứng

- **Confound.** r2 vừa có thêm kiến thức Goofy vừa có thêm epoch. Chưa loại trừ
  được khả năng TTA tệ đi chỉ vì train lâu hơn. → **E2b**
- **`TEACHER_ADAPTER` chưa bao giờ được A/B.** Mặc định bật, nhưng chưa ai đo
  xem adapt thầy có đáng công không. → **E9**

---

## 2026-12-06 · Leak: ảnh query lọt vào tập train qua `coco_train.json`

**Kết quả `measure_mickey_balanced_r1.txt` của lần chạy self-training đầu tiên
không dùng được.** Phải chạy lại sau khi đã fix. Minnie không bị (xem dưới).

### Cơ chế

`data/coco_mickey_mouse.json` là file nhãn **cũ**: 102 annotation, toàn bộ dưới
category 6 tên `mickey_mouse`, phủ **cả 69 frame** của cả Mickey và Minnie — từ
thời hai nhân vật chưa tách. Nó đã được thay bằng `coco_mickey.json` (59, cat 6)
và `coco_minnie.json` (43, cat 8), nhưng **vẫn còn nằm trong
`data/merged/coco_train.json`**.

`train_pseudo.sh` trộn `$LBL_COCO` (= `coco_train.json`) + `support.json` +
pseudo-label. Comment trong script ghi "query.json is deliberately NOT merged
in" — đúng, nhưng **không đủ**: ảnh query vẫn vào bằng đường khác, qua
`coco_train.json`, nơi chúng mang annotation cat-6 cũ.

Với Mickey, `valid_class_ids=[1,2,3,4,5,6]` → category 6 **được sample** → model
train trên đúng những ảnh sau đó dùng để đo. Dựng lại bằng data thật:
**38/38 ảnh query lọt vào tập train.**

Tệ thêm một tầng: annotation cat-6 cũ gồm cả 43 figure **Minnie** bị gán là
`mickey_mouse`. Nên Mickey còn học "Minnie cũng là Mickey". Đây đúng là lý do
`train_merged.py` đặt `VALID_CLASS_IDS = [1,2,3,4,5]`, loại cat 6 khi train base
— nhưng lý do đó không được mang theo sang self-training.

**Minnie thoát.** `valid_class_ids=[1,2,3,4,5,8]` không có 6, nên annotation
cat-6 có trong json nhưng không bao giờ được sample. Lần chạy Minnie chết vì lỗi
khác (xem dưới), không phải vì leak.

### Vì sao nó im lặng

Không có gì phía sau phát hiện được. Training chạy xong, log trông khỏe, và số
đo *cao hơn* — leak làm kết quả **đẹp ra**, nên nó không tự báo. Dấu hiệu duy
nhất là dòng `! duplicate file_name across inputs`, in ra giữa hàng trăm dòng
warning của mmcv và không nói gì về hậu quả.

### Sửa

Hai lớp, trong [merge_coco.py](merge_coco.py) và [train_pseudo.sh](train_pseudo.sh):

1. `--exclude-images query.json` — bỏ mọi ảnh mà query split nhắc tới, **từ mọi
   input**, kèm annotation của nó. Chặn theo `file_name` nên bắt được mọi đường
   vào, không phụ thuộc annotation đó thuộc category nào.
2. Sau merge, assert thẳng trên file sắp được train: giao của `file_name` giữa
   tập train và query phải rỗng, không thì dừng. Kiểm tra trên *kết quả*, không
   tin vào việc flag đã được truyền đúng.

Thêm `--exclude-category ID` để dọn gốc: `coco_train.json` nên được build lại
**không có** cat 6 cũ, vì nó đã bị thay thế. Không dùng flag này trong
`train_pseudo.sh` — nhãn support của nhân vật đích chính là category đó.

### Bài học chung, đáng ghi vào bài

Một tập holdout không được định nghĩa bằng "chúng ta không thêm nó vào", mà phải
bằng "chúng ta chủ động loại nó ra, và kiểm lại". Dữ liệu cũ bị thay thế nhưng
chưa xóa là đường leak kinh điển, và nó luôn làm số đẹp hơn.

---

## 2026-12-06 · `merge_coco.py` crash vì alias tên nhân vật

`KeyError: 'mickey'` tại bước merge của Minnie.

`CANONICAL` map **cả hai** `"mickey_mouse"` và `"mickey"` về id 6. Hàm
`merge()` khi đó dùng *tên* làm khóa ở hai chỗ mà hai chỗ chọn alias khác nhau:

- trước khi cap: `per_cat[name]` dùng tên **trong input** (`mickey_mouse`)
- sau khi cap: `per_cat = Counter(id2name_canon[...])`, mà `id2name_canon` là
  dict comprehension nghịch đảo nên với id 6 nó giữ entry **cuối** → `mickey`
- `meta_by_name` lại dùng tên trong input → không có khóa `mickey` → KeyError

Mickey chạy được chỉ vì input của nó có `coco_mickey.json` khai category 6 tên
`mickey`. Minnie không có file nào khai cat 6 là `mickey`, nên crash.

**Sửa: khóa mọi thứ bằng canonical ID, không bao giờ bằng tên.** Tên là alias;
id là thứ dataset thật sự dùng.

Đường đi không cap cũng sai theo cùng nguyên nhân, chỉ là không crash: nó phát
ra **hai** category cùng id 6 (`mickey_mouse` và `mickey`) trong json output.

---

## 2026-12-06 · TTA replicate trên Mickey và Minnie, và độ lợi tỉ lệ với khoảng cách miền

Chạy `kaggle/eval_characters_cell.py` trên Kaggle, 5-shot, 10 trial, checkpoint
`selftrain_r4/best_PCK_epoch_40.pth` (model chỉ train trên 5 nhân vật nguồn).
Log: `tta_mickey.txt`, `tta_minnie.txt`. Bảng đầy đủ ở
[EXPERIMENTS.md](EXPERIMENTS.md), mục E1.

### Vì sao mục này nằm trong nhật ký phương pháp

Không phải vì có thêm hai con số. Mà vì nó **trả lời một câu hỏi về bản chất của
adapter** mà trước đây chỉ có lập luận, chưa có bằng chứng: adapter đang *thích
nghi miền*, hay chỉ đang bù cho việc model train chưa đủ?

| | PCK@0.05 base | delta của TTA |
|---|---|---|
| Goofy | 0.470 | +0.072 |
| Minnie | 0.337 | +0.119 |
| Mickey | 0.291 | +0.131 |

**Đơn điệu ngược chiều, qua cả ba nhân vật**: base càng tệ (khoảng cách miền càng
lớn) thì TTA ăn càng nhiều. Cộng với nhân vật nguồn — nơi cùng adapter đó chỉ cho
~+0.001 ở @0.2 vì không còn khoảng cách nào để lấp — đây đúng là dấu hiệu của
thích nghi. Nếu adapter chỉ bù under-training thì độ lợi phải *đều* ở mọi nhân
vật, kể cả nhân vật nguồn.

Ba điểm vẫn là ba điểm. Viết thành "xu hướng nhất quán", đừng viết thành quy luật.

### Một ràng buộc mới cho cách báo cáo số

Mickey có số joint được score **dao động 4–16/21** tùy 5 ảnh support rơi vào đâu,
và điểm đi theo nó gần như tuyến tính (4 joint → 0.076 / 0.194 / 0.199; 15–16
joint → 0.414 / 0.416). Đó là lý do spread của Mickey là ±0.102 còn Minnie chỉ
±0.029 (joint của Minnie ổn định 10–18).

Hệ quả bắt buộc: **PCK@0.05 có mask không so được giữa các nhân vật.** Mọi phát
biểu so sánh chéo phải dùng **PCK@0.2** (spread ±0.068 / ±0.028), và mọi
PCK@0.05 phải in `joints/21` bên cạnh. Không phải chuyện làm đẹp — bỏ cột đó đi
là so hai đại lượng khác nhau.

### Phát hiện phụ: LOO support loss dự đoán được độ khó của episode

Ba draw tệ nhất của Mickey đúng là ba draw có LOO loss > 0.9 (0.99 → 0.194,
1.01 → 0.076, 1.05 → 0.203); draw có loss thấp nhất 0.33 cho 0.414.

Điều này đáng chú ý vì **LOO loss chỉ cần nhãn của support**, thứ người triển
khai luôn có, và **không cần nhãn query**, thứ họ không bao giờ có. Nên nó là một
đại lượng đo được tại thời điểm triển khai mà dự đoán được chất lượng.

Và nó là *cùng một tín hiệu* mà cả phương pháp đang dựa vào: khi các support shot
không dự đoán được nhau thì tập đó không mô tả nhân vật một cách đáng tin. Luận
điểm "support-set redundancy là tín hiệu confidence" xuất hiện lần thứ ba — trong
model (shot aggregation), ngoài model (lọc pseudo-label), và giờ ở mức *chọn ảnh
nào để annotate*. → **E10**

Phải loại một confound trước: LOO loss có thể chỉ là proxy cho số joint, thứ cũng
tương quan với PCK. Kiểm trên Minnie, nơi số joint gần như không đổi.

### Hai điều cần nhớ khi đọc lại

- `preflight_character.py` **dự đúng**: 8.7 cho Mickey (thực 8.1), 12.4 cho
  Minnie (thực 12.5). Công thức `sum(p_k ** shots)` dùng được để lên kế hoạch.
- Mickey và Minnie annotate trên **cùng một pool frame** (support của cả hai đều
  là `mickey_mouse_*.jpg`), và 33 frame chứa cả hai nhân vật. Ở đây vô hại vì
  không train gì, nhưng hai cột **không phải hai mẫu độc lập**, và nó thành leak
  thật khi bắt đầu self-training. → **E0**

---

## 2026-12-07 · Self-training lặp lại được trên nhân vật thứ hai

### Kết quả

Mickey (category 6), frozen split `--trials 1 --seed 0`, 1 vòng self-training:

| | base | self-trained | delta |
|---|---|---|---|
| PCK@0.05 | 0.416 | **0.556** | **+0.140** |
| PCK@0.05 + TTA | 0.492 | 0.553 | −0.003 so vối chính nó |
| PCK@0.2 | 0.819 | 0.899 | +0.080 |
| EPE (px) | 101.2 | 71.8 | −29.4 |
| LOO support loss | 0.520 | 0.372 | −0.148 |

Goofy trước đó: 0.435 → 0.583 (+0.148). **Hai nhân vật, hai pool, cùng một
hướng và cùng độ lớn.** Đóng góp chính của bài không còn là n=1.

### Vì sao đây là replication, không phải leak lặp lại

Ba điều, theo thứ tự sức thuyết phục:

1. **Nằm đúng trong khoảng đã dự báo trước khi chạy** (0.50–0.60). Lần leak
   cho 0.743 với @0.2 = 0.989 — đúng chợ calibration của một nhân vật đã
   nấm trong training. Việc đặt khoảng *trước* khi đo là thứ biến con số này
   thành bằng chứng; đầu ra sau mới quyết định đạt hay không thì không.
2. **TTA hết tác dụng** (−0.003 ở @0.05, từ +0.076 trên base). Adaptation đã
   bị hấp thụ vào weight nên adapter không còn gì để sửa. Goofy ra y hệt. Đây
   là bằng chứng sạch nhất rằng **hai cơ chế xử lý cùng một domain gap**, không
   cộng dồn — và phải viết như vậy trong bài, chứ đừng trình bày TTA và
   self-training như hai đóng góp tách biệt.
3. **LOO support loss giảm cùng chiều** (0.520 → 0.372). Đại lượng này
   **không dùng nhãn query**, nên nhãn query bị rò không thể làm nó đẹp lên.

### Phát hiện phụ: gain gần như không phụ thuộc kích cỡ pool

Mickey đạt **80%** gain của Goofy từ **91** frame không nhãn (giự 72
pseudo-label), trong khi Goofy có **614** (giự ~490). Gấp 6.7 lần dự liệu để
thêm 25% gain.

Hoặc phương pháp saturate rất sớm, hoặc gain không đến từ *số lượng*
pseudo-label mà từ việc pool **phủ nhứng pose mà support set thiếu**. Hai giải
thích này dẫn đến hai cách viết bài khác nhau, và phân biệt được bằng một
ablation gần như miễn phí: subsample pool Goofy xuống 91 frame. → **E0b**

Đáng làm vì "chạy được từ ~90 frame" là claim mạnh hơn hẳn "chạy được từ
600 frame" đối với phần ứng dụng, và dự liệu đã nằm sẵn trên đĩa.

### Rủi ro cần chặn trước khi chạy Minnie

Mickey và Minnie **chia nhau cùng một pool frame**, và 33 frame chứa cả hai
nhân vật. `check_pool_leakage.py` đã xác nhận pool không trùng với query của
**Mickey** (0 frame trong phạm vi 6 bit dHash). Chưa kiểm với query của
**Minnie** — phải chạy lại check đó với `--query` trỏ vào `query.json` của
Minnie trước khi tin bất cứ con số nào của Minnie.

Một điều nữa: vòng Mickey này train với `STALE_CATS=6` để gỡ 103 annotation
category 6 cũ (trong đó có 43 hình Minnie bị dán nhãn Mickey) ra khỏi
`coco_train.json`. Vòng Minnie phải gỡ **cả 6 lẫn 8**, vì những annotation sai
nhãn đó chính là Minnie.

## 2026-12-12 · Tách Mickey/Minnie tự động: không làm được

Khai thác 3 tập Mickey Mouse (2013, style khác hẳn dữ liệu cũ) được 1655 frame
sau khi lọc mờ và trùng. Vì Mickey và Minnie gần như luôn cùng khung hình, thử
tách tự động bằng hai đường, cả hai đều hỏng — đo trên 60 frame mẫu:

| bước | kết quả |
|---|---|
| YOLO-World `yolov8s-worldv2` khoanh nhân vật | **50/60 frame không ra box nào** |
| CLIP phân biệt Mickey/Minnie trên crop | Minnie (nơ, váy chấm bi, giày cao gót) bị gán **Mickey** |
| CLIP lọc full-body trên crop | một ảnh cận mặt lọt qua `--body-thresh 0.5` |

YOLO-World huấn luyện trên ảnh thật; hoạt hình phẳng nằm ngoài phân bố của nó.

Trước đó, lọc toàn khung với `--solo-thresh 0.5` loại **684/1110** ảnh vì "có
hơn một nhân vật" — đúng về mặt kỹ thuật và vô dụng về mặt thực tế, vì đây là
phim có hai nhân vật chính.

**Kết luận: không tách tự động.** Để nguyên khung hình, annotate trong CVAT với
**hai label riêng**, mỗi nhân vật một skeleton + một bbox. CVAT chứa nhiều
instance trên một ảnh và COCO cần đúng như vậy. Đây cũng là cách tránh lặp lại
lý do `split_mickey_minnie.py` phải ra đời: lần trước cả hai dùng chung một
label nên về sau phải tách tay bằng danh sách filename.

Hệ quả thứ hai, quan trọng hơn: **đừng crop ảnh dùng để label tay.** PCK chuẩn
hoá bằng `max(bbox_w, bbox_h)`; nếu crop rồi coi cả ảnh là bbox thì mẫu số trở
thành sai số của detector, và số đo không còn so được với Goofy/Mickey cũ vốn
dùng box vẽ tay.

## 2026-12-13 · Minnie: nhân vật thứ ba, và mức tăng lớn nhất

Self-training chạy 2 vòng trên Minnie (category 8, 43 ảnh có nhãn, 5 support /
38 query, 13/21 khớp sống sót qua AND-mask).

| vòng | PCK@0.05 | +TTA | PCK@0.2 | EPE | LOO support loss |
|---|---|---|---|---|---|
| r0 (base) | 0.352 | 0.467 | 0.835 | 103.9 | 0.5579 |
| r1 | 0.546 | 0.610 | 0.980 | 54.0 | 0.2220 |
| r2 | **0.599** | 0.674 | 0.982 | 44.7 | **0.1855** |

Đóng góp chính giờ lặp lại được trên **3 nhân vật**: Goofy +0.148, Mickey +0.140,
Minnie **+0.247**. Minnie tăng nhiều nhất dù pool nhỏ nhất — củng cố E0b (kích
thước pool không phải nút thắt).

LOO support loss giảm 2/3 mà **không dùng một nhãn query nào**, nên đây là xác
nhận độc lập chứ không phải cùng một con số nhìn từ ba góc.

**Vòng 2 có ích, và chữ ký TTA giải thích vì sao.** Ở ngưỡng thô (@0.2) TTA hết
tác dụng sau r1 rồi âm nhẹ ở r2 — đúng chữ ký của Goofy và Mickey, nơi
self-training thay thế test-time adaptation. Ở ngưỡng chặt (@0.05) nó vẫn cộng
+0.075. Tức là self-training đã xử lý xong định vị thô, phần tinh còn lại cho
TTA. Đó là lý do chạy vòng 3, và cũng là quy tắc dừng: nếu r3 có PCK@0.05 thấp
hơn r2 thì đó là confirmation bias, lấy r2.

### Hai cái bẫy đã sập trong lúc chạy

1. **`CHR_IMGS` dò bằng tên file cứng `mickey_mouse_00078.jpg`** — chạy Minnie mà
   thư mục ảnh do một file của Mickey quyết định. Giờ đọc từ chính
   `coco_<name>.json`.

2. **Khối khôi phục split đặt sau bước tạo split.** Session Kaggle mới không có
   `/kaggle/working/out/adapt_minnie`, nên bước 0b tự chia split mới — support
   mới, query mới, và query mới chứa ảnh model đã train ở vòng 1. Log in ra
   "5 support / rest query" y hệt lần chạy đầu, không có gì báo động. Đã chuyển
   khối khôi phục lên trước 0b, thêm `ADAPT_FROM` và `PREV_CKPT` để chỉ thẳng.
