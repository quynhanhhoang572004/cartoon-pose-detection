# Tổng quan dự án

Bản đồ toàn cảnh: đề tài làm gì, dữ liệu đi qua những bước nào, và file nào
chịu trách nhiệm bước nào. Đọc hết mất khoảng 10 phút.

Đây là file **vào cửa**. Ba file kia trả lời ba câu hỏi khác:

| file | trả lời câu hỏi |
|---|---|
| [CONTRIBUTIONS.md](CONTRIBUTIONS.md) | đóng góp khoa học là gì, cái nào đã có bằng chứng |
| [EXPERIMENTS.md](EXPERIMENTS.md) | còn phải đo gì, và kết quả đã có |
| [METHOD_LOG.md](METHOD_LOG.md) | đã đổi gì trong phương pháp, vì sao |
| [CLAUDE.md](CLAUDE.md) | quy ước code của repo này |

---

## 1. Bài toán trong một đoạn

Ước lượng **pose (tư thế) của nhân vật hoạt hình**: cho một ảnh, tìm toạ độ
21 keypoint (đầu, vai, khuỷu, cổ tay, hông, gối, cổ chân...).

Cái khó: mỗi nhân vật mới cần hàng nghìn ảnh gán nhãn thì mới train được mô
hình pose thông thường. Đề tài dùng **CAPE** (Category-Agnostic Pose
Estimation) để không phải làm thế.

**Ý tưởng cốt lõi của CAPE:** mô hình không học "Goofy trông thế nào". Nó học
cách *so khớp*. Lúc chạy, bạn đưa cho nó vài ảnh mẫu (**support**) đã gán nhãn
của nhân vật mới, và một ảnh cần đoán (**query**). Nó tìm trên query những chỗ
giống các keypoint trên support.

Hệ quả: **nhân vật mới chỉ cần ~5 ảnh gán nhãn, không cần train lại.** Định
nghĩa của một nhân vật nằm trong support set lúc inference, không nằm trong
trọng số.

Nhưng CAPE gốc train trên ảnh **thật** (động vật, đồ vật, người). Ảnh hoạt
hình là một *domain* khác — nét vẽ, tỉ lệ cơ thể, màu phẳng. Đó là khoảng cách
mà đề tài này thu hẹp, và **thu hẹp mà không có nhãn của nhân vật mới** (gọi là
*source-free domain adaptation*).

---

## 2. Dữ liệu

8 nhân vật, tất cả dùng chung **một bộ 21 keypoint**. Đây là điều kiện tiên
quyết — nhờ nó mà chỉ số keypoint (0..20) trở thành một nhãn dùng chung giữa
các nhân vật.

| id | nhân vật | vai trò |
|---|---|---|
| 1 | tom | nguồn (có trong training) |
| 2 | jerry | nguồn |
| 3 | bugs_bunny | nguồn |
| 4 | pink_panther | nguồn |
| 5 | sylvester | nguồn |
| 6 | mickey | **đích** (giữ riêng, chưa thấy bao giờ) |
| 7 | goofy | **đích** |
| 8 | minnie | **đích** |

Map này nằm ở `CANONICAL` trong [merge_coco.py](merge_coco.py). Thêm nhân vật
= **thêm một dòng vào map**, không bao giờ thêm file.

---

## 3. Toàn cảnh: từ video YouTube đến con số trong bài

```
  video YouTube
       │   mine_frames.py          tải, tách frame, bỏ ảnh mờ/trùng,
       ▼                           lọc bằng YOLO-World + CLIP
  thư mục frame thô
       │   refilter_clip.py        lọc vòng hai: bỏ cận cảnh, nhận diện sai
       ▼
  frame sạch
       │   split_label.py          tách ~60 frame đi gán nhãn,
       ▼                           phần còn lại là POOL KHÔNG NHÃN
  ┌──────────────┬──────────────────────┐
  │ _to_label/   │  (phần còn lại)      │
  │   ↓ CVAT     │       ↓              │
  │ cvat2yolo_pose.py          pool không nhãn ──────┐
  │   ↓ yolo2coco_pose.py                            │
  │ coco_<char>.json                                 │
  └──────┬───────────────────────────────────────────┘
         │                                           │
         │  adapt_character.py --steps 1             │
         ▼                                           │
   5 support  +  phần còn lại = query                │
   (vào training)  (KHÔNG BAO GIỜ vào training)      │
         │                                           │
         └──────────► train_pseudo.sh ◄──────────────┘
                            │
                            ▼
                   số PCK trong bài
```

---

## 4. Bản đồ code

### Lớp 1 — Khai thác dữ liệu (gốc repo)

| file | làm gì |
|---|---|
| [mine_frames.py](mine_frames.py) | YouTube → frame. yt-dlp → ffmpeg → bỏ ảnh mờ → bỏ trùng lặp → YOLO-World tìm nhân vật → giữ ảnh toàn thân |
| [refilter_clip.py](refilter_clip.py) | Lọc vòng hai bằng CLIP trên thư mục đã có. Ảnh bị loại **chuyển** sang `_rejected/`, không xoá |
| [split_label.py](split_label.py) | Tách N frame cách đều (đa dạng tư thế) ra `_to_label/` để gán nhãn; phần còn lại là pool không nhãn |

### Lớp 2 — Nhãn → COCO

| file | làm gì |
|---|---|
| [cvat2yolo_pose.py](cvat2yolo_pose.py) | CVAT (chỉ có skeleton, không box, không nhãn lớp) → YOLO-pose. Map `CHARACTER_TO_CLASS` |
| `PoseAnything_ours/tools/yolo2coco_pose.py` | YOLO-pose → COCO |
| [merge_coco.py](merge_coco.py) | Gộp nhiều file COCO thành một. Đây là **chốt chặn leak**: `--exclude-images` loại frame query, `--exclude-category` gỡ nhãn cũ sai |
| [split_mickey_minnie.py](split_mickey_minnie.py) | Tách category `mickey_mouse` gộp thành mickey(6) + minnie(8). Cần **danh sách tay**, vì dữ liệu không phân biệt được |

### Lớp 3 — Model

**Chỉ sửa đúng MỘT file so với PoseAnything gốc:**

```
PoseAnything_ours/models/models/keypoint_heads/head.py    (+185 dòng)
```

Toàn bộ phần còn lại của PoseAnything nguyên vẹn. Điều này đáng nói trong bài:
đóng góp ở mức model nằm gọn trong **một hàm**.

Hàm đó là `_aggregate_shots()` — trả lời câu hỏi *"có K ảnh support, gộp lại
thành một prototype cho mỗi keypoint như thế nào?"*

| `keypoint_agg` | cách gộp | trạng thái |
|---|---|---|
| `mean` | trung bình cộng — cách của PoseAnything gốc | baseline |
| `weighted` | trọng số theo năng lượng heatmap, không có tham số | baseline |
| `attn` | mạng con chấm điểm từng shot, shot khuất bị mask | ✅ đã đo |
| `attn_set` | mạng con thấy **cả `e_k` lẫn `e_k − μ`** — tức là shot đó lệch khỏi các shot kia bao nhiêu | ⚠️ **chưa đo** |

Vì sao `attn_set` quan trọng: với `attn`, mạng chấm điểm chỉ nhìn **một shot
mỗi lần**, nên về nguyên tắc nó *không thể* nhận ra shot nào là ngoại lai.
`attn_set` cho nó thấy độ lệch so với μ (trung bình của **chỉ những shot nhìn
thấy được**), nên nó mới nhận ra được.

Phần thứ hai trong `head.py` là **SupCon**: contrastive loss trên *định danh
keypoint*. Vì mọi nhân vật dùng chung 21 keypoint, chỉ số 0..20 là nhãn chung
— "vai trái của Tom" và "vai trái của Goofy" nên nằm gần nhau trong không gian
prototype.

### Lớp 4 — Thích nghi (phần nghiên cứu chính)

| file | làm gì |
|---|---|
| `test_tta.py` | **Test-time adaptation.** Chỉ cập nhật hệ số affine của normalisation (48.7k = 0.08% tham số), fit trên support set bằng leave-one-shot-out. Làm được vì CAPE *vốn* đưa support có nhãn lúc test. Cũng là script đo PCK chính |
| `generate_pseudo.py` | **Bộ lọc đồng thuận support-ensemble.** Chạy lại cùng một query với N tập support con khác nhau; keypoint nào mọi tập con đặt cùng chỗ thì giữ, bất đồng thì vứt. Đây là thứ chỉ CAPE làm được |
| `adapt_character.py` | Driver 6 bước cho một nhân vật: chia support/query → đo → kiểm chất lượng nhãn giả → sinh nhãn giả → gộp → in lệnh train |

### Lớp 5 — Entry point

**Một script cho một việc, ở gốc repo, tự nhận biết môi trường.**

| file | làm gì |
|---|---|
| [train_pseudo.sh](train_pseudo.sh) | **Script chính.** Chạy toàn bộ vòng self-training rồi đo. `bash train_pseudo.sh minnie 8 1 balanced`. Tự phát hiện Kaggle và tự tìm đường dẫn |
| [eval_character.sh](eval_character.sh) | Chỉ đo một nhân vật, có và không có adapter |
| [viz_eval.py](viz_eval.py) | Vẽ dự đoán thật lên ảnh gốc, từ `result_keypoints.json` |

**Một vòng của `train_pseudo.sh`:**

```
a) fit adapter trên model HIỆN TẠI    → thầy = model + adapter
b) thầy gán nhãn giả cho pool         → lọc đồng thuận
c) gộp: nhãn thật + support + nhãn giả → loại query → ASSERT không lọt
d) train TIẾP từ vòng trước (cumulative, kiểu Noisy Student)
e) đo; lùi thì dừng; không lùi thì model này dạy vòng sau
```

Mô hình tốt lên → adapter tốt lên → nhãn tốt lên → mô hình tốt lên. Đó là lý
do chạy nhiều vòng có nghĩa.

### Lớp 6 — Kiểm tra an toàn

Mỗi cái dưới đây tồn tại vì **đã có một lần mất nửa ngày**:

| file / chốt | chặn cái gì |
|---|---|
| `tools/preflight_character.py` | Kiểm COCO json **trước khi** đốt một session GPU. Mọi check ở đây soi đúng một bộ lọc mà dataset loader áp dụng **trong im lặng** |
| `tools/check_pool_leakage.py` | Pool không nhãn có trùng (gần trùng) với query không — bằng dHash |
| `WRONG FILE` trong `train_pseudo.sh` | File eval có đúng category không. Path tồn tại ≠ path đúng |
| `LEAK` assert sau bước gộp | Frame query có lọt vào json training không |
| mtime assert trước bước đo | Training có thật sự chạy không, hay resume rồi train 0 iteration |

---

## 5. Kết quả hiện có

Self-training (đóng góp chính), frozen split:

| | base PCK@0.05 | sau self-train | chênh |
|---|---|---|---|
| Goofy | 0.435 | 0.583 | **+0.148** |
| Mickey | 0.416 | 0.556 | **+0.140** |
| Minnie | — | — | đang chạy |

TTA, 10 trial:

| | base | +TTA | chênh (paired) |
|---|---|---|---|
| Goofy | 0.470 | 0.541 | +0.072 |
| Mickey | 0.291 | 0.422 | +0.131 |
| Minnie | 0.337 | 0.456 | +0.119 |

**Hai phát hiện quan trọng hơn bản thân các con số:**

1. **Mức cải thiện của TTA tỉ lệ với khoảng cách domain.** Nhân vật càng kém
   thì TTA càng giúp nhiều. Trên nhân vật *đã train*, nó cho ~+0.001. Đây là
   bằng chứng rằng nó đang *thích nghi*, chứ không phải bù cho việc train thiếu.

2. **TTA ngừng có tác dụng sau khi self-train** (−0.003). Hai cơ chế xử lý
   **cùng một** khoảng cách domain, không cộng dồn. Đây là kết quả âm sạch —
   và nó bắt bài phải kể theo cách khác: không được trình bày TTA và
   self-training như hai đóng góp tách biệt.

---

## 6. Ba cái bẫy khi đọc số

Cả ba đều từng làm một mô hình đang chạy tốt trông như hỏng.

1. **PCK chỉ chấm những khớp nhìn thấy được ở query VÀ ở MỌI ảnh support.**
   Với 5 shot, chỉ khoảng một phần ba trong 21 khớp sống sót. Nên
   **PCK@0.05 có mask không so được giữa các nhân vật** — số khớp khác nhau
   và PCK bám gần như tuyến tính theo nó. So sánh chéo thì dùng **PCK@0.2**,
   và luôn in `joints/21` bên cạnh.

2. **`PCK` trong log training là @0.2**, không phải @0.05. Lẫn hai cái là
   nhầm hẳn một bậc.

3. **Sau khi self-train, chỉ `--trials 1 --seed 0` là hợp lệ.** Seed khác sẽ
   rút một support set khác, mà query của nó chứa ảnh mô hình đã train.
   Hai protocol này **không bao giờ được so với nhau**.

---

## 7. Đang thiếu gì

Xem [EXPERIMENTS.md](EXPERIMENTS.md) cho danh sách đầy đủ. Hai thứ **chặn
việc nộp bài**:

- **`attn_set` chưa bao giờ được train.** Hình kiến trúc vẽ nó, nhưng mọi con
  số hiện có là của `attn`. Phải đo, hoặc phải hạ hình xuống `attn`.
- **Chưa có baseline ngoài.** Không có nó, "+0.140" bị đọc thành "model nền
  yếu nên dễ cải thiện". Baseline CAPE (CapeX, EdgeCape) không cần map
  keypoint nên rẻ hơn hẳn baseline pose chuyên biệt.
