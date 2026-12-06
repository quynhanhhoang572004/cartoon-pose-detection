# Chạy cái gì, cần file gì, nó ghi ra file gì

Bảng tra cứu cho hai việc trên Kaggle: **đo base + TTA** và **self-training**.
Mọi thứ đều tham số hoá theo nhân vật — thêm nhân vật là thêm một dòng trong
`CHARACTERS`, không bao giờ copy file.

Kế hoạch thí nghiệm ở [../EXPERIMENTS.md](../EXPERIMENTS.md), thay đổi phương
pháp ở [../METHOD_LOG.md](../METHOD_LOG.md). File này chỉ trả lời "tên file là gì".

---

## 1. Chuẩn bị data (chạy ở máy mình, không cần GPU)

```bash
# trong d:\HCMIU\Projects\carton-pose-detection
IMGS=data/mickey_mouse/frames \
UNLAB=data/mickey_mouse/frames_other \
bash kaggle/pack_eval_data.sh mickey:6 minnie:8
```

Đọc vào:

| file / thư mục | là gì |
|---|---|
| `data/coco_mickey.json` | 59 annotation, category 6 |
| `data/coco_minnie.json` | 43 annotation, category 8 |
| `data/mickey_mouse/frames/` | 73 ảnh **đã** gán nhãn |
| `data/mickey_mouse/frames_other/` | 91 ảnh **chưa** gán nhãn (pool cho self-training) |

Ghi ra `up/` → zip thành `mickey_minnie_eval.zip` (166 file, 68.6 MB):

```
coco_mickey.json
coco_minnie.json
images/          73 jpg  — ảnh có nhãn, dùng cho support + query
unlabeled/       91 jpg  — pool để pseudo-label
```

Script tự kiểm tra ba thứ, nên nếu nó chạy xong là data không có lỗi im lặng:

- preflight từng nhân vật (`PoseAnything_ours/tools/preflight_character.py`) —
  replay đúng các bộ lọc mà dataloader áp dụng **trong im lặng**
- `images/` và `unlabeled/` **không trùng tên file nào**. Trùng là pseudo-label
  lên chính ảnh query → điểm "held-out" mất giá trị
- mọi ảnh mà json tham chiếu đều có trong `images/`

Upload: **version dataset cũ, đừng tạo dataset mới.** Slug đổi là notebook trỏ
vào dataset cũ mà không ai biết.

```bash
kaggle datasets version -p up -m "add the 91-frame unlabelled pool" --dir-mode zip
```

Dataset đang dùng: `hoangngocquynhanh/mickey-minnie-eval`

---

## 2. Dataset cần attach vào notebook

| dataset | giữ gì | dùng cho |
|---|---|---|
| `mickey-minnie-eval` | 2 json + `images/` + `unlabeled/` | cả hai việc |
| `self-train-r4` | `best_PCK_epoch_40.pth` | checkpoint BASE |
| `merge-train-data` | `coco_train.json` + ảnh train 5 nhân vật nguồn | **chỉ** self-training |

`best_PCK_epoch_40.pth` là model **chỉ train trên 5 nhân vật nguồn** — tên
dataset `self-train-r4` nói về vòng self-training phía nguồn, không phải Goofy.
Nó là BASE đúng cho cả ba nhân vật unseen. Xem [../EXPERIMENTS.md](../EXPERIMENTS.md)
dòng `export BASE=`.

---

## 3. Cell notebook

Thứ tự: môi trường → (A) hoặc (B).

| cell | file | làm gì | lâu |
|---|---|---|---|
| 1. môi trường | `.claude/skills/adapt-new-character/references/kaggle.md` | venv Python 3.11 | ~5 phút |
| 2. clone | 4 dòng dưới đây | lấy repo (cần secret `GH_TOKEN`) | ~5 giây |
| A | [`eval_characters_cell.py`](eval_characters_cell.py) | base + TTA, **không train** | ~1 h / 2 nhân vật |
| B | [`../train_pseudo.sh`](../train_pseudo.sh) | self-training, **có train** | ~2 h / nhân vật / vòng (2 GPU) |

Cell môi trường phải chạy lại mỗi session: `/kaggle/temp` không sống qua session.

Cell sync — phải là Python vì secret chỉ đọc được từ `kaggle_secrets`.

**Nó phải SYNC, không phải chỉ clone.** `/kaggle/working` sống qua các lần chạy
notebook, nên một `if not os.path.isdir(REPO): clone` sẽ bỏ qua mãi mãi và bạn
chạy code của phiên trước — triệu chứng là `No such file or directory` cho một
file bạn vừa commit, hoặc tệ hơn: một bug đã sửa vẫn chạy mà không báo gì.

```python
import os, subprocess
REPO = "/kaggle/working/cartoon-pose-detection"
URL  = "github.com/quynhanhhoang572004/cartoon-pose-detection.git"

def git(*a, cwd=None):
    # capture_output, KHONG dung check=True: khi loi, CalledProcessError nhet ca
    # token vao traceback, va notebook da save giu no mai mai.
    r = subprocess.run(["git", *a], cwd=cwd, capture_output=True, text=True)
    # Loc token ra khoi moi thu in ra, phong khi git nhac lai URL.
    return r.returncode, (r.stdout + r.stderr).replace(tok, "***")

from kaggle_secrets import UserSecretsClient
tok = UserSecretsClient().get_secret("GH_TOKEN")
remote = f"https://{tok}@{URL}"
if os.path.isdir(f"{REPO}/.git"):
    git("remote", "set-url", "origin", remote, cwd=REPO)
    git("fetch", "--depth", "1", "origin", "develop", cwd=REPO)
    rc, out = git("reset", "--hard", "origin/develop", cwd=REPO)
else:
    rc, out = git("clone", "--depth", "1", "-b", "develop", remote, REPO)
del tok, remote
print(out.strip() or f"rc={rc}")
assert os.path.isdir(f"{REPO}/kaggle"), "sync failed (kiem tra secret GH_TOKEN)"
print(subprocess.run(["git","log","-1","--oneline"], cwd=REPO,
                     capture_output=True, text=True).stdout.strip())
```

Dòng cuối in commit đang có. Đối chiếu với commit bạn vừa push — không khớp là
chưa push, hoặc push nhầm branch.

`git reset --hard` xoá mọi sửa đổi tại chỗ trong repo của notebook. Đó là điều
mình muốn ở đây: repo trên Kaggle là bản sao dùng-rồi-bỏ, mọi thay đổi thật đi
qua git.

### A — base + TTA

Fit ~48 700 tham số (chỉ lớp norm, 0.08% model, 20 bước, trên 5 ảnh support) rồi
đo ngay. Không ghi vào checkpoint, không dùng `unlabeled/`.

Ghi ra:

| file | là gì |
|---|---|
| `/kaggle/working/tta_mickey.txt` | log đầy đủ, 10 trial |
| `/kaggle/working/tta_minnie.txt` | — |
| `/kaggle/working/mickey_adapter.pth` | adapter 0.2 MB |
| `/kaggle/working/minnie_adapter.pth` | — |

### B — self-training

Một dòng mỗi nhân vật:

```python
!cd /kaggle/working/cartoon-pose-detection && bash train_pseudo.sh mickey 6 1 balanced
!cd /kaggle/working/cartoon-pose-detection && bash train_pseudo.sh minnie 8 1 balanced
```

**Cùng một script chạy ở mọi nơi.** `train_pseudo.sh` thấy `/kaggle/input` tồn
tại thì tự tìm checkpoint, json và ảnh theo **tên file**, tự đếm GPU, tự bật
`--no-validate`. Trên server thì không có `/kaggle/input` nên nó dùng đường dẫn
server như cũ. Không có wrapper, không có bản sao đường dẫn nào để lệch nhau.

Tham số: `<tên> <category> [số vòng] [variant]`. Mọi biến vẫn override được, và
đặt biến nào thì phần tự-nhận-diện để yên biến đó:

```python
!cd /kaggle/working/cartoon-pose-detection && EPOCHS=10 bash train_pseudo.sh mickey 6
```

Một vòng = fit adapter → pseudo-label 91 frame → lọc → trộn với nhãn thật →
train 20 epoch → đo.

Ghi ra, dưới `/kaggle/working/out/`:

| file | là gì |
|---|---|
| `adapt_mickey/support.json` | 5 ảnh support đã **đóng băng** — mọi vòng, mọi lần đo dùng chung |
| `adapt_mickey/query.json` | phần còn lại; **không bao giờ** vào tập train |
| `adapt_mickey/mickey_balanced_adapter_r1.pth` | adapter của thầy ở vòng 1 |
| `adapt_mickey/pseudo_mickey_balanced_r1.json` | pseudo-label còn lại sau lọc |
| `adapt_mickey/train_mickey_balanced_r1.json` | nhãn thật + support + pseudo |
| `work_dirs/selftrain_mickey_balanced_r1/latest.pth` | **checkpoint cần tải về** |
| `measure_mickey_balanced_r0.txt` | base, trước khi train |
| `measure_mickey_balanced_r1.txt` | sau vòng 1 |
| `selftrain_mickey.txt` | log toàn bộ |
| `selftrain_images_mickey/` | một thư mục phẳng, gộp mọi ảnh (train cần `img_prefix` duy nhất) |

Mọi tên đều có `_balanced` (tức `$VARIANT`) và `_r<số vòng>`, nên chạy lại với
cấu hình khác **không ghi đè** lần trước. `support.json` cố tình **không** có
`_balanced`: mọi biến thể phải dùng chung một split, nếu không thì A/B vô nghĩa.

**Tải `latest.pth` về trước khi session kết thúc**, rồi version vào dataset
checkpoint. Session chết là mất.

---

## 4. Đọc số thế nào — ba cái bẫy

**Chỉ joint nào thấy được ở query VÀ ở cả 5 ảnh support mới được tính điểm.**
Vì `head.py` zero hoá embedding của support keypoint không thấy, nên toạ độ model
vẫn xuất ra cho ô đó là vô nghĩa. Cột `unmasked` tính mọi joint — báo cáo cả hai:
cột masked là số CAPE so sánh được, cột unmasked là thứ người dùng thực sự nhận.

**`PCK` trong log training là PCK@0.2, không phải @0.05.** So lẫn hai cái là cách
nhanh nhất để một model tốt trông như hỏng.

**PCK@0.05 có mask không so được giữa các nhân vật.** Số joint được tính thay đổi
theo nhân vật (Goofy ~7/21, Mickey 8.1 dao động 4–16, Minnie 12.5) và điểm đi
theo nó gần như tuyến tính. Mọi so sánh chéo nhân vật dùng **PCK@0.2**, và mọi
PCK@0.05 phải in `joints/21` bên cạnh.

Mốc hiệu chỉnh, để biết khi nào là *sai* chứ không phải *kém*:

| | PCK@0.05 | PCK@0.2 |
|---|---|---|
| nhân vật **có** trong training, 5-shot | 0.84 – 0.94 | 0.99 – 1.00 |
| Goofy, unseen | 0.470 | 0.876 |
| Mickey, unseen | 0.291 | 0.793 |
| Minnie, unseen | 0.337 | 0.865 |

Nếu một nhân vật unseen ra 0.84–0.94 thì **category id sai** và nhân vật đó nằm
trong training — không phải model giỏi đột xuất.

**Hai protocol đo, không được trộn.** `--trials 1 --seed 0` dùng split đóng băng,
là protocol **duy nhất đúng** sau khi đã self-train (seed khác sẽ kéo ảnh đã train
vào tập query). `--trials 10` là trung bình trên các draw mới, chỉ đúng khi chưa
self-train. Cell A dùng 10 trial, cell B dùng 1 trial seed 0 — **số của hai cell
không so trực tiếp với nhau được.**

---

## 5. Self-training cho Mickey/Minnie bị giới hạn data

Goofy có pool 614 frame, giữ 490 pseudo-label, được +0.184 PCK@0.05.
Mickey và Minnie **dùng chung 91 frame**, nên mỗi nhân vật giữ được vài chục là
nhiều. Thêm nữa, 33 trong 102 frame có nhãn chứa **cả hai** nhân vật, và
`generate_pseudo.py` chỉ sinh một annotation mỗi frame — nên nó có thể gán lên
con chuột sai mà không bộ lọc nào phát hiện (dáng hợp lý, embedding là chuột,
confidence cao).

Nghĩa là: **gain nhỏ hoặc không có gain là phát biểu về pool, không phải về
phương pháp.** Chạy để biết pipeline có chạy end-to-end trên nhân vật thứ hai và
để có một dòng "data-limited" trung thực — đừng chạy với kỳ vọng +0.184.

Muốn có số self-training thật cho hai nhân vật này thì phải mine thêm frame
trước (mục **E0**, mục tiêu 300+ frame/nhân vật, dùng
`PoseAnything_ours/tools/mine_frames.py`).
