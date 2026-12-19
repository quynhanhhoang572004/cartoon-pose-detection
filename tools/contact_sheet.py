"""Build a grid contact sheet from a folder, a scores.csv ranking, or a COCO
keypoint json, for quick eyeballing.

    # plain folder
    python tools/contact_sheet.py data/bad_bunny/frames --out sheet.jpg

    # ordered by a mining score
    python tools/contact_sheet.py data/bad_bunny/frames --csv data/bad_bunny/scores.csv \
        --slice top --n 36 --out top.jpg

    # pseudo-labels drawn on their frames -- one cell per annotation
    python tools/contact_sheet.py data/minnie_frames --coco data/pseudo_minnie.json \
        --category 8 --slice spread --n 36 --out viz/pseudo_minnie.jpg

With --coco the cell keeps the image's aspect ratio (letterboxed) instead of
being squashed to 16:9, because a squashed frame makes a correct pose look
wrong. The cell caption is `<frame> <visible>/21`, and the ranking score is the
number of visible joints, so --slice bottom shows the sparsest labels, which is
where a bad pseudo-label usually is.
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Must match cvat2yolo_pose.EXPECTED_ORDER / the data.yaml skeleton.
EDGES = [(0, 1), (0, 2), (0, 3), (1, 4), (1, 5), (1, 6), (6, 7), (6, 8),
         (7, 9), (8, 10), (9, 10), (7, 11), (8, 12), (11, 13), (12, 14),
         (9, 15), (10, 16), (15, 17), (16, 18), (19, 20), (9, 19)]
BONE = (80, 220, 90)       # BGR
PT_SURE = (60, 60, 240)    # v == 2
PT_WEAK = (0, 200, 255)    # v == 1


def load_coco(path, category=None):
    """-> list of (file_name, keypoints[21,3], bbox|None, n_visible)."""
    d = json.load(open(path, encoding="utf-8"))
    by_id = {im["id"]: im["file_name"] for im in d["images"]}
    out = []
    for a in d["annotations"]:
        if category is not None and a.get("category_id") != category:
            continue
        k = np.asarray(a["keypoints"], np.float32).reshape(-1, 3)
        vis = int((k[:, 2] > 0).sum())
        out.append((by_id[a["image_id"]], k, a.get("bbox"), vis))
    if not out:
        cats = sorted({a.get("category_id") for a in d["annotations"]})
        raise SystemExit(
            f"{path}: no annotations for category {category}. "
            f"Categories present: {cats}")
    return out


def draw_pose(img, kpts):
    u = max(1, int(round(min(img.shape[:2]) / 110)))   # stroke unit
    for i, j in EDGES:
        if kpts[i, 2] > 0 and kpts[j, 2] > 0:
            cv2.line(img, (int(kpts[i, 0]), int(kpts[i, 1])),
                     (int(kpts[j, 0]), int(kpts[j, 1])), BONE, u, cv2.LINE_AA)
    for x, y, v in kpts:
        if v <= 0:
            continue
        c = PT_SURE if v >= 2 else PT_WEAK
        cv2.circle(img, (int(x), int(y)), u + 1, c, -1, cv2.LINE_AA)
    return img


def crop_to_bbox(img, kpts, bbox, pad=0.35):
    """Zoom on the annotated character. Without this the pose is a few dozen
    pixels in a 16:9 frame and the sheet shows the scenery, not the label."""
    if bbox:
        x, y, w, h = bbox
    else:
        v = kpts[kpts[:, 2] > 0]
        if len(v) == 0:
            return img, kpts
        x, y = v[:, 0].min(), v[:, 1].min()
        w, h = v[:, 0].max() - x, v[:, 1].max() - y
    m = pad * max(w, h)
    x0 = max(0, int(x - m));              y0 = max(0, int(y - m))
    x1 = min(img.shape[1], int(x + w + m)); y1 = min(img.shape[0], int(y + h + m))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return img, kpts
    k = kpts.copy()
    k[:, 0] -= x0
    k[:, 1] -= y0
    return img[y0:y1, x0:x1], k


def letterbox(img, w, h):
    s = min(w / img.shape[1], h / img.shape[0])
    nw, nh = max(1, int(img.shape[1] * s)), max(1, int(img.shape[0] * s))
    r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    out = np.full((h, w, 3), 30, np.uint8)
    y, x = (h - nh) // 2, (w - nw) // 2
    out[y:y + nh, x:x + nw] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path, help="folder holding the images")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--csv", type=Path, default=None, help="scores.csv to order by")
    ap.add_argument("--coco", type=Path, default=None,
                    help="COCO keypoint json to draw on the frames")
    ap.add_argument("--category", type=int, default=None,
                    help="with --coco: keep only this category id")
    ap.add_argument("--slice", choices=["top", "bottom", "spread"], default="spread")
    ap.add_argument("--n", type=int, default=36)
    ap.add_argument("--cols", type=int, default=6)
    ap.add_argument("--cell", type=int, default=320, help="cell width in px")
    ap.add_argument("--no-crop", action="store_true",
                    help="with --coco: show the whole frame instead of the bbox")
    ap.add_argument("--pad", type=float, default=0.35,
                    help="with --coco: margin around the bbox, as a fraction")
    args = ap.parse_args()

    poses = None
    if args.coco:
        if args.csv:
            raise SystemExit("--coco and --csv order the same thing; pick one")
        poses = load_coco(args.coco, args.category)
        poses.sort(key=lambda t: t[3], reverse=True)
        rows = [(t[0], float(t[3])) for t in poses]
        print(f"{len(rows)} annotations, "
              f"{len({t[0] for t in poses})} distinct frames, "
              f"visible joints: min {rows[-1][1]:.0f} "
              f"median {np.median([r[1] for r in rows]):.0f} "
              f"max {rows[0][1]:.0f}")
    elif args.csv:
        with open(args.csv, newline="", encoding="utf-8") as f:
            rows = [(r["file"], float(r["score"])) for r in csv.DictReader(f)]
    else:
        rows = [(p.name, 0.0) for p in sorted(args.src.iterdir())
                if p.suffix.lower() in EXTS]

    if args.slice == "top":
        keep = list(range(min(args.n, len(rows))))
    elif args.slice == "bottom":
        keep = list(range(max(0, len(rows) - args.n), len(rows)))
    else:
        keep = np.linspace(0, len(rows) - 1, min(args.n, len(rows))).astype(int).tolist()
    rows = [rows[i] for i in keep]
    poses = [poses[i] for i in keep] if poses is not None else None

    cw = args.cell
    ch = cw if args.coco else int(cw * 9 / 16)
    cols = args.cols
    grid_rows = int(np.ceil(len(rows) / cols))
    sheet = np.full((grid_rows * (ch + 24), cols * cw, 3), 30, np.uint8)

    missing = 0
    for i, (name, score) in enumerate(rows):
        img = cv2.imread(str(args.src / Path(name).name))
        if img is None:
            missing += 1
            continue
        if poses is not None:
            sub, k = (crop_to_bbox(img, poses[i][1], poses[i][2], args.pad)
                      if not args.no_crop else (img, poses[i][1]))
            img = letterbox(draw_pose(sub.copy(), k), cw, ch)
            cap = f"{Path(name).stem[-12:]} {int(score)}/21"
        else:
            img = cv2.resize(img, (cw, ch))
            cap = f"{name[-9:-4]} {score:.2f}"
        r, c = divmod(i, cols)
        y, x = r * (ch + 24), c * cw
        sheet[y:y + ch, x:x + cw] = img
        cv2.putText(sheet, cap, (x + 4, y + ch + 17),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"{len(rows) - missing} frames -> {args.out}")
    if missing:
        print(f"!! {missing} not found under {args.src} -- wrong --src?")


if __name__ == "__main__":
    main()
