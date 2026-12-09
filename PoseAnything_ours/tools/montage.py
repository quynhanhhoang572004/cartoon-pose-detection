#!/usr/bin/env python
"""Stack demo_batch.py's output into ONE sheet per character.

demo_batch writes two files per query -- `<stem>_support.png` (the K shots it
chose) and `<stem>_pred.png` (its prediction) -- so looking at five queries
means opening ten files and remembering which pairs with which. One sheet puts
each support beside its own prediction, one row per query, which is both what
you look at and what you send to someone else.

    python tools/montage.py viz/mickey -o viz/sheet_mickey.png -t "mickey, K=1"
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

FG, BG = (30, 30, 30), (250, 250, 250)
FONT, SC, TH = cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1


def label_bar(w, text, h=24, scale=SC):
    bar = np.full((h, w, 3), BG, np.uint8)
    cv2.putText(bar, text, (6, h - 8), FONT, scale, FG, TH, cv2.LINE_AA)
    return bar


def to_height(img, h):
    if img.shape[0] == h:
        return img
    w = max(1, int(round(img.shape[1] * h / img.shape[0])))
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)


def pad_to_width(img, w):
    if img.shape[1] >= w:
        return img[:, :w]
    pad = np.full((img.shape[0], w - img.shape[1], 3), BG, np.uint8)
    return cv2.hconcat([img, pad])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('dir', help='a demo_batch --outdir')
    p.add_argument('-o', '--out', required=True)
    p.add_argument('-t', '--title', default='')
    p.add_argument('--row-height', type=int, default=256)
    a = p.parse_args()

    # demo_batch writes into <outdir>/<category name>/, not <outdir>, so a
    # flat glob finds nothing and says the run produced nothing when it did.
    d = Path(a.dir)
    preds = sorted(d.rglob('*_pred.png'))
    if not preds:
        raise SystemExit('no *_pred.png under %s' % d)

    # Scale everything to one row height first, so the two columns can be
    # padded to a common width. Without that the prediction column starts at a
    # different x on every row and the sheet does not read as a table.
    pairs = []
    for pred_path in preds:
        stem = pred_path.name[:-len('_pred.png')]
        sup_path = pred_path.parent / (stem + '_support.png')
        sup = cv2.imread(str(sup_path)) if sup_path.exists() else None
        pairs.append((stem,
                      to_height(sup, a.row_height) if sup is not None else None,
                      to_height(cv2.imread(str(pred_path)), a.row_height)))

    sw = max([p[1].shape[1] for p in pairs if p[1] is not None] or [0])
    qw = max(p[2].shape[1] for p in pairs)

    rows = []
    for stem, sup, pred in pairs:
        panels = []
        if sw:
            blank = np.full((a.row_height, sw, 3), BG, np.uint8)
            col = pad_to_width(sup, sw) if sup is not None else blank
            panels.append(cv2.vconcat([label_bar(sw, 'support (nearest pose)'), col]))
            panels.append(np.full((a.row_height + 24, 8, 3), BG, np.uint8))
        panels.append(cv2.vconcat([label_bar(qw, 'prediction'), pad_to_width(pred, qw)]))
        row = cv2.hconcat(panels)
        # the query's filename, so a bad row can be traced back to its frame
        rows.append(cv2.vconcat([row, label_bar(row.shape[1], stem, 20, 0.4),
                                 np.full((6, row.shape[1], 3), BG, np.uint8)]))

    w = max(r.shape[1] for r in rows)
    sheet = cv2.vconcat([pad_to_width(r, w) for r in rows])
    if a.title:
        sheet = cv2.vconcat([label_bar(w, a.title, 34, 0.75), sheet])

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(a.out, sheet)
    print('sheet -> %s  (%d queries, %dx%d)'
          % (a.out, len(preds), sheet.shape[1], sheet.shape[0]))


if __name__ == '__main__':
    main()
