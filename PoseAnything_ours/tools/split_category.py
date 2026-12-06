#!/usr/bin/env python
"""Split one COCO category into several, by eye.

Why this exists: the cartoon set was annotated per *episode*, not per character,
so a label can cover two characters that were never distinguished -- the original
case was `mickey_mouse`, which held both Mickey and Minnie. A category like that
is unusable for few-shot CAPE: the 5 support shots end up mixing two characters,
the keypoint prototypes average them, and the model is blamed for a labelling
problem. The keypoints themselves are fine; only the class is wrong. So this
tool re-labels, and never touches the annotations.

Two passes, because a machine cannot tell the characters apart but a person can
in about ten minutes:

  1. --make-sheets  renders contact sheets (one tile per annotation, cropped to
                    its bbox, keypoints drawn so you can see WHICH character in
                    a two-character frame is the annotated one) plus a blank
                    labels.tsv to fill in.
  2. --labels       reads that file back and writes one COCO json per label.

The label file is the record of the decision: keep it next to the data and the
split reproduces exactly, by anyone, without redoing the eyeballing.

    # pass 1
    python tools/split_category.py data/coco_mickey.json \
        --category mickey_mouse --images data/cartoon_yolo/images/train \
        --make-sheets review/

    # ... fill in the `label` column of review/labels.tsv ...

    # pass 2
    python tools/split_category.py data/coco_mickey.json \
        --category mickey_mouse --labels review/labels.tsv \
        --out-dir data --ids mickey=6,minnie=8

Rows are matched by (file_name, keypoint centroid), not by annotation id: ids
are reassigned every time the COCO export is regenerated, the centroid is not.
"""
import argparse
import json
import os
import sys


# ---------------------------------------------------------------- helpers

def centroid(ann):
    """Mean of the visible keypoints.

    Used as the row key. The bbox would do as well, except that a bbox is
    sometimes recomputed (generate_pseudo.py derives one from the keypoints,
    with padding), while the visible keypoints are the annotation itself.
    """
    kp = ann['keypoints']
    pts = [(kp[i], kp[i + 1]) for i in range(0, len(kp), 3) if kp[i + 2] > 0]
    if not pts:                                   # degenerate, fall back to bbox
        x, y, w, h = ann['bbox']
        return x + w / 2, y + h / 2
    return sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)


def index_images(roots):
    """filename -> first path that holds it, across every given root.

    The frames of one character are usually scattered (train/ val/ a mining
    directory), and the COCO json stores a bare file name, so searching several
    roots is the normal case rather than the exception.
    """
    idx = {}
    for r in roots:
        if not os.path.isdir(r):
            sys.exit('not a directory: %s' % r)
        for f in os.listdir(r):
            idx.setdefault(f, os.path.join(r, f))
    return idx


def target_anns(coco, category):
    """The annotations of one category, in a stable order (file name, then x)."""
    cats = {c['name']: c['id'] for c in coco['categories']}
    if category not in cats:
        sys.exit('category %r not in %s' % (category, sorted(cats)))
    cid = cats[category]
    byid = {im['id']: im['file_name'] for im in coco['images']}
    anns = [a for a in coco['annotations'] if a['category_id'] == cid]
    anns.sort(key=lambda a: (byid[a['image_id']], a['bbox'][0]))
    return cid, byid, anns


# ---------------------------------------------------------------- pass 1

def make_sheets(coco, category, roots, out_dir, tile, cols, per_sheet):
    from PIL import Image, ImageDraw

    _, byid, anns = target_anns(coco, category)
    index = index_images(roots)
    missing = sorted({byid[a['image_id']] for a in anns
                      if byid[a['image_id']] not in index})
    if missing:
        sys.exit('%d image(s) not found under --images, e.g. %s'
                 % (len(missing), missing[:3]))

    os.makedirs(out_dir, exist_ok=True)
    for s in range((len(anns) + per_sheet - 1) // per_sheet):
        chunk = anns[s * per_sheet:(s + 1) * per_sheet]
        rows = (len(chunk) + cols - 1) // cols
        sheet = Image.new('RGB', (cols * tile, rows * (tile + 22)), 'white')
        label = ImageDraw.Draw(sheet)
        for k, a in enumerate(chunk):
            im = Image.open(index[byid[a['image_id']]]).convert('RGB')
            x, y, w, h = a['bbox']
            pad = 0.12 * max(w, h)
            ox, oy = int(max(0, x - pad)), int(max(0, y - pad))
            crop = im.crop((ox, oy, int(min(im.width, x + w + pad)),
                            int(min(im.height, y + h + pad))))
            # Keypoints ON the crop, before resizing: in a frame with two
            # characters the padded bbox catches both, and the dots are the
            # only thing that says which one carries the annotation.
            dots = ImageDraw.Draw(crop)
            kp = a['keypoints']
            for j in range(0, len(kp), 3):
                if kp[j + 2] > 0:
                    px, py = kp[j] - ox, kp[j + 1] - oy
                    dots.ellipse([px - 7, py - 7, px + 7, py + 7],
                                 fill=(255, 0, 255), outline='white', width=2)
            crop.thumbnail((tile, tile))
            cx, cy = (k % cols) * tile, (k // cols) * (tile + 22)
            sheet.paste(crop, (cx + (tile - crop.width) // 2,
                               cy + 22 + (tile - crop.height) // 2))
            label.rectangle([cx, cy, cx + tile - 1, cy + 20], fill=(20, 20, 20))
            label.text((cx + 6, cy + 5), '#%03d' % (s * per_sheet + k), fill='white')
        p = os.path.join(out_dir, 'sheet%d.jpg' % s)
        sheet.save(p, quality=88)
        print('wrote', p)

    tsv = os.path.join(out_dir, 'labels.tsv')
    with open(tsv, 'w') as f:
        f.write('# idx\tfile_name\tcx\tcy\tlabel\n')
        f.write('# fill in the last column from the sheets; one name per row\n')
        for i, a in enumerate(anns):
            cx, cy = centroid(a)
            f.write('%03d\t%s\t%.1f\t%.1f\t\n' % (i, byid[a['image_id']], cx, cy))
    print('wrote', tsv, '--', len(anns), 'rows to label')


# ---------------------------------------------------------------- pass 2

def read_labels(path):
    rows = []
    for ln in open(path):
        if ln.startswith('#') or not ln.strip():
            continue
        parts = ln.rstrip('\n').split('\t')
        if len(parts) < 5 or not parts[4].strip():
            continue                              # unlabelled row: dropped, reported below
        rows.append((parts[1], float(parts[2]), float(parts[3]), parts[4].strip()))
    return rows


def apply_labels(coco, category, label_file, out_dir, ids, prefix, tol,
                 args_coco_path):
    cid, byid, anns = target_anns(coco, category)
    rows = read_labels(label_file)

    # Match each annotation to its row by file name + nearest centroid. Exact
    # float equality would break the moment the json is re-exported with a
    # different rounding, so allow a tolerance -- but keep it tight enough that
    # two characters in one frame can never be confused for each other.
    by_file = {}
    for fn, cx, cy, lab in rows:
        by_file.setdefault(fn, []).append((cx, cy, lab))

    assigned, unmatched = {}, []
    for a in anns:
        fn = byid[a['image_id']]
        ax, ay = centroid(a)
        best, bestd = None, None
        for cx, cy, lab in by_file.get(fn, []):
            d = ((ax - cx) ** 2 + (ay - cy) ** 2) ** 0.5
            if bestd is None or d < bestd:
                best, bestd = lab, d
        if best is None or bestd > tol:
            unmatched.append((fn, round(ax, 1), round(ay, 1)))
        else:
            assigned[a['id']] = best
    if unmatched:
        sys.exit('%d annotation(s) had no label row within %g px, e.g. %s\n'
                 'Regenerate the sheets if the json changed since they were made.'
                 % (len(unmatched), tol, unmatched[:3]))

    names = sorted(set(assigned.values()))
    if ids:
        missing = [n for n in names if n not in ids]
        if missing:
            sys.exit('--ids gives no category id for %s' % missing)
    else:
        # Keep the old id for whichever label is most common, so the larger half
        # of the split stays compatible with jsons that already reference it.
        nxt = max(c['id'] for c in coco['categories']) + 1
        top = max(names, key=lambda n: sum(v == n for v in assigned.values()))
        ids = {}
        for n in names:
            ids[n] = cid if n == top else nxt
            nxt += 0 if n == top else 1
        print('no --ids given, using', ids)

    src_cat = next(c for c in coco['categories'] if c['id'] == cid)
    os.makedirs(out_dir, exist_ok=True)

    # Refuse to write over the input. The natural naming collides: splitting
    # `coco_mickey.json` on category `mickey_mouse` into mickey/minnie wants to
    # write `coco_mickey.json`, which would silently destroy the combined file
    # the labels were made against -- and it is the only copy of the original
    # labelling. Caught the hard way.
    src = os.path.abspath(args_coco_path)
    clash = [n for n in names
             if os.path.abspath(os.path.join(out_dir, '%s%s.json' % (prefix, n))) == src]
    if clash:
        sys.exit('refusing to overwrite the input %s (label %r maps onto it).\n'
                 'Use a different --out-dir or --prefix.' % (src, clash[0]))

    for n in names:
        keep = [a for a in coco['annotations'] if assigned.get(a['id']) == n]
        img_ids = {a['image_id'] for a in keep}
        cat = dict(src_cat, id=ids[n], name=n)
        out = dict(coco)
        out['categories'] = [cat]
        out['images'] = [im for im in coco['images'] if im['id'] in img_ids]
        out['annotations'] = [dict(a, category_id=ids[n]) for a in keep]
        p = os.path.join(out_dir, '%s%s.json' % (prefix, n))
        json.dump(out, open(p, 'w'))
        print('wrote %s -- %d images, %d annotations, category id %d'
              % (p, len(out['images']), len(out['annotations']), ids[n]))


# ---------------------------------------------------------------- cli

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('coco', help='COCO json holding the category to split')
    ap.add_argument('--category', required=True, help='category NAME to split')
    ap.add_argument('--images', nargs='+', default=[],
                    help='directories to search for the frames (--make-sheets only)')
    ap.add_argument('--make-sheets', metavar='DIR',
                    help='pass 1: write contact sheets + a blank labels.tsv here')
    ap.add_argument('--labels', metavar='TSV',
                    help='pass 2: the filled-in labels.tsv')
    ap.add_argument('--out-dir', default='.', help='pass 2: where the new jsons go')
    ap.add_argument('--prefix', default='coco_', help='pass 2: output file name prefix')
    ap.add_argument('--ids', default='',
                    help='pass 2: category ids, e.g. "mickey=6,minnie=8". '
                         'Omit and the most common label keeps the old id.')
    ap.add_argument('--tol', type=float, default=40.0,
                    help='pass 2: max px between an annotation and its label row')
    ap.add_argument('--tile', type=int, default=300)
    ap.add_argument('--cols', type=int, default=6)
    ap.add_argument('--per-sheet', type=int, default=24)
    args = ap.parse_args()

    coco = json.load(open(args.coco))
    if args.make_sheets:
        if not args.images:
            sys.exit('--make-sheets needs --images')
        make_sheets(coco, args.category, args.images, args.make_sheets,
                    args.tile, args.cols, args.per_sheet)
    elif args.labels:
        ids = {}
        for part in filter(None, args.ids.split(',')):
            k, v = part.split('=')
            ids[k.strip()] = int(v)
        apply_labels(coco, args.category, args.labels, args.out_dir,
                     ids, args.prefix, args.tol, args.coco)
    else:
        sys.exit('give either --make-sheets or --labels')


if __name__ == '__main__':
    main()
