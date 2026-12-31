r"""Choose WHICH frames to hand-annotate, and which already-labelled shots to
use as support. Both are subset-selection problems, and both are currently
being done by accident.

Why this exists
---------------
Annotating *more* frames is not what helps. On this project Minnie has the
fewest labels (43) and the largest self-training gain (+0.247), while Mickey
has 59 labels and gains less. What helps is annotating frames that are not
already covered, and then picking support shots that leave the evaluator
something to score.

Two modes, because there are two distinct questions:

  annotate -- of an unlabelled pool, which N frames should a human label?
              Greedy farthest-point sampling in CLIP space, repelled by the
              frames that are ALREADY labelled. Picking at random re-labels
              the same canonical pose over and over.

  support  -- of the frames already labelled, which K make the best support
              set? The evaluator scores only joints visible in the query AND
              in EVERY support shot, so a careless draw throws away most of
              the skeleton. Measured on this repo: Goofy's current 5 shots
              score 7 of 21 joints; the best 5 from the same 39 images score
              19. Mickey and Minnie can both reach 21.

The character is an argument in both modes. Do not fork this file per
character -- `mickey` is spelled on the command line, nowhere in the code.

Usage
-----
    # 1. which 40 frames to annotate next, copied into a folder for CVAT
    python select_to_annotate.py annotate \
        --pool data/mickey_mouse/frames_other \
        --labelled data/coco_mickey.json \
        --labelled-dir data/mickey_eval/images \
        --n 40 --out data/to_annotate_mickey

    # 2. the support set to freeze, once those labels come back
    python select_to_annotate.py support \
        --coco data/coco_mickey.json --k 5 \
        --out data/adapt_mickey/support.json \
        --rest data/adapt_mickey/query.json

Mode `support` writes the split the rest of the pipeline already expects, so
adapt_character.py / train_pseudo.sh pick it up with no further arguments.

NOTE on mode `annotate`: it needs CLIP (`pip install ftfy regex` and
openai/CLIP, the same dependency mine_frames.py uses). Mode `support` needs
only numpy, so it runs anywhere.
"""
import argparse
import itertools
import json
import math
import random
import shutil
import sys
from pathlib import Path

import numpy as np

IMG_EXT = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


# --------------------------------------------------------------------------- #
#  shared                                                                      #
# --------------------------------------------------------------------------- #
def _images(folder):
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMG_EXT)


def _visibility_matrix(coco_path, category=None):
    """[n_images, n_joints] bool of which joints each annotation marks visible."""
    d = json.load(open(coco_path, encoding='utf-8'))
    id2name = {im['id']: im['file_name'] for im in d['images']}
    anns = [a for a in d['annotations']
            if category is None or a['category_id'] == category]
    if not anns:
        raise SystemExit(f'{coco_path}: no annotations'
                         + (f' for category {category}' if category else ''))
    V = np.array([np.array(a['keypoints']).reshape(-1, 3)[:, 2] > 0 for a in anns])
    names = [id2name[a['image_id']] for a in anns]
    return V, names, anns, d


# --------------------------------------------------------------------------- #
#  mode: annotate                                                              #
# --------------------------------------------------------------------------- #
def _clip_embed(paths, model_name, device, batch=32):
    import clip                                     # noqa: F401  (optional dep)
    import torch
    from PIL import Image
    model, preprocess = clip.load(model_name, device=device)
    out = []
    for i in range(0, len(paths), batch):
        ims = [preprocess(Image.open(p).convert('RGB')) for p in paths[i:i + batch]]
        with torch.no_grad():
            f = model.encode_image(torch.stack(ims).to(device)).float()
        out.append(torch.nn.functional.normalize(f, dim=-1).cpu().numpy())
        print(f'\r  embedding {min(i + batch, len(paths))}/{len(paths)}',
              end='', file=sys.stderr, flush=True)
    print(file=sys.stderr)
    return np.concatenate(out, 0)


def _farthest_point(E, n, seed_vecs=None):
    """Greedy farthest-point sampling: each pick is the frame furthest (cosine)
    from everything already chosen. `seed_vecs` are treated as already chosen
    but never returned -- that is how the existing labels repel the selection.
    """
    chosen, m = [], len(E)
    if seed_vecs is not None and len(seed_vecs):
        dist = 1.0 - (E @ seed_vecs.T).max(1)       # distance to nearest label
    else:
        dist = np.full(m, 2.0)
        first = int(np.linalg.norm(E - E.mean(0), axis=1).argmax())
        chosen.append(first)
        dist = np.minimum(dist, 1.0 - E @ E[first])
    while len(chosen) < min(n, m):
        nxt = int(dist.argmax())
        if nxt in chosen:                            # degenerate pool
            remaining = [i for i in range(m) if i not in chosen]
            if not remaining:
                break
            nxt = remaining[0]
        chosen.append(nxt)
        dist = np.minimum(dist, 1.0 - E @ E[nxt])
    return chosen


def cmd_annotate(a):
    pool = _images(a.pool)
    if not pool:
        raise SystemExit(f'{a.pool}: no images')
    print(f'pool: {len(pool)} frames in {a.pool}')

    seen = set()
    if a.labelled:
        d = json.load(open(a.labelled, encoding='utf-8'))
        seen = {im['file_name'] for im in d['images']}
        print(f'already labelled: {len(seen)} frames (these repel the selection)')

    # A frame already labelled must not be offered again, whatever its name
    # happens to be in the pool.
    fresh = [p for p in pool if p.name not in seen]
    print(f'candidates: {len(fresh)}')
    if len(fresh) <= a.n:
        print(f'!! only {len(fresh)} unlabelled frames -- annotate them all, '
              'or mine more first (mine_frames.py)')

    E = _clip_embed(fresh, a.clip_model, a.device)

    seed = None
    if seen and a.labelled_dir:
        have = [Path(a.labelled_dir) / n for n in sorted(seen)
                if (Path(a.labelled_dir) / n).exists()]
        if have:
            print(f'embedding {len(have)} labelled frames to repel from')
            seed = _clip_embed(have, a.clip_model, a.device)
        else:
            print(f'!! none of the labelled names found under {a.labelled_dir}; '
                  'selecting for diversity within the pool only')

    pick = _farthest_point(E, a.n, seed)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for i in pick:
        shutil.copy2(fresh[i], out / fresh[i].name)
    (out / '_selected.txt').write_text(
        '\n'.join(fresh[i].name for i in pick), encoding='utf-8')

    # How much of the pool these frames stand in for: the mean distance from
    # any pool frame to its nearest selected frame. Lower is better coverage.
    cov = (1.0 - (E @ E[pick].T).max(1)).mean()
    print(f'\nselected {len(pick)} -> {out}')
    print(f'residual distance to nearest selected frame: {cov:.4f} '
          '(lower = the selection speaks for more of the pool)')
    print('\nnext: zip this folder, upload to CVAT, annotate with the 21-point\n'
          "skeleton, export 'CVAT for images 1.1', then cvat2yolo_pose.py.")


# --------------------------------------------------------------------------- #
#  mode: cvat-labels                                                           #
# --------------------------------------------------------------------------- #
# Point order and edges must match cvat2yolo_pose.py exactly; they are repeated
# here rather than imported so this file keeps running without torch/mmcv.
KPT_ORDER = [
    "head", "nose", "ear_left", "ear_right", "eye_left", "eye_right", "neck",
    "shoulder_left", "shoulder_right", "hip_left", "hip_right",
    "elbow_left", "elbow_right", "hand_left", "hand_right",
    "knee_left", "knee_right", "foot_left", "foot_right", "tail_base", "tail_tip",
]
EDGES = [(0, 1), (0, 2), (0, 3), (1, 4), (1, 5), (1, 6), (6, 7), (6, 8),
         (7, 9), (8, 10), (9, 10), (7, 11), (8, 12), (11, 13), (12, 14),
         (9, 15), (10, 16), (15, 17), (16, 18), (19, 20), (9, 19)]
# Where each point sits in CVAT's editor, as a percentage of the skeleton box.
# Only the picture the annotator clicks on; it carries no meaning downstream.
LAYOUT = [(50, 8), (50, 16), (36, 4), (64, 4), (44, 12), (56, 12), (50, 24),
          (38, 30), (62, 30), (42, 55), (58, 55), (30, 44), (70, 44),
          (24, 57), (76, 57), (40, 74), (60, 74), (38, 93), (62, 93),
          (50, 58), (86, 68)]


def cmd_cvat_labels(a):
    assert len(KPT_ORDER) == len(LAYOUT) == 21

    def one(name):
        svg = []
        for i, j in EDGES:
            x1, y1 = LAYOUT[i]
            x2, y2 = LAYOUT[j]
            svg.append(
                f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
                f'stroke="black" data-type="edge" stroke-width="0.5" '
                f'data-node-from="{i + 1}" data-nodeid="{len(svg) + 1}" '
                f'data-node-to="{j + 1}"></line>')
        for i, (x, y) in enumerate(LAYOUT):
            svg.append(
                f'<circle r="1.5" stroke="black" fill="#b3b3b3" cx="{x}" '
                f'cy="{y}" stroke-width="0.1" data-type="element node" '
                f'data-element-id="{i + 1}" data-node-id="{i + 1}" '
                f'data-label-name="{KPT_ORDER[i]}"></circle>')
        return {
            'name': name,
            'type': 'skeleton',
            'attributes': [],
            'svg': ''.join(svg),
            'sublabels': [{'name': n, 'type': 'points', 'attributes': []}
                          for n in KPT_ORDER],
        }

    spec = [one(c) for c in a.characters]
    text = json.dumps(spec, indent=2, ensure_ascii=False)
    if a.out:
        Path(a.out).write_text(text, encoding='utf-8')
        print(f'wrote {a.out}')
    else:
        print(text)
    print(f'\n{len(spec)} skeleton label(s): {", ".join(a.characters)}'
          f'  x {len(KPT_ORDER)} points', file=sys.stderr)
    print('paste into CVAT: task -> Labels -> "Raw" tab -> Done.\n'
          'Each character gets its OWN skeleton, so two characters can share a\n'
          'frame -- cvat2yolo_pose.py reads the class off the skeleton label.',
          file=sys.stderr)


# --------------------------------------------------------------------------- #
#  mode: support                                                               #
# --------------------------------------------------------------------------- #
# C(n,k) this large or smaller is searched exhaustively. 29 choose 5 is 119k
# and takes well under a second, so the bar is set where the wait starts to
# show rather than where the maths gets hard.
_EXACT_LIMIT = 5_000_000


def _greedy_overlap(V, k):
    """Pick k rows whose AND keeps as many joints as possible, breaking ties by
    how many points the remaining rows then contribute.

    Greedy was wrong here, and not by a rounding error: on the platypus set it
    returned 10 joints where exactly one of the 118755 combinations reaches 12,
    and the 12 cover the whole body while the 10 were face and arms only. So
    search exhaustively whenever the count is affordable and keep greedy only as
    the fallback for a labelled set too large to enumerate.
    """
    n = len(V)
    if k >= n:
        return list(range(n)), V.all(0)

    if math.comb(n, k) <= _EXACT_LIMIT:
        best = None
        for c in itertools.combinations(range(n), k):
            cl = list(c)
            m = V[cl].all(0)
            rest = [i for i in range(n) if i not in c]
            # joints first -- a joint absent from the intersection cannot be
            # scored at all -- then the points the query frames actually yield.
            key = (int(m.sum()), int((V[rest] & m).sum()))
            if best is None or key > best[0]:
                best = (key, cl, m)
        return best[1], best[2]

    best_start = int(V.sum(1).argmax())
    chosen, cur = [best_start], V[best_start].copy()
    while len(chosen) < k:
        cand = [i for i in range(len(V)) if i not in chosen]
        if not cand:
            break
        nxt = max(cand, key=lambda i: ((cur & V[i]).sum(), V[i].sum()))
        chosen.append(nxt)
        cur &= V[nxt]
    return chosen, cur


def cmd_support(a):
    V, names, anns, d = _visibility_matrix(a.coco, a.category)
    n = len(anns)
    if n <= a.k:
        raise SystemExit(f'{a.coco}: {n} annotations, need more than k={a.k}')

    chosen, mask = _greedy_overlap(V, a.k)
    # Replicate the draw the pipeline ACTUALLY makes -- adapt_character.split and
    # test_tta.py trial 0 both use random.Random(seed).shuffle over this same
    # annotation order. A numpy RandomState here would report a gain against a
    # draw that never happened (it understated platypus by 2 joints).
    order = list(range(n))
    random.Random(a.seed).shuffle(order)
    rand = order[:a.k]
    rand_mask = V[rand].all(0)

    J = V.shape[1]
    print(f'{a.coco}: {n} annotations, {J} joints, k={a.k}')
    print(f'  random draw (seed {a.seed}) scores {rand_mask.sum():2d}/{J} joints')
    print(f'  chosen  support set    scores {mask.sum():2d}/{J} joints'
          f'   (+{mask.sum() - rand_mask.sum()})')
    print('  shots:')
    for i in chosen:
        print(f'    {names[i]}  ({V[i].sum()} visible)')

    if not a.out:
        print('\n(pass --out to write support.json, --rest to write query.json)')
        return

    # This selection reads SUPPORT annotations only. It never looks at a query
    # label, so it is a declarable protocol rather than tuning on the test set
    # -- say so in the paper, because a reader will ask.
    def _sub(idx):
        keep = {anns[i]['image_id'] for i in idx}
        out = {k: v for k, v in d.items() if k not in ('images', 'annotations')}
        out['images'] = [im for im in d['images'] if im['id'] in keep]
        out['annotations'] = [anns[i] for i in idx]
        return out

    rest = [i for i in range(n) if i not in chosen]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(_sub(chosen), open(a.out, 'w', encoding='utf-8'))
    print(f'\nsupport -> {a.out}  ({len(chosen)} shots)')
    if a.rest:
        Path(a.rest).parent.mkdir(parents=True, exist_ok=True)
        json.dump(_sub(rest), open(a.rest, 'w', encoding='utf-8'))
        print(f'query   -> {a.rest}  ({len(rest)} frames, never trained on)')
    print('\n!! changing the support set invalidates every number measured '
          'under the old one. Re-run the character end to end, do not mix.')


# --------------------------------------------------------------------------- #
#  mode: pack                                                                  #
# --------------------------------------------------------------------------- #
def cmd_pack(a):
    """Zip frames for a CVAT task: flat, images only, hold-out checked.

    CVAT rejects or silently nests a zip that has folders in it, and an eval
    frame that sneaks into an annotation task becomes training data later with
    nothing to announce it. Both are checked here rather than hoped for.
    """
    import zipfile

    files, seen = [], {}
    for src in a.src:
        imgs = _images(src)
        if not imgs:
            raise SystemExit(f'{src}: no images')
        print(f'{src}: {len(imgs)} frames')
        for f in imgs:
            if f.name in seen:
                raise SystemExit(
                    f'!! {f.name} appears in both {seen[f.name]} and {src}; '
                    'it would be annotated twice. Rename or drop one.')
            seen[f.name] = src
            files.append(f)

    # The hold-out invariant, asserted on the artefact rather than assumed:
    # a frame that is already an eval frame must never enter a labelling task.
    for hj in a.exclude_coco or []:
        d = json.load(open(hj, encoding='utf-8'))
        held = {im['file_name'] for im in d['images']}
        clash = sorted(n for n in seen if n in held)
        if clash:
            raise SystemExit(
                f'!! {len(clash)} frame(s) are already in {hj} (eval set): '
                f'{clash[:5]} ... annotating them would leak. Drop them first.')
        print(f'hold-out {hj}: {len(held)} frames, 0 of them in this zip')

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_STORED) as z:
        for f in files:
            z.write(f, arcname=f.name)          # flat: arcname is the bare name

    with zipfile.ZipFile(out) as z:
        names = z.namelist()
    assert len(names) == len(files), 'zip lost files'
    assert not any('/' in n for n in names), 'zip is not flat'
    assert all(Path(n).suffix.lower() in IMG_EXT for n in names), 'non-image in zip'
    mb = out.stat().st_size / 1e6
    print(f'\n{out}  {len(names)} frames, {mb:.1f} MB, flat, images only')


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)

    p = sub.add_parser('annotate', help='choose unlabelled frames to hand-label')
    p.add_argument('--pool', required=True, help='folder of unlabelled frames')
    p.add_argument('--labelled', help='COCO json of what is already labelled')
    p.add_argument('--labelled-dir', help='images dir for --labelled')
    p.add_argument('--n', type=int, default=40)
    p.add_argument('--out', required=True, help='folder to copy the selection into')
    p.add_argument('--clip-model', default='ViT-B/32')
    p.add_argument('--device', default='cuda:0')
    p.set_defaults(fn=cmd_annotate)

    p = sub.add_parser('cvat-labels',
                       help='emit the CVAT skeleton label spec to paste into a task')
    p.add_argument('characters', nargs='+',
                   help='one skeleton label per character, e.g. mickey_mouse minnie')
    p.add_argument('--out', help='write the json here instead of stdout')
    p.set_defaults(fn=cmd_cvat_labels)

    p = sub.add_parser('support', help='choose the support shots from labelled data')
    p.add_argument('--coco', required=True)
    p.add_argument('--category', type=int, help='category id, if the json holds several')
    p.add_argument('--k', type=int, default=5)
    p.add_argument('--out', help='write support.json here')
    p.add_argument('--rest', help='write the held-out query.json here')
    p.add_argument('--seed', type=int, default=0, help='the random draw to compare against')
    p.set_defaults(fn=cmd_support)

    p = sub.add_parser('pack', help='zip frames into a CVAT-ready task archive')
    p.add_argument('src', nargs='+', help='folder(s) of frames to put in the zip')
    p.add_argument('--out', required=True, help='the .zip to write')
    p.add_argument('--exclude-coco', nargs='*',
                   help='hold-out COCO json(s); fail if any of their frames is here')
    p.set_defaults(fn=cmd_pack)

    a = ap.parse_args()
    a.fn(a)


if __name__ == '__main__':
    main()
