"""Can this training json actually form an episode for every category?

`random.sample(self.cat2obj[cls], self.num_shots + 1)` in
transformer_dataset.py is where a thin category finally bites, and the message
it raises -- "Sample larger than population or is negative" -- names neither
the category nor the reason. By then the real cause is three steps back: a
merge that kept too few, pseudo-labels that were all filtered out, or images
that never reached img_prefix.

So count the objects the loader will ACTUALLY see, with its own four filters,
and say which category is short and which filter removed the rest. The json's
own annotation count answers none of this: every one of the four drops an
annotation in silence.

    python check_episodes.py --coco train.json --img-dir images/ \
        --cats 1 2 3 4 5 9 --num-shots 5
"""
import argparse
import json
import os
from collections import defaultdict


def survivors(coco, img_dir):
    """Replay transformer_dataset.TransformerPoseDataset's own filters.

    Kept deliberately parallel to _get_db / the sanitize block there: if that
    code changes, this must change with it, and a side-by-side diff is the
    only way anyone will notice.
    """
    d = json.load(open(coco, encoding='utf-8'))
    imgs = {i['id']: i for i in d['images']}
    kept = defaultdict(int)
    dropped = defaultdict(lambda: defaultdict(int))

    for a in d['annotations']:
        cat = a['category_id']
        im = imgs.get(a['image_id'])
        if im is None:
            dropped[cat]['no image entry'] += 1
            continue
        if a.get('iscrowd', 0):
            dropped[cat]['iscrowd'] += 1
            continue
        # 1. bbox must exist and must not degenerate once clamped
        if 'bbox' not in a:
            dropped[cat]['no bbox'] += 1
            continue
        x, y, w, h = a['bbox']
        x1, y1 = max(0, x), max(0, y)
        x2 = min(im['width'] - 1, x1 + max(0, w - 1))
        y2 = min(im['height'] - 1, y1 + max(0, h - 1))
        if not (('area' not in a or a['area'] > 0) and x2 > x1 and y2 > y1):
            dropped[cat]['bbox degenerate / area 0'] += 1
            continue
        # 2. keypoints must exist and not be all zero
        if 'keypoints' not in a:
            dropped[cat]['no keypoints'] += 1
            continue
        if max(a['keypoints']) == 0:
            dropped[cat]['keypoints all zero'] += 1
            continue
        if a.get('num_keypoints', 1) == 0:
            dropped[cat]['num_keypoints 0'] += 1
            continue
        # 3. and the image file has to be THERE. This is the one that looks
        #    like a data problem and is really a path problem.
        if not os.path.exists(os.path.join(img_dir, im['file_name'])):
            dropped[cat]['image missing from img-dir'] += 1
            continue
        kept[cat] += 1
    return d, kept, dropped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--coco', required=True)
    ap.add_argument('--img-dir', required=True,
                    help='what will be passed as data.train.img_prefix')
    ap.add_argument('--cats', nargs='+', type=int, required=True,
                    help='valid_class_ids, the categories training will sample')
    ap.add_argument('--num-shots', type=int, default=5)
    a = ap.parse_args()

    d, kept, dropped = survivors(a.coco, a.img_dir)
    names = {c['id']: c['name'] for c in d['categories']}
    need = a.num_shots + 1

    print('%s\n  img_prefix %s\n  need %d objects per category '
          '(num_shots %d + 1 query)\n'
          % (a.coco, a.img_dir, need, a.num_shots))
    short = []
    for cat in a.cats:
        n = kept.get(cat, 0)
        flag = 'OK ' if n >= need else '!! '
        print('  %s cat %-3d %-14s %4d usable' % (flag, cat,
                                                  names.get(cat, '?'), n))
        if dropped[cat]:
            for why, k in sorted(dropped[cat].items(), key=lambda kv: -kv[1]):
                print('              %-30s %4d dropped' % (why, k))
        if n < need:
            short.append((cat, names.get(cat, '?'), n))

    if short:
        print('\nFAIL: %d category/categories cannot form a %d-shot episode.'
              % (len(short), a.num_shots))
        for cat, nm, n in short:
            print('  cat %d (%s): %d usable, needs %d' % (cat, nm, n, need))
        print('\nThis is what "Sample larger than population" means. Fix the '
              'count or drop the category from valid_class_ids; training '
              'cannot start either way.')
        raise SystemExit(1)
    print('\nOK: every category can form a %d-shot episode.' % a.num_shots)


if __name__ == '__main__':
    main()
