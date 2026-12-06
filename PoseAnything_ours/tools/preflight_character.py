#!/usr/bin/env python
"""Check a character's COCO json BEFORE burning a GPU session on it.

    python tools/preflight_character.py ../data/coco_mickey.json 6 \
        --img-dir ../data/mickey_mouse/frames --shots 5

Every check here mirrors a filter that `TransformerPoseDataset._load_coco_keypoint_annotations`
applies in SILENCE. A json can look complete, load without a word, and
contribute nothing; training then dies far away in `random.sample()` with
"Sample larger than population", which really means "this category has fewer
than num_shots + 1 usable objects".

Needs nothing but the standard library, so it runs anywhere -- no mmcv, no
torch, no GPU. That is the point: it is meant to run on the laptop before the
job is submitted.
"""
import argparse
import json
import os
import sys
from collections import Counter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('coco')
    ap.add_argument('category', type=int)
    ap.add_argument('--img-dir', help='verify every image file is really there')
    ap.add_argument('--shots', type=int, default=5,
                    help='episodes need shots + 1 usable objects, at least')
    ap.add_argument('--num-kpt', type=int, default=21)
    a = ap.parse_args()

    with open(a.coco, encoding='utf-8') as fh:
        d = json.load(fh)

    problems, warnings = [], []
    imgs = {im['id']: im for im in d['images']}

    # --- the category must exist and carry a skeleton -------------------
    cats = {c['id']: c for c in d.get('categories', [])}
    if a.category not in cats:
        problems.append(
            'category %d is not in "categories" (present: %s). test_tta.py reads '
            'the skeleton from there and will raise StopIteration.'
            % (a.category, sorted(cats)))
    else:
        c = cats[a.category]
        nk, ne = len(c.get('keypoints', [])), len(c.get('skeleton', []))
        print('category %d  %-10s  %d keypoints, %d skeleton edges'
              % (a.category, c.get('name', '?'), nk, ne))
        if nk != a.num_kpt:
            problems.append('category declares %d keypoints, expected %d' % (nk, a.num_kpt))
        if ne == 0:
            problems.append('category has no skeleton edges; the graph decoder needs them')

    anns = [an for an in d['annotations'] if an['category_id'] == a.category]
    print('annotations for this category: %d  (file holds %d across %s)'
          % (len(anns), len(d['annotations']),
             dict(Counter(x['category_id'] for x in d['annotations']))))
    if not anns:
        problems.append('no annotations with category_id %d' % a.category)

    # --- replay the loader's own filters, in its order ------------------
    usable, dropped = 0, Counter()
    for an in anns:
        im = imgs.get(an['image_id'])
        if im is None:
            dropped['image_id not in "images"'] += 1
            continue
        if 'bbox' not in an or not an['bbox']:
            dropped['no bbox'] += 1
            continue
        x, y, w, h = an['bbox']
        x1, y1 = max(0, x), max(0, y)
        x2 = min(im['width'] - 1, x1 + max(0, w - 1))
        y2 = min(im['height'] - 1, y1 + max(0, h - 1))
        if not (x2 > x1 and y2 > y1):
            dropped['bbox degenerate after clipping to the image'] += 1
            continue
        if 'area' in an and not an['area'] > 0:
            dropped['area is 0'] += 1
            continue
        if 'keypoints' not in an:
            dropped['no keypoints'] += 1
            continue
        if max(an['keypoints']) == 0:
            dropped['all keypoints are 0'] += 1
            continue
        if an.get('num_keypoints', 1) == 0:
            dropped['num_keypoints is 0'] += 1
            continue
        if len(an['keypoints']) != a.num_kpt * 3:
            dropped['keypoints is not %d*3 long' % a.num_kpt] += 1
            continue
        usable += 1

    print('usable after the loader filters: %d' % usable)
    for reason, n in dropped.most_common():
        print('   dropped %3d: %s' % (n, reason))

    need = a.shots + 1
    if usable < need:
        problems.append(
            'only %d usable objects, but an episode draws %d (shots + 1). '
            'random.sample() will raise "Sample larger than population".'
            % (usable, need))
    elif usable < a.shots * 3:
        warnings.append(
            '%d usable objects leaves %d query images after %d go to support -- '
            'a thin test set.' % (usable, usable - a.shots, a.shots))

    # --- do the image files actually exist ------------------------------
    if a.img_dir:
        missing = [im['file_name'] for im in d['images']
                   if not os.path.exists(os.path.join(a.img_dir, im['file_name']))]
        print('images present: %d/%d in %s'
              % (len(d['images']) - len(missing), len(d['images']), a.img_dir))
        if missing:
            problems.append('%d image files are missing, first: %s'
                            % (len(missing), ', '.join(missing[:3])))

    # --- how many joints survive the support AND-mask -------------------
    # The evaluator scores only joints visible in the query AND in every
    # support shot, so a character whose shots rarely agree scores on very
    # few joints and the headline PCK is not comparable with another one's.
    if usable >= a.shots:
        vis = [[an['keypoints'][3 * k + 2] > 0 for k in range(a.num_kpt)]
               for an in anns if len(an.get('keypoints', [])) == a.num_kpt * 3]
        per_joint = [sum(v[k] for v in vis) / len(vis) for k in range(a.num_kpt)]
        # Do NOT report the intersection over all annotations here. It is far
        # stricter than what an episode actually faces -- an episode ANDs over
        # `shots` frames, not over all of them -- and reading it as the episode
        # figure makes a usable character look unusable. Estimate the episode
        # figure instead: joint k survives `shots` draws with probability
        # p_k ** shots, so the expected count is the sum of those.
        expect = sum(p ** a.shots for p in per_joint)
        print('mean per-joint visibility: %.2f' % (sum(per_joint) / a.num_kpt))
        print('expected joints scored in a %d-shot episode: %.1f/%d'
              % (a.shots, expect, a.num_kpt))
        print('   (the evaluator ANDs visibility over the query and all shots;')
        print('   Goofy sits near 7/21, so that is the bar for comparability.')
        print('   A PCK over very few joints is not comparable across characters.)')
        if expect < 4:
            warnings.append(
                'only ~%.1f joints are expected to survive the %d-shot AND-mask; '
                'the PCK would rest on a couple of easy central joints. Report '
                'the joint count beside it, or lower --shots.' % (expect, a.shots))

    print()
    for w in warnings:
        print('WARNING: %s' % w)
    if problems:
        for p in problems:
            print('PROBLEM: %s' % p)
        return 1
    print('OK -- nothing here will make the loader drop this character silently.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
