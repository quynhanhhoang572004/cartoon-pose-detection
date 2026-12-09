#!/usr/bin/env python
"""How many DISTINCT poses a set of annotations actually holds.

A pool of 91 frames is not 91 poses. Consecutive frames of one shot differ by
a few pixels, and self-training learns nothing from the 80th copy of a pose it
already has -- which is why pool size and pool value come apart (Mickey reached
80% of Goofy's gain from a seventh of his frames).

This measures the pool the way the model sees it: bbox-normalised keypoints,
distance over the joints two frames both show, then a greedy cover -- the
smallest set of poses such that every frame is within r of one of them. That
cover size is the effective number of poses, and `frames / cover` is how much
of the pool is repetition.

    python tools/pose_diversity.py ../data/coco_mickey.json
    python tools/pose_diversity.py ../data/merged/coco_train.json --category 4
"""
import argparse
import json
from collections import defaultdict

import numpy as np

# Mirrors demo_batch.norm_pose / pose_dist. Kept standalone on purpose: this
# runs on a laptop in a second, and importing demo_batch pulls in torch and
# mmpose to compare arrays of 21 points.
MIN_COMMON = 6


def norm_pose(ann):
    kp = np.array(ann['keypoints'], float).reshape(-1, 3)
    vis = kp[:, 2] > 0
    if vis.sum() < MIN_COMMON:
        return None, None
    x, y, w, h = ann['bbox']
    s = max(w, h)
    if s <= 0:
        return None, None
    return (kp[:, :2] - [x, y]) / s, vis


def pose_dist(a, b):
    (pa, va), (pb, vb) = a, b
    both = va & vb
    if both.sum() < MIN_COMMON:
        return np.inf
    return float(np.linalg.norm(pa[both] - pb[both], axis=1).mean())


def greedy_cover(D, r):
    """Smallest set of poses with every frame within r of one -- greedily."""
    n = len(D)
    uncovered = np.ones(n, bool)
    picked = []
    while uncovered.any():
        # the pose that newly covers the most
        gains = ((D <= r) & uncovered).sum(1)
        i = int(np.argmax(gains))
        if gains[i] == 0:
            picked += list(np.where(uncovered)[0])
            break
        picked.append(i)
        uncovered &= ~(D[i] <= r)
    return len(picked)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('coco')
    p.add_argument('--category', type=int, nargs='+', metavar='ID')
    p.add_argument('--radii', type=float, nargs='+', default=[0.02, 0.05, 0.10])
    a = p.parse_args()

    d = json.load(open(a.coco))
    id2cat = {c['id']: c['name'] for c in d['categories']}
    by_cat = defaultdict(list)
    for an in d['annotations']:
        if 'bbox' not in an or 'keypoints' not in an:
            continue
        if a.category and an['category_id'] not in a.category:
            continue
        by_cat[an['category_id']].append(an)

    if not by_cat:
        raise SystemExit('no annotations%s in %s'
                         % (' for category %s' % a.category if a.category else '', a.coco))

    print('%-14s %6s %7s %8s   %s' % ('category', 'anns', 'usable', 'nn-dist',
                                      '  '.join('poses@r=%.2f' % r for r in a.radii)))
    for cat, anns in sorted(by_cat.items()):
        poses = [norm_pose(an) for an in anns]
        poses = [q for q in poses if q[0] is not None]
        n = len(poses)
        if n < 2:
            print('%-14s %6d %7d   (too few)' % (id2cat.get(cat, cat), len(anns), n))
            continue
        D = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                D[i, j] = D[j, i] = pose_dist(poses[i], poses[j])
        off = D + np.eye(n) * 1e9
        nn = float(np.median(off.min(1)))     # typical distance to the closest other frame
        covers = [greedy_cover(D, r) for r in a.radii]
        print('%-14s %6d %7d %8.4f   %s'
              % (id2cat.get(cat, cat), len(anns), n, nn,
                 '  '.join('%4d (%.0f%%)' % (c, 100.0 * c / n) for c in covers)))

    print()
    print('nn-dist : median distance to the nearest OTHER frame. Small = the pool')
    print('          keeps re-showing the same pose.')
    print('poses@r : effective distinct poses at that radius, and as a share of the')
    print('          usable frames. 30% means two thirds of the pool is repetition.')


if __name__ == '__main__':
    main()
