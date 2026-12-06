#!/usr/bin/env python
"""Is the unlabelled pool a near-duplicate of the query set?

    python tools/check_pool_leakage.py ../data/adapt_mickey/query.json \
        --img-dir ../data/mickey_mouse/frames \
        --pool ../data/mickey_mouse/frames_other

Excluding query frames from training by FILENAME -- which merge_coco.py's
--exclude-images does -- stops the obvious leak. It does nothing about the
subtler one, which this footage is unusually exposed to: every frame is mined
from the same cartoons, so a pool frame two frames away from a query frame is
pixel-for-pixel almost the same image. Pseudo-labelling it and training on it is
training on the query in all but name, and the resulting score looks like a
breakthrough.

The tell is a held-out score that lands in the "character was in training" band
(PCK@0.2 of 0.99-1.00) instead of the unseen band (~0.88).

Method: dHash, the standard difference hash. Each image becomes 64 bits of
"is this pixel brighter than the one to its right" on a 9x8 grayscale
thumbnail, which is invariant to scale, light compression and small brightness
shifts, but not to actual changes in content. Hamming distance between two
hashes is the number of differing bits:

    0        the same frame
    1-6      near-duplicate: same shot, a frame or two apart
    7-12     same scene, something moved
    >12      different images

Needs only Pillow and numpy -- no torch, no GPU -- so it runs on the laptop
before a job is submitted.
"""
import argparse
import json
import os
import sys
from collections import Counter

import numpy as np
from PIL import Image


def dhash(path, size=8):
    """64-bit difference hash, returned as a bool array of length size*size."""
    with Image.open(path) as im:
        g = im.convert('L').resize((size + 1, size), Image.LANCZOS)
    a = np.asarray(g, dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).ravel()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('query', help='query.json -- the frames that must stay unseen')
    ap.add_argument('--img-dir', required=True, help='where the query frames live')
    ap.add_argument('--pool', required=True, help='the unlabelled frame directory')
    ap.add_argument('--threshold', type=int, default=6,
                    help='Hamming distance at or below which two frames are '
                         'called near-duplicates (default 6)')
    ap.add_argument('--show', type=int, default=10, help='how many pairs to list')
    ap.add_argument('--write-exclude', metavar='TXT',
                    help='write the offending POOL filenames here, one per line, '
                         'so they can be removed from the pool')
    a = ap.parse_args()

    with open(a.query, encoding='utf-8') as fh:
        qnames = sorted({im['file_name'] for im in json.load(fh)['images']})
    pool = sorted(f for f in os.listdir(a.pool) if f.lower().endswith('.jpg'))
    if not qnames or not pool:
        sys.exit('nothing to compare: %d query frames, %d pool frames'
                 % (len(qnames), len(pool)))

    print('query frames %d   pool frames %d   threshold %d bits'
          % (len(qnames), len(pool), a.threshold))

    qh, missing = [], []
    for n in qnames:
        p = os.path.join(a.img_dir, n)
        if not os.path.exists(p):
            missing.append(n)
            continue
        qh.append((n, dhash(p)))
    if missing:
        print('  ! %d query frames not found in %s, skipped' % (len(missing), a.img_dir))
    if not qh:
        sys.exit('no query frames could be read from %s' % a.img_dir)

    Q = np.stack([h for _, h in qh])                     # [nq, 64]

    # Exact filename overlap first -- cheap, and it is the failure the hash
    # would otherwise report as "distance 0", which reads as a subtler problem
    # than it is.
    same_name = sorted(set(qnames) & set(pool))
    if same_name:
        print('\n!! %d frames are in BOTH the query set and the pool, by name.'
              % len(same_name))
        for n in same_name[:a.show]:
            print('     %s' % n)

    hits, dists = [], Counter()
    for n in pool:
        h = dhash(os.path.join(a.pool, n))
        d = (Q != h).sum(axis=1)                         # Hamming to every query
        j = int(d.argmin())
        dists[int(d[j])] += 1
        if d[j] <= a.threshold:
            hits.append((int(d[j]), n, qh[j][0]))

    print('\ndistance from each pool frame to its NEAREST query frame:')
    for band, lo, hi in (('0      identical', 0, 0),
                         ('1-6    near-duplicate', 1, 6),
                         ('7-12   same scene', 7, 12),
                         ('>12    different', 13, 64)):
        n = sum(c for d, c in dists.items() if lo <= d <= hi)
        bar = '#' * round(40 * n / len(pool))
        print('  %-22s %4d  %s' % (band, n, bar))

    if not hits:
        print('\nOK -- no pool frame is within %d bits of a query frame. The '
              'unlabelled pool is genuinely disjoint from the query set.'
              % a.threshold)
        return 0

    hits.sort()
    print('\n!! %d of %d pool frames (%.0f%%) are near-duplicates of a query frame.'
          % (len(hits), len(pool), 100 * len(hits) / len(pool)))
    for d, pn, qn in hits[:a.show]:
        print('   %2d bits   pool/%s  ~  query/%s' % (d, pn, qn))
    if len(hits) > a.show:
        print('   ... %d more' % (len(hits) - a.show))

    print('\nWhat this means. Pseudo-labelling these and training on them is '
          '\ntraining on the query set in all but the filename, so the held-out '
          '\nscore is not held out. Remove them from the pool and re-run the '
          '\nround before reporting the number.')
    if a.write_exclude:
        with open(a.write_exclude, 'w', encoding='utf-8') as fh:
            fh.write('\n'.join(pn for _, pn, _ in hits) + '\n')
        print('\nwrote %d filenames -> %s' % (len(hits), a.write_exclude))
    return 1


if __name__ == '__main__':
    sys.exit(main())
