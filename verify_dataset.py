"""Assert the hold-out invariants on the artefacts that will actually be used.

A leak makes every number better, so it never announces itself. This script is
the thing that announces it. It exits non-zero on the first violation, so it
can sit in front of a training run.

Three invariants, all of them already broken once on this project:

  1. FRAME-level disjointness. An eval frame must not appear in ANY character's
     adaptation pool -- not just its own. Two characters share a frame often
     (platypus and crocodile in 15 frames of ZooBit Ep.1), so splitting per
     character leaves the same picture on both sides.
  2. No eval frame inside a training COCO.
  3. Every provenance entry names a frame that exists, and every frame on disk
     has a provenance entry -- otherwise the release cannot be rebuilt.

    python verify_dataset.py
    python verify_dataset.py --chars platypus crocodile --train data/coco_train.json
"""
import argparse
import glob
import json
import os
import sys


def basenames(pattern):
    return {os.path.basename(p) for p in glob.glob(pattern)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--chars', nargs='+',
                    default=['platypus', 'crocodile', 'wolf', 'gumball'],
                    help='characters to check; the character is a parameter, '
                         'never a hard-coded branch')
    ap.add_argument('--provenance', default='data/provenance.json')
    ap.add_argument('--train', nargs='*', default=[],
                    help='training COCO json(s) that must not hold an eval frame')
    ap.add_argument('--eval-dir', default='data/{char}_eval/images')
    ap.add_argument('--pool-dir', default='data/{char}_frames')
    a = ap.parse_args()

    fail = []

    ev_all, pool_all, per = set(), set(), {}
    for ch in a.chars:
        ev = basenames(a.eval_dir.format(char=ch) + '/*.jpg')
        pool = basenames(a.pool_dir.format(char=ch) + '/*.jpg')
        per[ch] = (ev, pool)
        ev_all |= ev
        pool_all |= pool
        print(f'  {ch:<11} eval {len(ev):>4}  pool {len(pool):>5}')

    # 1. frame-level disjointness, globally and not merely per character
    cross = ev_all & pool_all
    if cross:
        fail.append(f'{len(cross)} eval frames are in some pool, '
                    f'e.g. {sorted(cross)[:3]}')
    for ch, (ev, pool) in per.items():
        if ev & pool:
            fail.append(f'{ch}: {len(ev & pool)} frames in both its own eval and pool')

    # 2. no eval frame inside a training json
    for t in a.train:
        if not os.path.exists(t):
            fail.append(f'missing training json {t}')
            continue
        names = {os.path.basename(im['file_name'])
                 for im in json.load(open(t, encoding='utf-8'))['images']}
        bad = names & ev_all
        if bad:
            fail.append(f'{t} holds {len(bad)} eval frames, e.g. {sorted(bad)[:3]}')

    # 3. provenance round-trips
    if os.path.exists(a.provenance):
        prov = json.load(open(a.provenance, encoding='utf-8'))
        on_disk = ev_all | pool_all
        missing_file = set(prov) - on_disk
        missing_prov = on_disk - set(prov)
        if missing_file:
            fail.append(f'{len(missing_file)} provenance entries have no frame on disk')
        if missing_prov:
            fail.append(f'{len(missing_prov)} frames on disk have no provenance, '
                        f'e.g. {sorted(missing_prov)[:3]}')
        for name, m in prov.items():
            if not all(m.get(k) is not None for k in ('video_id', 'fps', 'frame_index')):
                fail.append(f'{name}: provenance lacks video_id/fps/frame_index, '
                            f'so it cannot be rebuilt')
                break
    else:
        fail.append(f'no {a.provenance}')

    print()
    if fail:
        for f in fail:
            print('FAIL:', f)
        sys.exit(1)
    print(f'OK: {len(ev_all)} eval frames, {len(pool_all)} pool frames, disjoint; '
          f'provenance complete')


if __name__ == '__main__':
    main()
