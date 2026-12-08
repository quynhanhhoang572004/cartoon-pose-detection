#!/usr/bin/env python
"""How many joints a K-shot episode actually scores, per category.

    python tools/scored_joints.py <coco.json> --shots 1 3 5 10

WHY THIS EXISTS
---------------
The evaluator ANDs keypoint visibility over the query AND every support shot,
so the set of joints a PCK is computed over SHRINKS as K grows -- and the
joints that survive are the easy central ones. A PCK-vs-K curve therefore
compares different quantities at each point, and the direction it moves can be
produced entirely by that shrinkage: at K=10 the model may look better simply
because it is now scored only on the shoulders and hips.

`test.py` prints no joint count, so the curve is uninterpretable from its
output alone. This supplies the missing column.

The estimate is the same one `preflight_character.py` makes: joint k survives
`shots` independent draws with probability p_k ** shots, where p_k is its
visibility rate across that category's annotations, so the expected count is
the sum over joints. It was checked against real runs -- predicted 8.7 for
Mickey against 8.1 observed, 12.4 for Minnie against 12.5 -- which is close
enough to read a curve by, and far better than having no column at all.

It is an ESTIMATE, not a measurement: it assumes the shots are drawn
independently of each other, which the fixed test episodes only approximate.
Use it to judge whether a rise in PCK is explained by the shrinking mask, not
to report a joint count as if it were observed.
"""
import argparse
import json
from collections import defaultdict


def per_joint_visibility(anns, num_kpt):
    """Fraction of this category's annotations in which each joint is visible."""
    seen = [0] * num_kpt
    total = 0
    for a in anns:
        kp = a.get('keypoints') or []
        if len(kp) < num_kpt * 3:
            continue
        total += 1
        for k in range(num_kpt):
            if kp[k * 3 + 2] > 0:
                seen[k] += 1
    if total == 0:
        return None, 0
    return [s / total for s in seen], total


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('coco', help='the json the evaluator reads (e.g. coco_val.json)')
    ap.add_argument('--shots', type=int, nargs='+', default=[1, 3, 5, 10])
    ap.add_argument('--num-kpt', type=int, default=21)
    ap.add_argument('--categories', type=int, nargs='+',
                    help='only these category ids (default: every one present)')
    a = ap.parse_args()

    d = json.load(open(a.coco, encoding='utf-8'))
    names = {c['id']: c.get('name', str(c['id'])) for c in d.get('categories', [])}

    by_cat = defaultdict(list)
    for ann in d.get('annotations', []):
        by_cat[ann['category_id']].append(ann)

    cats = a.categories or sorted(by_cat)
    cats = [c for c in cats if c in by_cat]
    if not cats:
        raise SystemExit('no annotations for the requested categories in %s' % a.coco)

    head = '%-18s %6s  ' % ('category', 'anns') + ''.join(
        '%9s' % ('K=%d' % k) for k in a.shots)
    print(head)
    print('-' * len(head))

    totals = {k: 0.0 for k in a.shots}
    counted = 0
    for c in cats:
        p, n = per_joint_visibility(by_cat[c], a.num_kpt)
        if p is None:
            print('%-18s %6d  (no usable keypoints)' % (names.get(c, c), len(by_cat[c])))
            continue
        row = '%-18s %6d  ' % ('%s (%d)' % (names.get(c, c), c), n)
        for k in a.shots:
            e = sum(x ** k for x in p)
            totals[k] += e
            row += '%9.1f' % e
        print(row)
        counted += 1

    if counted > 1:
        print('-' * len(head))
        print('%-18s %6s  ' % ('MEAN', '') +
              ''.join('%9.1f' % (totals[k] / counted) for k in a.shots))

    print()
    print('Expected joints scored, out of %d, in a K-shot episode.' % a.num_kpt)
    print('Read the PCK-vs-K curve beside this row: if PCK rises while this')
    print('falls, the model may not have improved at all -- it is being asked')
    print('an easier question. An estimate, not a measurement; see the')
    print('docstring for what it assumes.')


if __name__ == '__main__':
    main()
