r"""C2 -- is support-ensemble dispersion a better pseudo-label selection
criterion than heatmap peak confidence, at the SAME coverage?

The method section argues that a coordinate regressor has no calibrated score,
that heatmap peaks are the usual surrogate and a poor one under domain shift,
and that the disagreement between predictions made from different support
subsets is better. Nothing has measured that. This does.

The comparison is a ranking problem, not a thresholding one. Both criteria see
the SAME frames, the SAME crop and the SAME candidate joints; they differ only
in the order they would accept them. So we rank every (frame, joint) pair by
each criterion and read accuracy off at matched coverage. No threshold is
tuned, which also means no threshold can be tuned to flatter one side.

Run it on a DEVELOPMENT character -- one whose labels you are allowed to look
at, and whose numbers you then keep out of the results table.

    python compare_filters.py \
        --config configs/cartoon/selftrain.py --checkpoint <base.pth> \
        --support-coco ../data/adapt_goofy/support.json \
        --eval-coco    ../data/adapt_goofy/query.json \
        --img-dir      ../data/goofy_eval/images \
        --category 7 --out ../data/adapt_goofy/c2_goofy.csv

On Kaggle nothing about the task changes, only where the files are, so pass the
tree of attached datasets and let the script find them by filename:

    python compare_filters.py \
        --config configs/cartoon/selftrain.py \
        --checkpoint best_PCK_epoch_40.pth \
        --kin /kaggle/input --name goofy \
        --category 7 --out /kaggle/working/c2_goofy.csv

It also answers a second question for free. `predict()` in generate_pseudo.py
reads `points[:21]`, which is `initial_proposals` -- the graph-transformer
refinement layers are discarded. This script scores the proposal and the final
layer side by side, so one run says whether that costs anything.
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np

# Everything below this line needs mmcv, mmpose, torch and a built models
# package. --from-csv needs none of them -- it is arithmetic on a file this
# script wrote earlier -- so the imports are deferred into the one function
# that runs the model. That is what lets the tables be recomputed on a machine
# with no GPU and no 2022 mmcv, which is where most of the reading happens.
def _imports():
    global cv2, torch, Config, load_checkpoint, build_posenet, transforms
    global TopDownGenerateTargetFewShot, SKELETON, Resize_Pad, apply_adapter
    global crop_char, bbox_from_pts, build_support_pool, draw_subsets
    global pad_to_orig, predict
    import cv2, torch                                      # noqa: E401
    from mmcv import Config
    from mmcv.runner import load_checkpoint
    from mmpose.models import build_posenet
    from torchvision import transforms
    # `import models`, not `from models import *`: the wildcard is illegal
    # inside a function, and all it was ever for is the import-time side effect
    # of registering the custom classes, which a plain import performs too.
    import models  # noqa: F401
    from models.datasets.pipelines.top_down_transform import \
        TopDownGenerateTargetFewShot
    from demo_batch import SKELETON, Resize_Pad, apply_adapter, crop_char
    from generate_pseudo import (bbox_from_pts, build_support_pool,
                                 draw_subsets, pad_to_orig, predict)
    for k, v in list(locals().items()):
        globals()[k] = v

NUM_KPT = 21


# --------------------------------------------------------------------------
#  one forward pass that also hands back the similarity map
# --------------------------------------------------------------------------
def predict_full(model, subset, q_t, skeleton):
    """Full-support prediction. Returns
        proposal [21,2], refined [21,2]  -- both in 256-pad space
        conf     [21]                    -- max of sigmoid(similarity), the
                                            heatmap peak value POST thresholds.
    Calls model.predict directly because forward_test drops the similarity map.
    """
    K = len(subset)
    meta = [{'sample_skeleton': [skeleton] * K, 'query_skeleton': skeleton,
             'sample_joints_3d': [e['kp3d'] for e in subset],
             'query_joints_3d': subset[0]['kp3d'],
             'sample_center': [e['cen'] for e in subset],
             'query_center': subset[0]['cen'],
             'sample_scale': [e['scl'] for e in subset],
             'query_scale': subset[0]['scl'],
             'sample_rotation': [0] * K, 'query_rotation': 0,
             'sample_bbox_score': [1] * K, 'query_bbox_score': 1,
             'query_image_file': '', 'sample_image_file': [''] * K}]
    with torch.no_grad():
        out, proposals, sim, _ = model.predict(
            [e['img'] for e in subset], [e['tgt'] for e in subset],
            [e['w'] for e in subset], q_t, meta)
    prop = proposals.squeeze().cpu().numpy()[:NUM_KPT] * 256.0
    refined = out[-1].squeeze().cpu().numpy()[:NUM_KPT] * 256.0
    # sim: [bs, num_query, h, w] -- the same tensor the heatmap loss sigmoids
    conf = sim.sigmoid().flatten(2).max(-1).values.squeeze().cpu().numpy()[:NUM_KPT]
    return prop, refined, conf


def ensemble(model, pool, q_t, skeleton, n_subsets, shots, rng, device):
    """N_d distinct subsets -> mean coordinate, dispersion, per-draw mask.

    Shares draw_subsets with generate_pseudo so that what is measured here is
    what the deployed filter does; a second copy would drift.
    """
    subsets = draw_subsets(pool, n_subsets, shots, rng)
    preds = np.stack([predict(model, ss, q_t, skeleton, device) for ss in subsets], 0)
    mean = preds.mean(0)
    disp = np.linalg.norm(preds - mean[None], axis=2).max(0)
    informed = np.ones(NUM_KPT, bool)
    for ss in subsets:
        for e in ss:
            informed &= (e['w'].reshape(-1).cpu().numpy()[:NUM_KPT] > 0)
    return mean, disp, informed


# --------------------------------------------------------------------------
#  accuracy at matched coverage
# --------------------------------------------------------------------------
def curve(score, correct, better_is_low, grid):
    """Rank by `score`, report accuracy of the best-scoring fraction."""
    order = np.argsort(score if better_is_low else -score, kind='stable')
    c = np.asarray(correct, bool)[order]
    n = len(c)
    return [(g, float(c[:max(1, int(round(g * n)))].mean())) for g in grid]


# --------------------------------------------------------------------------
#  the same script on the server and on Kaggle -- only the paths differ
# --------------------------------------------------------------------------
def kfind(pattern, root, what):
    """Resolve an input by FILENAME, never by dataset slug: a slug changes
    when someone re-versions or renames a dataset, the filename does not.

    It refuses to guess when a name is in more than one place. That matters
    more here than in train_pseudo.sh, because `support.json` and `query.json`
    are names that EVERY character's split repeats, so first-hit-wins would
    quietly score one character's queries against another's support and report
    a number that looks merely disappointing instead of wrong.

    This mirrors `kfind` in train_pseudo.sh. The two cannot share an
    implementation -- one is bash and one is Python -- so they have to be kept
    honest with each other by hand.
    """
    hits = sorted(Path(root).rglob(pattern))
    if not hits:
        raise SystemExit(f'{what}: nothing matching {pattern} under {root}\n'
                         f'  attach the dataset that holds it, or pass {what}.')
    dirs = sorted({h.parent for h in hits})
    if len(dirs) > 1:
        listing = '\n'.join(f'      {d}' for d in dirs)
        raise SystemExit(f'{what}: {pattern} is in {len(dirs)} folders:\n'
                         f'{listing}\n  refusing to guess -- pass {what}.')
    return str(hits[0])


def paired_ci(disp_rank, conf, correct, frames, grid, n_boot=2000, seed=0):
    """95% interval on (dispersion - heatmap) at each coverage.

    Resamples FRAMES, not joints. A failed self-crop ruins every joint in one
    frame at once, so joints within a frame are not independent and a
    joint-level bootstrap reports an interval several times too narrow.

    Paired: both criteria rank the same pairs, so the difference between the
    columns is far better determined than either column on its own, and an
    interval built from the two columns separately would hide a real effect.
    """
    rs = np.random.RandomState(seed)
    uniq = np.unique(frames)
    where = {f: np.flatnonzero(frames == f) for f in uniq}
    diffs = {g: [] for g in grid}
    for _ in range(n_boot):
        pick = np.concatenate([where[f] for f in rs.choice(uniq, len(uniq))])
        d = dict(curve(disp_rank[pick], correct[pick], True, grid))
        c = dict(curve(conf[pick], correct[pick], False, grid))
        for g in grid:
            diffs[g].append(d[g] - c[g])
    return {g: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
            for g, v in diffs.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default=None)
    ap.add_argument('--checkpoint', default=None,
                    help='a path, or a bare filename to find under --kin')
    # These three are required in effect: either given, or resolved from --kin.
    ap.add_argument('--support-coco', default=None, help='the split support.json')
    ap.add_argument('--eval-coco', default=None, help='labelled frames to score on')
    ap.add_argument('--img-dir', default=None)
    ap.add_argument('--eval-img-dir', default=None, help='defaults to --img-dir')
    ap.add_argument('--kin', default=None,
                    help='tree of attached datasets to resolve paths under '
                         '(Kaggle: /kaggle/input); also the test seam')
    ap.add_argument('--name', default=None,
                    help='character, to disambiguate adapt_<name>/support.json')
    ap.add_argument('--category', type=int, default=None)
    ap.add_argument('--adapter', default=None)
    ap.add_argument('--n-subsets', type=int, default=3)
    ap.add_argument('--shots', type=int, default=3)
    ap.add_argument('--pck-thr', type=float, default=0.05)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--out', default=None, help='per-joint CSV, for re-analysis')
    ap.add_argument('--n-boot', type=int, default=2000,
                    help='bootstrap resamples for the CI; 0 skips it')
    ap.add_argument('--from-csv', default=None,
                    help='re-analyse an earlier --out instead of running the '
                         'model: same tables, no GPU, seconds not minutes')
    a = ap.parse_args()

    # Re-analysis needs none of the paths, the config or a GPU: the CSV holds
    # every per-joint number the tables are computed from. This is the usual
    # way to change the coverage grid, the PCK threshold or the bootstrap.
    if a.from_csv:
        import csv as _csv
        with open(a.from_csv, newline='', encoding='utf-8') as fh:
            rows = [{k: (v if k == 'frame' else float(v)) for k, v in r.items()}
                    for r in _csv.DictReader(fh)]
        print(f're-analysing {len(rows)} rows from {a.from_csv}')
        a.out = None                      # nothing was written this run
        report(rows, a)
        return

    _imports()
    for k in ('config', 'checkpoint', 'category'):
        if getattr(a, k) is None:
            raise SystemExit(f'--{k} is required unless --from-csv is given.')

    # Fill in only what was not given, so an explicit path always wins and the
    # server command keeps working unchanged.
    if a.kin and Path(a.kin).is_dir():
        if not a.name:
            raise SystemExit('--kin needs --name <character>: support.json and '
                             'query.json are names every split repeats.')
        if not a.support_coco:
            a.support_coco = kfind(f'adapt_{a.name}/support.json', a.kin,
                                   '--support-coco')
        if not a.eval_coco:
            a.eval_coco = kfind(f'adapt_{a.name}/query.json', a.kin, '--eval-coco')
        if not Path(a.checkpoint).is_file():
            a.checkpoint = kfind(Path(a.checkpoint).name, a.kin, '--checkpoint')
        if not a.img_dir:
            # Ask the character's OWN json which images it needs, then find the
            # folder holding one of them. Hardcoding a filename here would make
            # every character's run depend on one other character's data being
            # attached, which is a bug this repo has already shipped once.
            first = json.load(open(a.eval_coco, encoding='utf-8'))['images'][0]
            a.img_dir = str(Path(kfind(Path(first['file_name']).name, a.kin,
                                       '--img-dir')).parent)
        print(f'resolved under {a.kin}:')
        for k in ('checkpoint', 'support_coco', 'eval_coco', 'img_dir'):
            print(f'  {k:13s} {getattr(a, k)}')

    missing = [f'--{k.replace("_", "-")}' for k in
               ('support_coco', 'eval_coco', 'img_dir') if not getattr(a, k)]
    if missing:
        raise SystemExit(f'give {", ".join(missing)}, or --kin <tree> --name <char>.')

    a.eval_img_dir = a.eval_img_dir or a.img_dir
    rng = random.Random(a.seed)

    cfg = Config.fromfile(a.config)
    model = build_posenet(cfg.model)
    load_checkpoint(model, a.checkpoint, map_location='cpu')
    if a.adapter:
        apply_adapter(model, a.adapter)
    model.to(a.device).eval()

    # Identical to generate_pseudo.py, deliberately and not by coincidence: the
    # point of this script is to judge two criteria on the input the DEPLOYED
    # filter sees. Normalise-then-pad is not the same image as pad-then-
    # normalise (the padding becomes mean grey instead of black), and the image
    # size comes from the config rather than a literal 256.
    imgsz = cfg.model.encoder_config.img_size
    preprocess = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        Resize_Pad(imgsz, imgsz)])
    gen = TopDownGenerateTargetFewShot()
    data_cfg = dict(cfg.data_cfg)
    data_cfg['image_size'] = np.array([imgsz, imgsz])
    data_cfg['joint_weights'] = None
    data_cfg['use_different_joint_weights'] = False

    sup = json.load(open(a.support_coco, encoding='utf-8'))
    # build_support_pool reads an['file_name'], which COCO keeps on the image,
    # not the annotation -- join it on the way in, as generate_pseudo does.
    sup_name = {im['id']: im['file_name'] for im in sup['images']}
    sup_anns = [dict(an, file_name=sup_name[an['image_id']])
                for an in sup['annotations'] if an['category_id'] == a.category]
    pool = build_support_pool(sup_anns, a.img_dir, gen, data_cfg, preprocess, a.device)
    assert len(pool) > a.shots, f'need more than {a.shots} support shots, have {len(pool)}'
    print(f'support: {len(pool)} shots, {a.n_subsets} distinct subsets of {a.shots}')

    ev = json.load(open(a.eval_coco, encoding='utf-8'))
    id2name = {im['id']: im['file_name'] for im in ev['images']}
    anns = [an for an in ev['annotations'] if an['category_id'] == a.category]
    print(f'scoring {len(anns)} labelled frames\n')

    rows = []          # one per (frame, joint) with a GT annotation
    for n, an in enumerate(anns, 1):
        frame = cv2.imread(str(Path(a.eval_img_dir) / id2name[an['image_id']]))
        if frame is None:
            continue
        H, W = frame.shape[:2]

        # two-stage self-crop, exactly as generate_pseudo does, so both
        # criteria are judged on the image the deployed filter would see
        q0 = preprocess(frame).flip(0)[None].to(a.device)
        m0, _, v0 = ensemble(model, pool, q0, SKELETON, a.n_subsets, a.shots,
                             rng, a.device)
        rough = pad_to_orig(m0, H, W)
        box_pts = rough[v0] if v0.sum() >= 3 else rough
        bx0, by0, bx1, by1 = bbox_from_pts(box_pts, W, H, pad=0.3)
        x0, y0, crop = (bx0, by0, frame[by0:by1, bx0:bx1]) \
            if (bx1 - bx0 >= 5 and by1 - by0 >= 5) else (0, 0, frame)
        ch, cw = crop.shape[:2]
        q_t = preprocess(crop).flip(0)[None].to(a.device)

        mean, disp, informed = ensemble(model, pool, q_t, SKELETON,
                                        a.n_subsets, a.shots, rng, a.device)
        prop, refined, conf = predict_full(model, pool, q_t, SKELETON)

        off = np.array([x0, y0])
        p_ens = pad_to_orig(mean, ch, cw) + off
        p_prop = pad_to_orig(prop, ch, cw) + off
        p_ref = pad_to_orig(refined, ch, cw) + off

        gt = np.array(an['keypoints']).reshape(-1, 3)
        gxy, gv = gt[:, :2], gt[:, 2] > 0
        bb = an.get('bbox')
        norm = max(bb[2], bb[3]) if bb else float((gxy[gv].max(0) - gxy[gv].min(0)).max())
        for k in range(NUM_KPT):
            if not gv[k]:
                continue
            rows.append({
                'frame': id2name[an['image_id']], 'joint': k,
                'disp': float(disp[k]),
                'conf': float(conf[k]),
                'informed': int(informed[k]),
                'err_ens': float(np.linalg.norm(p_ens[k] - gxy[k]) / norm),
                'err_prop': float(np.linalg.norm(p_prop[k] - gxy[k]) / norm),
                'err_ref': float(np.linalg.norm(p_ref[k] - gxy[k]) / norm),
            })
        if n % 5 == 0:
            print(f'  {n}/{len(anns)} frames')

    if not rows:
        raise SystemExit('no scorable joints -- check --category and --eval-coco')

    if a.out:
        import csv
        with open(a.out, 'w', newline='', encoding='utf-8') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    report(rows, a)


def report(rows, a):
    disp = np.array([r['disp'] for r in rows])
    conf = np.array([r['conf'] for r in rows])
    info = np.array([r['informed'] for r in rows], bool)
    frames = np.array([r['frame'] for r in rows])
    ok_ens = np.array([r['err_ens'] for r in rows]) < a.pck_thr
    ok_prop = np.array([r['err_prop'] for r in rows]) < a.pck_thr
    ok_ref = np.array([r['err_ref'] for r in rows]) < a.pck_thr

    # A joint unannotated in some shot of every draw is uninformed: its
    # coordinate owes nothing to the support, and our criterion rejects it
    # outright. Ranking it last is how that shows up here.
    disp_rank = np.where(info, disp, np.inf)

    grid = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    d_curve = curve(disp_rank, ok_ens, True, grid)
    c_curve = curve(conf, ok_ens, False, grid)
    r_curve = curve(np.random.RandomState(0).rand(len(rows)), ok_ens, True, grid)

    cat = a.category if a.category is not None else 'from csv'
    print('\n' + '=' * 84)
    print(f'C2  dispersion vs heatmap confidence   cat={cat}  '
          f'PCK@{a.pck_thr}  n={len(rows)} scorable joints')
    print('=' * 84)
    ci = paired_ci(disp_rank, conf, ok_ens, frames, grid, a.n_boot) \
        if a.n_boot else None
    print(f'{"coverage":>9} | {"dispersion":>10} | {"heatmap":>8} | '
          f'{"random":>7} | {"ours - theirs":>13} | {"95% CI":>16}')
    print('-' * 84)
    for (g, d), (_, c), (_, r) in zip(d_curve, c_curve, r_curve):
        band = ''
        if ci:
            lo, hi = ci[g]
            band = f'[{lo:+.3f},{hi:+.3f}]' + ('' if lo <= 0 <= hi else ' *')
        print(f'{g:>9.0%} | {d:>10.3f} | {c:>8.3f} | {r:>7.3f} | '
              f'{d - c:>+13.3f} | {band:>16}')
    print('-' * 84)
    print('Read the rows where coverage matches what the filter actually keeps.')
    print('A criterion that cannot beat the random column is not a criterion.')
    print('The CI is paired and resamples frames; * marks an interval clear of')
    print('zero. Rows without a * say the claim in Section 1.3 is unsupported')
    print('at this sample size, and the paper has to say so.')

    # ---- the decision the filter actually makes is per FRAME --------------
    # Section 1.5.1 emits a frame when enough of its joints pass, so a
    # criterion is used to rank frames, not joints. Averaging over ~17 joints
    # cancels per-joint noise, and a criterion can be weak per joint and strong
    # per frame. This is the row that matches deployment; the table above is
    # the mechanism underneath it.
    #
    # Average the raw dispersion over the INFORMED joints only. disp_rank puts
    # inf on the uninformed ones so they sort last per joint, which is right
    # there and fatal here: `informed` is a property of the fixed support set,
    # so the same joints are uninformed in every frame, and a mean that
    # includes them is inf for every frame -- the ranking collapses to file
    # order and reads as "no better than random", which is not a result but a
    # bug. A frame with nothing informed still ranks last, explicitly.
    uniq = np.unique(frames)
    def _mean(vals, f, mask=None):
        sel = frames == f if mask is None else (frames == f) & mask
        return float(vals[sel].mean()) if sel.any() else np.inf
    f_disp = np.array([_mean(disp, f, info) for f in uniq])
    f_conf = np.array([_mean(conf, f, info) for f in uniq])
    f_conf = np.where(np.isfinite(f_conf), f_conf, -np.inf)   # last either way
    f_ok = np.array([_mean(ok_ens, f) for f in uniq])
    f_grid = [g for g in grid if round(g * len(uniq)) >= 3]

    def f_curve(score, low):
        order = np.argsort(score if low else -score, kind='stable')
        acc = f_ok[order]
        return [(g, float(acc[:max(1, int(round(g * len(uniq))))].mean()))
                for g in f_grid]

    print('\n' + '=' * 84)
    print(f'Per-FRAME selection, which is what the filter does   '
          f'n={len(uniq)} frames')
    print('=' * 84)
    print(f'{"kept":>9} | {"dispersion":>10} | {"heatmap":>8} | {"random":>7} |'
          f' {"ours - theirs":>13} | {"95% CI":>16}')
    print('-' * 84)
    rnd = np.random.RandomState(0).rand(len(uniq))

    # The unit of this table is the frame, so the bootstrap is a plain paired
    # resample of frames. It will be wide at n=34 -- that is the finding, not a
    # reason to print the point estimate alone and invite reading a sign off
    # noise.
    f_ci = None
    if a.n_boot:
        rs = np.random.RandomState(0)
        acc = {g: [] for g in f_grid}
        for _ in range(a.n_boot):
            b = rs.choice(len(uniq), len(uniq))
            ok_b, d_b, c_b = f_ok[b], f_disp[b], f_conf[b]

            def _c(score, low):
                o = np.argsort(score if low else -score, kind='stable')
                z = ok_b[o]
                return {g: float(z[:max(1, int(round(g * len(b))))].mean())
                        for g in f_grid}
            d, c = _c(d_b, True), _c(c_b, False)
            for g in f_grid:
                acc[g].append(d[g] - c[g])
        f_ci = {g: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
                for g, v in acc.items()}

    for (g, d), (_, c), (_, r) in zip(f_curve(f_disp, True),
                                      f_curve(f_conf, False),
                                      f_curve(rnd, True)):
        band = ''
        if f_ci:
            lo, hi = f_ci[g]
            band = f'[{lo:+.3f},{hi:+.3f}]' + ('' if lo <= 0 <= hi else ' *')
        print(f'{g:>9.0%} | {d:>10.3f} | {c:>8.3f} | {r:>7.3f} | '
              f'{d - c:>+13.3f} | {band:>16}')
    print('-' * 84)
    print('Accuracy here is the FRACTION of a kept frame\'s joints that are')
    print('correct, averaged over kept frames -- what self-training consumes.')

    print('\n' + '=' * 84)
    print('Side question: which coordinate is being scored?')
    print('=' * 84)
    print(f'  ensemble mean of {a.n_subsets} subsets   PCK@{a.pck_thr} = {ok_ens.mean():.3f}')
    print(f'  proposal, full support            PCK@{a.pck_thr} = {ok_prop.mean():.3f}'
          '   <- what predict() returns today')
    print(f'  final decoder layer, full support PCK@{a.pck_thr} = {ok_ref.mean():.3f}')
    print('  generate_pseudo.predict() slices points[:21], which is the')
    print('  proposal; the graph-transformer layers are discarded. If the last')
    print('  row is higher, every number in the paper is understated.')

    if a.out:
        print(f'\nper-joint rows -> {a.out}')


if __name__ == '__main__':
    main()
