"""Second-pass CLIP filter over folders of mined frames.

Does the three things a single pass over a video cannot do well:

  1. SPLIT characters that look alike. Mickey and Minnie are both small black
     mice; scoring each against its own prompt independently calls almost
     every frame both of them. So the characters compete in ONE softmax and
     each frame goes to the winner by a margin -- the only thing that can
     separate two characters mined out of the same episode.

  2. ENFORCE full body. The mining pass keeps nearly everything here
     (805 Mickey frames, 5 dropped as not-full-body), because its threshold
     is loose and its prompt is short. Keypoints on a frame whose legs are
     off-screen are not wrong, they are absent -- and they arrive as
     invisible joints that shrink every K-shot episode that uses them.

  3. DROP near-duplicates by MEANING, not by pixels. Mining compares
     consecutive frames, so a pose that recurs after a cut survives as many
     times as it recurs. Two frames whose CLIP embeddings agree above
     --dedup-sim are the same picture to the model, and the second one
     teaches it nothing.

With --crop it does all three PER CHARACTER instead of per frame. An
open-vocabulary detector finds the characters, and every decision above is
then made on a crop holding one of them. This matters most where the two
characters share the screen, which in a Mickey-and-Minnie cartoon is most of
the time: asked which character a frame showing both of them is, CLIP can
only be wrong, and such a frame is otherwise thrown away.

The detector only localises; it never names anyone. Open-vocabulary detection
on cartoons is not reliable enough to tell two mice apart, so its prompts are
deliberately generic and identity is decided by CLIP on the crop.

MEASURED, AND IT DOES NOT WORK ON THIS DATA. On 60 Mickey-and-Minnie frames,
yolov8s-worldv2 found no box at all in 50 of them: it is trained on photos and
a flat cartoon is out of its distribution. Of the 7 crops that survived, one
full-body Minnie -- bow, polka-dot dress, heels -- was filed as Mickey, and a
head close-up passed --body-thresh 0.5. So on cartoons this path fails three
times over: detection, identity, and the full-body check.

Keep --crop for a character a detector can actually find. For Mickey and
Minnie, do not separate them automatically at all: annotate the whole frames
in CVAT with one label per character. CVAT holds several instances per image,
COCO wants exactly that, and a human telling two mice apart is the only part
of this that is reliable. It also avoids the reason split_mickey_minnie.py had
to exist -- both characters sharing one CVAT label.

Nothing is deleted: every rejected frame moves to <out>/_rejected/<reason>/.

  python refilter_clip.py --dir data/mickey_batch2 data/minnie_batch2 \
      --char "mickey mouse" "minnie mouse" \
      --body-thresh 0.65 --dedup-sim 0.93

  python refilter_clip.py --dir data/mm_pool --crop \
      --char "mickey mouse" "minnie mouse" --out data/mm_crops
"""
import argparse
import re
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image


def slug(s):
    return re.sub(r'[^a-z0-9]+', '_', s.lower()).strip('_')


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter == 0:
        return 0.0
    ar = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ar if ar else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', nargs='+', required=True,
                    help='folders of frames; all are pooled and then re-split '
                         'by character, so having mined each character into '
                         'its own folder first does no harm')
    ap.add_argument('--char', nargs='+', required=True,
                    help='the characters to tell apart. With one, this is just '
                         'a stricter filter; with two or more they compete.')
    ap.add_argument('--out', default=None,
                    help='where the per-character folders go '
                         '(default: beside the first --dir)')
    ap.add_argument('--clip-model', default='ViT-B/32')
    ap.add_argument('--char-thresh', type=float, default=0.55,
                    help='min probability for the winning character')
    ap.add_argument('--margin', type=float, default=0.15,
                    help='how far the winner must beat the runner-up. A frame '
                         'inside the margin is ambiguous and is rejected; 0 '
                         'sends every frame to whichever character scored '
                         'higher, for sorting by hand afterwards.')
    ap.add_argument('--body-thresh', type=float, default=0.65,
                    help='min probability the frame is a full body, head to '
                         'feet; 0 disables the check')
    ap.add_argument('--solo-thresh', type=float, default=0.5,
                    help='min probability only one character is in frame; '
                         '0 disables the check')
    ap.add_argument('--dedup-sim', type=float, default=0.93,
                    help='drop a frame whose CLIP embedding is this close to '
                         'one already kept; 1.0 disables')
    ap.add_argument('--keep-frames', action='store_true',
                    help='with --crop: write the WHOLE frame plus a sidecar\n'
                         'boxes.json of {frame: [{char, bbox, prob, rel_h}]}, '
                         'instead of the cropped image. The crop is how CLIP '
                         'decides identity, but a crop is the wrong thing to '
                         'annotate: its coordinates cannot be reproduced from '
                         'a video id, and a model trained on full frames with '
                         'a bbox is not comparable to one scored on tight '
                         'crops. Keep the frame, keep the box, throw the crop '
                         'away.')
    ap.add_argument('--crop', action='store_true',
                    help='detect the characters and judge each CROP instead of '
                         'the whole frame, so a frame holding both of them '
                         'yields one image per character instead of none')
    ap.add_argument('--detector', default='yolov8s-worldv2.pt')
    ap.add_argument('--det-classes', nargs='+',
                    default=['cartoon character', 'cartoon mouse',
                             'cartoon animal character'],
                    help='what the detector looks for. Deliberately generic: '
                         'it localises, CLIP decides who it is.')
    ap.add_argument('--det-conf', type=float, default=0.05)
    ap.add_argument('--min-box', type=float, default=0.18,
                    help='drop boxes shorter than this fraction of the frame '
                         'height; tiny ones carry no usable pose')
    ap.add_argument('--pad', type=float, default=0.08,
                    help='margin around a box, as a fraction of its size')
    a = ap.parse_args()

    import clip
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, preprocess = clip.load(a.clip_model, device=device)
    print('[clip] %s on %s' % (a.clip_model, device))
    print('[chars] %s' % ', '.join(a.char))

    def enc(prompts):
        with torch.no_grad():
            t = clip.tokenize(prompts).to(device)
            f = model.encode_text(t)
            return f / f.norm(dim=-1, keepdim=True)

    # One softmax over every character plus the traps. The characters share a
    # distribution on purpose: that is what makes them compete.
    TRAPS = ['a cartoon background with no character in it',
             'cartoon title text, a logo or end credits on screen',
             'some other cartoon character']
    presence = enc(['a clear view of %s, a cartoon character' % c for c in a.char]
                   + TRAPS)
    body = enc(['the whole body of a cartoon character, head to feet, legs and '
                'feet visible, standing or walking, full body shot',
                'a close-up of a face, or only the head and shoulders',
                'only the upper half of the body, legs not visible'])
    solo = enc(['exactly one cartoon character in the scene, alone',
                'two or more cartoon characters together in the scene'])

    out_root = Path(a.out) if a.out else Path(a.dir[0]).parent
    dirs = [Path(d) for d in a.dir]
    imgs = sorted(p for d in dirs for p in d.glob('*.jpg'))
    if not imgs:
        raise SystemExit('no .jpg in %s' % ', '.join(a.dir))
    print('[input] %d frames from %d folder(s)' % (len(imgs), len(dirs)))

    frame_boxes = {}
    rej_root = out_root / '_rejected'
    counts = {'nochar': 0, 'ambiguous': 0, 'notbody': 0, 'multi': 0, 'dup': 0}

    def reject(p, why):
        d = rej_root / why
        d.mkdir(parents=True, exist_ok=True)
        shutil.move(str(p), str(d / p.name))
        counts[why] += 1

    detector = None
    if a.crop:
        from ultralytics import YOLOWorld
        detector = YOLOWorld(a.detector)
        detector.set_classes(a.det_classes)
        counts['nobox'] = 0
        print('[detector] %s looking for: %s' % (a.detector, ', '.join(a.det_classes)))

    def boxes_in(img):
        """Character boxes, padded and clipped, largest first."""
        H, W = img.shape[:2]
        r = detector.predict(img, conf=a.det_conf, verbose=False)[0]
        out = []
        for b in r.boxes.xyxy.cpu().numpy():
            x1, y1, x2, y2 = b
            if (y2 - y1) < a.min_box * H:
                continue
            px, py = a.pad * (x2 - x1), a.pad * (y2 - y1)
            out.append((max(0, int(x1 - px)), max(0, int(y1 - py)),
                        min(W, int(x2 + px)), min(H, int(y2 + py))))
        # One character picked up by two of the generic prompts arrives as two
        # near-identical boxes; keep the larger and drop anything overlapping it.
        out.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
        keep = []
        for b in out:
            if all(iou(b, k) < 0.5 for k in keep):
                keep.append(b)
        return keep

    def embed(img_bgr):
        pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        im = preprocess(pil).unsqueeze(0).to(device)
        with torch.no_grad():
            f = model.encode_image(im)
            return f / f.norm(dim=-1, keepdim=True)

    seen = {c: [] for c in a.char}      # kept embeddings, for the dedup check
    kept = {c: 0 for c in a.char}

    for i, p in enumerate(imgs, 1):
        if i % 200 == 0:
            print('  %d/%d' % (i, len(imgs)))
        img = cv2.imread(str(p))
        if img is None:
            continue

        if detector is not None:
            crops = [(img[y1:y2, x1:x2], '_b%d' % j, (x1, y1, x2, y2))
                     for j, (x1, y1, x2, y2) in enumerate(boxes_in(img))]
            if not crops:
                reject(p, 'nobox')
                continue
        else:
            crops = [(img, '', None)]

        placed = False
        for crop, tag, box in crops:
            if crop.size == 0:
                continue
            f = embed(crop)
            with torch.no_grad():
                pp = (100 * f @ presence.T).softmax(-1)[0]
                bb = (100 * f @ body.T).softmax(-1)[0]
                ss = (100 * f @ solo.T).softmax(-1)[0]

            probs = pp[:len(a.char)]
            win = int(probs.argmax())
            best = float(probs[win])
            runner = (float(probs.sort(descending=True).values[1])
                      if len(a.char) > 1 else 0.0)
            if int(pp.argmax()) >= len(a.char) or best < a.char_thresh:
                why = 'nochar'
            elif len(a.char) > 1 and a.margin > 0 and best - runner < a.margin:
                why = 'ambiguous'
            elif a.body_thresh > 0 and (int(bb.argmax()) != 0
                                        or float(bb[0]) < a.body_thresh):
                why = 'notbody'
            elif a.solo_thresh > 0 and float(ss[0]) < a.solo_thresh:
                why = 'multi'
            else:
                why = None

            char = a.char[win]
            if why is None and a.dedup_sim < 1.0 and seen[char]:
                if float((torch.cat(seen[char]) @ f.T).max()) >= a.dedup_sim:
                    why = 'dup'

            if why is not None:
                if detector is not None:
                    # A rejected crop is worth keeping only as evidence about a
                    # threshold, and only the whole frame can be moved once.
                    d = rej_root / why
                    d.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(d / (p.stem + tag + '.jpg')), crop)
                    counts[why] += 1
                continue

            seen[char].append(f)
            dst = out_root / slug(char)
            dst.mkdir(parents=True, exist_ok=True)
            if detector is not None and a.keep_frames:
                H0, W0 = img.shape[:2]
                x1, y1, x2, y2 = box
                frame_boxes.setdefault(p.name, []).append(
                    {'char': char, 'bbox': [int(x1), int(y1), int(x2), int(y2)],
                     'prob': round(best, 3), 'rel_h': round((y2 - y1) / H0, 3)})
                shutil.copy2(str(p), str(dst / p.name))
            elif detector is not None:
                cv2.imwrite(str(dst / (p.stem + tag + '.jpg')), crop)
            else:
                shutil.move(str(p), str(dst / p.name))
            kept[char] += 1
            placed = True

        if detector is None and not placed:
            reject(p, why)

    if a.keep_frames:
        out_root.mkdir(parents=True, exist_ok=True)
        import json as _json
        _json.dump(frame_boxes, open(out_root / 'boxes.json', 'w'), indent=1)
        print('\n[boxes] %d frames -> %s' % (len(frame_boxes), out_root / 'boxes.json'))
    print()
    print('[done]')
    for c in a.char:
        print('  %-16s %4d  -> %s' % (c, kept[c], out_root / slug(c)))
    print('  rejected: ' + ', '.join('%d %s' % (v, k) for k, v in counts.items()))
    print('  nothing deleted; see %s' % rej_root)
    if detector is not None:
        if a.keep_frames:
            print('  frames were COPIED; %s is untouched' % ', '.join(a.dir))
        else:
            print('  NOTE: frames were MOVED out of %s, not copied -- the\n'
                  '        source folder is now empty of everything sorted.'
                  % ', '.join(a.dir))


if __name__ == '__main__':
    main()
