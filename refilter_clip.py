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

Nothing is deleted: every rejected frame moves to <out>/_rejected/<reason>/.

  python refilter_clip.py --dir data/mickey_batch2 data/minnie_batch2 \
      --char "mickey mouse" "minnie mouse" \
      --body-thresh 0.65 --dedup-sim 0.93
"""
import argparse
import re
import shutil
from pathlib import Path

import cv2
import torch
from PIL import Image


def slug(s):
    return re.sub(r'[^a-z0-9]+', '_', s.lower()).strip('_')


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
                    help='how far the winner must beat the runner-up. This is '
                         'what separates Mickey from Minnie; a frame inside '
                         'the margin is ambiguous and is rejected.')
    ap.add_argument('--body-thresh', type=float, default=0.65,
                    help='min probability the frame is a full body, head to feet')
    ap.add_argument('--solo-thresh', type=float, default=0.5,
                    help='min probability only one character is in frame; '
                         '0 disables the check')
    ap.add_argument('--dedup-sim', type=float, default=0.93,
                    help='drop a frame whose CLIP embedding is this close to '
                         'one already kept; 1.0 disables')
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

    rej_root = out_root / '_rejected'
    counts = {'nochar': 0, 'ambiguous': 0, 'notbody': 0, 'multi': 0, 'dup': 0}

    def reject(p, why):
        d = rej_root / why
        d.mkdir(parents=True, exist_ok=True)
        shutil.move(str(p), str(d / p.name))
        counts[why] += 1

    seen = {c: [] for c in a.char}      # kept embeddings, for the dedup check
    kept = {c: 0 for c in a.char}

    for i, p in enumerate(imgs, 1):
        if i % 200 == 0:
            print('  %d/%d' % (i, len(imgs)))
        img = cv2.imread(str(p))
        if img is None:
            continue
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        im = preprocess(pil).unsqueeze(0).to(device)
        with torch.no_grad():
            f = model.encode_image(im)
            f = f / f.norm(dim=-1, keepdim=True)
            pp = (100 * f @ presence.T).softmax(-1)[0]
            bb = (100 * f @ body.T).softmax(-1)[0]
            ss = (100 * f @ solo.T).softmax(-1)[0]

        probs = pp[:len(a.char)]
        win = int(probs.argmax())
        best = float(probs[win])
        runner = float(probs.sort(descending=True).values[1]) if len(a.char) > 1 else 0.0
        if int(pp.argmax()) >= len(a.char) or best < a.char_thresh:
            reject(p, 'nochar')
            continue
        if len(a.char) > 1 and best - runner < a.margin:
            reject(p, 'ambiguous')
            continue
        if int(bb.argmax()) != 0 or float(bb[0]) < a.body_thresh:
            reject(p, 'notbody')
            continue
        if a.solo_thresh > 0 and float(ss[0]) < a.solo_thresh:
            reject(p, 'multi')
            continue

        char = a.char[win]
        if a.dedup_sim < 1.0 and seen[char]:
            sims = torch.cat(seen[char]) @ f.T
            if float(sims.max()) >= a.dedup_sim:
                reject(p, 'dup')
                continue
        seen[char].append(f)

        dst = out_root / slug(char)
        dst.mkdir(parents=True, exist_ok=True)
        shutil.move(str(p), str(dst / p.name))
        kept[char] += 1

    print()
    print('[done]')
    for c in a.char:
        print('  %-16s %4d  -> %s' % (c, kept[c], out_root / slug(c)))
    print('  rejected: ' + ', '.join('%d %s' % (v, k) for k, v in counts.items()))
    print('  nothing deleted; see %s' % rej_root)


if __name__ == '__main__':
    main()
