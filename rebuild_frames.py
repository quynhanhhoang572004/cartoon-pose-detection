"""Rebuild the dataset's images from provenance.json.

The annotations are ours to publish; the frames are not. So the release ships
coordinates plus this script, and the frames are reconstructed locally from
the public videos -- the same arrangement Kinetics, AVA and YouTube-8M use.

What makes a frame reproducible is (video_id, fps, frame_index), and nothing
else. An earlier version of provenance.json recorded the detector's box INDEX
instead of its coordinates, which silently required rerunning the exact
detector; and a sha256 of our own jpeg, which no re-download can ever match
because YouTube re-encodes. Neither is a specification. Both are gone.

    pip install yt-dlp          # plus ffmpeg on PATH
    python rebuild_frames.py --provenance provenance.json --out data

Frames land in <out>/<char>_eval/images (annotated) and <out>/<char>_frames
(unlabelled adaptation pool), matching what train_pseudo.sh expects.

If a video has been taken down the script says so and carries on; there is no
technical remedy for that, which is why the paper's headline number should
rest on a public benchmark rather than on these clips.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict


def download(video_id, dest):
    url = f'https://www.youtube.com/watch?v={video_id}'
    cmd = ['yt-dlp', '--no-update', '--no-playlist']
    for rt in ('deno', 'node', 'bun'):
        if shutil.which(rt):
            cmd += ['--js-runtimes', rt]
            break
    # Format 18 is long retired and the DASH ids rotate; let yt-dlp pick any
    # <=720p stream. Audio is irrelevant to frames, so a video-only stream is
    # a perfectly good fallback rather than a failure.
    cmd += ['-f', 'b[height<=720]/bv*[height<=720]/bv*/b',
            '--merge-output-format', 'mp4', '-o', dest, url]
    return subprocess.run(cmd).returncode == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--provenance', default='data/provenance.json')
    ap.add_argument('--out', default='data')
    ap.add_argument('--videos', default=None,
                    help='folder of already-downloaded <video_id>.mp4, to skip '
                         'the download')
    a = ap.parse_args()

    prov = json.load(open(a.provenance, encoding='utf-8'))
    by_video = defaultdict(list)
    for name, m in prov.items():
        by_video[(m['video_id'], m['fps'])].append((m['frame_index'], name, m))

    missing = []
    for (vid, fps), items in sorted(by_video.items()):
        print(f'[{vid}] fps={fps:g}, {len(items)} frames')
        with tempfile.TemporaryDirectory() as work:
            mp4 = os.path.join(a.videos, vid + '.mp4') if a.videos else None
            if not (mp4 and os.path.exists(mp4)):
                mp4 = os.path.join(work, 'v.mp4')
                if not download(vid, mp4):
                    print(f'  UNAVAILABLE: {vid} could not be downloaded')
                    missing += [n for _, n, _ in items]
                    continue
            raw = os.path.join(work, 'raw')
            os.makedirs(raw)
            subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error',
                            '-i', mp4, '-vf', f'fps={fps:g}', '-q:v', '2',
                            os.path.join(raw, 'f_%06d.jpg')], check=True)
            for idx, name, m in items:
                src = os.path.join(raw, f'f_{idx:06d}.jpg')
                if not os.path.exists(src):
                    missing.append(name)
                    continue
                for ch in m['characters']:
                    sub = (f'{ch}_eval/images' if m['role'] == 'eval'
                           else f'{ch}_frames')
                    d = os.path.join(a.out, sub)
                    os.makedirs(d, exist_ok=True)
                    shutil.copy2(src, os.path.join(d, name))

    done = len(prov) - len(missing)
    print(f'\nrebuilt {done}/{len(prov)} frames into {a.out}')
    if missing:
        print(f'{len(missing)} could not be rebuilt (video gone or re-cut):')
        for n in missing[:10]:
            print('   ', n)
        sys.exit(1)
    print('run verify_dataset.py next')


if __name__ == '__main__':
    main()
