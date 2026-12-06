#!/usr/bin/env bash
# Assemble the Kaggle upload folder for one or more characters, and refuse to
# build a broken one.
#
#   bash kaggle/pack_eval_data.sh mickey:6 minnie:8
#   IMGS=data/goofy/frames bash kaggle/pack_eval_data.sh goofy:7
#
# Each argument is <name>:<category_id>. The json is taken from
# data/coco_<name>.json unless COCO_DIR says otherwise.
#
# Set UNLAB to also pack an unlabelled pool for self-training, which base+TTA
# does not need but train_pseudo.sh does:
#
#   UNLAB=data/mickey_mouse/frames_other bash kaggle/pack_eval_data.sh mickey:6 minnie:8
#
# Then version the dataset -- do NOT create a new one, or the notebook ends up
# pointing at a stale slug and the gallery fills with near-duplicates:
#
#   kaggle datasets version -p up -m "add mickey + minnie eval" --dir-mode zip
#
# First time only:
#   kaggle datasets init -p up      # edit id: <user>/<slug>
#   kaggle datasets create -p up --dir-mode zip
set -eu

HERE=$(cd "$(dirname "$0")/.." && pwd)
OUT=${OUT:-$HERE/up}
COCO_DIR=${COCO_DIR:-$HERE/data}
IMGS=${IMGS:-$HERE/data/mickey_mouse/frames}
SHOTS=${SHOTS:-5}

[ $# -gt 0 ] || { echo "usage: $0 <name>:<cat> [<name>:<cat> ...]" >&2; exit 1; }
[ -d "$IMGS" ] || { echo "missing image dir: $IMGS  (set IMGS=)" >&2; exit 1; }

# Make every path absolute before using it. The preflight below runs from
# PoseAnything_ours/, so a relative IMGS resolves against the wrong directory
# there -- and the way it fails is the worst kind: preflight reports "59 image
# files are missing" about images that are perfectly fine, which reads as a
# broken dataset rather than a broken flag.
IMGS=$(cd "$IMGS" && pwd)
[ -n "${UNLAB:-}" ] && UNLAB=$(cd "$UNLAB" && pwd)
case $COCO_DIR in /*) ;; *) COCO_DIR=$(cd "$COCO_DIR" && pwd) ;; esac
case $OUT in /*) ;; *) OUT=$PWD/$OUT ;; esac

rm -rf "$OUT"
mkdir -p "$OUT/images"

# Only top-level jpgs. A plain `cp -r` would drag in frames/_rejected, which is
# how a 31 MB upload turns into 146 MB of images nothing references.
cp "$IMGS"/*.jpg "$OUT/images/"

for spec in "$@"; do
    name=${spec%%:*}
    cat=${spec##*:}
    [ "$name" != "$cat" ] || { echo "bad argument '$spec', want <name>:<cat>" >&2; exit 1; }

    src=$COCO_DIR/coco_${name}.json
    [ -f "$src" ] || { echo "missing: $src" >&2; exit 1; }

    # Catch what the loader would drop in silence, here rather than after the
    # Kaggle session has already started.
    ( cd "$HERE/PoseAnything_ours" \
      && python tools/preflight_character.py "$src" "$cat" --img-dir "$IMGS" --shots "$SHOTS" )

    cp "$src" "$OUT/"
    echo
done

# The unlabelled pool, if one was asked for. It must share no filename with
# the annotated images: generate_pseudo.py would then pseudo-label a frame that
# the evaluator also uses as a query, and the "held-out" score would be
# measured on an image the model trained on. Checked, not assumed.
if [ -n "${UNLAB:-}" ]; then
    [ -d "$UNLAB" ] || { echo "missing unlabelled dir: $UNLAB" >&2; exit 1; }
    mkdir -p "$OUT/unlabeled"
    cp "$UNLAB"/*.jpg "$OUT/unlabeled/"
    python - "$OUT" <<'PY'
import os, sys
out = sys.argv[1]
lab = set(os.listdir(os.path.join(out, 'images')))
unl = set(os.listdir(os.path.join(out, 'unlabeled')))
both = lab & unl
if both:
    raise SystemExit('%d frames are in BOTH images/ and unlabeled/, first: %s\n'
                     'Pseudo-labelling a query image invalidates the held-out '
                     'score. Remove them from the unlabelled pool.'
                     % (len(both), sorted(both)[:3]))
print('unlabelled pool: %d frames, no overlap with the %d annotated' % (len(unl), len(lab)))
PY
    echo
fi

python - "$OUT" <<'PY'
import json, os, sys
out = sys.argv[1]
have = set(os.listdir(os.path.join(out, 'images')))
ref = set()
for f in sorted(os.listdir(out)):
    if not f.endswith('.json'):
        continue
    d = json.load(open(os.path.join(out, f), encoding='utf-8'))
    names = {i['file_name'] for i in d['images']}
    missing = names - have
    if missing:
        raise SystemExit('%s references %d images that were not packed, first: %s'
                         % (f, len(missing), sorted(missing)[:3]))
    ref |= names
print('packed %d images, %d referenced, %d spare' % (len(have), len(ref), len(have - ref)))
PY

du -sh "$OUT"
echo
echo "upload with:"
echo "  kaggle datasets version -p $OUT -m \"<what changed>\" --dir-mode zip"
