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
