#!/usr/bin/env bash
# Render 1-support / 1-query predictions, with the support chosen to be the
# POSE NEAREST each query. Several characters in one call.
#
#   bash viz_pairs.sh                        # mickey minnie pink_panther, 5 pairs each
#   bash viz_pairs.sh mickey                 # one character
#   bash viz_pairs.sh "mickey goofy" 8       # a set, 8 pairs each
#
# WHY NEAREST-POSE, AND WHY K=1
# -----------------------------
# The question these pictures answer is whether the model fails because the
# support does not MATCH the query, rather than because the character is hard.
# demo_batch.py already picks, for each query, the support whose bbox-normalised
# keypoints are closest to it (`pose_dist`), so K=1 shows the model at its best
# case: exactly one shot, and the most similar one available.
#
# If the predictions are good here and poor at K=5, the aggregation is losing
# something the single best shot already had -- which is the claim the whole
# attn_set line rests on, in a form you can see rather than infer from a table.
set -euo pipefail

CHARS=${1:-mickey minnie pink_panther}
PER=${2:-5}

# Characters live in different jsons: the held-out ones have their own, the
# source ones share coco_val.json. The category id is what tells them apart
# once the json is open, which is why both travel together here.
#   name|category id|coco json|image dir     -- relative to $ROOT unless absolute
ROWS="
mickey|6|data/coco_mickey.json|data/mickey_eval/images
minnie|8|data/coco_minnie.json|data/mickey_eval/images
goofy|7|data/coco_goofy.json|data/goofy_eval/images
tom|1|data/merged/coco_val.json|data/merged/images/val
jerry|2|data/merged/coco_val.json|data/merged/images/val
bugs_bunny|3|data/merged/coco_val.json|data/merged/images/val
pink_panther|4|data/merged/coco_val.json|data/merged/images/val
sylvester|5|data/merged/coco_val.json|data/merged/images/val
"

KIN=${KIN:-/kaggle/input}
if [ -d "$KIN" ] && [ "${KEEP_PATHS:-0}" != "1" ]; then
  for v in ROOT OURS OUT PY CKPT; do
    if [ -n "${!v:-}" ]; then echo "  ignoring inherited $v=${!v}"; fi
    unset "$v"
  done
fi

: "${ROOT:=$(cd "$(dirname "$0")" && pwd)}"
: "${OURS:=$ROOT/PoseAnything_ours}"
if [ -d "$KIN" ]; then
  : "${OUT:=/kaggle/working/viz}"
  : "${PY:=/kaggle/temp/env/bin/python}"
  find1 () { find "$KIN" -name "$1" 2>/dev/null | sort | head -1; }
  : "${CKPT:=$(find1 best_PCK_epoch_40.pth)}"
else
  : "${OUT:=$ROOT/viz}"
  : "${PY:=python}"
  : "${CKPT:=$ROOT/data/ckpt_slim/selftrain_r4_ep40.pth}"
fi
: "${CONFIG:=configs/cartoon/selftrain.py}"
: "${SHOTS:=1}"

echo "=== checks ==="
printf '  %-11s %s\n' checkpoint "$CKPT" out "$OUT" chars "$CHARS" 'pairs each' "$PER"
[ -e "$CKPT" ] || { echo "MISSING: $CKPT -- set \$CKPT"; exit 1; }
cd "$OURS"
"$PY" setup.py develop >/dev/null 2>&1 || true
export MPLBACKEND=Agg

# Resolve a path against $ROOT unless it is already absolute, and look in
# $KIN by filename when the repo-relative guess is not there (Kaggle).
#
# It must ALWAYS return 0. Ending on a failed test makes the function's exit
# status non-zero, which under `set -e` kills the script inside the $( ) that
# called it -- no message, no line number, just a run that stops after the
# checks as though it had finished.
resolve () {  # resolve <path>; prints nothing if not found
  case "$1" in /*) [ -e "$1" ] && { echo "$1"; return 0; } ;; esac
  [ -e "$ROOT/$1" ] && { echo "$ROOT/$1"; return 0; }
  if [ -d "$KIN" ]; then
    find "$KIN" -name "$(basename "$1")" 2>/dev/null | sort | head -1
  fi
  return 0
}

# The image directory cannot be resolved by name. Under /kaggle/input there are
# several directories called "images", one per eval dataset, and matching the
# first one silently hands Mickey's annotations Goofy's pictures -- which shows
# up far away as `imread` returning None.
#
# So the json decides: take a file_name out of it and keep only a candidate
# directory that actually holds that file.
first_image () { "$PY" - "$1" <<'EOF'
import json, sys
print(json.load(open(sys.argv[1]))['images'][0]['file_name'])
EOF
}

resolve_imgs () {  # resolve_imgs <relative dir> <resolved json>
  rel=$1; ann=$2
  fname=$(first_image "$ann" 2>/dev/null) || return 0
  [ -n "$fname" ] || return 0
  # last two components, e.g. mickey_eval/images. (`rev` is not everywhere.)
  tail2=$(echo "$rel" | awk -F/ '{ if (NF>1) print $(NF-1)"/"$NF; else print $NF }')
  {
    case "$rel" in /*) echo "$rel" ;; esac
    echo "$ROOT/$rel"
    echo "$(dirname "$ann")/images"
    echo "$(dirname "$ann")"
    if [ -d "$KIN" ]; then
      find "$KIN" -type d -path "*/$tail2" 2>/dev/null | sort
      find "$KIN" -type d -name "$(basename "$rel")" 2>/dev/null | sort
    fi
  } | while read -r cand; do
    if [ -n "$cand" ] && [ -e "$cand/$fname" ]; then echo "$cand"; break; fi
  done | head -1
  return 0
}

FAILED=
for name in $CHARS; do
  row=$(printf '%s\n' "$ROWS" | grep "^$name|" || true)
  [ -n "$row" ] || { echo "!! unknown character '$name' -- add a row to \$ROWS"; FAILED="$FAILED $name"; continue; }
  cat_id=$(echo "$row" | cut -d'|' -f2)
  ann=$(resolve "$(echo "$row" | cut -d'|' -f3)")
  imgs=
  [ -n "$ann" ] && imgs=$(resolve_imgs "$(echo "$row" | cut -d'|' -f4)" "$ann")

  echo
  echo "=== $name (category $cat_id) ==="
  if [ -z "$ann" ] || [ -z "$imgs" ]; then
    echo "!! could not resolve the json or image dir for $name -- skipping"
    if [ -z "$ann" ]; then
      echo "   json NOT found: $(echo "$row" | cut -d'|' -f3)"
    else
      echo "   json ok:  $ann"
      echo "   but no directory holds its images (looked for $(first_image "$ann" 2>/dev/null))"
    fi
    FAILED="$FAILED $name"; continue
  fi
  printf '  %-6s %s\n' ann "$ann" imgs "$imgs"

  # One character does not stop the others: these are for looking at, and a
  # missing dataset for one is no reason to lose the two that are present.
  if "$PY" demo_batch.py --config "$CONFIG" --checkpoint "$CKPT" \
        --ann "$ann" --img-dir "$imgs" --category "$cat_id" \
        --num-shots "$SHOTS" --per-cat "$PER" \
        --outdir "$OUT/$name" 2>&1 | tail -6; then
    # One sheet per character: each support beside its own prediction, one row
    # per query. demo_batch writes two files per query, so five queries is ten
    # files with nothing saying which support produced which prediction.
    "$PY" tools/montage.py "$OUT/$name" -o "$OUT/sheet_$name.png" \
          -t "$name  (category $cat_id, K=$SHOTS, $(basename "$CKPT"))" || true
  else
    echo "!! $name FAILED -- continuing"
    FAILED="$FAILED $name"
  fi
done

echo
echo "================ done ================"
echo "One sheet per character -- this is what to look at and what to send:"
ls -1 "$OUT"/sheet_*.png 2>/dev/null | sed 's/^/  /' || echo "  (none)"
echo
echo "Each row is ONE support (its pose nearest the query) beside the"
echo "prediction on that query. If these look good while the K=5 numbers do"
echo "not, the aggregation is losing what the single best shot already had."
echo
echo "To see them in a notebook:"
echo "  from IPython.display import Image, display"
echo "  for p in sorted(__import__('glob').glob('$OUT/sheet_*.png')): display(Image(p))"
[ -z "$FAILED" ] || { echo; echo "!! failed:$FAILED"; exit 1; }
