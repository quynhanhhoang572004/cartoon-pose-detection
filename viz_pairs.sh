#!/usr/bin/env bash
# Render 1-support / 1-query predictions, with the support chosen to be the
# POSE NEAREST each query. Several characters in one call.
#
#   bash viz_pairs.sh                        # mickey minnie pink_panther, 5 pairs each
#   bash viz_pairs.sh mickey                 # one character
#   bash viz_pairs.sh "mickey goofy" 8       # a set, 8 pairs each
#
# Each character is drawn by ITS OWN model: a held-out character by the run
# that self-trained on it, a source character by the base checkpoint. The
# search is automatic; CKPT_<name>=... overrides it, $CKPT sets the base.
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
#   name|category id|coco json|image dir|self? -- paths relative to $ROOT
#
# The last field is what the character's pictures must come FROM. A held-out
# character (self) was adapted by self-training, so showing it through the base
# checkpoint shows a model that never saw it -- which looks like a failure of
# the method rather than of the checkpoint choice. A source character (source)
# is in the base model already and has no self-trained run of its own.
ROWS="
mickey|6|data/coco_mickey.json|data/mickey_eval/images|self
minnie|8|data/coco_minnie.json|data/mickey_eval/images|self
goofy|7|data/coco_goofy.json|data/goofy_eval/images|self
tom|1|data/merged/coco_val.json|data/merged/images/val|source
jerry|2|data/merged/coco_val.json|data/merged/images/val|source
bugs_bunny|3|data/merged/coco_val.json|data/merged/images/val|source
pink_panther|4|data/merged/coco_val.json|data/merged/images/val|source
sylvester|5|data/merged/coco_val.json|data/merged/images/val|source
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
  find1 () { hits=$(find "$KIN" -name "$1" 2>/dev/null | sort); [ -z "$hits" ] || printf '%s
' "$hits" | sed -n 1p; }
  # The base is what self-training round 1 starts from -- train_pseudo.sh:
  #   BASE=$OURS/work_dirs/selftrain_r4/best_PCK_epoch_40.pth
  # not cartoon_test_ckpt.pth, which is an earlier model.
  : "${CKPT:=$(find1 best_PCK_epoch_40.pth)}"
  : "${CKPT:=$(find1 cartoon_test_ckpt.pth)}"
else
  : "${OUT:=$ROOT/viz}"
  : "${PY:=python}"
  : "${CKPT:=$ROOT/data/ckpt_slim/selftrain_r4_ep40.pth}"
fi
: "${CONFIG:=configs/cartoon/selftrain.py}"
: "${SHOTS:=1}"   # one K, or several: SHOTS="1 3 5 10" sweeps them
# RENDER=0 rebuilds the sheets from pictures already on disk. Rendering is the
# slow half and it does not change when only the layout does.
: "${RENDER:=1}"

echo "=== checks ==="
printf '  %-11s %s\n' 'ckpt (base)' "$CKPT" out "$OUT" chars "$CHARS" 'pairs each' "$PER"
if [ -z "$CKPT" ] || [ ! -e "$CKPT" ]; then
  echo "  (no base checkpoint: $CKPT) -- fine while every character below has"
  echo "  a self-trained one of its own; set \$CKPT if one does not"
  CKPT=
fi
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
    # `find | sort | head -1` makes head close the pipe under sort, which then
    # prints "Broken pipe" over the output that matters. Collect, then cut.
    hits=$(find "$KIN" -name "$(basename "$1")" 2>/dev/null | sort)
    [ -z "$hits" ] || printf '%s
' "$hits" | sed -n 1p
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
  cands=$({
    case "$rel" in /*) echo "$rel" ;; esac
    echo "$ROOT/$rel"
    echo "$(dirname "$ann")/images"
    echo "$(dirname "$ann")"
    if [ -d "$KIN" ]; then
      find "$KIN" -type d -path "*/$tail2" 2>/dev/null | sort
      find "$KIN" -type d -name "$(basename "$rel")" 2>/dev/null | sort
    fi
  })
  # Fed by <<< rather than a pipe: breaking out of a pipe leaves `find` writing
  # into a closed one, which it reports as an error over the real output.
  while IFS= read -r cand; do
    if [ -n "$cand" ] && [ -e "$cand/$fname" ]; then echo "$cand"; break; fi
  done <<< "$cands"
  return 0
}

# The self-trained checkpoint for a character, if there is one. $CKPT is only
# the fallback: it is the base model, which is right for a source character and
# wrong for a held-out one.
#
#   CKPT_mickey=/path/to/latest.pth bash viz_pairs.sh mickey
#
# overrides the search, which is by PATH pattern (a run directory carrying the
# character's name), never by bare filename -- every run writes a latest.pth.
#
# A TTA adapter is never picked up on its own: it is a weaker result than the
# self-trained model (Mickey: 0.492 against 0.556 PCK@0.05) and it sits in the
# same directories, so finding one automatically would quietly show the wrong
# number. Point CKPT_<name> or ADAPTER_<name> at one to use it deliberately.
char_ckpt () {  # char_ckpt <name>; prints a path, or nothing
  v="CKPT_$1"
  if [ -n "${!v:-}" ]; then echo "${!v}"; return 0; fi
  hits=$(for base in "$ROOT" "$KIN" /kaggle/working; do
    [ -d "$base" ] || continue
    find "$base" -path "*selftrain*$1*/latest.pth" 2>/dev/null
    find "$base" -path "*selftrain*$1*/best_PCK_epoch_*.pth" 2>/dev/null
  done | sort)
  [ -z "$hits" ] || printf '%s
' "$hits" | sed -n 1p
  return 0
}

# A character's weights may arrive as a full checkpoint or as a TTA adapter --
# the norm affines only, ~0.2 MB, meaningless without the base they were fitted
# over. They are told apart by what is inside the file, not by its name, and the
# adapter records its own base, so laying it over a different one is caught here
# rather than showing up as a quietly worse picture.
adapter_base () {  # adapter_base <path>; prints '' if not an adapter
  "$PY" - "$1" <<'EOF' 2>/dev/null
import sys, torch
d = torch.load(sys.argv[1], map_location='cpu')
if isinstance(d, dict) and 'adapter' in d:
    print(d.get('base_checkpoint') or '?')
EOF
}

# latest.pth says nothing on its own; the run directory is what identifies the
# model, and this label goes in the sheet's title bar.
ckpt_label () {
  # Always parent/name. latest.pth, epoch_20.pth and best_PCK_epoch_40.pth are
  # all written by every run; the directory is the only part that identifies
  # which model this is.
  echo "$(basename "$(dirname "$1")")/$(basename "$1")"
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
  # Which model draws these pictures is a result, not a detail: say it here
  # and put it in the sheet, so a picture can never be read against the wrong
  # checkpoint later.
  kind=$(echo "$row" | cut -d'|' -f5)
  ck=$(char_ckpt "$name")
  if [ -z "$ck" ]; then
    ck=$CKPT
    if [ "$kind" = self ]; then
      echo "  !! no self-trained checkpoint found for $name -- falling back to"
      echo "     the BASE model, which never saw this character. Set CKPT_$name=..."
    fi
  fi
  if [ -z "$ck" ] || [ ! -e "$ck" ]; then
    echo "!! no checkpoint for $name (tried '$ck') -- skipping. Set CKPT_$name=..."
    FAILED="$FAILED $name"; continue
  fi

  # An adapter is not a model. Route it to --adapter and find the base it was
  # fitted over -- by basename, since the path recorded in it belongs to the
  # session that wrote it and is usually gone.
  ADOPT=()
  label=$(ckpt_label "$ck")
  av="ADAPTER_$name"; ad=${!av:-}
  # adapter_base exits 0 either way; what tells them apart is whether it
  # printed anything.
  if [ -z "$ad" ] && [ -n "$(adapter_base "$ck")" ]; then ad=$ck; fi
  if [ -n "$ad" ]; then
    rec=$(adapter_base "$ad")
    base=
    if [ -n "$rec" ] && [ "$rec" != '?' ] && [ -e "$rec" ]; then
      base=$rec
    elif [ -n "$rec" ] && [ "$rec" != '?' ]; then
      base=$(resolve "$(basename "$rec")")
    fi
    [ -n "$base" ] || base=$CKPT
    if [ -z "$base" ] || [ ! -e "$base" ]; then
      echo "!! $name: $(basename "$ad") is an adapter and its base is missing"
      echo "   (recorded: $rec) -- set \$CKPT to the base checkpoint"
      FAILED="$FAILED $name"; continue
    fi
    label="$(ckpt_label "$base") + $(basename "$ad")"
    ADOPT=(--adapter "$ad")
    ck=$base
    echo "  adapter $ad"
    echo "  over    $ck"
  else
    echo "  ckpt    $ck"
  fi
  printf '  %-6s %s\n' ann "$ann" imgs "$imgs"

  # One character does not stop the others: these are for looking at, and a
  # missing dataset for one is no reason to lose the two that are present.
  # Pictures on disk must carry the model that drew them. Without that,
  # RENDER=0 puts today's title bar on yesterday's pictures -- a sheet that
  # names a checkpoint it was not made with is worse than no sheet.
  # SHOTS may name several K. Each gets its own directory and its own sheet:
  # demo_batch names its files after the query, so two K writing into one
  # directory leaves whichever files the other did not overwrite, and montage
  # globs the lot into a sheet that mixes them.
  for K in $SHOTS; do
  if [ "$(echo "$SHOTS" | wc -w)" -gt 1 ]; then tag=${name}_k$K; else tag=$name; fi
  stamp=$OUT/$tag/.model
  rendered=1
  if [ "$RENDER" = 0 ]; then
    was=$(cat "$stamp" 2>/dev/null || echo '')
    if [ -z "$was" ]; then
      echo "  !! RENDER=0 but $OUT/$tag has no record of its model -- skipping"
      echo "     (rendered before this check existed; re-run with RENDER=1)"
      FAILED="$FAILED $name"; continue
    fi
    if [ "$was" != "$label" ]; then
      echo "  !! RENDER=0: these pictures came from"
      echo "       $was"
      echo "     but $tag now resolves to"
      echo "       $label"
      echo "     -- skipping rather than mislabelling. Re-run with RENDER=1."
      FAILED="$FAILED $name"; continue
    fi
    echo "  (RENDER=0: reusing $OUT/$tag, drawn by $was)"
  else
    # RENDER=1 means "draw these again". demo_batch only ever adds files, so
    # without this the previous run's pairs survive under their own query
    # names and montage stacks them alongside today's.
    rm -rf "$OUT/$tag"
    if ! "$PY" demo_batch.py --config "$CONFIG" --checkpoint "$ck" "${ADOPT[@]}" \
          --ann "$ann" --img-dir "$imgs" --category "$cat_id" \
          --num-shots "$K" --per-cat "$PER" \
          --outdir "$OUT/$tag" 2>&1 | tail -6; then
      rendered=0
    fi
  fi
  if [ "$rendered" = 1 ]; then
    [ "$RENDER" = 0 ] || printf '%s' "$label" > "$stamp"
    # One sheet per character: each support beside its own prediction, one row
    # per query. demo_batch writes two files per query, so five queries is ten
    # files with nothing saying which support produced which prediction.
    "$PY" tools/montage.py "$OUT/$tag" -o "$OUT/sheet_$tag.png" \
          -t "$name  --  K=$K, support = pose nearest the query  --  $label" || true
  else
    echo "!! $name FAILED -- continuing"
    FAILED="$FAILED $name"
  fi
  done   # K
done

echo
echo "================ done ================"
echo "One sheet per character -- this is what to look at and what to send:"
ls -1 "$OUT"/sheet_*.png 2>/dev/null | sed 's/^/  /' || echo "  (none)"
echo
echo "Each row is the support set (poses nearest the query) beside the"
echo "prediction on that query. If K=1 looks good while the K=5 numbers do"
echo "not, the aggregation is losing what the single best shot already had --"
echo "which is what SHOTS=\"1 3 5 10\" lets you see rather than infer."
echo
echo "To see them in a notebook:"
echo "  from IPython.display import Image, display"
echo "  for p in sorted(__import__('glob').glob('$OUT/sheet_*.png')): display(Image(p))"
[ -z "$FAILED" ] || { echo; echo "!! failed:$FAILED"; exit 1; }
