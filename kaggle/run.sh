#!/usr/bin/env bash
# Self-train one character on Kaggle, in one line.
#
#   !bash /kaggle/working/cartoon-pose-detection/kaggle/run.sh mickey 6 1 balanced
#   !bash /kaggle/working/cartoon-pose-detection/kaggle/run.sh minnie 8 1 balanced
#
# Arguments are train_pseudo.sh's own: <name> <category> [rounds] [variant].
# Everything this script adds is Kaggle's paths, which differ from the server's
# and are the only reason a wrapper exists at all. All the self-training logic
# lives in train_pseudo.sh, and every train_pseudo.sh variable can still be
# overridden from the environment:
#
#   EPOCHS=10 bash kaggle/run.sh mickey 6
set -eu

NAME=${1:?usage: run.sh <name> <category_id> [rounds] [variant]}
CAT=${2:?usage: run.sh <name> <category_id> [rounds] [variant]}
ROUNDS=${3:-1}
VARIANT=${4:-balanced}

HERE=$(cd "$(dirname "$0")/.." && pwd)
IN=${IN:-/kaggle/input}
# Pin the eval dataset when you know it; everything else is resolved by name.
EVAL_DATA=${EVAL_DATA:-$IN/datasets/hoangngocquynhanh/mickey-minnie-eval}
[ -d "$EVAL_DATA" ] || { echo "note: $EVAL_DATA not attached, searching $IN"; EVAL_DATA=$IN; }

# Resolve by FILENAME, never by dataset slug: a slug changes when someone
# renames or re-versions a dataset, the filename does not. But refuse to guess
# silently when the name is in more than one place -- the merged training data
# carries mickey_mouse_*.jpg too, so a first-hit-wins lookup can point the eval
# images at the training copy and report a suspiciously good "held-out" score.
find1 () {  # find1 <filename> [root]
  local pat=$1 root=${2:-$IN} hits n
  hits=$(find "$root" -name "$pat" 2>/dev/null | sort) || true
  [ -n "$hits" ] || { echo "NOT FOUND under $root: $pat" >&2; exit 1; }
  n=$(printf '%s\n' "$hits" | xargs -n1 dirname 2>/dev/null | sort -u | wc -l)
  if [ "$n" -gt 1 ]; then
    echo "  ! $pat is in $n folders:" >&2
    printf '%s\n' "$hits" | xargs -n1 dirname | sort -u | sed 's/^/      /' >&2
    echo "    -> using the first; set EVAL_DATA to override" >&2
  fi
  printf '%s\n' "$hits" | head -1
}

BASE=$(find1 best_PCK_epoch_40.pth)                              # source-only model
CHR_IMGS=$(dirname "$(find1 mickey_mouse_00078.jpg "$EVAL_DATA")")
UNLAB=$(dirname "$CHR_IMGS")/unlabeled
LBL_COCO=$(find1 coco_train.json)
EVAL_COCO=$(find1 "coco_${NAME}.json" "$EVAL_DATA")

# The training images sit beside coco_train.json, but the depth has moved
# between dataset versions.
LBL_IMGS=$(dirname "$LBL_COCO")/images/train
if [ -z "$(find "$LBL_IMGS" -name '*.jpg' -print -quit 2>/dev/null)" ]; then
  LBL_IMGS=$(find "$(dirname "$LBL_COCO")" -type d -name train 2>/dev/null | head -1)
  echo "  note: training images at $LBL_IMGS"
fi

[ -d "$UNLAB" ] || { echo "no unlabelled pool at $UNLAB
Re-pack and version the dataset with it:
  UNLAB=data/mickey_mouse/frames_other bash kaggle/pack_eval_data.sh mickey:6 minnie:8" >&2; exit 1; }

# Use every GPU the notebook was given. train_pseudo.sh then drops
# samples-per-GPU so the EFFECTIVE batch stays 2 either way -- the gradient is
# averaged across ranks, so 2 GPUs x 1 is the same arithmetic as 1 GPU x 2, and
# the result stays comparable with the single-GPU Goofy rounds.
GPUS=${GPUS:-$(nvidia-smi -L 2>/dev/null | wc -l)}
[ "$GPUS" -ge 1 ] 2>/dev/null || GPUS=1

echo "character   $NAME (category $CAT), $ROUNDS round(s), variant '${VARIANT:-none}'"
echo "base        $BASE"
echo "labelled    $CHR_IMGS  ($(find "$CHR_IMGS" -name '*.jpg' | wc -l) jpg)"
echo "unlabelled  $UNLAB  ($(find "$UNLAB" -name '*.jpg' | wc -l) jpg)"
echo "real labels $LBL_COCO"
echo "train imgs  $LBL_IMGS  ($(find "$LBL_IMGS" -name '*.jpg' | wc -l) jpg)"
echo "eval coco   $EVAL_COCO"
echo "gpus        $GPUS"
echo

# VAL_COCO points at a path that does not exist on purpose: that is how
# train_pseudo.sh is told to pass --no-validate. The val split holds only the
# SOURCE characters, so it answers "did we forget them" (E4), not "did this
# character improve", and it is not in the attached data anyway.
PY=${PY:-/kaggle/temp/env/bin/python} \
ROOT=$HERE OURS=$HERE/PoseAnything_ours OUT=${OUT:-/kaggle/working/out} \
BASE=$BASE LBL_COCO=$LBL_COCO LBL_IMGS=$LBL_IMGS \
CHR_IMGS=$CHR_IMGS UNLAB=$UNLAB EVAL_COCO=$EVAL_COCO \
VAL_COCO=${VAL_COCO:-/kaggle/working/no-val-on-kaggle} \
GPUS=$GPUS PORT=${PORT:-29501} \
EPOCHS=${EPOCHS:-20} MAX_PER_CAT=${MAX_PER_CAT:-150} \
  exec bash "$HERE/train_pseudo.sh" "$NAME" "$CAT" "$ROUNDS" "$VARIANT"
