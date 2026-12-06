#!/usr/bin/env bash
# Measure one character with and without the test-time adapter.
#
#   bash eval_character.sh <name> <category_id> [more test_tta.py flags]
#
#   bash eval_character.sh mickey 6
#   bash eval_character.sh minnie 8
#   bash eval_character.sh goofy  7 --trials 1 --seed 0
#
# Use this for a character that has NOT been self-trained. For one that has,
# use train_pseudo.sh, which measures before and after around the training run.
#
# WHY --trials 10 HERE, when train_pseudo.sh pins --trials 1 --seed 0.
# That pin exists because a self-trained model has seen some of the images; any
# support draw other than the frozen one puts training images into the query
# set. Nothing is trained here, so every draw is clean, and more draws is
# strictly better: a 5-shot score swings about +-0.025 depending on which five
# frames fall out, which is twice the size of the TTA effect itself. One draw
# is not a result. test_tta.py reports mean +- std and, for the delta, pairs
# before/after on the SAME draw, which is the spread that actually matters.
#
# Env overrides: CONFIG, CKPT, COCO, IMGS, OUTDIR, TTA, SHOTS, TRIALS, GPU.
set -u

NAME=${1:?usage: eval_character.sh <name> <category_id> [extra flags]}
CAT=${2:?usage: eval_character.sh <name> <category_id> [extra flags]}
shift 2

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$HERE/PoseAnything_ours

# The config has to match the checkpoint's architecture, not just be any
# config: keypoint_agg and with_contrast_loss change which tensors exist. An
# 'attn' checkpoint will NOT load into an attn_set config -- shot_attn.weight
# is [1,768] there and [1,1536] here.
CONFIG=${CONFIG:-$REPO/configs/cartoon/train_merged_supcon.py}
CKPT=${CKPT:?set CKPT to the base checkpoint}
COCO=${COCO:-$HERE/data/coco_${NAME}.json}
IMGS=${IMGS:?set IMGS to the folder holding the images for this character}
OUTDIR=${OUTDIR:-$HERE/data/adapt_${NAME}}

SHOTS=${SHOTS:-5}
TRIALS=${TRIALS:-10}
# Tuned on Goofy; see .claude/skills/adapt-new-character. norm_head DIVERGES
# on 5 shots (0.470 -> 0.075) and lr 1e-4 reads as failure (+0.005).
TTA=${TTA:-"--steps 20 --lr 1e-3 --mode norm"}
GPU=${GPU:-0}

mkdir -p "$OUTDIR"
LOG=$OUTDIR/tta_${NAME}.txt

for f in "$CONFIG" "$CKPT" "$COCO"; do
    [ -e "$f" ] || { echo "missing: $f" >&2; exit 1; }
done
[ -d "$IMGS" ] || { echo "missing image dir: $IMGS" >&2; exit 1; }

echo "=== $NAME (category $CAT) ==="
echo "    config     $CONFIG"
echo "    checkpoint $CKPT"
echo "    coco       $COCO"
echo "    images     $IMGS"
echo "    $SHOTS shots, $TRIALS trials, $TTA"
echo

cd "$REPO" || exit 1
CUDA_VISIBLE_DEVICES=$GPU MPLBACKEND=Agg python test_tta.py \
    --config "$CONFIG" --checkpoint "$CKPT" \
    --coco "$COCO" --img-dir "$IMGS" --category "$CAT" \
    --shots "$SHOTS" --trials "$TRIALS" $TTA \
    --save-adapted "$OUTDIR/${NAME}_adapter.pth" \
    "$@" 2>&1 | tee "$LOG"

echo
echo "log -> $LOG"
echo
echo "Read the MASKED column (joints visible in the query and in all $SHOTS"
echo "shots) as the CAPE number, and the unmasked one as what a user gets."
echo "If PCK@0.05 lands near 0.84-0.94 this character was in training and is"
echo "not a held-out result; an unseen character sits near 0.47."
