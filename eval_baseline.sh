#!/usr/bin/env bash
# Measure a PUBLISHED baseline, and our own model, on one character --
# through the SAME episode generator, so the two numbers are comparable.
#
#   bash eval_baseline.sh edgecape minnie 8
#   bash eval_baseline.sh ours     minnie 8
#
# WHY THIS IS NOT eval_character.sh.
# eval_character.sh runs test_tta.py: our model, our adapter, our frozen
# support/query split. A baseline has none of those. What it does have, and
# this is the whole reason the comparison is cheap, is the SAME dataset class:
# EdgeCape/datasets/datasets/mp100/test_dataset.py and ours differ only in
# import order and whitespace (diff -u it), and TestPoseDataset.make_paired_samples
# hard-seeds random.seed(1) / np.random.seed(0). So the same json, the same
# num_shots / num_episodes / num_queries gives BYTE-IDENTICAL episodes in both
# repos, and the metric is computed by the same _report_metric. Nothing has to
# be ported for the numbers to line up.
#
# WHAT THIS NUMBER IS, AND IS NOT.
# It draws supports from the character's whole json, so it is a fair "neither
# model has seen this character" comparison -- base vs baseline. It is NOT the
# row to put a SELF-TRAINED checkpoint in: that model trained on some of these
# images, and every episode here is free to draw them as queries. The
# self-trained column stays on train_pseudo.sh's frozen split.
#
# Env overrides: CKPT, COCO, IMGS, SHOTS, EPISODES, QUERIES, OUT, GPU, PY, CONFIG.
set -u

METHOD=${1:?usage: eval_baseline.sh <edgecape|ours> <name> <category_id> [extra flags]}
NAME=${2:?usage: eval_baseline.sh <edgecape|ours> <name> <category_id>}
CAT=${3:?usage: eval_baseline.sh <edgecape|ours> <name> <category_id>}
shift 3

HERE=$(cd "$(dirname "$0")" && pwd)
KIN=${KIN:-/kaggle/input}

SHOTS=${SHOTS:-5}
EPISODES=${EPISODES:-50}
QUERIES=${QUERIES:-5}
GPU=${GPU:-0}

# ---- where things are. Kaggle moves the files and nothing else. ----
if [ -d "$KIN" ]; then
    : "${PY:=/kaggle/temp/env/bin/python}"
    : "${OUT:=/kaggle/working/out}"
    # by FILENAME, never by dataset slug -- a slug changes on re-version.
    if [ -z "${COCO:-}" ]; then
        hits=$(find "$KIN" -name "coco_${NAME}.json" 2>/dev/null)
        n=$(printf '%s\n' "$hits" | grep -c . || true)
        [ "$n" = 1 ] || { echo "coco_${NAME}.json found $n times under $KIN; set COCO=" >&2
                          printf '  %s\n' $hits >&2; exit 1; }
        COCO=$hits
    fi
else
    : "${PY:=python}"
    : "${OUT:=$HERE/data/baseline_${NAME}}"
    : "${COCO:=$HERE/data/coco_${NAME}.json}"
fi
IMGS=${IMGS:?set IMGS to the folder holding this character images}
CKPT=${CKPT:?set CKPT to the checkpoint to evaluate}

case $METHOD in
  edgecape)
    REPO=${REPO:-$HERE/baseline/EdgeCape}
    # The baseline is a separate clone with its own .git, so it is NOT part of
    # this repo and does NOT arrive when the notebook clones us. Bootstrap it
    # here rather than in a notebook cell: a cell is unversioned and a fix there
    # reaches exactly one caller.
    if [ ! -d "$REPO/.git" ]; then
        echo "=== cloning EdgeCape into $REPO ==="
        mkdir -p "$(dirname "$REPO")"
        git clone --depth 1 https://github.com/orhir/EdgeCape.git "$REPO" || {
            echo "clone failed -- is the notebook's Internet switch on?" >&2; exit 1; }
    fi
    # mmpose resolves type='EdgeCape' through its registry, which only fills in
    # once the package is importable. Without this the run dies much later with
    # an unhelpful KeyError on the model type.
    if ! (cd "$REPO" && "$PY" -c "import EdgeCape" 2>/dev/null); then
        echo "=== registering the EdgeCape package (setup.py develop) ==="
        (cd "$REPO" && "$PY" setup.py develop) || {
            echo "setup.py develop failed in $REPO" >&2; exit 1; }
    fi
    : "${CONFIG:=$REPO/configs/test/${SHOTS}shot_split1.py}"
    ;;
  ours)
    REPO=${REPO:-$HERE/PoseAnything_ours}
    : "${CONFIG:=$REPO/configs/cartoon/eval_ksweep.py}"
    export KSHOT=$SHOTS
    ;;
  *) echo "unknown method: $METHOD (want edgecape or ours)" >&2; exit 1 ;;
esac

for f in "$CONFIG" "$CKPT" "$COCO"; do
    [ -e "$f" ] || { echo "missing: $f" >&2; exit 1; }
done
[ -d "$IMGS" ] || { echo "missing image dir: $IMGS" >&2; exit 1; }
[ -d "$REPO" ] || { echo "missing repo: $REPO" >&2; exit 1; }

mkdir -p "$OUT"
LOG=$OUT/baseline_${METHOD}_${NAME}_${SHOTS}shot.txt

echo "=== $METHOD on $NAME (category $CAT) ==="
echo "    repo       $REPO"
echo "    config     $CONFIG"
echo "    checkpoint $CKPT"
echo "    coco       $COCO"
echo "    images     $IMGS"
echo "    $SHOTS shots, $EPISODES episodes x $QUERIES queries"
echo

# mmcv's DictAction splits argv on whitespace: no spaces inside the list.
cd "$REPO" || exit 1
CUDA_VISIBLE_DEVICES=$GPU MPLBACKEND=Agg "$PY" test.py "$CONFIG" "$CKPT" \
    --cfg-options \
        data.test.ann_file="$COCO" \
        data.test.img_prefix="${IMGS%/}/" \
        data.test.valid_class_ids="[$CAT]" \
        data.test.num_shots="$SHOTS" \
        data.test.num_episodes="$EPISODES" \
        data.test.num_queries="$QUERIES" \
    "$@" 2>&1 | tee "$LOG"

echo
echo "log -> $LOG"
echo
echo "Both methods score only joints visible in the query AND in all $SHOTS"
echo "shots, so the columns are comparable. Do NOT put a self-trained"
echo "checkpoint in this table -- its training images are in these episodes."
