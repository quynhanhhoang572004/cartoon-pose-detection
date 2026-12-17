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
# TWO TARGETS, AND THE FIRST ONE IS THE PAPER'S BASELINE TABLE.
#
#   eval_baseline.sh edgecape source       <- the architecture comparison
#   eval_baseline.sh edgecape minnie 8     <- one held-out character
#
# `source` evaluates on the MERGED VAL SPLIT over the source characters, with
# exactly the numbers ablate.sh uses (train_merged.py:133: num_queries=5,
# num_episodes=5; valid_class_ids=[1,2,3,4,5]; K swept 1/3/5/10). That is the
# row that sits next to our mean / attn / attn_set columns, because every arm
# then shares the json, the episodes and the AND-mask. Use this one for the
# baseline table.
#
# The character target answers a different question -- how a model that never
# saw this character does on it -- and it is NOT the architecture comparison.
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

METHOD=${1:?usage: eval_baseline.sh <edgecape|ours> <source|name> [category_id]}
NAME=${2:?usage: eval_baseline.sh <edgecape|ours> <source|name> [category_id]}
if [ "$NAME" = source ]; then
    CAT=${3:-}            # ignored; SRC_CATS decides
    shift 2; [ $# -gt 0 ] && [ "${1:-}" = "$CAT" ] && shift
else
    CAT=${3:?a character target needs its category id: eval_baseline.sh $METHOD $NAME <category_id>}
    shift 3
fi

HERE=$(cd "$(dirname "$0")" && pwd)
KIN=${KIN:-/kaggle/input}

SHOTS=${SHOTS:-5}
GPU=${GPU:-0}
# Defaults differ by TARGET so that the `source` row lands column-for-column on
# ablate.sh's table: train_merged.py:133 sets num_queries=5, num_episodes=5, and
# ablate.sh sweeps num_shots over KSWEEP. Same json + same three numbers =>
# byte-identical episodes in both repos, because make_paired_samples hard-seeds.
if [ "$NAME" = source ]; then
    EPISODES=${EPISODES:-5}
    QUERIES=${QUERIES:-5}
    KSWEEP=${KSWEEP:-"1 3 5 10"}
else
    EPISODES=${EPISODES:-50}
    QUERIES=${QUERIES:-5}
    KSWEEP=${KSWEEP:-$SHOTS}
fi

# EPOCHS=0 measures the checkpoint as given -- the pipeline smoke test, and the
# "off-the-shelf MP-100 transfer" row. EPOCHS=100 fine-tunes on the merged
# cartoon training split FIRST, which is the row that goes in the paper: our
# base is cartoon_test_ckpt.pth + 100 epochs on exactly that json, so a baseline
# that skipped it would be measuring the fine-tune, not the architecture.
EPOCHS=${EPOCHS:-0}
SPG=${SPG:-2}                        # samples_per_gpu; ours trains at 2
# EdgeCape's config asks for 8 dataloader workers per GPU. On a 4-vCPU Kaggle
# box with two ranks that is 16 workers fighting over 4 cores. Speed only --
# it cannot change a result.
WORKERS=${WORKERS:-2}
LR=${LR:-1e-5}
LR_STEP=${LR_STEP:-"[70,90]"}        # train_merged.py:38, no spaces for DictAction

# BACKBONE overrides whether the backbone takes a gradient during the
# fine-tune. Unset is the default and means "each method as published".
#
# WHY THE KNOB EXISTS. Our model and EdgeCape differ in two places at once --
# head architecture AND whether the backbone adapts, because EdgeCape wraps its
# DINOv2 calls in torch.no_grad() (EdgeCape.py:187) while our Swin-V2 trains
# (pam.py:183). So the gap between the two published rows cannot be attributed
# to either difference. A third row where only ONE differs separates them:
#
#   BACKBONE=frozen bash eval_baseline.sh ours source
#     -> vs EdgeCape : head against head, features held equal
#     -> vs ours      : what adapting the features is worth
#
# Prefer that to BACKBONE=trainable on EdgeCape. Both break the confound, but
# handicapping ourselves needs no defence, keeps the baseline byte-identical to
# the authors' commit, cannot break a design that assumes fixed features, and
# costs ~3.5h instead of ~6-7h because no ViT activations are kept.
#
# Note for anyone reading EdgeCape's config: its `encoder_config` block names
# SwinTransformerV2 and is DEAD -- EdgeCape.__init__ ignores the argument and
# always loads dinov2_vits14 from torch.hub (EdgeCape.py:33-37).
BACKBONE=${BACKBONE:-}
case "$BACKBONE:$METHOD" in
  '':*) ;;                             # as published
  frozen:edgecape)
    echo "BACKBONE=frozen: EdgeCape already freezes its backbone -- drop the flag" >&2
    exit 1 ;;
  trainable:ours)
    echo "BACKBONE=trainable: ours already trains its backbone -- drop the flag" >&2
    exit 1 ;;
  frozen:*|trainable:*) ;;
  *) echo "BACKBONE must be frozen, trainable or unset (got '$BACKBONE')" >&2; exit 1 ;;
esac
# Separate work dir and log, so a patched run can never be mistaken for, or
# resumed from, the unpatched one -- --auto-resume would happily continue it.
SUF=''; [ -n "$BACKBONE" ] && SUF=_$BACKBONE
SRC_CATS=${SRC_CATS:-"[1,2,3,4,5]"}  # source characters; the target is held out
PORT=${PORT:-29503}
# GPUS is deliberately NOT defaulted here: the Kaggle block below counts the
# GPUs the notebook was given, and a default set this early would win over it.

# ---- where things are. Kaggle moves the files and nothing else. ----
if [ -d "$KIN" ]; then
    : "${PY:=/kaggle/temp/env/bin/python}"
    : "${OUT:=/kaggle/working/out}"
    # by FILENAME, never by dataset slug -- a slug changes on re-version.
    # Refuse to guess, the same way the character json is resolved below: a
    # second attached dataset carrying a coco_train.json would otherwise be
    # picked by first-hit-wins and silently become the training set.
    if [ -z "${MERGED:-}" ]; then
        mhits=$(find "$KIN" -name coco_train.json 2>/dev/null)
        mn=$(printf '%s\n' "$mhits" | grep -c . || true)
        [ "$mn" = 1 ] || { echo "coco_train.json found $mn times under $KIN; set MERGED=" >&2
                           printf '  %s\n' $mhits >&2; exit 1; }
        MERGED=$(dirname "$mhits")
    fi
    : "${GPUS:=$(nvidia-smi -L 2>/dev/null | wc -l)}"
    [ "${GPUS:-0}" -ge 1 ] 2>/dev/null || GPUS=1
    if [ "$NAME" = source ]; then
        : "${COCO:=$MERGED/coco_val.json}"
        : "${IMGS:=$MERGED/images/val}"
    elif [ -z "${COCO:-}" ]; then
        hits=$(find "$KIN" -name "coco_${NAME}.json" 2>/dev/null)
        n=$(printf '%s\n' "$hits" | grep -c . || true)
        [ "$n" = 1 ] || { echo "coco_${NAME}.json found $n times under $KIN; set COCO=" >&2
                          printf '  %s\n' $hits >&2; exit 1; }
        COCO=$hits
    fi
else
    : "${PY:=python}"
    : "${OUT:=$HERE/data/baseline_${NAME}}"
    : "${MERGED:=$HERE/data/merged}"
    if [ "$NAME" = source ]; then
        : "${COCO:=$MERGED/coco_val.json}"
        : "${IMGS:=$MERGED/images/val}"
    else
        : "${COCO:=$HERE/data/coco_${NAME}.json}"
    fi
fi
: "${GPUS:=1}"
IMGS=${IMGS:?set IMGS to the folder holding this character images}

# ---- the starting checkpoint ------------------------------------------------
# Resolved per method, because the two load different weights: ours starts from
# the MP-100 model both repos share, EdgeCape from its own released split-1
# checkpoint. Resolved by FILENAME and refusing when a name matches twice --
# the same rule MERGED uses above. first-hit-wins would silently pick whichever
# attached dataset `find` happened to walk first, and the run would look fine.
if [ -z "${CKPT:-}" ]; then
    case $METHOD in
        ours)     CKPT_NAME=cartoon_test_ckpt.pth ;;
        edgecape) CKPT_NAME=${SHOTS}shot_split1.pth ;;
    esac
    if [ -d "$KIN" ]; then
        chits=$(find "$KIN" -name "$CKPT_NAME" 2>/dev/null)
        cn=$(printf '%s\n' "$chits" | grep -c . || true)
        [ "$cn" = 1 ] || { echo "$CKPT_NAME found $cn times under $KIN; set CKPT=" >&2
                           printf '  %s\n' $chits >&2; exit 1; }
        CKPT=$chits
    else
        # On the server the MP-100 checkpoint lives in the UPSTREAM PoseAnything
        # dir, not in ours -- it was never copied across. Try both layouts.
        for c in "$HERE/PoseAnything_ours/$CKPT_NAME" \
                 "$HERE/PoseAnything/$CKPT_NAME" \
                 "$HERE/baseline/EdgeCape/pretrained/$CKPT_NAME"; do
            [ -e "$c" ] && { CKPT=$c; break; }
        done
        # so the MISSING message below names a path instead of being empty
        : "${CKPT:=$HERE/PoseAnything_ours/$CKPT_NAME}"
    fi
fi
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
    # EdgeCape's requirements.txt lists six packages; the code imports five more.
    # detectors/EdgeCape.py:14 pulls in backbones/dino.py (einops, transformers)
    # and backbones/adapter.py (fvcore) at package-import time, so these are not
    # optional -- without them `from EdgeCape import *` dies before any config is
    # read. (munkres is imported only by post_processing/group.py, which nothing
    # reaches, so it is left out.)
    #
    # Probe with the import EdgeCape actually performs, not `import <pkg>`.
    # transformers is the reason: the package imports fine while the ONE symbol
    # dino.py wants does not, so a bare `import transformers` would report
    # success and leave the broken version in place on every later run.
    ensure_py_dep () {   # ensure_py_dep <pip spec> <python probe>
        "$PY" -c "$2" 2>/dev/null && return 0
        echo "=== installing EdgeCape dependency: $1 ==="
        "$PY" -m pip install -q "$1" || { echo "pip install $1 failed" >&2; exit 1; }
        "$PY" -c "$2" || { echo "installed $1 but the import still fails" >&2; exit 1; }
    }
    ensure_py_dep fvcore 'import fvcore.nn.weight_init'
    ensure_py_dep einops 'import einops'
    # Not an EdgeCape import: their config registers a TensorboardLoggerHook,
    # and mmcv raises from before_run if the package is absent -- after the
    # checkpoint has loaded and the runner has started, which makes it look
    # like a training failure. Installed rather than configured away, so the
    # authors' config runs exactly as published. Its deps (protobuf, grpcio,
    # werkzeug...) are nothing else in this venv depends on.
    ensure_py_dep tensorboard 'import tensorboard'

    # The last two are NOT pip-installed, each for its own reason, and each has
    # a stand-in under baseline/shims used ONLY when the real import fails.
    # Each shim lives in its own directory so activating one never activates
    # the other. EdgeCape's source is not edited either way: the baseline runs
    # byte-identical to what the authors published.
    use_shim () {   # use_shim <dir under baseline/shims> <probe> <why>
        "$PY" -c "$2" 2>/dev/null && return 0
        echo "=== $3; using baseline/shims/$1 ==="
        export PYTHONPATH="$HERE/baseline/shims/$1${PYTHONPATH:+:$PYTHONPATH}"
        "$PY" -c "$2" || { echo "shim $1 is not importable" >&2; exit 1; }
    }
    # fairseq does not install on Python 3.11, and bias_attn.py is on the path
    # because the checkpoint's config sets use_bias_attn_module=True.
    use_shim fairseq_shim 'from fairseq.modules.quant_noise import quant_noise' \
        'fairseq not installed'
    # transformers is worse than unavailable, it is actively harmful here. A
    # version new enough for this Python refuses to load torch models under
    # torch 2.0.1; an old enough one drags huggingface_hub down with it, which
    # breaks `kernels` -- and `kernels` registers a setuptools entry point, so
    # EdgeCape's own `setup.py develop` then fails. All for one sin-cos helper
    # feeding a DINO class the config never instantiates (EdgeCape.py:36 loads
    # DINOv2 through torch.hub instead).
    use_shim transformers_shim \
        'from transformers.models.vit_mae.modeling_vit_mae import get_2d_sincos_pos_embed_from_grid' \
        'transformers unusable under torch 2.0.1'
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

# ---- optional step 1: fine-tune on the merged cartoon training split --------
if [ "$EPOCHS" != 0 ]; then
    for f in "$MERGED/coco_train.json" "$MERGED/coco_val.json"; do
        [ -e "$f" ] || { echo "missing merged data: $f  (set MERGED=)" >&2; exit 1; }
    done
    WORK=${WORK:-$OUT/ft_${METHOD}${SUF}_merged}
    echo "=== 1. fine-tune $METHOD on $MERGED, $EPOCHS epochs ==="
    echo "    work dir   $WORK"
    echo "    from       $CKPT"
    echo

    # The released checkpoint is the LAST of EdgeCape's three training stages,
    # so configs/test/*.py is the config whose architecture matches it --
    # configs/train/*.py is the stage-1 config and lacks learn_skeleton /
    # masked_supervision. That is why CONFIG defaults to the test one.
    #
    # model_freeze='skeleton' in that config freezes skeleton_head, input_proj
    # and query_proj (head.py:133). It belongs to their final stage, not to a
    # domain fine-tune: leaving it on would hobble the baseline, and a hobbled
    # baseline is worth nothing in a paper. Anything that is not the string
    # 'skeleton' or 'prediction' disables it.
    # load_from goes through --cfg-options, NOT --load-from: EdgeCape's train.py
    # has that flag (train.py:29) and ours does not -- ours only takes
    # --resume-from, which is a different thing (it restores optimizer state and
    # the epoch counter, so it would refuse to start a fresh 100-epoch run).
    # Both accept --cfg-options, and ablate.sh:308 already starts its runs this
    # way, so this is one code path instead of a per-method branch.
    FT_OPTS=(load_from="$CKPT"
             data.train.ann_file="$MERGED/coco_train.json"
             data.train.img_prefix="$MERGED/images/train/"
             data.train.valid_class_ids="$SRC_CATS"
             data.train.num_shots="$SHOTS"
             data.val.ann_file="$MERGED/coco_val.json"
             data.val.img_prefix="$MERGED/images/val/"
             data.val.valid_class_ids="$SRC_CATS"
             data.val.num_shots="$SHOTS"
             data.samples_per_gpu="$SPG"
             data.workers_per_gpu="$WORKERS"
             total_epochs="$EPOCHS"
             optimizer.lr="$LR"
             lr_config.step="$LR_STEP")
    [ "$METHOD" = edgecape ] && FT_OPTS+=(model.keypoint_head.model_freeze=none)

    # The patch is applied by a launcher that imports the detector, replaces the
    # one method, then runs train.py under runpy -- so both repos stay
    # byte-identical to their commits and the diff between two rows is one
    # function, printed at startup. Empty by default: no import, no patch.
    ENTRY=(train.py)
    if [ -n "$BACKBONE" ]; then
        [ -e "$HERE/baseline/backbone_grad.py" ] || {
            echo "missing: $HERE/baseline/backbone_grad.py" >&2; exit 1; }
        case $BACKBONE in frozen) MODE=off ;; trainable) MODE=on ;; esac
        ENTRY=("$HERE/baseline/backbone_grad.py" "$MODE" train.py)
    fi

    T0=$(date +%s)
    if [ "$GPUS" -gt 1 ]; then
        FT_OPTS+=(find_unused_parameters=True)
        # NO CUDA_VISIBLE_DEVICES here. Pinning it to a single id while launching
        # $GPUS ranks gives every rank the same device, and NCCL dies with
        # "Duplicate GPU detected : rank 0 and rank 1 both on CUDA device N".
        # torchrun assigns devices by local rank; let it.
        (cd "$REPO" && "$PY" -m torch.distributed.run \
            --nproc_per_node="$GPUS" --master_port="$PORT" \
            "${ENTRY[@]}" --config "$CONFIG" --work-dir "$WORK" \
            --launcher pytorch --cfg-options "${FT_OPTS[@]}")
    else
        (cd "$REPO" && CUDA_VISIBLE_DEVICES=$GPU "$PY" \
            "${ENTRY[@]}" --config "$CONFIG" --work-dir "$WORK" \
            --cfg-options "${FT_OPTS[@]}")
    fi

    # Prove training happened before trusting the number that follows: EdgeCape's
    # train.py has --auto-resume ON by default, so a work dir whose budget is
    # already spent trains zero iterations and exits 0.
    [ -e "$WORK/latest.pth" ] || { echo "!! training produced no checkpoint" >&2; exit 1; }
    if [ "$(stat -c %Y "$WORK/latest.pth" 2>/dev/null || echo 0)" -lt "$T0" ]; then
        echo "!! $WORK/latest.pth predates this run -- training was a no-op." >&2
        echo "   (--auto-resume found a finished run; use a fresh WORK=)" >&2
        exit 1
    fi
    CKPT=$WORK/latest.pth
    echo
    echo "    fine-tuned -> $CKPT"
    echo
fi

LOG=$OUT/baseline_${METHOD}${SUF}_${NAME}.txt
if [ "$NAME" = source ]; then CATS=$SRC_CATS; else CATS="[$CAT]"; fi

echo "=== 2. measure $METHOD on $NAME $CATS ==="
echo "    repo       $REPO"
echo "    config     $CONFIG"
echo "    checkpoint $CKPT"
echo "    coco       $COCO"
echo "    images     $IMGS"
echo "    K = $KSWEEP, $EPISODES episodes x $QUERIES queries"
echo
: > "$LOG"

# mmcv's DictAction splits argv on whitespace: no spaces inside the list.
for k in $KSWEEP; do
    echo "--- K=$k ---" | tee -a "$LOG"
    (cd "$REPO" && CUDA_VISIBLE_DEVICES=$GPU MPLBACKEND=Agg "$PY" test.py "$CONFIG" "$CKPT" \
        --cfg-options \
            data.test.ann_file="$COCO" \
            data.test.img_prefix="${IMGS%/}/" \
            data.test.valid_class_ids="$CATS" \
            data.test.num_shots="$k" \
            data.test.num_episodes="$EPISODES" \
            data.test.num_queries="$QUERIES" \
        "$@" 2>&1) | grep -E "PCK|AUC|EPE|n_sup" | tee -a "$LOG" || true
done

echo
echo "log -> $LOG"
echo
echo "The evaluator scores only joints visible in the query AND in every support"
echo "shot, and that intersection SHRINKS as K grows -- so never read one K"
echo "against another. Compare methods at EQUAL K: same json, same episodes,"
echo "same mask, so the difference is the method and nothing else."
