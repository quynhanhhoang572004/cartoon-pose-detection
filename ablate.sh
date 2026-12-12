#!/usr/bin/env bash
# Train ONE shot-aggregation variant on the source characters and measure it,
# including the PCK-vs-K curve that is the whole point of the comparison.
#
#   bash ablate.sh attnset               # train 100 epochs, measure, sweep K
#   bash ablate.sh attnset 40            # same but 40 epochs
#   bash ablate.sh attnset 0             # SKIP training, measure an existing run
#   RESUME=1 bash ablate.sh attnset 100  # continue a run a session cut short
#   RESUME=1 RESUME_FROM=/kaggle/input/<dataset> bash ablate.sh attnset 100
#   bash ablate.sh mean ; bash ablate.sh attn ; bash ablate.sh attnset
#
# The variant is a parameter, never a file: adding one means adding a row to
# the CONFIG map below, which is data.
#
# WHY THE K SWEEP IS HERE AND NOT A SEPARATE SCRIPT
# -------------------------------------------------
# "Does attn_set beat attn" is not actually the question the paper needs
# answered. The question is "does giving the model MORE support shots help",
# because with `mean` it demonstrably does not: averaging a front view and a
# profile view gives a prototype that matches neither, so the extra shots blur
# the target instead of sharpening it. attn_set exists to make the extra shots
# pay. A single number at K=5 cannot show that; a curve can. So the curve is
# part of measuring a variant, not an optional extra.
set -euo pipefail

VARIANT=${1:-attnset}
EPOCHS_ARG=${2:-}

# Absolute path to this file, so `all` can re-invoke it from any cwd and
# however it was called (bash ablate.sh / ./ablate.sh / an absolute path).
SELF=$(cd "$(dirname "$0")" && pwd)/$(basename "$0")

case "$VARIANT" in
  mean)           CFG=train_merged_mean.py ;;
  attn)           CFG=train_merged.py ;;
  supcon)         CFG=train_merged_supcon.py ;;
  attnset)        CFG=train_merged_attnset.py ;;
  attnset_supcon) CFG=train_merged_attnset_supcon.py ;;
  all)            CFG= ;;
  *) echo "unknown variant: $VARIANT" >&2
     echo "one of: mean attn supcon attnset attnset_supcon all" >&2; exit 1 ;;
esac

# "all" runs the three arms of the comparison back to back, in one call, with
# ONE epoch budget shared between them.
#
# That shared budget is the whole reason this exists rather than three commands
# in a notebook cell. The arms are only comparable at equal epochs, and the
# tempting shortcut when a session is running out -- cut the epochs for the one
# arm still to run -- produces a number that looks like evidence and is not.
# Asking for the budget once makes that mistake require effort.
#
# ARMS can override the set, e.g. ARMS="attn attnset" to skip a finished arm.
if [ "$VARIANT" = "all" ]; then
  ARMS=${ARMS:-mean attn attnset}
  ALL_T0=$(date +%s)
  echo "### running arms: $ARMS, ${EPOCHS_ARG:-config default} epoch(s) each ###"
  for v in $ARMS; do
    echo
    echo "##################################################################"
    echo "###  $v"
    echo "##################################################################"
    # Re-invoke rather than loop inline: each arm then gets the same argument
    # handling, the same checks and the same archive-stale-work-dir behaviour
    # as a single run, with no second code path to keep in step.
    #
    # A failed arm does NOT stop the rest. This runs detached for hours, often
    # overnight on a Kaggle session that cannot be restarted, so one arm dying
    # on an OOM must not cost the two that would have succeeded. The failures
    # are collected and repeated at the end, where they cannot scroll past.
    #
    # `bash "$SELF"`, not `"$0"`: invoked as `bash ablate.sh`, $0 is the bare
    # relative name, which is not on PATH and not executable, so every arm
    # died instantly with "command not found" -- and because a failed arm is
    # tolerated by design, all three "ran" in under a second and the summary
    # printed as if the comparison had happened.
    if ! bash "$SELF" "$v" ${EPOCHS_ARG:+"$EPOCHS_ARG"}; then
      echo "!! arm '$v' FAILED -- continuing with the remaining arms"
      FAILED="${FAILED:-} $v"
    fi
  done
  echo
  echo "##################################################################"
  echo "###  all arms, PCK vs K"
  echo "##################################################################"
  # $OUT is not resolved yet here -- that happens below, after the Kaggle
  # block. Mirror the same two defaults rather than guessing at both paths.
  SUMOUT=${OUT:-}
  if [ -z "$SUMOUT" ]; then
    if [ -d "${KIN:-/kaggle/input}" ]; then SUMOUT=/kaggle/working/out
    else SUMOUT=$(cd "$(dirname "$0")" && pwd)/work_dirs; fi
  fi
  # Only show results THIS run produced. An arm that failed instantly leaves
  # an earlier run's file sitting there, and printing it under the arm's name
  # presents a stale number as a fresh one -- the same silent-no-op failure
  # that reported an old checkpoint as a finished training round. It is worse
  # here, because a tolerated failure means the summary still looks complete.
  for v in $ARMS; do
    f=$SUMOUT/ablate_${v}_ksweep.txt
    if [ ! -e "$f" ]; then
      echo "--- $v: no result at $f"
    elif [ "$(stat -c %Y "$f" 2>/dev/null || echo 0)" -lt "$ALL_T0" ]; then
      echo "--- $v: STALE -- $f predates this run, not showing it"
    else
      echo "--- $v"; cat "$f"
    fi
  done
  echo
  echo "Compare arms at EQUAL K: same K means the same mask and the same"
  echo "joints, so the difference between arms is the aggregation alone."
  echo "The per-K trend WITHIN one arm proves nothing -- the scored joints"
  echo "shrink as K grows, so PCK rises on an untrained model too."
  echo "The claim is the attn_set-minus-mean gap WIDENING with K."
  if [ -n "${FAILED:-}" ]; then
    echo
    echo "!! these arms FAILED and have no numbers:${FAILED}"
    echo "!! the comparison is incomplete until they are rerun."
    exit 1
  fi
  exit 0
fi

# ---- Kaggle, same contract as train_pseudo.sh ----
# On Kaggle the paths come from the attached datasets and nothing else. A
# notebook kernel keeps every variable any cell ever exported, so a stale cell
# upstream silently reroutes the run; see the same block in train_pseudo.sh for
# the three times that happened. KEEP_PATHS=1 opts out.
KIN=${KIN:-/kaggle/input}
if [ -d "$KIN" ] && [ "${KEEP_PATHS:-0}" != "1" ]; then
  for v in ROOT OURS OUT PY MERGED CKPT0; do
    if [ -n "${!v:-}" ]; then echo "  ignoring inherited $v=${!v}"; fi
    unset "$v"
  done
fi

if [ -d "$KIN" ] && [ -z "${ROOT:-}" ]; then
  echo "=== Kaggle detected ($KIN) ==="
  : "${ROOT:=$(cd "$(dirname "$0")" && pwd)}"
  : "${OUT:=/kaggle/working/out}"
  : "${PY:=/kaggle/temp/env/bin/python}"
  : "${GPUS:=$(nvidia-smi -L 2>/dev/null | wc -l)}"
  [ "${GPUS:-0}" -ge 1 ] 2>/dev/null || GPUS=1
  find1 () {  # find1 <filename>
    find "$KIN" -name "$1" 2>/dev/null | sort | head -1
  }
  : "${MERGED:=$(dirname "$(find1 coco_train.json)")}"
  : "${CKPT0:=$(find1 cartoon_test_ckpt.pth)}"
fi

: "${ROOT:=$(cd "$(dirname "$0")" && pwd)}"
: "${OURS:=$ROOT/PoseAnything_ours}"
: "${OUT:=$ROOT/work_dirs}"
: "${PY:=python}"
: "${GPUS:=1}"
: "${PORT:=29502}"
: "${MERGED:=$ROOT/data/merged}"
# The starting checkpoint lives in the UPSTREAM PoseAnything dir, not in ours:
# it is the MP-100 pretrained model both repos load from, and it was never
# copied across. Look in both, so the script works whichever layout a clone has.
if [ -z "${CKPT0:-}" ]; then
  for c in "$OURS/cartoon_test_ckpt.pth" "$ROOT/PoseAnything/cartoon_test_ckpt.pth"; do
    [ -e "$c" ] && { CKPT0=$c; break; }
  done
fi
: "${CKPT0:=$OURS/cartoon_test_ckpt.pth}"   # so the MISSING message names a path
: "${KSWEEP:=1 3 5 10}"
# RESUME=1 continues an interrupted run instead of archiving it. A 100-epoch
# arm does not fit one Kaggle session, so this is the normal case, not a
# recovery path.
#
# RESUME_FROM names where the previous session's checkpoint is. Give it a
# .pth, or a directory to look inside -- a dataset mount point is the usual
# case. Without it the search is automatic, which is fine when exactly one
# dataset holds an ablate_<variant>/latest.pth and a coin toss when two do.
: "${RESUME:=0}"
: "${RESUME_FROM:=}"
WORK=$OUT/ablate_$VARIANT

echo "=== 0. checks ==="
printf '  %-11s %s\n' \
  variant "$VARIANT ($CFG)" \
  'merged data' "$MERGED" \
  'start ckpt' "$CKPT0" \
  'work dir' "$WORK" \
  'K sweep' "$KSWEEP"
for f in "$MERGED/coco_train.json" "$MERGED/coco_val.json" "$CKPT0"; do
  [ -e "$f" ] || { echo "MISSING: $f"; exit 1; }
done
"$PY" -c "import mmcv, mmpose, torch" 2>/dev/null || {
  echo "MISSING: \$PY ($PY) cannot import mmcv/mmpose/torch."; exit 1; }

cd "$OURS"
"$PY" setup.py develop >/dev/null 2>&1 || echo "  (setup.py develop failed; cwd import is enough)"
export MPLBACKEND=Agg

# The ablation configs log to Weights & Biases; selftrain.py does not, which is
# why train_pseudo.sh never hit this. mmcv builds every logger hook while it
# REGISTERS them, before the first batch, so a missing wandb does not degrade
# to text logging -- it kills the run four seconds in, after the whole config
# has scrolled past, and on two GPUs it raises twice with the tracebacks
# interleaved. The one line that matters is buried in the middle.
#
# Where wandb is installed, nothing here changes and the run logs as usual.
# Where it is not, drop the hook rather than install it: a logging backend is
# not worth a dependency and an account, and the numbers are identical either
# way. The override is a GENERATED file, not a hand-written config per variant
# -- it inherits the real config by absolute path and replaces exactly one key.
CFGPATH=configs/cartoon/$CFG
if ! "$PY" -c "import wandb" 2>/dev/null; then
  CFGPATH=$OUT/cfg_${VARIANT}_nowandb.py
  mkdir -p "$OUT"
  cat > "$CFGPATH" <<EOF
# GENERATED by ablate.sh -- do not edit, and do not commit.
# Identical to the config below except that the W&B logger hook is dropped,
# because wandb is not installed in this interpreter.
_base_ = '$OURS/configs/cartoon/$CFG'
log_config = dict(interval=10, hooks=[dict(type='TextLoggerHook')])
EOF
  echo "  no wandb in \$PY -- logging to text via $CFGPATH"
fi

# Every run overrides the data paths: the configs carry an absolute server path
# in DATA_DIR, which is correct there and wrong everywhere else.
DATA_OPTS=(data.train.ann_file="$MERGED/coco_train.json"
           data.train.img_prefix="$MERGED/images/train/"
           data.val.ann_file="$MERGED/coco_val.json"
           data.val.img_prefix="$MERGED/images/val/"
           data.test.ann_file="$MERGED/coco_val.json"
           data.test.img_prefix="$MERGED/images/val/")

if [ "${EPOCHS_ARG:-}" = "0" ]; then
  echo "=== 1. training SKIPPED (epochs=0), measuring $WORK ==="
  [ -e "$WORK/latest.pth" ] || { echo "!! no $WORK/latest.pth to measure"; exit 1; }
else
  echo "=== 1. train $VARIANT ==="
  # A finished work dir must not be trained into: mmpose would resume, find the
  # budget already spent, train zero iterations, and the measurement below would
  # report the OLD checkpoint as this variant's result. Archive, never delete --
  # a stale run may be the only copy of a number.
  # A work dir does not survive a Kaggle session; the way to keep it is to
  # version it into a dataset, which comes back mounted READ-ONLY under
  # /kaggle/input. mmpose has to write into its work dir, so bring the
  # checkpoint across -- --auto-resume only ever looks at $WORK/latest.pth.
  if [ "$RESUME" = 1 ] && [ ! -e "$WORK/latest.pth" ]; then
    SRC=
    if [ -n "$RESUME_FROM" ]; then
      # Named by hand: say exactly what was wrong rather than falling back to
      # a search, because a silent fallback here retrains from epoch 0 and
      # looks like a resume that worked.
      if [ -f "$RESUME_FROM" ]; then
        SRC=$RESUME_FROM
      elif [ -d "$RESUME_FROM" ]; then
        for c in "$RESUME_FROM/ablate_$VARIANT/latest.pth" \
                 "$RESUME_FROM/$VARIANT/latest.pth" \
                 "$RESUME_FROM/latest.pth"; do
          [ -f "$c" ] && { SRC=$c; break; }
        done
        if [ -z "$SRC" ]; then
          hits=$(find "$RESUME_FROM" -name latest.pth 2>/dev/null | sort)
          SRC=$([ -z "$hits" ] || printf '%s\n' "$hits" | sed -n 1p)
        fi
        [ -n "$SRC" ] || { echo "!! RESUME_FROM=$RESUME_FROM holds no latest.pth"; exit 1; }
      else
        echo "!! RESUME_FROM=$RESUME_FROM does not exist"; exit 1
      fi
    elif [ -d "$KIN" ]; then
      hits=$(find "$KIN" -path "*ablate_$VARIANT/latest.pth" 2>/dev/null | sort)
      SRC=$([ -z "$hits" ] || printf '%s\n' "$hits" | sed -n 1p)
      n=$(printf '%s\n' "$hits" | grep -c . || true)
      [ "${n:-0}" -le 1 ] || echo "    note: $n candidates under $KIN; set RESUME_FROM to choose"
    fi
    if [ -n "$SRC" ]; then
      echo "    found $SRC"
      echo "    copying into the writable work dir $WORK"
      mkdir -p "$WORK"
      cp "$SRC" "$WORK/latest.pth"
    fi
  fi

  RESUME_FLAG=()
  if [ "$RESUME" = 1 ] && [ -e "$WORK/latest.pth" ]; then
    # Resuming into a FINISHED run is the silent no-op this script exists to
    # prevent: the runner loads latest.pth, sees the budget already spent,
    # trains zero iterations, and the measurement below reports the old
    # checkpoint as a fresh result. So read the epoch and refuse.
    DONE=$("$PY" - "$WORK/latest.pth" <<'EOF'
import sys, torch
print(torch.load(sys.argv[1], map_location='cpu').get('meta', {}).get('epoch', 0))
EOF
)
    WANT=${EPOCHS_ARG:-100}
    echo "    resuming $WORK at epoch ${DONE:-?} of $WANT"
    if [ -n "$DONE" ] && [ "$DONE" -ge "$WANT" ] 2>/dev/null; then
      echo "    !! already at epoch $DONE of $WANT -- nothing left to train."
      echo "       Measure it with: bash $(basename "$SELF") $VARIANT 0"
      exit 1
    fi
    RESUME_FLAG=(--auto-resume)
  elif [ -e "$WORK/latest.pth" ]; then
    STALE=$WORK.stale.$(date +%Y%m%d-%H%M%S)
    echo "    !! $WORK already holds a run; moving it to $STALE"
    echo "       (RESUME=1 would have continued it instead)"
    mv "$WORK" "$STALE"
  elif [ "$RESUME" = 1 ]; then
    echo "    RESUME=1 but $WORK/latest.pth is not there -- training from scratch"
  fi
  T0=$(date +%s)
  CFG_OPTS=(load_from="$CKPT0" "${DATA_OPTS[@]}")
  [ -n "${EPOCHS_ARG:-}" ] && CFG_OPTS+=(total_epochs="$EPOCHS_ARG")
  # attn_set adds +768 params to shot_attn, so the starting checkpoint has no
  # matching tensor. Exactly one "missing key keypoint_head.shot_attn.*" on load
  # is expected and correct; it is zero-initialised, so training starts at the
  # masked mean, identical to attn's starting point. That is what makes the
  # comparison fair.
  if [ "$GPUS" -gt 1 ]; then
    CFG_OPTS+=(find_unused_parameters=True)
    "$PY" -m torch.distributed.run --nproc_per_node="$GPUS" --master_port="$PORT" \
      train.py --config "$CFGPATH" --work-dir "$WORK" "${RESUME_FLAG[@]}" \
      --launcher pytorch --cfg-options "${CFG_OPTS[@]}"
  else
    "$PY" train.py --config "$CFGPATH" --work-dir "$WORK" "${RESUME_FLAG[@]}" \
      --cfg-options "${CFG_OPTS[@]}"
  fi
  # Prove training happened before trusting any number that follows.
  [ -e "$WORK/latest.pth" ] || { echo "!! training produced no checkpoint"; exit 1; }
  if [ "$(stat -c %Y "$WORK/latest.pth" 2>/dev/null || echo 0)" -lt "$T0" ]; then
    echo "!! $WORK/latest.pth predates this run -- training was a no-op."; exit 1
  fi
fi

echo "=== 2. PCK vs K ==="
# num_shots is overridden per call rather than swept inside the config, so each
# K is an independent, re-runnable command that names its own K in the log.
#
# NOTE ON COMPARING ACROSS K: the evaluator scores only joints visible in the
# query AND in every support shot, and that intersection SHRINKS as K grows --
# so the rows below do not score the same joints. Read the TREND per variant,
# and compare variants at equal K; never read one variant's K=1 against
# another's K=10.
RESULT=$OUT/ablate_${VARIANT}_ksweep.txt
: > "$RESULT"

# test.py prints no joint count, so that shrinkage is invisible in its output
# and the curve below cannot be read on its own: PCK can rise with K purely
# because the model is being asked an easier question. Print the expected
# count first, so the two sit together in one file. CPU only, a second.
"$PY" tools/scored_joints.py "$MERGED/coco_val.json" --shots $KSWEEP \
  2>/dev/null | tee -a "$RESULT" || echo "  (could not estimate scored joints)"
echo | tee -a "$RESULT"
for k in $KSWEEP; do
  echo "--- K=$k ---" | tee -a "$RESULT"
  "$PY" test.py "$CFGPATH" "$WORK/latest.pth" \
    --cfg-options "${DATA_OPTS[@]}" data.test.num_shots="$k" \
    2>&1 | grep -E "PCK|AUC|EPE|n_sup" | tee -a "$RESULT" || true
done

echo
echo "================ $VARIANT ================"
cat "$RESULT"
echo
echo "Saved: $RESULT"
echo
echo "HOW TO READ THIS -- one arm alone says almost nothing."
echo
echo "PCK rising with K is NOT evidence that the model uses the extra shots."
echo "The scored joints shrink as K grows (see the table above), so the"
echo "question gets easier and PCK rises for that reason alone. EPE falls for"
echo "the same reason. A one-epoch model shows the same rising curve."
echo
echo "What IS clean is the GAP BETWEEN ARMS AT EQUAL K: same K, same mask,"
echo "same joints, so the difference is the aggregation and nothing else."
echo "Run the other arms and compare column by column:"
echo "  attn_set - mean at each K, and whether that gap WIDENS with K."
echo "A widening gap is the claim -- attn_set turns extra shots into"
echo "accuracy where mean only blurs them together."
echo "If the gap is flat or absent, say so: that is a negative result about"
echo "the aggregation, and it is worth reporting rather than dropping."
