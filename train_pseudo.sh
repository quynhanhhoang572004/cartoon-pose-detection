#!/usr/bin/env bash
# Self-train on a character's pseudo-labels, for as many rounds as you ask,
# then measure whether it helped.
#
#   bash train_pseudo.sh goofy 7                 # 1 round
#   bash train_pseudo.sh goofy 7 3               # 3 rounds, curriculum
#   bash train_pseudo.sh goofy 7 1 balanced      # 1 round, capped merge
#
# A round is: fit an adapter on the current model -> pseudo-label with it ->
# merge -> train -> that becomes the model the next round teaches with. Later
# rounds get better labels because the teacher got better, which is the whole
# point of doing more than one.
#
# One command does all of it, including the support/query split on first run.
# Everything a round writes is tagged with the round number, so a run can be
# resumed or compared against an earlier one without overwriting it.
set -euo pipefail

NAME=${1:-goofy}
CAT=${2:-7}
ROUNDS=${3:-1}
VARIANT=${4:-}                       # "" or e.g. "balanced"; see MAX_PER_CAT

# ---- Kaggle: fill in the defaults nobody should have to type ----
# The only thing Kaggle changes is where the files are, so that is the only
# thing handled here. A separate wrapper script was tried and removed: two
# scripts that half-overlap is exactly what folding run_selftrain.sh into this
# one was meant to stop, and a wrapper means the Kaggle path can drift from the
# server path without anyone noticing.
#
# Everything below is a default. Set any of these yourself and this block
# leaves it alone -- except on Kaggle, see directly below.
KIN=${KIN:-/kaggle/input}            # also the test seam: point it anywhere

# On Kaggle the paths have exactly one honest source: the attached datasets,
# resolved below. But a notebook kernel keeps every variable any cell ever
# exported, for the whole session and in cell order through a batch run. So a
# Goofy cell sitting further up the notebook leaves EVAL_COCO, CHR_IMGS and OUT
# pointing at Goofy, and the block below -- which only fills in what is UNSET --
# politely leaves them there. That silently misrouted three Mickey runs, and
# the workaround was a 20-variable `env -u` prefix on the call, which is the
# notebook cell growing logic again.
#
# So drop inherited PATHS here and re-resolve them. Inherited BEHAVIOUR (GPUS,
# EPOCHS, STALE_CATS, TEACHER_ADAPTER, ...) is kept, because that is what a
# caller legitimately types in front of the command. KEEP_PATHS=1 opts out, for
# the test seam where KIN points at a fixture and the paths come from outside.
if [ -d "$KIN" ] && [ "${KEEP_PATHS:-0}" != "1" ]; then
  for v in ROOT OURS OUT BASE ADAPT LBL_COCO LBL_IMGS CHR_IMGS UNLAB \
           EVAL_COCO VAL_COCO VAL_IMGS IMGDIR PY; do
    if [ -n "${!v:-}" ]; then echo "  ignoring inherited $v=${!v}"; fi
    unset "$v"
  done
fi

if [ -d "$KIN" ] && [ -z "${ROOT:-}" ]; then
  echo "=== Kaggle detected ($KIN), resolving inputs ==="
  : "${ROOT:=$(cd "$(dirname "$0")" && pwd)}"
  : "${OUT:=/kaggle/working/out}"
  : "${PY:=/kaggle/temp/env/bin/python}"
  # VAL_COCO points at a path that does not exist on purpose: that is how the
  # training step below is told to pass --no-validate. The val split holds only
  # the SOURCE characters, so it answers "did we forget them" (E4), not "did
  # this character improve", and it is not in the attached data anyway.
  : "${VAL_COCO:=/kaggle/working/no-val-on-kaggle}"
  # Use every GPU the notebook was given. SPG below then drops to 1 so the
  # EFFECTIVE batch stays 2 either way.
  : "${GPUS:=$(nvidia-smi -L 2>/dev/null | wc -l)}"
  [ "${GPUS:-0}" -ge 1 ] 2>/dev/null || GPUS=1
  : "${PORT:=29501}"

  # Pin the eval dataset when you know it; everything else is found by name.
  KEVAL=${KEVAL:-$KIN/datasets/hoangngocquynhanh/mickey-minnie-eval}
  [ -d "$KEVAL" ] || { echo "  note: $KEVAL not attached, searching $KIN"; KEVAL=$KIN; }
  # The pin disambiguates; it must not constrain. Each new character arrives in
  # its own dataset, so the pinned one stops holding coco_<name>.json the first
  # time the character is not Mickey -- and the failure reads "attach the
  # dataset that holds it" while that dataset IS attached, just not pinned.
  # Fall back to searching everything, which is what the pin is an optimisation
  # over, not a precondition for.
  if [ -z "$(find "$KEVAL" -name "coco_${NAME}.json" -print -quit 2>/dev/null)" ]; then
    echo "  note: coco_${NAME}.json is not under $KEVAL, searching $KIN"
    KEVAL=$KIN
  fi

  # Resolve by FILENAME, never by dataset slug: a slug changes when someone
  # renames or re-versions a dataset, the filename does not. But refuse to
  # guess silently when a name is in more than one place -- the merged training
  # data carries mickey_mouse_*.jpg too, so first-hit-wins can point the eval
  # images at the TRAINING copy and report a suspiciously good held-out score.
  kfind () {  # kfind <filename> [root]
    local hits n
    hits=$(find "${2:-$KIN}" -name "$1" 2>/dev/null | sort) || true
    [ -n "$hits" ] || { echo "NOT FOUND under ${2:-$KIN}: $1" >&2; exit 1; }
    n=$(printf '%s\n' "$hits" | xargs -n1 dirname | sort -u | wc -l)
    if [ "$n" -gt 1 ]; then
      echo "  ! $1 is in $n folders:" >&2
      printf '%s\n' "$hits" | xargs -n1 dirname | sort -u | sed 's/^/      /' >&2
      echo "    -> using the first; set KEVAL to override" >&2
    fi
    printf '%s\n' "$hits" | head -1
  }

  : "${BASE:=$(kfind best_PCK_epoch_40.pth)}"
  : "${LBL_COCO:=$(kfind coco_train.json)}"
  : "${EVAL_COCO:=$(kfind "coco_${NAME}.json" "$KEVAL")}"
  # The character's image dir used to be found by looking for a hardcoded
  # mickey_mouse_00078.jpg, so every other character's run depended on one of
  # Mickey's files being attached. Ask the character's OWN json instead: take a
  # file_name out of it and find the directory that holds that file.
  if [ -z "${CHR_IMGS:-}" ] && [ -n "${EVAL_COCO:-}" ]; then
    EV_FIRST=$("$PY" - "$EVAL_COCO" <<'EOF' 2>/dev/null
import json, sys
print(json.load(open(sys.argv[1]))['images'][0]['file_name'])
EOF
)
    [ -n "$EV_FIRST" ] && CHR_IMGS=$(dirname "$(kfind "$EV_FIRST" "$KEVAL")")
  fi
  # ":-." and not ":-": dirname of the empty string is "." either way, and the
  # check below already rejects ".". What matters is only that `set -u` does
  # not abort here with "CHR_IMGS: unbound variable", which fires before the
  # message written to explain this very case and names the wrong problem.
  : "${UNLAB:=$(dirname "${CHR_IMGS:-.}")/unlabeled}"
  # The training images sit beside coco_train.json, but the depth has moved
  # between dataset versions.
  if [ -z "${LBL_IMGS:-}" ]; then
    LBL_IMGS=$(dirname "$LBL_COCO")/images/train
    [ -n "$(find "$LBL_IMGS" -name '*.jpg' -print -quit 2>/dev/null)" ] || \
      LBL_IMGS=$(find "$(dirname "$LBL_COCO")" -type d -name train 2>/dev/null | head -1)
  fi
  # kfind's `exit 1` only leaves the $(...) subshell it runs in, so a missing
  # file leaves its variable EMPTY and the script walks on. It does die later,
  # at the step-0 existence check -- but by then the NOT FOUND lines have
  # scrolled past and the message names a different thing, which is how a
  # missing dataset reads as a broken config. Stop here, naming the variable.
  #
  # Checked AFTER all four kfind calls on purpose: one run then lists
  # everything that is missing, instead of one item per re-run.
  #
  # "." is rejected as well as empty: CHR_IMGS is `dirname` of a kfind result,
  # and dirname of the empty string is ".", which is non-empty, exists, and
  # would sail through any check that only asked those two questions.
  for v in BASE CHR_IMGS LBL_COCO EVAL_COCO; do
    [ -n "${!v:-}" ] && [ "${!v}" != "." ] || {
                          echo "could not resolve \$$v under $KIN." >&2
                          echo "  attach the dataset that holds it, or set \$$v." >&2
                          exit 1; }
  done
  echo "  base $BASE"
  echo "  labelled $CHR_IMGS | unlabelled $UNLAB"
  echo "  real labels $LBL_COCO | train imgs $LBL_IMGS"
  echo "  eval coco $EVAL_COCO | gpus $GPUS"
fi

# ---- defaults, each overridable from the environment ----
# Every value below takes an env var, so the same script runs on the server and
# on Kaggle (where /kaggle/input is read-only and the paths differ) without
# anyone editing it and then committing their machine's paths.
#     ROOT=/kaggle/working CHR_IMGS=... bash train_pseudo.sh goofy 7 2
ROOT=${ROOT:-/home/subnh3/projects/QuynhAnh/cartoon-pose-detection}
OURS=${OURS:-$ROOT/PoseAnything_ours}
OUT=${OUT:-$ROOT}                                         # where results are written
BASE=${BASE:-$OURS/work_dirs/selftrain_r4/best_PCK_epoch_40.pth}   # round 1 starts here
ADAPT=${ADAPT:-$OUT/adapt_$NAME}                          # split + adapters + pseudo
LBL_COCO=${LBL_COCO:-$ROOT/data/merged/coco_train.json}   # the existing real labels
LBL_IMGS=${LBL_IMGS:-$ROOT/data/merged/images/train}
CHR_IMGS=${CHR_IMGS:-$ROOT/data/${NAME}_eval/images}      # its labelled frames
UNLAB=${UNLAB:-$ROOT/data/${NAME}_frames}                 # its unlabelled frames
EVAL_COCO=${EVAL_COCO:-$ROOT/data/coco_$NAME.json}        # all its labelled frames
# Validation during the rounds is optional: the val split holds only the
# source characters, so it says "did we forget them", not "did the new one
# improve". When it is missing -- which it is anywhere but the server -- train
# with --no-validate rather than dying on a path the run does not need.
VAL_COCO=${VAL_COCO:-$ROOT/data/merged/coco_val.json}
VAL_IMGS=${VAL_IMGS:-$ROOT/data/merged/images/val}
IMGDIR=${IMGDIR:-$OUT/selftrain_images_$NAME}             # one flat dir for img_prefix
EPOCHS=${EPOCHS:-20}
GPU=${GPU:-0}                 # which GPU the single-process steps use
GPUS=${GPUS:-1}               # processes for TRAINING only; >1 uses torch.distributed
PORT=${PORT:-29500}           # raise it if a previous run left the port bound
# Per-process batch, chosen so the EFFECTIVE batch stays 2 however many GPUs there
# are. Changing the effective batch changes training dynamics, and a 2-GPU round
# would then not be comparable with a 1-GPU one -- which defeats the point of
# running rounds at all. Override only deliberately.
SPG=${SPG:-$(( 2 / GPUS > 0 ? 2 / GPUS : 1 ))}
CUMULATIVE=${CUMULATIVE:-1}   # 1: each round trains on from the last (Noisy Student).
                              # 0: each round restarts from BASE.
MAX_PER_CAT=${MAX_PER_CAT:-}                 # set e.g. 150 for the "balanced" variant
# CURRICULUM: a per-round cap, e.g. "120,240,480". Round r uses the r-th value
# as MAX_PER_CAT (the last value repeats once the rounds outrun it), and
# merge_coco keeps the HIGHEST-SCORING pseudo-labels instead of a random
# sample. The point is self-paced learning: train round 1 on only the frames
# the teacher is surest about, and let each better teacher earn more frames.
#
# Why this is not the --eps threshold that is already there: a threshold is a
# fixed bar, so a model that grows over-confident in round 2 floods the
# training set with its own mistakes -- textbook confirmation bias. A quota
# caps how much noise can enter however confident the model becomes.
#
# Set it and MAX_PER_CAT is ignored. Empty = the old fixed-cap behaviour.
CURRICULUM=${CURRICULUM:-}
RANK_BY=${RANK_BY:-pseudo_score}             # the field generate_pseudo writes
FILTER=${FILTER:-"--n-subsets 3 --shots 3 --eps 0.05 --min-visible 4 --use-embedding --emb-thresh 0.35"}
TTA=${TTA:-"--steps 20 --lr 1e-3 --mode norm"}
# The interpreter to run everything with. On Kaggle the repo's stack lives in a
# separate venv, and relying on PATH is fragile -- name it instead:
#   PY=/kaggle/temp/env/bin/python bash train_pseudo.sh goofy 7 2
PY=${PY:-python}
# ---------------------------------------------------------

[ "$VARIANT" = "balanced" ] && MAX_PER_CAT=${MAX_PER_CAT:-150}
TAG=$NAME${VARIANT:+_$VARIANT}
SUP=$ADAPT/support.json
# the dataset never samples a category outside this list, so a missing $CAT
# means training completes, looking healthy, having learnt nothing new
IDS="[1,2,3,4,5,$CAT]"

echo "=== 0. checks ==="
# Print every resolved path, always, whatever set it. "Does the file exist" is
# the weaker half of the question -- a path can exist and still be the wrong
# file, and then the failure surfaces three steps later as something unrelated
# ("category 6 has 0 labelled images") with no way to tell which input was wrong.
printf '  %-11s %s\n' \
  base "$BASE" \
  'real lbls' "$LBL_COCO" \
  'train imgs' "$LBL_IMGS" \
  'eval coco' "$EVAL_COCO" \
  'char imgs' "$CHR_IMGS" \
  unlabelled "$UNLAB" \
  out "$OUT"
for f in "$BASE" "$LBL_COCO" "$EVAL_COCO" "$UNLAB" "$CHR_IMGS"; do
  [ -e "$f" ] || { echo "MISSING: $f"; exit 1; }
done

# Existing is not enough: $EVAL_COCO must actually contain this category, or
# the split step dies with a message that says nothing about which file it read.
"$PY" - "$EVAL_COCO" "$CAT" <<'PYCHK'
import json, sys
p, cat = sys.argv[1], int(sys.argv[2])
d = json.load(open(p, encoding='utf-8'))
n = sum(a['category_id'] == cat for a in d.get('annotations', []))
have = {}
for a in d.get('annotations', []):
    have[a['category_id']] = have.get(a['category_id'], 0) + 1
if n == 0:
    raise SystemExit(
        'WRONG FILE: %s has no annotations for category %d.\n'
        '  it holds: %s\n'
        '  Set EVAL_COCO to the json for this character.' % (p, cat, have or '{}'))
print('  eval coco holds %d annotations for category %d' % (n, cat))
PYCHK
"$PY" -c "import mmcv, mmpose, torch" 2>/dev/null || {
  echo "MISSING: \$PY ($PY) cannot import mmcv/mmpose/torch."
  echo "         Point PY at the interpreter that has them, e.g."
  echo "         PY=/kaggle/temp/env/bin/python bash train_pseudo.sh $NAME $CAT $ROUNDS"
  exit 1; }
echo "  ok | $ROUNDS round(s)${MAX_PER_CAT:+, merge capped at $MAX_PER_CAT/cat} | $PY"
echo "     $PY | train on $GPUS GPU(s) x $SPG = effective batch $((GPUS * SPG))"

cd "$OURS"
# Non-fatal: every call below runs from this directory, so `import models`
# resolves from cwd whether or not the package is registered. setup.py develop
# also drags in the repo's requirements.txt, whose unpinned opencv-python wants
# numpy>=2 and so fails the whole run over something it does not need.
"$PY" setup.py develop >/dev/null 2>&1 || echo "  (setup.py develop failed; cwd import is enough)"
export WANDB_MODE=offline MPLBACKEND=Agg

# The support/query split, if it is not there yet. Written once and reused by
# every round and every measurement: the shots in it are the ones that end up
# in training, and the queries are the ones that never do. Re-splitting between
# rounds would quietly move images across that line.
# The split is the one thing a rerun must NOT recreate. support.json and
# query.json decide which images train and which measure; regenerate them and
# the new query set contains images the model has already trained on, so every
# number after that is wrong while looking entirely normal. A work dir does not
# survive a Kaggle session, so bring the split back from the dataset holding
# the previous round before step 2 below can decide to make a new one.
if [ ! -e "$SUP" ] && [ -d "$KIN" ]; then
  hits=$(find "$KIN" -path "*adapt_$NAME/support.json" 2>/dev/null | sort)
  SRC=${ADAPT_FROM:-$([ -z "$hits" ] || printf '%s\n' "$hits" | sed -n 1p)}
  if [ -n "$SRC" ] && [ -e "$SRC" ]; then
    echo "=== 0a2. restoring the split from $(dirname "$SRC") ==="
    mkdir -p "$ADAPT"
    cp -n "$(dirname "$SRC")"/* "$ADAPT"/ 2>/dev/null || true
    echo "  $(ls "$ADAPT" | wc -l) files -> $ADAPT"
  fi
fi

if [ ! -e "$SUP" ]; then
  echo "=== 0b. support/query split ==="
  mkdir -p "$ADAPT"
  "$PY" adapt_character.py --name "$NAME" --category "$CAT" \
    --config configs/cartoon/selftrain.py --checkpoint "$BASE" \
    --coco "$EVAL_COCO" --img-dir "$CHR_IMGS" --out-dir "$ADAPT" --steps 1
fi

# Strip superseded categories out of the REAL label file before it is merged.
#
# data/merged/coco_train.json still carries the old mixed set: 102 objects under
# category 6 "mickey_mouse", covering every Mickey and Minnie frame, from before
# the two were split into mickey=6 and minnie=8. Those labels are wrong now --
# Minnie figures are annotated as Mickey -- and the base config hid the problem
# by setting VALID_CLASS_IDS = [1,2,3,4,5], which self-training then undoes when
# it adds the target category to the list.
#
# The target character's own labels come from $SUP and $PSEUDO, never from here,
# so dropping the stale category costs nothing. Set STALE_CATS= (empty) to skip.
STALE_CATS=${STALE_CATS:-6}
if [ -n "$STALE_CATS" ]; then
  echo "=== 0c. strip superseded categories ($STALE_CATS) from \$LBL_COCO ==="
  CLEAN=$OUT/lbl_clean_$(echo "$STALE_CATS" | tr ' ,' '--').json
  EXC=""
  for c in $(echo "$STALE_CATS" | tr ',' ' '); do EXC="$EXC --exclude-category $c"; done
  "$PY" "$ROOT/merge_coco.py" --out "$CLEAN" $EXC "$LBL_COCO" | tail -4
  # If this emptied the file, STALE_CATS is wrong -- training on nothing but
  # pseudo-labels would run, and would quietly forget every source character.
  "$PY" -c "
import json,sys
d=json.load(open(sys.argv[1],encoding='utf-8'))
n=len(d['annotations'])
if n < 100:
    raise SystemExit('only %d annotations left after stripping %s -- that is not '
                     'the source-character set. Check STALE_CATS.' % (n, sys.argv[2]))
" "$CLEAN" "$STALE_CATS"
  LBL_COCO=$CLEAN
fi

echo "=== 1. one flat image dir ==="
mkdir -p "$IMGDIR"
for d in "$LBL_IMGS" "$CHR_IMGS" "$UNLAB"; do
  cp -n "$d"/*.jpg "$IMGDIR"/ 2>/dev/null || true
done
echo "  $(ls "$IMGDIR" | wc -l) images"

# Every measurement reads the split from $SUP, so the support shots are the ones
# in training and the query images are the ones that are not. --trials 1 --seed 0
# stays because it is what the pin degrades to when $SUP is a drawn split; any
# other seed would draw a support set whose queries include trained-on images.
# Passing $SUP explicitly is what makes a CHOSEN support set safe -- without it
# test_tta re-draws, and the shots in training come back as queries, which
# inflates the score and announces nothing.
# test_tta.py prints the no-TTA and with-TTA columns from one call, so each of
# these fills a row of the table.
PIN=""
if [ -f "$SUP" ]; then PIN="--support-coco $SUP"; else
  echo "  !! $SUP missing: test_tta will draw its own support set, which is only"
  echo "     safe if the split was drawn too. Do not trust a CHOSEN split here."
fi
measure () {   # measure <checkpoint> <outfile>
  "$PY" test_tta.py --config configs/cartoon/selftrain.py --checkpoint "$1" \
    --coco "$EVAL_COCO" --img-dir "$CHR_IMGS" --category "$CAT" \
    --shots 5 --trials 1 --seed 0 $PIN $TTA | tee "$2" | tail -12
}

# A round takes most of a Kaggle session, so continuing a finished run is the
# normal way to reach round 2 -- not a recovery path. Without this the loop
# always restarts at 1, the existing work dir is archived, and round 1 is
# retrained from scratch before round 2 can begin.
FROM_ROUND=${FROM_ROUND:-1}
if [ "$FROM_ROUND" -gt 1 ]; then
  PREV=$OUT/work_dirs/selftrain_${TAG}_r$((FROM_ROUND - 1))/latest.pth
  # A work dir does not survive a Kaggle session, so round 1's checkpoint comes
  # back as a dataset -- mounted READ-ONLY, where mmpose cannot write. Copy it
  # into the writable work dir. PREV_CKPT names it; otherwise it is searched
  # for by PATH, never by bare filename, since every run writes a latest.pth.
  if [ ! -e "$PREV" ]; then
    SRC=${PREV_CKPT:-}
    if [ -z "$SRC" ] && [ -d "$KIN" ]; then
      hits=$(find "$KIN" -path "*selftrain_${TAG}_r$((FROM_ROUND - 1))/latest.pth" 2>/dev/null | sort)
      SRC=$([ -z "$hits" ] || printf '%s\n' "$hits" | sed -n 1p)
    fi
    if [ -n "$SRC" ] && [ -e "$SRC" ]; then
      echo "    bringing round $((FROM_ROUND - 1)) across from $SRC"
      mkdir -p "$(dirname "$PREV")"
      cp "$SRC" "$PREV"
    fi
  fi
  [ -e "$PREV" ] || { echo "!! FROM_ROUND=$FROM_ROUND needs $PREV, which is not there."
                      echo "   Set PREV_CKPT=/kaggle/input/<dataset>/.../latest.pth"; exit 1; }
  echo "=== 2. BEFORE: skipped, resuming at round $FROM_ROUND from $PREV ==="
  CKPT=$PREV
else
  echo "=== 2. BEFORE: the base model ==="
  measure "$BASE" "$OUT/measure_${TAG}_r0.txt"
  CKPT=$BASE
fi

for r in $(seq "$FROM_ROUND" "$ROUNDS"); do
  echo "================ $TAG  round $r / $ROUNDS ================"
  WORK=$OUT/work_dirs/selftrain_${TAG}_r$r
  # $TAG, not $NAME: two variants of the same character (balanced vs not,
  # teacher-adapter on vs off) otherwise write over each other's pseudo-labels
  # and adapters, which silently ruins any A/B between them. support.json
  # deliberately stays keyed on $NAME so every variant shares one split.
  ADAPTER=$ADAPT/${TAG}_adapter_r$r.pth
  PSEUDO=$ADAPT/pseudo_${TAG}_r$r.json
  MERGED=$ADAPT/train_${TAG}_r$r.json

  # a) fit an adapter on the CURRENT model and teach with it. It is ~0.08% of
  #    the parameters, so it is cheap, and a better teacher gets more frames
  #    through the filter: on Goofy, coverage 0.221 -> 0.258, about +17%, with
  #    no measurable difference in the accuracy of what survives.
  #
  #    An earlier note here claimed "490 frames against 44". That comparison
  #    was confounded -- those two runs differed in the filter thresholds as
  #    well as the teacher -- and the controlled number is the +17% above.
  #
  #    CAVEAT, and the reason TEACHER_ADAPTER exists: that +17% was measured
  #    with the BASE model as teacher. On Goofy, adapting a model that has
  #    ALREADY been self-trained makes it worse on every metric (round 2:
  #    0.619 -> 0.587 at PCK@0.05), because the character is already learnt
  #    and fitting 5 frames only overfits. The same argument may apply to the
  #    teacher from round 2 on, which would mean this step quietly degrades
  #    the labels -- and would explain why round 2 gained only +0.009.
  #    Untested. TEACHER_ADAPTER=0 runs the rounds without it, for the A/B.
  TEACHER_ADAPTER=${TEACHER_ADAPTER:-1}
  if [ "$TEACHER_ADAPTER" = "1" ]; then
    echo "--- a) adapter for round $r ---"
    "$PY" test_tta.py --config configs/cartoon/selftrain.py --checkpoint "$CKPT" \
      --coco "$EVAL_COCO" --img-dir "$CHR_IMGS" --category "$CAT" \
      --shots 5 --trials 1 --seed 0 $PIN $TTA --save-adapted "$ADAPTER" | tail -4
    TEACH=(--adapter "$ADAPTER")
  else
    echo "--- a) skipped: TEACHER_ADAPTER=0, teaching with the plain model ---"
    TEACH=()
  fi

  echo "--- b) pseudo-label $(ls "$UNLAB"/*.jpg | wc -l) frames ---"
  "$PY" generate_pseudo.py --config configs/cartoon/selftrain.py \
    --checkpoint "$CKPT" "${TEACH[@]}" \
    --support-coco "$SUP" --support-img-dir "$CHR_IMGS" --category "$CAT" \
    --unlabeled-dir "$UNLAB" --out "$PSEUDO" $FILTER | tail -3

  # c) merge. query.json is not an input -- and that alone is NOT enough, which
  #    is why --exclude-images is passed too.
  #
  #    The query frames also arrive through $LBL_COCO. The merged training json
  #    still carries the OLD mixed annotations for this footage: 102 objects
  #    under category 6 "mickey_mouse", covering every Mickey AND Minnie frame,
  #    from before the two were split into 6 and 8. Training Mickey samples
  #    category 6, so without the exclusion the model trains on exactly the
  #    images it is then measured on, and the round reports a large gain that
  #    means nothing. Nothing downstream would notice.
  echo "--- c) merge (holding out $(basename "$ADAPT")/query.json) ---"
  CAP=$MAX_PER_CAT
  if [ -n "$CURRICULUM" ]; then
    # the r-th entry, or the last one once the rounds outrun the schedule
    CAP=$(echo "$CURRICULUM" | awk -F, -v r="$r" '{print (r<=NF) ? $r : $NF}')
    echo "    curriculum round $r: at most $CAP per character, best first"
  fi
  "$PY" "$ROOT/merge_coco.py" --out "$MERGED" \
    --exclude-images "$ADAPT/query.json" \
    ${CAP:+--max-per-cat $CAP --rank-by $RANK_BY} \
    "$LBL_COCO" "$SUP" "$PSEUDO" | tail -5

  # Belt and braces: assert the invariant on the file that will actually be
  # trained on, rather than trusting the flag above to have been passed.
  "$PY" - "$MERGED" "$ADAPT/query.json" <<'PYCHECK'
import json, sys
train = {i['file_name'] for i in json.load(open(sys.argv[1], encoding='utf-8'))['images']}
query = {i['file_name'] for i in json.load(open(sys.argv[2], encoding='utf-8'))['images']}
leak = train & query
if leak:
    raise SystemExit('LEAK: %d query frames are in the training json, first: %s'
                     % (len(leak), sorted(leak)[:5]))
print('  [holdout] verified: none of the %d query frames are in training' % len(query))
PYCHECK

  # And: can every category actually form an episode? The loader drops an
  # annotation with no bbox, a degenerate bbox, no keypoints, or -- the one
  # that reads as a data problem and is really a path problem -- an image that
  # is not under img_prefix, all four in silence. It then dies in
  # random.sample() with "Sample larger than population", which names neither
  # the category nor the reason and is three steps from the cause. A round
  # where the filter kept 0 pseudo-labels fails exactly here, blaming the
  # dataset loader for a decision made back in step (b).
  "$PY" "$ROOT/check_episodes.py" --coco "$MERGED" --img-dir "$IMGDIR" \
    --cats $(echo "$IDS" | tr -d '[]' | tr ',' ' ') --num-shots 5

  # d) train on from the previous round's weights (CUMULATIVE=1, the default)
  #    or restart from the base each round (CUMULATIVE=0).
  #
  #    Cumulative is what Noisy Student does, and the reason is arithmetic:
  #    restarting makes round N just "base + EPOCHS epochs on round-N labels",
  #    so the only thing that ever improves is the labels. Once those saturate
  #    -- which they do after a round or two -- the later rounds buy nothing.
  #    Training on compounds instead.
  #
  #    What it costs is confirmation bias: the model reinforcing its own
  #    mistakes round after round. That is what the per-round measurement and
  #    the regression stop below are for.
  echo "--- d) train ($EPOCHS epochs) ---"
  # A work dir left over from an earlier attempt at this same round must not be
  # trained into. mmpose would resume from its latest.pth, find the epoch budget
  # already spent, train ZERO iterations, and the measure step below would then
  # report that OLD checkpoint as this round's result -- a silent no-op that
  # looks like a finished round. It happened: a Mickey round came back at
  # PCK@0.2 0.989, which was the previous, leaking checkpoint's score.
  #
  # Archive rather than delete: a stale round may still be the only copy of a
  # result, and this script is not the place to destroy one.
  if [ -e "$WORK/latest.pth" ]; then
    STALE=$WORK.stale.$(date +%Y%m%d-%H%M%S)
    echo "    !! $WORK already holds a finished run."
    echo "    !! moving it to $STALE so this round trains from scratch."
    mv "$WORK" "$STALE"
  fi
  TRAIN_T0=$(date +%s)
  [ "$CUMULATIVE" = "1" ] && START=$CKPT || START=$BASE
  echo "    starting from: $START"
  CFG_OPTS=(load_from="$START" total_epochs=$EPOCHS
            data.samples_per_gpu=$SPG
            data.train.ann_file="$MERGED"
            data.train.img_prefix="$IMGDIR/"
            data.train.valid_class_ids="$IDS")
  if [ -e "$VAL_COCO" ]; then
    CFG_OPTS+=(data.val.ann_file="$VAL_COCO" data.val.img_prefix="$VAL_IMGS/")
    NOVAL=""
  else
    echo "    no val set at $VAL_COCO -- training with --no-validate"
    NOVAL="--no-validate"
  fi
  if [ "$GPUS" -gt 1 ]; then
    echo "    $GPUS GPUs x $SPG per GPU = effective batch $((GPUS * SPG))"
    # DDP asserts that every parameter took part in producing the loss, and in
    # this model some genuinely do not: the Swin backbone uses stochastic depth
    # (drop_path_rate=0.3), so on any given step a deep block's residual branch
    # can be skipped outright, and with one sample per GPU that leaves its
    # parameters with no gradient. DDP then aborts with "Expected to have
    # finished reduction in the prior iteration", naming indices that land
    # inside backbone.layers.2.blocks.17.
    #
    # This is a property of the architecture, not a bug to chase: the fix is to
    # let DDP discover the unused parameters each step. It costs a little speed,
    # which is why it is set only when it is needed. Single-GPU runs never hit
    # this, which is why the Goofy rounds never did.
    CFG_OPTS+=(find_unused_parameters=True)
    "$PY" -m torch.distributed.run --nproc_per_node="$GPUS" --master_port="$PORT"       train.py --config configs/cartoon/selftrain.py --work-dir "$WORK"       --launcher pytorch $NOVAL --cfg-options "${CFG_OPTS[@]}"
  else
    CUDA_VISIBLE_DEVICES=$GPU "$PY" train.py       --config configs/cartoon/selftrain.py --work-dir "$WORK"       $NOVAL --cfg-options "${CFG_OPTS[@]}"
  fi

  echo "--- e) measure round $r ---"
  # Prove training actually happened before trusting the number. Resuming a
  # finished run, a crash the launcher swallowed, or a wrong work dir all end
  # here with a checkpoint that predates this round, and the measurement would
  # report it as a result.
  [ -e "$WORK/latest.pth" ] || { echo "!! no $WORK/latest.pth -- training produced nothing"; exit 1; }
  if [ "$(stat -c %Y "$WORK/latest.pth" 2>/dev/null || echo 0)" -lt "$TRAIN_T0" ]; then
    echo "!! $WORK/latest.pth is OLDER than this round's training step."
    echo "!! Training was a no-op, so measuring it would report stale weights."
    exit 1
  fi
  measure "$WORK/latest.pth" "$OUT/measure_${TAG}_r$r.txt"

  # Stop if this round went backwards. Training on compounds whatever the
  # previous round became, so carrying a bad round forward poisons every round
  # after it -- and the useful artefact is the last round that improved, which
  # $CKPT still points at.
  prev=$(grep -oP '^PCK@0.05\s+\K[0-9.]+' "$OUT/measure_${TAG}_r$((r-1)).txt" 2>/dev/null || echo 0)
  now=$(grep -oP '^PCK@0.05\s+\K[0-9.]+' "$OUT/measure_${TAG}_r$r.txt" 2>/dev/null || echo 0)
  if awk "BEGIN{exit !($now < $prev - 0.005)}"; then
    echo "!! round $r PCK@0.05 $now < round $((r-1)) $prev -- the labels got worse."
    echo "!! stopping; keeping round $((r-1)). Tighten --eps in FILTER and rerun."
    break
  fi
  echo "    round $r: PCK@0.05 $prev -> $now"
  CKPT=$WORK/latest.pth            # next round teaches with this
done

echo
echo "================ $TAG ================"
for f in "$OUT"/measure_${TAG}_r*.txt; do
  echo "--- $(basename "$f" .txt)"
  grep -E "^PCK@|^EPE" "$f"
done
echo
echo "Each line is:  no TTA | with TTA | delta | unmasked."
echo "Self-training should move the 'no TTA' column -- it changed the weights,"
echo "so the gain must be there without adapting at all. Whether '+TTA' still"
echo "gains on top is the question of whether the two compose."
echo "Rounds should improve while the teacher does, then flatten. A round that"
echo "goes backwards means the labels got worse: tighten --eps in FILTER."
echo "If PCK@0.2 rises while PCK@0.05 falls, the labels taught position but"
echo "blurred precision -- same fix."
