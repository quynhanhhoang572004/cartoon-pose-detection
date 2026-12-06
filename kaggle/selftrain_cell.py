# Kaggle notebook cell: self-train a character on its own pseudo-labels, then
# measure. Paste as ONE cell, after the environment cell.
#
# The environment cell is in .claude/skills/adapt-new-character/references/
# kaggle.md -- do not improvise it, every pin there exists because something
# broke without it.
#
# This drives train_pseudo.sh, which does the whole round: fit an adapter ->
# pseudo-label the unlabelled pool -> filter -> merge with the real labels ->
# train -> measure. Nothing here duplicates that logic; this cell only resolves
# Kaggle's paths and passes them in as environment variables.
#
# To add a character, add a row to CHARACTERS. Never copy this file.
#
# BEFORE RUNNING, know what the result can and cannot say. Goofy's pool was
# 614 frames and kept 490 pseudo-labels. Mickey and Minnie SHARE 91 frames, so
# each will keep a few dozen at best. A small or absent gain is then a statement
# about the pool, not about the method -- see E0 in EXPERIMENTS.md. Run it to
# find out whether the pipeline works end to end on a second character, and to
# get an honest "data-limited" row; do not run it expecting Goofy's +0.184.

import glob, os, subprocess

PY   = "/kaggle/temp/env/bin/python"
ROOT = "/kaggle/working/cartoon-pose-detection"   # repo root: merge_coco.py lives here
OURS = f"{ROOT}/PoseAnything_ours"
OUT  = "/kaggle/working/out"                      # everything this run writes

#  ------------------------------------------------------------------ clone
if not os.path.isdir(OURS):
    from kaggle_secrets import UserSecretsClient
    tok = UserSecretsClient().get_secret("GH_TOKEN")
    # capture_output, NOT check=True: on failure CalledProcessError puts the
    # whole command -- token included -- into the traceback, and a saved
    # notebook keeps that forever.
    subprocess.run(
        ["git", "clone", "--depth", "1", "-b", "develop",
         f"https://{tok}@github.com/quynhanhhoang572004/cartoon-pose-detection.git",
         ROOT],
        capture_output=True, text=True)
    del tok
    assert os.path.isdir(OURS), "clone failed (check the GH_TOKEN secret)"

os.makedirs(OUT, exist_ok=True)


#  ------------------------------------------------- resolve inputs by NAME
# Glob for the filename, never for a dataset slug: a slug changes when someone
# renames or re-versions a dataset, the filename does not. But a bare "first hit
# wins" is a trap -- more than one attached dataset can carry a file of the same
# name, and the merged training data contains mickey_mouse_*.jpg too, so
# resolving the eval images by filename alone can silently point at the training
# copy and produce a suspiciously good "held-out" number.
def find(pattern, root="/kaggle/input"):
    hits = sorted(glob.glob(f"{root}/**/{pattern}", recursive=True))
    assert hits, f"NOT FOUND under {root}: {pattern}"
    folders = {os.path.dirname(h) for h in hits}
    if len(folders) > 1:
        print(f"  ! {pattern} found in {len(folders)} folders:")
        for f in sorted(folders):
            print(f"      {f}")
        print(f"    -> using {os.path.dirname(hits[0])}; pin the dataset to override")
    return hits[0]

EVAL_DATA = "/kaggle/input/datasets/hoangngocquynhanh/mickey-minnie-eval"
if not os.path.isdir(EVAL_DATA):
    print(f"note: {EVAL_DATA} is not attached; searching all of /kaggle/input")
    EVAL_DATA = "/kaggle/input"

BASE     = find("best_PCK_epoch_40.pth")                       # source-only model
CHR_IMGS = os.path.dirname(find("mickey_mouse_00078.jpg", EVAL_DATA))
UNLAB    = f"{os.path.dirname(CHR_IMGS)}/unlabeled"            # packed by pack_eval_data.sh
LBL_COCO = find("coco_train.json")                             # the real labels

# The training images sit beside coco_train.json in the merged dataset, but the
# exact depth has changed between versions. Try the documented layout, then fall
# back to any directory named train that actually holds jpgs.
_lbl_root = os.path.dirname(LBL_COCO)
LBL_IMGS = f"{_lbl_root}/images/train"
if not glob.glob(f"{LBL_IMGS}/*.jpg"):
    cands = sorted(d for d in glob.glob(f"{_lbl_root}/**/train", recursive=True)
                   if glob.glob(f"{d}/*.jpg"))
    assert cands, f"no training images found under {_lbl_root}"
    LBL_IMGS = cands[0]
    print(f"note: training images are at {LBL_IMGS}, not images/train")

assert os.path.isdir(UNLAB), (
    f"no unlabelled pool at {UNLAB}.\n"
    f"Re-pack and version the dataset with it:\n"
    f"  UNLAB=data/mickey_mouse/frames_other bash kaggle/pack_eval_data.sh mickey:6 minnie:8")
print(f"base checkpoint  : {BASE}")
print(f"labelled frames  : {CHR_IMGS}  ({len(glob.glob(CHR_IMGS + '/*.jpg'))} jpg)")
print(f"unlabelled pool  : {UNLAB}  ({len(glob.glob(UNLAB + '/*.jpg'))} jpg)")
print(f"real labels      : {LBL_COCO}")
print(f"training images  : {LBL_IMGS}  ({len(glob.glob(LBL_IMGS + '/*.jpg'))} jpg)")
print()


#  --------------------------------------------------------------- the run
CHARACTERS = [("mickey", 6), ("minnie", 8)]   # add rows here
ROUNDS     = 1          # a round is ~20 epochs; 2 rounds will not fit a session
EPOCHS     = 20
VARIANT    = "balanced" # caps the merge at MAX_PER_CAT so the source characters
                        # are not drowned by one character's pseudo-labels

# Set GPUS=2 on Kaggle's "GPU T4 x2" accelerator -- the notebook's Accelerator
# setting has to say x2 first, or torch.distributed hangs waiting for a rank
# that will never appear. train_pseudo.sh then drops samples-per-GPU to 1 so the
# EFFECTIVE batch stays 2 either way: the gradient is averaged across ranks, so
# 2 GPUs x 1 is the same arithmetic as 1 GPU x 2, and the result stays
# comparable with the single-GPU Goofy rounds. Changing the effective batch
# would change training dynamics and break that comparison, which is the whole
# reason to run rounds at all.
GPUS = 2

# Check it against what torch actually sees, in the venv that will run the
# training -- not in Kaggle's own Python, which has a different torch.
_seen = int(subprocess.run(
    [PY, "-c", "import torch;print(torch.cuda.device_count())"],
    capture_output=True, text=True).stdout.strip() or 0)
assert _seen >= GPUS, (
    f"GPUS={GPUS} but torch sees {_seen} device(s).\n"
    f"Set the notebook's Accelerator to 'GPU T4 x2', or set GPUS = {max(_seen, 1)}.")
print(f"torch sees {_seen} GPU(s); training on {GPUS}")

# Roughly 10 min/epoch on one T4, so a round is ~3.5 h per character; two T4s
# bring that to roughly 2 h. Two characters still has to fit Kaggle's 12 h limit
# alongside the image copy. If it looks tight, cut CHARACTERS to one and run two
# sessions -- train_pseudo.sh tags everything by character, so the second
# session does not overwrite the first.
print(f"{len(CHARACTERS)} character(s) x {ROUNDS} round(s) x {EPOCHS} epochs"
      f"  ~= {len(CHARACTERS) * ROUNDS * EPOCHS * 10 / 60 / GPUS:.1f} h")
print("Use Save Version -> Save & Run All so it survives a lost connection.\n")

for name, cat in CHARACTERS:
    env = {
        "PY": PY, "ROOT": ROOT, "OURS": OURS, "OUT": OUT,
        "BASE": BASE,
        "LBL_COCO": LBL_COCO, "LBL_IMGS": LBL_IMGS,
        "CHR_IMGS": CHR_IMGS, "UNLAB": UNLAB,
        "EVAL_COCO": find(f"coco_{name}.json", EVAL_DATA),
        # The val split holds only the SOURCE characters, so it answers "did we
        # forget them" (that is E4), not "did this character improve". It is not
        # in the attached data, and pointing this at a path that does not exist
        # is how train_pseudo.sh is told to pass --no-validate.
        "VAL_COCO": "/kaggle/working/no-val-on-kaggle",
        "EPOCHS": str(EPOCHS),
        "MAX_PER_CAT": "150",
        # GPUS affects TRAINING only. The adapter, the pseudo-labelling and the
        # measurement are single-process by design: they are short, and a
        # distributed launch there would only add a way to fail.
        "GPUS": str(GPUS),
        # Raise it if a previous run in this session left the port bound -- the
        # symptom is a hang at "train", not an error.
        "PORT": "29501",
    }
    cmd = (" ".join(f'{k}="{v}"' for k, v in env.items())
           + f" bash {ROOT}/train_pseudo.sh {name} {cat} {ROUNDS} {VARIANT}"
           + f" 2>&1 | tee {OUT}/selftrain_{name}.txt")
    print("=" * 72)
    print(cmd)          # printing it means an unset variable is visible at once
    print("=" * 72)
    # One line, and no backslash after '!' -- IPython mangles the continuation.
    get_ipython().system(cmd)

print("\n" + "=" * 72)
print("What this run wrote, under /kaggle/working/out :")
for p in sorted(glob.glob(f"{OUT}/measure_*.txt") + glob.glob(f"{OUT}/selftrain_*.txt")):
    print("   ", p)
print("""
Read measure_<char>_balanced_r0.txt (base) against _r1.txt (self-trained).
Each PCK line is:  no TTA | with TTA | delta | unmasked.

Self-training must move the 'no TTA' column -- it changed the weights, so the
gain has to be there without adapting at all. On Goofy, '+TTA' then stopped
adding anything, which is the finding that self-training supersedes TTA.

DOWNLOAD THE CHECKPOINTS before the session ends: /kaggle/working/out/work_dirs/
selftrain_<char>_balanced_r1/latest.pth . /kaggle/temp is gone when the session
ends and an unsaved /kaggle/working is not guaranteed either -- version them
into the checkpoint dataset.""")
