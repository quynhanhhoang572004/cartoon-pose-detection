# Kaggle notebook cell: measure characters with and without the test-time
# adapter. Paste as ONE cell, after the environment cell.
#
# The environment cell is in .claude/skills/adapt-new-character/references/
# kaggle.md -- do not improvise it, every pin there exists because something
# broke without it.
#
# To add a character, add a row to CHARACTERS. Never copy this file.

import glob, os, subprocess

PY   = "/kaggle/temp/env/bin/python"
WORK = "/kaggle/working/cartoon-pose-detection"
REPO = f"{WORK}/PoseAnything_ours"

#  ------------------------------------------------------------------ clone
if not os.path.isdir(REPO):
    from kaggle_secrets import UserSecretsClient
    tok = UserSecretsClient().get_secret("GH_TOKEN")
    # capture_output, NOT check=True: on failure CalledProcessError puts the
    # whole command -- token included -- into the traceback, and a saved
    # notebook keeps that forever.
    subprocess.run(
        ["git", "clone", "--depth", "1", "-b", "develop",
         f"https://{tok}@github.com/quynhanhhoang572004/cartoon-pose-detection.git",
         WORK],
        capture_output=True, text=True)
    del tok
    assert os.path.isdir(REPO), "clone failed (check the GH_TOKEN secret)"

subprocess.run([PY, "setup.py", "develop", "-q"], cwd=REPO,
               capture_output=True, text=True)

#  ------------------------------------------------- resolve inputs by NAME
# Glob for the filename, never for a dataset slug: a slug changes when someone
# renames or re-versions a dataset, the filename does not.
def find(pattern):
    hits = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    assert hits, f"NOT FOUND in /kaggle/input: {pattern}"
    return hits[0]

CKPT = find("best_PCK_epoch_40.pth")                  # the BASE model
IMGS = os.path.dirname(find("mickey_mouse_00078.jpg"))

# The config must match the CHECKPOINT's architecture. keypoint_agg and
# with_contrast_loss decide which tensors exist; a mismatch shows up as a
# shape error or a wall of "unexpected key", not as a bad score.
CONFIG = f"{REPO}/configs/cartoon/train_merged_supcon.py"

CHARACTERS = [("mickey", 6), ("minnie", 8)]           # add rows here

#  --------------------------------------------------------------- measure
# --trials 10, not 1. Nothing is trained here, so every support draw is clean,
# and a 5-shot score swings ~+-0.025 with which five frames fall out -- twice
# the TTA effect. test_tta.py pairs the delta on the same draw.
for name, cat in CHARACTERS:
    coco = find(f"coco_{name}.json")
    log  = f"/kaggle/working/tta_{name}.txt"
    cmd = (
        f"cd {REPO} && MPLBACKEND=Agg {PY} test_tta.py"
        f" --config {CONFIG} --checkpoint {CKPT}"
        f" --coco {coco} --img-dir {IMGS} --category {cat}"
        f" --shots 5 --trials 10 --steps 20 --lr 1e-3 --mode norm"
        f" --save-adapted /kaggle/working/{name}_adapter.pth"
        f" 2>&1 | tee {log}"
    )
    print("=" * 72)
    print(cmd)          # printing it means an unset variable is visible at once
    print("=" * 72)
    # One line, and no backslash after '!' -- IPython mangles the continuation.
    get_ipython().system(cmd)

print("\nlogs: /kaggle/working/tta_*.txt")
print("Read the MASKED column as the CAPE number. PCK@0.05 near 0.84-0.94")
print("means the character was in training; an unseen one sits near 0.47.")
