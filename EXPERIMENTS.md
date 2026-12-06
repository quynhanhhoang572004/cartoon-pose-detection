# Experiment plan — what is missing before this is a journal paper

Status at the time of writing: one unseen character (Goofy), one seed, no
baselines. Everything below closes a specific hole that a reviewer would put a
finger on. Run them roughly in order — the early ones are cheap and the later
ones depend on knowing the early answers.

Tick a box when the result is **written into the table at the bottom**, not
when the command finishes.

---

## E0 · Prerequisites (do this first, it is not optional)

- [ ] **Mine more unlabelled frames for Mickey and Minnie**

Self-training needs an unlabelled pool. Goofy had hundreds of frames and kept
490 pseudo-labels. Mickey and Minnie currently share **91 frames** in
`data/mickey_mouse/frames_other`, and some of those are already labelled. That
is too thin for the loop to do anything, and a round that pseudo-labels 30
frames will show no effect for reasons that have nothing to do with the method.

Use the existing mining pipeline (`tools/mine_frames.py`, the yt-dlp → ffmpeg →
blur/duplicate filter → CLIP character filter chain). Target **300+ frames per
character** before starting E1.

- [ ] **Decide how to handle frames containing both Mickey and Minnie**

A large fraction of this footage shows both characters in shot — 33 of the 102
labelled frames do. `generate_pseudo.py` produces one annotation per frame, so
on a two-character frame it may land on the wrong mouse, and nothing in the
filter would notice: the pose is plausible, the embedding is a mouse, the
confidence is high. Options, cheapest first:

1. Exclude two-character frames from the unlabelled pool (a CLIP or simple
   detector pass; loses data but is safe).
2. Let the support embedding filter decide and accept the noise, then measure
   whether Minnie's round-1 result is worse than Mickey's.

This matters more for Minnie, who appears alongside Mickey more often than the
reverse. **Flag whichever option is chosen in the paper** — it is a real
limitation of the dataset, not something to hide.

---

## E1 · Mickey and Minnie through the full pipeline

**Question it answers.** Does the method generalise, or did it fit one
character? Takes the evaluation from n=1 to n=3. *This is the most dangerous
hole: "single-character evaluation" is on its own enough to reject a paper.*

```bash
export ROOT=/home/subnh3/projects/QuynhAnh/cartoon-pose-detection
export BASE=$ROOT/PoseAnything_ours/work_dirs/selftrain_r4/best_PCK_epoch_40.pth

# Mickey — category 6
CHR_IMGS=$ROOT/data/label_set/images \
UNLAB=$ROOT/data/mickey_mouse/frames_other \
EVAL_COCO=$ROOT/data/coco_mickey.json \
bash train_pseudo.sh mickey 6 2 balanced

# Minnie — category 8
CHR_IMGS=$ROOT/data/label_set/images \
UNLAB=$ROOT/data/mickey_mouse/frames_other \
EVAL_COCO=$ROOT/data/coco_minnie.json \
bash train_pseudo.sh minnie 8 2 balanced
```

**`BASE` must be the same checkpoint for all three characters** — the model
trained on the five source characters only. Starting Mickey from the
Goofy-self-trained checkpoint would conflate the two experiments and make the
numbers meaningless. Set it explicitly rather than trusting the default.

**Record.** The four rows of the 2×2 table for each character, from
`measure_mickey_balanced_r{0,1,2}.txt` and the Minnie equivalents. Also record
**how many joints were scored** (`n=… scored`) — it will differ per character
and the paper must report it.

**What would count as a problem.** If Mickey and Minnie gain far less than
Goofy's +0.148, the honest reading is that Goofy was favourable, not that the
method failed — report all three and say so. If one of them *loses*, check the
two-character contamination from E0 before concluding anything.

---

## E2 · Batch-norm-statistics baseline

**Question it answers.** We claim +0.085 PCK@0.05 from the adapter. How much of
that needs no gradient at all — just recomputing normalisation statistics on
the support images? Until this is answered the first contribution hangs.

**Blocked: needs code.** About 20 lines in `test_tta.py`:

- add `--mode stats`
- in that mode: put every normalisation layer in train mode, run forward passes
  over the 5 support images with `torch.no_grad()`, so the running mean and
  variance update from the new domain
- no optimizer, no backward pass, no parameter updates at all
- then evaluate exactly as the other modes do, so the numbers are comparable

```bash
python test_tta.py --config configs/cartoon/selftrain.py --checkpoint $BASE \
  --coco data/coco_goofy.json --img-dir <imgs> --category 7 \
  --shots 5 --trials 1 --seed 0 --mode stats
```

**Record.** One row per character, beside the `--mode norm` row.

**How to read it.** If stats-only recovers most of the gain, the gradient-based
adapter is not earning its complexity and the paper should say so plainly. If
it recovers little, that is a strong result and belongs in the abstract.

---

## E3 · Ten trials, mean ± standard deviation

**Question it answers.** Are the numbers stable, or is the table one lucky
seed? The exact `+0.000` at PCK@0.05 between self-trained and
self-trained+adapter is suspicious on a single run.

```bash
python test_tta.py ... --trials 10        # instead of --trials 1
```

**Caution.** `train_pseudo.sh` deliberately pins `--trials 1 --seed 0` because
other seeds draw a different support set, whose query images include frames the
model trained on. **E3 is a separate, final measurement** against the base
model and the frozen final checkpoint — do not change the seed inside the
training loop.

**Record.** Every number in the final table becomes `mean ± std`. If a gap
that looked real disappears inside one standard deviation, it was never real.

---

## E4 · Regression check on the source characters

**Question it answers.** Did self-training on a new character damage the five
it already knew? Certain to be asked, cheap to answer.

```bash
cd PoseAnything_ours
python test.py configs/cartoon/train_merged.py <selftrained_ckpt>.pth
```

Compare against the same command on `$BASE`. Both use
`VALID_CLASS_IDS = [1,2,3,4,5]`, so this measures only the source characters.

**Record.** Source-character PCK before and after, per character if possible.

**How to read it.** A small drop is expected and acceptable, and saying so with
a number is far stronger than not measuring. A large drop means the pseudo-label
share is too high — lower `MAX_PER_CAT` (the `balanced` variant already caps it
at 150) and rerun.

---

## E5 · Fixed-skeleton baseline

**Question it answers.** *Why use a category-agnostic architecture at all?* If a
conventional pose model fine-tuned on the same five images is competitive, the
architectural choice of the whole paper has no justification. Better to find
out now than from a reviewer.

Two variants, both on the shared 21-keypoint skeleton:

- [ ] **HRNet-21 trained on the five source characters**, evaluated zero-shot on
      Goofy / Mickey / Minnie
- [ ] **the same model fine-tuned on each character's 5 support images**, which
      is the fair comparison to our setting: identical label budget

`mmpose` 0.29 ships HRNet configs; the work is writing a dataset class for the
21-keypoint skeleton and the existing COCO files.

**Record.** Both variants beside our four rows, same characters, same scored
joints, same metric.

**This is the experiment most likely to change the paper's framing**, so do not
leave it until the end.

---

## E6 · Complete the ablation (it is 3/4 done)

**Question it answers.** Do `attn` aggregation and the SupCon loss stay in the
paper? **Largely answered already** — three of the four cells exist, on the
source-character split:

| run | AUC | EPE | PCK@0.05 | @0.1 | @0.2 | mPCK |
|---|---|---|---|---|---|---|
| mean (baseline) | 0.9216 | 36.25 | 0.7198 | 0.8944 | 0.9651 | 0.9010 |
| attn | 0.9246 | 33.46 | 0.7454 | 0.9104 | 0.9700 | 0.9111 |
| attn + SupCon | 0.9265 | 30.99 | **0.7658** | 0.9088 | 0.9713 | **0.9165** |

Both components earn their place. `attn` beats `mean` on every metric, and
SupCon adds again on top. EPE is the cleanest signal: **36.25 → 33.46 → 30.99**,
a 14.5% reduction, monotone. The single wobble is PCK@0.1, where SupCon is
0.0016 below `attn` — noise at one seed.

**What is still missing: one cell.**

- [ ] **mean + SupCon**

The table is *incremental*, not factorial, so it shows SupCon helping on top of
`attn` but not that it helps on its own. One run completes the 2×2 and closes
the question:

```bash
python train.py --config configs/cartoon/train_merged_supcon.py   --work-dir work_dirs/ablate_mean_supcon   --cfg-options model.keypoint_head.keypoint_agg="'mean'"                 model.keypoint_head.with_contrast_loss=True
```

- [ ] Rerun the three existing cells at the **final** setting if the training
      recipe has changed since they were measured, and report the seed.

### E6b · Set-aware shot attention (new, 2026-12-06)

**Question it answers.** `attn` scores each support shot from that shot's
embedding alone, so it cannot see that a shot *disagrees* with the other K−1 —
yet disagreement across shots is exactly the signal the pseudo-label filter
runs on. `attn_set` gives the scorer the shot's deviation from the mean over
the visible shots. Does the model use it?

This matters beyond the number. With `attn_set` the aggregator and the
agreement filter implement **one principle** — support-set redundancy is a
confidence signal, used inside the model and outside it — instead of being two
unrelated tricks. That is the difference between a thesis and a list.

Implementation: `keypoint_agg='attn_set'` in `head.py`. `shot_attn` grows from
`Linear(C,1)` to `Linear(2C,1)`, **+768 params**, still zero-initialised, so
training starts at the masked mean exactly as `attn` does.

- [ ] **attn_set** — `configs/cartoon/train_merged_attnset.py`
- [ ] **attn_set + SupCon** — `configs/cartoon/train_merged_attnset_supcon.py`

```bash
python train.py --config configs/cartoon/train_merged_attnset.py        --work-dir work_dirs/ablate_attnset
python train.py --config configs/cartoon/train_merged_attnset_supcon.py --work-dir work_dirs/ablate_attnset_supcon
```

**Trap.** An `attn` checkpoint will not load into `attn_set`: `shot_attn.weight`
goes from `[1, 768]` to `[1, 1536]`. Start from the same pretrained backbone the
other ablation cells started from, not from an `attn` checkpoint.

**If it does not help**, say so and keep `attn` — the unification argument is
only worth making if the number supports it. A negative cell here is cheap and
still belongs in the table.

**Note for the write-up.** These numbers are on the *source* characters —
a different kind of evidence from the adapter and self-training results, which
are on a *held-out* character. Label them as such in the paper; conflating the
two invites a reviewer to notice before you do.

## E7 · Support-count sweep, reporting coverage as well as accuracy

**Question it answers.** How does performance change with K, and — the point —
how many joints are even *scoreable* at each K?

`configs/cartoon/eval_ksweep.py` exists; it needs to additionally print the
number of joints that survive the support mask.

**Record.** For K = 1, 2, 3, 5: PCK **and** `n_scored / 21`.

**What it will show.** Because the support masks are intersected
([`pam.py:174-176`](PoseAnything_ours/models/models/detectors/pam.py#L174-L176)),
`n_scored` *falls* as K rises — roughly 17/21 at K=1 down to 7/21 at K=5 for
Goofy. This is the evidence for E8, and on its own it is a legitimate
limitations-section finding even if E8 never happens.

---

## E8 · (optional, decide after E1–E4) Union mask with visibility-weighted prototypes

**Question it answers.** Can the model predict more joints without losing
accuracy on the ones it already gets?

The current code intersects the support visibility masks, so a joint hidden in
**one** support frame is dropped from the output even when the other four show
it clearly. The consequence is a property that is hard to defend:

```
mask(K=5) ⊆ mask(K=4) ⊆ … ⊆ mask(K=1)
```

Adding support images can only *reduce* what the model predicts.

**The change.** Take the union instead, and build each prototype as a
visibility-weighted mean over only the support frames where that joint is
visible.

**Expect the headline number to fall.** The intersection is biased towards easy
joints — head, nose and ears are visible in every frame. Opening it up admits
wrists, feet and tail tip, built from one or two frames and therefore noisier.
`0.583 on 7 joints` may become `≈0.45 on 19 joints`. The number gets worse and
the model gets better, so it **must be reported as coverage × accuracy**, never
as PCK alone.

This is the only item in reach that would make the paper a method contribution
rather than a careful composition of known techniques. It is also the riskiest.
Do not start it until E1–E4 have reported.

---

## E9 · Is the teacher worth adapting? (`TEACHER_ADAPTER` A/B)

**Question it answers.** Every self-training round currently fits a test-time
adapter on the teacher *before* it labels the 614 frames —
`TEACHER_ADAPTER` defaults to `1` in `train_pseudo.sh`. Nobody has ever tested
whether that step earns its runtime. It may be doing nothing.

This is the cheapest open question in the whole plan: one round, one run.

```bash
BASE=<r1 latest.pth> MAX_PER_CAT=150 TEACHER_ADAPTER=0 bash train_pseudo.sh goofy 7 1 noteach
```

Compare against the matching `TEACHER_ADAPTER=1` round already on disk.

**Either outcome is useful, which is why it is worth running.**

- If `noteach` matches, drop the adapter from the loop. The method loses a
  moving part and the pipeline gets faster, with evidence for the cut.
- If `noteach` is worse, there is a measured reason to keep the adapter in the
  paper — as the **round-0 teacher**, which is a different and more defensible
  claim than "adapter improves final accuracy", a claim the Goofy table
  actually contradicts.

**Report it with coverage, not only PCK.** A better teacher should raise the
*number* of keypoints that survive the agreement filter, not just the accuracy
of the survivors. Coverage is where the effect should appear first.

---

## Non-experimental work, still required

- [ ] **Related work** positioning against POMNet / CapeFormer (CAPE), TENT and
      SAR (test-time adaptation), MAML (few-shot adaptation), Noisy Student
      (self-training), POST and SHOT (source-free DA for pose), PC-Adapter
      (the closest prior work: adapter plus pseudo-labels for DA).
- [ ] **Dataset release.** The frames come from copyrighted cartoons. The
      *annotations* are ours and can be released freely; the images may have to
      ship as frame references plus a download script rather than as files.
      **Settle this before promising a release in the abstract.**
- [ ] **Report the evaluation protocol honestly.** PCK is computed only on the
      joints visible in all support frames; training-log PCK is @0.2 while the
      paper's headline is @0.05. Mixing the two makes a good model look broken,
      and a reader who notices will not trust the rest.

---

## Results table — fill in as they land

| Experiment | Goofy | Mickey | Minnie | Notes |
|---|---|---|---|---|
| Base PCK@0.05 | 0.435 | | | |
| Base + adapter | 0.520 | | | |
| Self-trained | 0.583 | | | |
| Self-trained + adapter | 0.583 | | | |
| Joints scored (of 21) | 7 | | | |
| E2 stats-only baseline | | | | |
| E5 HRNet-21 zero-shot | | | | |
| E5 HRNet-21 + 5-shot FT | | | | |
| Source-character PCK, before | | | | E4 |
| Source-character PCK, after | | | | E4 |

Single seed until E3 replaces every cell with `mean ± std`.
