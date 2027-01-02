# Experiment plan — what is missing before this is a journal paper

Status at the time of writing: one unseen character (Goofy), one seed, no
baselines. Everything below closes a specific hole that a reviewer would put a
finger on. Run them roughly in order — the early ones are cheap and the later
ones depend on knowing the early answers.

Tick a box when the result is **written into the table at the bottom**, not
when the command finishes.

---

## E-plan v2 · After the method review (2027-01-02)

Supersedes the 2026-12-19 ranking below it. Four characters are now measured,
so the hole is no longer "does it generalise" — it is that **the table is not
yet honest**. Six defects, worst first:

| # | defect | consequence |
|---|---|---|
| 1 | thresholds picked on **Goofy's `query.json`** | Goofy is not held-out |
| 2 | round count chosen by a stopping rule reading Q ([train_pseudo.sh:558](train_pseudo.sh#L558)) | model selection on test |
| 3 | rounds differ per character (1, 1, 2, 2) | the four columns are not comparable |
| 4 | Goofy scores **7/21** joints; E-F says the same 39 images support 19/21 | measured on a bad support draw |
| 5 | the per-draw mask (added 2027-01-02) **changes the filter** | Table 1 is no longer calibrated |
| 6 | `selftrain.py` runs `keypoint_agg='attn'` **and** SupCon on | the paper describes `mean`, no SupCon |

Where the numbers stand, frozen split `--trials 1 --seed 0`, PCK@0.05:

| | Goofy | Mickey | Minnie | platypus |
|---|---|---|---|---|
| M0 | 0.435 | 0.416 | 0.352 | 0.261 |
| self-trained | 0.583 | 0.556 | 0.599 | 0.444 |
| delta | +0.148 | +0.140 | +0.247 | +0.183 |
| joints scored /21 | 7 | 16 | 13 | 12 |
| rounds run | 1 | 1 | 2 | 2 |

Labelled characters: **9**. Source (in M0, `VALID_CLASS_IDS=[1,2,3,4,5]`): tom
120, jerry 120, bugs_bunny 113, pink_panther 112, sylvester 105 annotations.
Held out: goofy 39, mickey 59, minnie 43, platypus 29.

### Critical path

```
A2 ──> B1 ──┬──> C1 ──> C2* ──> C3 ──> D3, D1, D2
            └──> B2 ──> C4
```

`*` C2 is where the contribution lives or dies, and it needs no training.
If only three things get done: **A2, C1, C2.**

### A · Decisions. No compute.

- [ ] **A1 — Goofy becomes the development character.**
      Its `query.json` chose ε, τ, m, so its numbers are not held-out. It is
      also the weakest measurement of the four (defect 4), so it costs least to
      give up. Then add to method.tex §1.3.4: *"This character is excluded from
      all reported test results."* Table keeps Mickey, Minnie, platypus.

- [ ] **A2 — Settle the aggregation/SupCon contradiction. Do this first.**
      `selftrain.py` → `train_merged_supcon.py` (`with_contrast_loss=True`) →
      `train_merged.py` (`keypoint_agg='attn'`), and `selftrain.py` overrides
      neither. Every number above was produced with attention aggregation and
      SupCon on. Meanwhile `experiments.tex` reports `mean` beating `attn` at
      every K (0.7736 vs 0.7634 at K=5).
      **Check before deciding:** that ablation ran under `graph_agg.py`. Confirm
      same backbone, same corpus, same 100-epoch schedule. If the conditions
      differ, the ablation table is what goes, and `attn` stays.
      *Everything in C is wasted if this is settled afterwards.*

### B · Code. No compute.

- [x] **B3 — per-draw mask + crop box from surviving joints.** Done
      2027-01-02 in `generate_pseudo.py`. A joint unannotated in any shot of a
      draw got a zero token, so every blind draw returned the same coordinate
      and tier 1 read the agreement as confidence. On the platypus support set
      only 12 of 21 joints are visible in all 5 shots; 6 of the rest were kept
      wrongly 100% of the time. The coarse pass also built its crop box from
      all 21 points, ignoring `visible`, so phantom joints stretched the box.

- [x] **B1 — draw three *distinct* subsets.** Done 2027-01-02,
      `generate_pseudo.draw_subsets()`, shared with `compare_filters.py`.
      `rng.sample(pool, 3)` three times was independent, so two draws coincided
      28% of the time and all three 1% of the time, making `d_j = 0` for every
      joint — the exact failure the method section warns about for `k_d = K`.
      Verified over 5000 seeds: 1432 runs with a repeat before, 0 after.
      Sampling distinct also changes the blind-draw odds, and §1.3.1 now
      carries the new ones:

      | joint missing in | blind subsets of 10 | all 3 draws blind |
      |---|---|---|
      | 1 of 5 shots | 6 | 17% |
      | 2 of 5 | 9 | 70% |
      | 3+ of 5 | 10 | 100% |

- [ ] **B2 — drop frames of U and S that sit near Q.**
      Exclusion by image identity does not exclude near-duplicates, and
      animation holds a pose for dozens of frames. This is the most dangerous
      single objection to the headline number. Filter by frame-number distance
      or image similarity; reuse the dedup logic in `mine_frames.py`.

### C · Experiments, in this order.

- [ ] **C1 — re-pick ε, τ, m on Goofy, with B1 and B3 in place.**
      The mask rejects a joint missing from one shot ~94% of the time, so
      coverage drops and `m = 4` may no longer be the right cut. Maximise
      coverage × accuracy, subject to accuracy exceeding the model's own
      PCK@0.05. Freeze the result and do not touch it again.
      Cost: one inference pass, no training.

- [ ] **C2 ⭐ — dispersion against heatmap confidence, at equal coverage.**
      §1.3 argues that peak activations are the wrong criterion and that
      support-ensemble dispersion is better. **No measurement supports this
      yet.** Run both filters on Goofy, tune each to retain the *same number*
      of joints, compare the accuracy of what they keep.
      *Falsified if:* the two are equal within noise. Then the contribution is
      "self-training helps", which is not new, and the paper needs reframing.
      Cost: one inference pass, no training. **Run before any training.**

- [ ] **C3 — re-run Mickey, Minnie, platypus at a fixed round count.**
      Fixes defects 2 and 3 together. Use `N_rd = 2` for all three, disable the
      Q-reading stopping rule, and report the PCK-per-round curve instead of
      letting the rule pick. Cost: 6 Kaggle sessions.

- [ ] **C4 — re-run platypus with B2 applied.**
      Smallest pool (90 frames) so it is cheapest, and continuous CGI footage
      means it has the most near-duplicates — the worst case. If the gain
      survives, the limitation becomes a strength. Cost: 2 sessions.

### D · Ablations, once the main table is sound.

- [ ] **D1 — drop `D^-Q`: train on S + pseudo-labels only.**
      If the result holds, the **source-free** claim comes back and the title
      can change again. Cost: 2 sessions.

- [ ] **D2 — `TEACHER_ADAPTER=0`.**
      Does the adapter-as-teacher actually help? The comment at
      [train_pseudo.sh:410](train_pseudo.sh#L410) suspects it *hurts* from
      round 2, which would explain why round 2 gained only +0.009 on Goofy.
      Never tested. Cost: 2 sessions.

- [ ] **D3 — filter off (`--n-subsets 1`, no embedding, `--single-stage`).**
      Separates this work from self-training in general: is +0.148 the filter,
      or would any pseudo-label do? Second most important after C2.
      Cost: 2 sessions.

- [ ] **D4 — 40 epochs per round on platypus, tag `ep40`.**
      `EPOCHS=40 bash train_pseudo.sh platypus 9 2 ep40`. The r0 row must come
      back 0.261 or the split has changed and the rest is unreadable. If 40
      wins at r2, every character has to be re-run at 40 — a table mixing 20
      and 40 is not a table. Cost: 2 sessions.

---

## E-plan · What to run next, in order (2026-12-19)

Ranked by what each buys against what it costs. Tier 1 defends the paper's own
contribution and is not optional; everything below it is strengthening.

### Tier 1 -- the contribution is undefended without these

| id | run | answers | cost |
|---|---|---|---|
| **A** | self-training, filter OFF: `--n-subsets 1`, no `--use-embedding`, `--single-stage` | is +0.148 the *filter*, or would any pseudo-label do? | 1 generate + 1 round |
| **B** | tier 2 replaced by a plain confidence threshold | is the prototype test better than thresholding what the model already outputs? | 1 generate + 1 round |
| **C** | `--n-subsets` 1 / 3 / 5, everything else fixed | the value of eq. (8) alone, one knob moved | 3 generates, 1 round each |

**A is the one that can sink the paper.** If the unfiltered run also reaches
+0.14, the filter contributes nothing and the primary claim is gone. Better to
find that here than in review. Note `--n-subsets 1` is what actually disables
the ensemble -- dropping only `--use-embedding` leaves tier 1 running.

**C subsumes part of A** and is the cleaner figure: a curve over N with the
filter otherwise untouched. If PCK rises with N, support-set disagreement is
carrying real information and eq. (8) is doing the work the paper says it does.

### Tier 2 -- fairness, and a stronger claim than winning

| id | run | answers |
|---|---|---|
| **D** | the same self-training pipeline on **EdgeCape**, 1 character, 1 round | does the method transfer to another CAPE model? |
| **E** | `BACKBONE=trainable bash eval_baseline.sh edgecape source` | does EdgeCape close the gap once its encoder adapts? |

**D changes what the paper claims.** Today: "our model beats EdgeCape", which
E11 shows is bought by encoder adaptation, not architecture. With D: "our
adaptation method improves *any* CAPE model" -- supported by the evidence,
immune to the encoder confound, and immune to the architecture objection. One
row is enough. `generate_pseudo.py` is written against our detector's API, so
this is a port, not a flag.

**E is now more urgent than it was.** E11 measured that freeing the encoder is
worth +0.43 on our model; there is no reason to assume EdgeCape would gain less.
If it is not run, say so in Limitations rather than letting a reviewer find it.

### Tier 3 -- make the measurements harder to attack

| id | run | why |
|---|---|---|
| **F** | re-pick support shots by maximum joint overlap (`select_to_annotate.py support`) | Goofy scores 7/21 joints today; the same 39 images support 19/21. Mickey and Minnie reach 21/21. **Invalidates every number measured under the old split** -- re-run the character end to end |
| **G** | bootstrap CIs on the paired per-episode differences | the aggregation table spans 0.010; without an interval it is not a result |
| **H** | stats-only floor (predict the mean pose) | gives every other number a scale |
| **I** | `tools/check_pool_leakage.py` on Minnie's `query.json` | the only held-out character never checked for near-duplicate pool frames |

### Tier 4 -- cheap ablations, already flags

`--eps` 0.03/0.05/0.08 · `CURRICULUM` on/off · `ROUNDS` 1/2/3 ·
`TEACHER_ADAPTER` 0/1 · `--single-stage` on/off. Each is one existing switch;
none needs new code.

---

## E-leak · Was the held-out set leaked into the source self-training base? (2026-12-19)

`train_pseudo.sh` starts the held-out characters from
`work_dirs/selftrain_r4/best_PCK_epoch_40.pth`, a model self-trained on the five
source characters. If that model had seen Mickey, Minnie or Goofy, "held out"
would be false and every gain in E1 would be inflated. Checked, because the
image folder looks alarming at first glance.

| check | result |
|---|---|
| frames in `server_data/selftrain_images` | 6830 |
| of which named `mickey_mouse_*` | **55** |
| those 55 vs `data/coco_mickey.json` (59 labelled) | 48 shared |
| those 55 vs `data/coco_minnie.json` (43 labelled) | 35 shared |
| `goofy`/`minnie` in any corpus image name | **0** |
| `mickey_mouse_*` annotations in `merged/coco_train.json` | 83, all **category 6** |
| r4 run's `valid_class_ids` (train, val and test blocks) | **`[1, 2, 3, 4, 5]`** |

**Verdict: not leaked.** The Mickey files sit in the `img_prefix` folder and
their annotations sit in the json, but category 6 is absent from
`valid_class_ids`, so `TransformerPoseDataset` never samples them -- the same
mechanism `smoke_merged.py` documents. Goofy (7) and Minnie (8) do not appear in
the corpus under any name. Source: `server_data/selftrain_r4/20261006_042936.log`
lines 202, 240, 276.

**One hole left, and it needs the server.** `valid_class_ids` filters by
*category*, not by filename. If `data/coco_selftrain_r4.json` happened to carry a
`mickey_mouse_*` frame under a **source** category -- a pseudo-label that landed
on the wrong character -- the filter would not catch it. The json is not in this
repo. Run:

```bash
python - <<'EOF'
import json
d = json.load(open('data/coco_selftrain_r4.json'))
n = {im['id']: im['file_name'] for im in d['images']}
bad = [n[a['image_id']] for a in d['annotations']
       if n[a['image_id']].startswith('mickey_mouse_') and a['category_id'] in (1,2,3,4,5)]
print('mickey frames under a SOURCE category:', len(bad), bad[:5])
EOF
```

Must print 0. Until it does, the held-out claim rests on the category filter
alone rather than on filename and category together.

**Reporting consequence, regardless of the above.** Two different models are
called "ours" in this project and the paper must not reuse the word:

| table | model | starting point |
|---|---|---|
| vs EdgeCape, source split | ours | `cartoon_test_ckpt.pth` (MP-100 release) + 100 ep |
| held-out characters | `M_0` | `selftrain_r4` (4 rounds on the source characters) |

`eval_baseline.sh:177` pins the first, so the EdgeCape comparison does **not**
include the source self-training and the two methods start from comparable
MP-100 releases. The E1 base of 0.435 / 0.416 / 0.352 belongs to the second
model, which is already adapted -- so the self-training deltas are measured on
top of a stronger starting point than a reader will assume. That makes them
conservative, and the paper should say so rather than leave it to be found.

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

### Done, 2026-12-06 — the base + TTA half (`kaggle/eval_characters_cell.py`)

- [x] **Mickey (cat 6) and Minnie (cat 8), base + TTA, 10 trials.** Logs:
      `tta_mickey.txt`, `tta_minnie.txt`. Self-training for these two is still
      blocked on E0 (91 unlabelled frames), so only the top row of each 2×2 is
      filled.

| 5-shot, 10 trials | base PCK@0.05 | + TTA | paired delta | base PCK@0.2 | + TTA | joints/21 |
|---|---|---|---|---|---|---|
| Mickey | 0.291 ±0.102 | 0.422 ±0.105 | **+0.131 ±0.041** | 0.793 ±0.068 | 0.913 ±0.039 | 8.1 (4–16) |
| Minnie | 0.337 ±0.029 | 0.456 ±0.033 | **+0.119 ±0.048** | 0.865 ±0.028 | 0.938 ±0.017 | 12.5 (10–18) |

**TTA replicates on both.** With Goofy's 10-trial +0.072 that is n=3 unseen
characters, every delta positive and outside its own spread.

**The gain scales inversely with the base score, monotonically over all three** —
and this is the strongest single argument that the adapter is doing *adaptation*
rather than making up for under-training:

| | base PCK@0.05 | TTA delta |
|---|---|---|
| Goofy | 0.470 | +0.072 |
| Minnie | 0.337 | +0.119 |
| Mickey | 0.291 | +0.131 |

Three points is three points — present it as a consistent trend, not a fitted
law. It is reinforced by the source characters, where the same adapter gives
about +0.001 at @0.2 because there is no gap to close.

**`preflight_character.py`'s joint-count estimate is validated.** It predicted
8.7 for Mickey and 12.4 for Minnie against 8.1 and 12.5 observed. The
`sum(p_k ** shots)` estimate can be trusted when planning a character.

**Mickey's masked PCK is not comparable to Goofy's, and the table must say so.**
Its scored-joint count swings 4–16 across draws, and the score tracks it almost
linearly (4 joints → 0.076/0.194/0.199; 15–16 joints → 0.414/0.416), which is why
its base spread is ±0.102 against Minnie's ±0.029. **Use PCK@0.2 for any
cross-character claim** (spreads ±0.068 / ±0.028) and print `joints/21` beside
every masked PCK@0.05.

**New, free finding: the leave-one-out support loss predicts episode difficulty.**
Mickey's three worst draws are exactly its three with LOO loss > 0.9 (0.99 →
0.194, 1.01 → 0.076, 1.05 → 0.203), while its lowest, 0.33, gives 0.414. The
loss is computable **without any labels on the query set**, so it can rank
candidate support sets at deployment time. See E10.

**Caveat to carry forward.** Mickey and Minnie are annotated on the *same* frame
pool (both support sets are `mickey_mouse_*.jpg`), and 33 frames hold both
characters. Harmless here — nothing is trained — but the two columns are not
independent samples, and it becomes a real leak once self-training starts.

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

## E6 · The aggregation ablation — ANSWERED, and the answer is no

**Settled, 2026-12-13.** `ablate.sh` ran all three arms at 100 epochs through
one `test.py` call per K, same config, same `valid_class_ids=[1,2,3,4,5]`, and
`TestPoseDataset.make_paired_samples` hard-seeds `random.seed(1)` /
`np.random.seed(0)` — so the three arms saw **identical episodes**. This is a
paired comparison, and it is the only aggregation table that should be cited.

PCK@0.05, source split, 100 epochs:

| K | mean | attn | attn_set | attn − mean | attn_set − mean |
|---|---|---|---|---|---|
| 1 | **0.6287** | 0.6193 | 0.6178 | −0.0094 | −0.0109 |
| 3 | **0.7311** | 0.7202 | 0.7300 | −0.0108 | −0.0011 |
| 5 | **0.7736** | 0.7634 | 0.7653 | −0.0102 | −0.0083 |
| 10 | **0.8188** | 0.8141 | 0.8084 | −0.0047 | −0.0104 |

`mean` wins **8 of 8** comparisons. mPCK says the same, smaller
(−0.0016 to −0.0056).

**The claim E6b was built to test is refuted.** It required the
`attn_set − mean` gap to WIDEN with K. The gap is not merely flat — it is
negative at every K, and there is no K at which `attn_set` wins. Nothing about
reading the curve rescues this: the arms share the episodes and therefore the
AND-mask, so the joint-count shrinkage that makes PCK rise with K cancels
exactly in the difference column.

**So:** report it as a negative result and keep `mean`, which is PoseAnything's
original. The paper's contribution is the source-free DA self-training
(E0/E0b, three replications); the aggregation was a secondary idea and it did
not survive measurement. An honest negative ablation costs the paper nothing
and buys it a reviewer's trust.

**Before this goes in the paper:** the gaps are ~0.01, and there is no interval
on them yet. Bootstrap CIs over the episode set (the arms are paired, so
bootstrap the per-episode differences, not each arm separately). If the CI on
`attn_set − mean` straddles zero, the honest sentence is "no measurable
difference", not "mean is better" — either way `attn_set` does not go in.

### E6-old · the superseded table — DO NOT MERGE WITH THE ABOVE

These three numbers predate `ablate.sh` and were measured on a **different
evaluation set**: `mean` here is 0.7198 at K=5 against 0.7736 above, a gap far
too large to be a seed. The likely cause is `valid_class_ids=[1,2,3,4,5,6]`
(`configs/cartoon/eval_ksweep.py:19`), which puts held-out Mickey — 19
annotations, hard — into the average and drags every arm down. Kept because it
is a real measurement, but it answers a different question and its arms were
not episode-paired:

| run | AUC | EPE | PCK@0.05 | @0.1 | @0.2 | mPCK |
|---|---|---|---|---|---|---|
| mean (baseline) | 0.9216 | 36.25 | 0.7198 | 0.8944 | 0.9651 | 0.9010 |
| attn | 0.9246 | 33.46 | 0.7454 | 0.9104 | 0.9700 | 0.9111 |
| attn + SupCon | 0.9265 | 30.99 | **0.7658** | 0.9088 | 0.9713 | **0.9165** |

On THIS eval set `attn` beat `mean` and SupCon added on top, EPE monotone
36.25 → 33.46 → 30.99. The paired 100-epoch run above reverses the first half of
that, so the `attn`-beats-`mean` sentence is **withdrawn**. What is still open
is SupCon, which the paired run did not include: its two cells here differ only
in SupCon and in nothing else, so the +0.0204 it adds on top of `attn` is the
one part of this table that survives as suggestive.

**Verifying it costs ONE arm, not two.** `attn` is already measured at 100
epochs in the paired table above, and `ablate.sh supcon` is `attn` + SupCon
(`train_merged_supcon.py` inherits `train_merged.py`). So:

```bash
bash ablate.sh supcon 100     # then: supcon column minus the attn column
```

gives the SupCon effect episode-paired, same mask, same K. This is the only
aggregation-family cell still worth GPU time.

**And do not switch the self-training runs to `mean`.** `selftrain.py` inherits
`train_merged_supcon.py` -> `train_merged.py`, so Goofy / Mickey / Minnie were
all measured on **attn + SupCon**. Re-running them to adopt `mean` would move
the base by ~0.010 while the effect being claimed is +0.148 / +0.140 / +0.247 --
14x to 25x larger. Keep the configuration the experiments ran under, report the
ablation honestly, and claim aggregation as nothing. A cheap robustness note, if
one is wanted, is Minnie alone re-run with `mean` (43 labelled / 91 unlabelled,
the smallest pool): if the delta survives, the gain is demonstrably not an
artifact of the aggregation choice.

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

- [x] **attn_set** — run at 100 epochs, **negative**, see the table in E6
- [ ] ~~**attn_set + SupCon**~~ — dropped: the base cell lost at every K, so
      the combination has nothing to build on

```bash
python train.py --config configs/cartoon/train_merged_attnset.py        --work-dir work_dirs/ablate_attnset
python train.py --config configs/cartoon/train_merged_attnset_supcon.py --work-dir work_dirs/ablate_attnset_supcon
```

**Trap.** An `attn` checkpoint will not load into `attn_set`: `shot_attn.weight`
goes from `[1, 768]` to `[1, 1536]`. Start from the same pretrained backbone the
other ablation cells started from, not from an `attn` checkpoint.

**It did not help.** Kept as written because the prediction was made BEFORE the
measurement and the measurement went against it — that is the record worth
having. Keep `mean`, not `attn`: the same run that killed `attn_set` also put
`attn` below `mean` at every K.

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

## E10 · Choose the support set by leave-one-out loss

**Where this came from.** Not planned — it fell out of E1. Mickey's ten draws
split cleanly by their LOO support loss: the three above 0.9 are the three worst
episodes (PCK@0.05 0.194 / 0.076 / 0.203) and the lowest, 0.33, is among the
best (0.414). `test_tta.py` already prints the number.

**Why it matters more than a tuning trick.** The LOO loss uses *only the support
labels*, which the deployer has by definition, and no query labels, which they
never have. So it is a quantity available at deployment that predicts how well
the model will do on that character — and it is the same signal the rest of the
method rests on: when the support shots fail to predict each other, the set is
not a reliable description of the character. That is the thesis
(support-set redundancy is a confidence signal) appearing a third time, now at
the level of *which shots to annotate*.

- [ ] **Quantify the correlation.** Across all 30 draws already logged for the
      three characters, correlate LOO loss against masked PCK@0.05. Pearson and
      Spearman; a scatter makes a good figure. Costs nothing — the numbers are
      in `tta_*.txt`.
- [ ] **Then test it as a selection rule.** Draw ~20 candidate 5-shot sets, pick
      the one with the lowest LOO loss, and compare its PCK against the mean over
      all 20. If it reliably beats the mean, "annotate 8 frames, keep the best 5"
      is a free recommendation for practitioners.

**Confound to rule out first.** LOO loss may be a proxy for nothing more than
the scored-joint count, which also tracks PCK. Partial out `joints/21` before
claiming the loss carries independent information — on Minnie, whose joint count
barely moves, the correlation should survive if the effect is real.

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

## E11 · EdgeCape as a published baseline (2026-12-16)

`eval_baseline.sh edgecape source` fine-tunes EdgeCape (ICLR 2026) on
`merged/coco_train.json` with our recipe -- 100 epochs, Adam 1e-5, step [70,90],
`samples_per_gpu=2`, `valid_class_ids=[1,2,3,4,5]`, `num_shots=5` -- then
measures on `coco_val.json` with `num_episodes=5`, `num_queries=5`, K swept.
`TestPoseDataset.make_paired_samples` hard-seeds, and EdgeCape's copy of that
file differs from ours only in whitespace, so **both methods saw identical
episodes and identical AND-masks**. The difference column is the method.

PCK@0.05, source split:

| K | ours (`mean`) | EdgeCape | gap | EPE ours | EPE EdgeCape |
|---|---|---|---|---|---|
| 1 | 0.6287 | 0.3878 | +0.241 | 49.8 | 74.9 |
| 3 | 0.7311 | 0.5367 | +0.194 | 39.3 | 55.5 |
| 5 | 0.7736 | 0.5834 | +0.190 | 32.5 | 46.7 |
| 10 | 0.8188 | 0.6619 | +0.157 | 34.1 | 44.2 |

### The gap is mostly NOT what it looks like

`EdgeCape.py:187`:

```python
def extract_features(self, img_s, img_q):
    with torch.no_grad():
        feature_q = self.encoder_query.get_intermediate_layers(...)
```

**EdgeCape freezes its DINOv2 backbone by design** -- the encoder is inside
`torch.no_grad()` and never takes a gradient. So "fine-tuned on cartoons" means
its head adapted and its *features did not*. Ours fine-tunes Swin-V2 end to end.

Do not write this up as "our architecture beats theirs". The defensible claim is
the one that actually follows: **under domain shift, whether the features can
adapt dominates whatever the head does.** EdgeCape spends its design budget on a
learned skeleton over frozen foundation-model features, which is the right trade
on MP-100 and the wrong one when the drawing style changes. That is an argument
for this paper's direction, not for its architecture.

A second trap for whoever reads the config next: its `encoder_config` block
names `SwinTransformerV2` and is **dead code**. `EdgeCape.__init__` accepts the
argument and never uses it -- line 33-37 always does
`torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')`. So EdgeCape is a
frozen ViT-S/14, not a Swin, whatever the config says, and the 384 channels
`in_channels` expects are DINOv2's.

### The row that breaks the confound: freeze OURS

The two rows above differ in **two** places at once -- head architecture, and
whether the backbone adapts -- so neither difference can be credited with the
gap. A third row where only one differs separates them, and the cheap, safe
version of that row handicaps *us*, not them:

```bash
BACKBONE=frozen bash eval_baseline.sh ours source     # ~3.5h, ~2 GB
```

| | head | backbone | PCK@0.05 K=5 |
|---|---|---|---|
| EdgeCape (as published) | skeleton + learned graph | frozen | 0.5834 |
| **ours, backbone frozen** | graph transformer | frozen | **to run** |
| ours (as published) | graph transformer | adapts | 0.7736 |

Read it in pairs. Rows 1-2 hold the features equal, so their difference is
**the head alone** -- that, and only that, is an architecture claim. Rows 2-3
hold the head equal, so their difference is **what adapting the features is
worth**, which is this paper's actual thesis. One run answers both.

Why this and not `BACKBONE=trainable` on EdgeCape (which the same launcher
supports): both break the confound, but unfreezing theirs invites "that is no
longer EdgeCape", risks breaking a design built on fixed features, costs ~6-7h
against Kaggle's session limit because the ViT's activations must be kept, and
needs a reimplementation of their function. Freezing ours needs no defence,
leaves `baseline/EdgeCape` byte-identical, and reuses **EdgeCape's own
mechanism** -- `baseline/backbone_grad.py` wraps our existing
`extract_features` in the same `torch.no_grad()`, so the forward value is
provably unchanged and only the gradient disappears.

**Possible surprise, worth naming in advance.** If ours-frozen comes out
*better* than ours, the end-to-end fine-tune is overfitting ~43 images per
character, and the headline row is the thing to re-examine -- not a result to
quietly drop.

- [x] `BACKBONE=frozen bash eval_baseline.sh ours source` -- **run 2026-12-19,
      result below.**
- [ ] Optional, lower priority: `BACKBONE=trainable bash eval_baseline.sh
      edgecape source`, which answers whether their design survives adaptation
      at all.

### Result, 2026-12-19: the frozen row, and what it actually settles

`out/baseline_ours_frozen_source.txt`. Same json, same seeded episodes, same
AND-mask as the other two rows; 100 epochs, val PCK@0.2 0.8718 at epoch 100.

PCK@0.05 / EPE(px), source split:

| K | EdgeCape (frozen) | ours, frozen | ours, adapts |
|---|---|---|---|
| 1  | 0.3878 / 74.9 | **0.2291** / 98.3 | 0.6287 / 49.8 |
| 3  | 0.5367 / 55.5 | **0.3163** / 79.3 | 0.7311 / 39.3 |
| 5  | 0.5834 / 46.7 | **0.3393** / 73.4 | 0.7736 / 32.5 |
| 10 | 0.6619 / 44.2 | **0.3763** / 66.4 | 0.8188 / 34.1 |

**Rows 2-3 are clean and they are the paper's thesis.** Identical model, data,
schedule and episodes; the only difference is whether `extract_features` runs
under `no_grad`. Adapting the encoder is worth **+0.400 / +0.415 / +0.434 /
+0.443** PCK@0.05. Nothing else in this project comes close to that effect
size -- the aggregation family spans 0.010 and self-training gives +0.148.

Freezing also costs precision far more than placement: at K=5 the frozen model
still reaches PCK@0.2 = 0.863 but only 0.339 @0.05. Frozen MP-100 features put
the keypoint in the right region and cannot resolve cartoon-specific detail.

**Rows 1-2 do NOT isolate the head, and the earlier plan in this file was
wrong to say they would.** Freezing both backbones makes the features *fixed*,
not *equal*: EdgeCape runs a self-supervised DINOv2 ViT-S/14 that was designed
to be used frozen, ours runs a Swin-V2 trained for MP-100 CAPE and then pinned.
The comparison is frozen-system against frozen-system. To isolate the head both
would have to sit on the same frozen encoder -- `configs/cartoon/
train_merged_dinov2.py` makes that possible, and it is the only legitimate
architecture comparison available here.

What rows 1-2 do settle, negatively: **the headline +0.19 is not an
architecture win and must never be written as one.** In the one configuration
where both models are frozen, ours loses by 0.159 to 0.286. Whatever the cause,
head or backbone, the gap in the two-row table is bought by encoder adaptation
and by nothing else.

**The pre-registered surprise did not happen.** Ours-frozen came out far worse,
not better, so the end-to-end fine-tune is not overfitting the ~43 images per
character; the headline row stands as measured.

**Do not spend a run on the DINOv2 head comparison.** The paper claims
adaptation, not architecture, and this result makes the adaptation claim
stronger than any architecture row could. The two missing adaptation baselines
-- self-training with no filter, and a confidence threshold in place of the
embedding filter -- attack the actual contribution and should take the slot.

### Verified: the baseline was not under-trained

The full training log is in hand. The budget was spent -- 100 epochs, 150 iters
each, 17:05 to 20:38 -- and the config it echoes back is the one intended:
`model_freeze='none'`, `optimizer.lr=1e-05`, `step=[70,90]`,
`valid_class_ids=[1,2,3,4,5]`, `num_shots=5`, `samples_per_gpu=2` over 2 ranks.
The measurement loaded `out/ft_edgecape_merged/latest.pth`, so it read the
fine-tuned weights and not the released MP-100 ones.

It trained normally rather than merely running: total loss 0.6945 -> ~0.31, and
the schedule's two LR drops land where they should (1e-5 -> 1e-6 at epoch 71,
-> 1e-7 at 91). Its own val PCK@**0.2** rose 0.9316 (ep 25) -> 0.9420 (ep 50) ->
0.9469 (ep 75). So the baseline converged; it is simply much worse at the tight
threshold, which is where a style shift shows up.

**Both sides are measured at `latest.pth`, the last epoch** -- `ablate.sh:352`
and `eval_baseline.sh:286` agree -- not at each one's own best-val checkpoint.
Worth stating in the paper, because EdgeCape's best val PCK was epoch 75, so
picking best-val per method would have favoured it, not us.

- [x] Epoch budget confirmed from the training log (2026-12-16).

---

## Results table — fill in as they land

**Two protocols, kept apart on purpose.** The frozen-split rows use
`--trials 1 --seed 0`, which is the only valid protocol once a character has been
self-trained (any other draw puts training images into the query set). The
10-trial rows are means over fresh draws, valid only for a character with no
self-training. **Never compare a number across the two blocks.**

Frozen split, `--trials 1 --seed 0`:

| Experiment | Goofy | Mickey | Minnie | platypus | Notes |
|---|---|---|---|---|---|
| Base PCK@0.05 | 0.435 | 0.416 | 0.352 | 0.261 | |
| Base + adapter | 0.520 | 0.492 | 0.467 | 0.307 | |
| Self-trained | 0.583 | **0.556** | **0.599** | **0.444** | 1 round Goofy/Mickey, 2 for Minnie/platypus |
| Self-trained + adapter | 0.583 | 0.553 | 0.674 | 0.444 | the adapter stops paying once self-trained — except Minnie, see below |
| **Self-training delta** | **+0.148** | **+0.140** | **+0.247** | **+0.183** | the paper's headline number |
| Base PCK@0.2 | | 0.819 | 0.835 | 0.712 | |
| Self-trained PCK@0.2 | | 0.899 | 0.982 | 0.830 | |
| Base EPE (px) | | 101.2 | 103.9 | 82.3 | |
| Self-trained EPE (px) | | 71.8 | 44.7 | 68.3 | |
| Joints scored (of 21) | 7 | 16 | 13 | 12 | seed-0 draw for the first three; platypus is the chosen set |
| Unlabelled pool size | 614 | 91 | 91 | 90 | |

### Done, 2027-01-01 — platypus re-measured on the chosen split, two rounds

Everything below supersedes the 2026-12-31 entry, which was measured on a
support draw scoring one joint. Same character, same checkpoints, same
pipeline; only the support set changed, from the random draw to the exhaustive
optimum. n rises from 23 to 153 masked and 245 unmasked, and every figure here
lands exactly on those two grids, so the rounds are comparable to each other.

| | PCK@0.05 | @0.1 | @0.2 | EPE | unmasked@0.05 |
|---|---|---|---|---|---|
| r0 (base) | 0.261 | 0.516 | 0.712 | 82.3 | 0.171 |
| r0 + TTA | 0.307 | 0.510 | 0.693 | 89.2 | 0.200 |
| r1 | 0.392 | 0.588 | 0.824 | 69.8 | 0.253 |
| r1 + TTA | 0.477 | 0.667 | 0.895 | 51.4 | 0.310 |
| **r2** | **0.444** | 0.634 | 0.830 | 68.3 | 0.286 |
| r2 + TTA | 0.444 | 0.634 | 0.824 | 66.9 | 0.282 |

**Self-training: +0.131 then +0.052, total +0.183.** Goofy over two rounds is
+0.184. Two characters from different source media — hand-drawn 2D and 3D CGI —
arriving within one scored point of the same total gain is the strongest
replication in this file, and it is a coincidence worth stating as such rather
than as a law.

**The 2026-12-31 reading was wrong in all three headline numbers**, and every
error was in the flattering direction: base 0.087 against 0.261 in truth,
self-training +0.478 against +0.183, TTA on the base +0.391 against +0.046.
A single scored joint is not a small sample, it is a different measurement.

**TTA fades as self-training closes the gap, and the curve is non-monotone.**

| | TTA delta @0.05 | @0.1 | @0.2 |
|---|---|---|---|
| r0 | +0.046 | −0.006 | −0.019 |
| r1 | **+0.085** | +0.079 | +0.071 |
| r2 | +0.000 | +0.000 | −0.006 |

This resolves the question the earlier entry left open. At r0 the domain gap is
too wide for twenty steps on five shots to bridge, so TTA does nothing. At r1
the model has been moved into the right region and TTA can refine it, which is
where it pays most. At r2 the character is learnt and there is nothing left to
adapt. The inverted U, previously a post-hoc reading of four characters, now
appears *within* one character where the only variable is how much the model
already knows. platypus therefore joins Goofy and Mickey rather than
contradicting them: three of four characters end with TTA superseded, and
Minnie (r2, +0.075) is the lone exception.

**Round 3 is not indicated.** The r1→r2 gain is concentrated entirely at the
fine thresholds — +8 points at @0.05, +7 at @0.1, **+1** at @0.2 — so coarse
localisation has saturated at 0.830 and the rounds are only sharpening. EPE
confirms it: −12.6 px over round 1, −1.5 px over round 2. A fourth round would
be expected to return about +0.02, three scored points, which this split can
display but cannot distinguish from noise on a single draw.

**Unmasked, over all 21 joints.** 0.171 → 0.253 → 0.286 against a ceiling of
153/245 = 0.624, so the pipeline reaches 46% of what the support annotation
permits. The column rises monotonically across rounds, which rules out the
reading that self-training merely sharpened the handful of easy central joints.

### Done, 2026-12-31 — platypus round 1 (SUPERSEDED, measured on a 1-joint draw)

> Kept for the record of how the measurement failed. Every number in this
> section was taken on a support draw scoring one joint of 21, and the entry
> above replaces all of them.

**The fourth character, and the first from 3D CGI.** ZooBit's platypus, category
9, 29 labelled images, 90-frame unlabelled pool, base checkpoint `self-train-r4`.

| | PCK@0.05 | @0.1 | @0.2 | EPE | LOO support loss |
|---|---|---|---|---|---|
| r0 (base) | 0.087 | 0.435 | 0.696 | 95.2 | 0.9385 |
| r0 + TTA | 0.478 | 0.826 | 0.913 | 43.2 | 0.2092 |
| **r1** | **0.565** | 0.696 | 0.913 | 42.4 | 0.2396 |
| r1 + TTA | 0.565 | 0.826 | 0.957 | 35.4 | 0.1341 |

Two things replicate exactly. **Self-training beats the adapter outright**
(0.565 against 0.478) even though the adapter was the teacher that produced its
labels. And **TTA stops paying once self-trained** — +0.000 at @0.05, the Goofy
and Mickey signature, and the inverse of Minnie, whose fine precision kept
improving. The label-free LOO support loss agrees: 0.9385 → 0.2396 without TTA.

**But the masked PCK here is one keypoint, so none of it is reportable.** The
seed-0 draw left `1/21 joints visible in all 5 shots`, n=23. Every figure in
the table is a multiple of 1/23 = 0.0435, so 0.087 → 0.565 is literally
*2 correct points → 13 correct points on a single joint type*. The direction is
unmistakable; the third decimal is noise, and the 0.478 → 0.565 gap is 2 points
and must not be quoted. Mickey already showed PCK@0.05 tracking the scored-joint
count almost linearly (4 joints → 0.076); platypus at 1 joint sits below
Mickey's worst draw, so **base 0.087 is not evidence about the character** — it
is the floor of the scored-joint axis.

The unmasked column confirms there is no broad measurement: 267 points, @0.2
goes 0.401 → 0.412 and EPE 170.1 → 169.4, both flat. Not a contradiction —
`head.py` zeroes the embedding of a support keypoint that is invisible, so the
20 slots absent from the 5-way AND were never shown and cannot have improved.
It does mean no claim about platypus pose estimation follows from r1.

**Re-annotation is NOT the cheap fix, and the per-joint table says why.** Both
ears are genuinely dead (`ear_left` 0/29, `ear_right` 1/29 — ZooBit's platypus
has no visible ears) and should leave the skeleton, but dropping them changes
nothing: the problem is that *every* joint is missing 30–60% of the time
(`shoulder_right` 0.52, `knee_right` 0.24), and the fifth power of those rates
is what the AND computes. Dropping the nine rarest joints moves the expected
5-shot intersection only from 3.19 to 3.12. Completing the labels means
*placing* 232 points as occluded, which is an hour of CVAT work.

**Re-picking the support set is the cheap fix, and it is enough.** On the
existing 29 labels, searching all C(29,5)=118755 combinations reaches an
intersection of **12/21 against the draw's 1/21**, raising n from 23 to **153**
and leaving no query scoring nothing. Step size falls 0.0435 → 0.0065, and
12/21 is inside the band Minnie (13) and Goofy (7) were reported from.

| support set | intersection | n | zero-scoring queries |
|---|---|---|---|
| `random.Random(0)` draw, as run | 1/21 | 23 | 1/24 |
| greedy max-overlap | 10/21 | 162 | 0/24 |
| **exhaustive optimum** | **12/21** | **153** | **0/24** |

Greedy was not good enough, and the shortfall is qualitative. Its 10 joints are
the face and both arms with no hips, legs or tail; the optimum's 12 run from
nose to tail_tip. A number measured on the first set would be a result about
faces, so the 6% fewer scored points is the right trade. Exactly one of the
118755 combinations reaches 12.

**And drawing the shots at random is not an alternative.** Over 10000 draws the
median intersection is 3/21, 71.6% give three or fewer, and 0.19% reach even
greedy's 10. The 1/21 this character was first measured at was close to the
typical outcome rather than bad luck, which is why the selection has to be a
declared step rather than a seed.

**Round 2 was not the next step.** Minnie's r1 → r2 was worth +0.053; on n=23
that is 1.2 scored points, indistinguishable from noise, so the round cannot be
read even if it works. And changing the support set invalidates r1 anyway —
the shots are in the training json and are the pseudo-label teacher's pool — so
a round trained on this split is work thrown away. Order: re-pick the support
set, re-run the character end to end, then take two rounds.

**Bug found while checking this.** `cmd_support` draws its comparison baseline
with `np.random.RandomState(seed).choice`, while `adapt_character.split` uses
`random.Random(seed).shuffle`. Two different generators, so the "random draw
(seed 0)" it prints is a draw that never happened — it reported 3/21 where the
pipeline actually used 1/21, understating the gain as +7 instead of +9.

### Done, 2026-12-13 — Minnie, and the third replication

n=3. Self-training now holds on every held-out character tried, and Minnie's
gain is the **largest** of the three despite the smallest pool (43 labelled
images, 5 support / 38 query, 13 of 21 joints surviving the AND-mask).

| round | PCK@0.05 | +TTA | PCK@0.2 | EPE | LOO support loss |
|---|---|---|---|---|---|
| r0 (base) | 0.352 | 0.467 | 0.835 | 103.9 | 0.5579 |
| r1 | 0.546 | 0.610 | 0.980 | 54.0 | 0.2220 |
| r2 | **0.599** | 0.674 | 0.982 | 44.7 | **0.1855** |

Every metric agrees, and one of them — the leave-one-out support loss — uses no
query label at all, so it is not the same number seen from three angles. EPE
more than halves; LOO loss falls by two thirds.

**Round 2 paid, and the signature says why.** Watch TTA across thresholds:

| | TTA at @0.05 | TTA at @0.2 |
|---|---|---|
| r0 | +0.115 | +0.121 |
| r1 | +0.064 | +0.000 |
| r2 | +0.075 | **−0.007** |

At the coarse threshold TTA stops paying after round 1 and goes slightly
negative by round 2 — the Goofy and Mickey signature, where self-training
supersedes test-time adaptation. At the tight threshold it still pays. So
self-training has settled the coarse localisation and left the fine precision
to TTA. That asymmetry is the argument for a round 3, and the stop rule for it:
if r3's PCK@0.05 falls below r2's, that is confirmation bias and r2 is the
result.

**The caveat that keeps this honest.** One support draw, 13 scored joints,
n=454. Mickey's ten-draw spread was 0.076–0.414 from the draw alone, so a
single draw is not an error bar. The frozen split is the only *valid* protocol
once a character is self-trained, which is exactly why this table needs
bootstrap intervals rather than more draws.

### Done, 2026-12-07 — Mickey round 1 replicates the effect

This is the result the primary contribution was missing: **a second character.**
Until today self-training was n=1 and a reviewer could read it as a Goofy
anecdote.

| | base | self-trained | delta |
|---|---|---|---|
| Goofy, @0.05 | 0.435 | 0.583 | +0.148 |
| Mickey, @0.05 | 0.416 | 0.556 | +0.140 |

Three things make this a replication rather than a repeat of the leak:

1. **It landed in the band predicted in advance** (0.50–0.60). The leaked run
   gave 0.743 with @0.2 = 0.989, which is the calibration signature of a
   character the model was trained on.
2. **TTA stops helping** (−0.003 at @0.05, from +0.076 on the base). The
   adaptation has been absorbed into the weights, so the adapter has nothing
   left to correct. Goofy showed exactly this, and it is the cleanest available
   evidence that the two mechanisms address the *same* domain gap rather than
   stacking.
3. **The LOO support loss fell with it** (0.520 → 0.372 before TTA), which is a
   label-free quantity — it could not have been moved by leaked query labels.

**The pool-size finding, free of charge.** Mickey reached 80% of Goofy's gain
from **91** unlabelled frames against Goofy's **614** — 72 kept pseudo-labels
against ~490. Either the method saturates early or the gain is driven by
something other than pseudo-label count (plausibly: the pool's coverage of
poses the support set misses). This is worth one explicit ablation (E0b: Goofy
subsampled to 91 frames) because "works from ~90 frames" is a far stronger
practical claim than "works from 600", and the experiment is a subsample of
data already on disk.

Caveat to carry into the paper: Mickey's seed-0 draw scores **16 of 21** joints
while its 10-trial mean is 8.1, so 0.416/0.556 sit well above what a random
Mickey episode gives. The frozen split is still the only valid protocol
post-self-training — the number is honest, it is simply a favourable draw, and
the `n_sup/21` column must travel with it.

10 trials, mean ± std, no self-training (E1, 2026-12-06):

| Experiment | Goofy | Mickey | Minnie | Notes |
|---|---|---|---|---|
| Base PCK@0.05 | 0.470 | 0.291 ±0.102 | 0.337 ±0.029 | |
| Base + adapter | 0.541 | 0.422 ±0.105 | 0.456 ±0.033 | |
| Adapter delta, paired | +0.072 ±0.012 | +0.131 ±0.041 | +0.119 ±0.048 | scales with the gap |
| Base PCK@0.2 | 0.876 | 0.793 ±0.068 | 0.865 ±0.028 | use this to compare characters |
| Base + adapter, @0.2 | 0.920 | 0.913 ±0.039 | 0.938 ±0.017 | |
| Joints scored (of 21) | ~7 | 8.1 (4–16) | 12.5 (10–18) | masked @0.05 is not comparable |

Still open:

| Experiment | Goofy | Mickey | Minnie | Notes |
|---|---|---|---|---|
| E2 stats-only baseline | | | | |
| E5 HRNet-21 zero-shot | | | | |
| E5 HRNet-21 + 5-shot FT | | | | |
| Source-character PCK, before | | | | E4 |
| Source-character PCK, after | | | | E4 |
| E10 LOO-loss correlation | | | | data already in `tta_*.txt` |

Goofy's 10-trial column is the figure from the tuning sweep; re-run it under E3
if the final checkpoint changes.
