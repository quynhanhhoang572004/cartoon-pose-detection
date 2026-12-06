# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This repository adapts **PoseAnything** — a few-shot Category-Agnostic Pose Estimation (CAPE) model — for carton/object pose detection. The model uses a Graph Transformer Decoder to localize keypoints on query images given only a support image with annotated keypoints (1-shot or 5-shot).

All commands below are run from inside the `PoseAnything/` subdirectory.

## Setup

```bash
# Install the local models package in editable mode (required before any training/testing)
cd PoseAnything
python setup.py develop
```

**Dependencies:** Python 3.8, PyTorch 2.0.1, CUDA 12.1, `mmcv-full==1.6.2`, `mmpose==0.29.0`. See `docker/Dockerfile` for the exact install sequence.

**Docker (recommended):**
```bash
docker pull orhir/pose_anything
docker run --name pose_anything -v {DATA_DIR}:/workspace/PoseAnything/PoseAnything/data/mp100 -it orhir/pose_anything /bin/bash
```

## Common Commands

**Train:**
```bash
python train.py --config configs/1shots/graph_split1_config.py --work-dir work_dirs/split1
```

**Evaluate:**
```bash
python test.py configs/1shots/graph_split1_config.py path/to/checkpoint.pth
```
Results are also appended to `work_dirs/testing_log.txt`.

**Terminal demo** (interactive keypoint annotation via OpenCV):
```bash
python demo.py --support examples/dog1.png --query examples/dog2.png \
  --config configs/demo_b.py --checkpoint path/to/checkpoint.pth
```

**Gradio demo:**
```bash
pip install gradio==3.44.0
python app.py --checkpoint path/to/checkpoint.pth
```

**Fix CarFusion dataset filename errors:**
```bash
python tools/fix_carfusion.py path/to/CarFusion path/to/mp100_annotations
```

## Architecture

### Model Flow
The model (`PoseAnythingModel` in `models/models/detectors/pam.py`) is registered with MMPose's `POSENETS` registry. It receives:
- **Support images** (`img_s`): 1 or 5 reference images with known keypoints and skeleton
- **Query image** (`img_q`): target image to localize keypoints on

Forward pass: `extract_features` → `PoseHead` (proposal generation + Graph Transformer) → coordinate predictions.

### Key Components

| Component | Location | Purpose |
|-----------|----------|---------|
| `PoseAnythingModel` | `models/models/detectors/pam.py` | Top-level model; handles backbone selection and the support/query split |
| `PoseHead` | `models/models/keypoint_heads/head.py` | Graph Transformer Decoder; generates keypoint proposals from support tokens, refines via cross-attention |
| `EncoderDecoder` | `models/models/utils/encoder_decoder.py` | Transformer backbone with `ProposalGenerator` for initial keypoint coordinate proposals |
| `TransformerPoseDataset` | `models/datasets/datasets/mp100/transformer_dataset.py` | Train/val dataset; dynamically pairs support+query images per episode |
| `TestPoseDataset` | `models/datasets/datasets/mp100/test_dataset.py` | Fixed-episode test dataset for reproducible evaluation |

### Backbone Options
Controlled by the `pretrained` field in config:
- `pretrained/swinv2_*.pth` → Swin Transformer V2 (default, best performance)
- `"dino"` / `"dinov2"` → loads from `torch.hub` (facebookresearch repos)
- `"resnet"` → ResNet-50 via torchvision

### Config Structure
Configs in `configs/` follow the naming pattern `{N}shot{-swin}/graph_split{1-5}_config.py`:
- `1shots/` — 1-shot with Tiny Swin backbone
- `1shot-swin/` — 1-shot with Small Swin backbone (stronger)
- `5shots/`, `5shot-swin/` — 5-shot equivalents
- Each config fully defines model architecture, optimizer, data pipeline, and dataset paths

The data root is hardcoded as `data/mp100` relative to the `PoseAnything/` directory. Annotation files are at `data/mp100/annotations/mp100_split{N}_{train|val|test}.json`.

### MMPose Integration
The `models/` package extends MMPose via its registry system. Custom classes (`PoseAnythingModel`, `PoseHead`, `TransformerPoseDataset`, etc.) are registered and resolved by MMPose's `build_posenet`/`build_dataset` when configs specify `type=`. The wildcard import `from models import *` in `train.py`/`test.py` triggers all registrations.

### Skeleton Representation
Keypoint connectivity is passed as a list of index tuples (e.g., `[(0,1), (1,2)]`) in `img_metas` under `sample_skeleton` and `query_skeleton`. The Graph Transformer uses this to structure cross-keypoint attention in `PoseHead`.
---

## Conventions for this fork (carton/cartoon adaptation)

These are rules, not descriptions. They exist because breaking each one has
already cost real time on this project.

### One entry point per task, at the repo root, that works everywhere

The runnable scripts live at the **repo root** — `train_pseudo.sh`,
`eval_character.sh`, `merge_coco.py` — not nested in a subdirectory. A nested
path makes every call site longer for no benefit.

**A script detects its environment; it does not get a wrapper.** When the same
task has to run on the server and on Kaggle, the differences (where the data
is, how many GPUs there are) go *inside* the one script behind a check like
`[ -d "$KIN" ]`, as defaults that any explicit value overrides. Do not add a
second script that resolves paths and calls the first.

Two scripts that half-overlap is the failure mode this repo keeps hitting:
`run_selftrain.sh` was folded into `train_pseudo.sh` for exactly this reason
(commit `5bd869e`), and a `kaggle/run.sh` wrapper was added and removed the same
day. The wrapper is always tempting and always wrong — it gives the Kaggle path
somewhere to drift away from the server path without anyone noticing.

Corollary: the notebook cell holds **no logic**. If a Kaggle cell is more than a
couple of lines, the logic belongs in the repo script instead, where it is
versioned and where a fix reaches every caller.

### The character is always a parameter

Never create `foo_<character>.py` or a config with a character's name in it.
Extend the existing entry point so the next character costs one command. Adding
a row to a map (`CANONICAL` in `merge_coco.py`, `CHARACTER_TO_CLASS` in
`cvat2yolo_pose.py`) is data and is fine; adding a file is not.

### Hold-out sets are enforced, never assumed

"We did not add the query set to the inputs" is not a hold-out. Query frames
reach training through other files — see the category-6 leak in `METHOD_LOG.md`.
Exclude them explicitly (`merge_coco.py --exclude-images`) **and** assert the
invariant on the artefact that will actually be trained on.

A leak makes the number *better*, so it never announces itself. Any pipeline
step that can admit a query frame needs a check that fails loudly.

### Kaggle datasets are versioned, never recreated

`kaggle datasets version -p up -m "<what changed>" --dir-mode zip`. A new
dataset leaves the notebook pointing at a stale slug. Resolve inputs in code by
**filename**, never by slug, and refuse to guess when a filename appears in more
than one attached dataset.
