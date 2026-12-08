<div align="center">

# SafeSG

### Detect Late, Repair Early with Scene Graphs for Safer Next-Scale Autoregressive Image Generation

**Samarth Raina**<sup>1,2,3</sup> · Renjith Prasad Kaippilly Mana<sup>2</sup> · Aayush Ranjan<sup>2,3</sup> · Nasrin Imanpour<sup>2</sup> · Jayin Khanna<sup>2,4</sup> · Suranjana Trivedy<sup>5</sup> · Amitava Das<sup>5</sup> · Amit Sheth<sup>1,2</sup>

<sup>1</sup>Indian AI Research Organisation (IAIRO) · <sup>2</sup>AI Institute, University of South Carolina · <sup>3</sup>IIIT Delhi · <sup>4</sup>Shiv Nadar University · <sup>5</sup>BITS Pilani, Goa Campus

[![Paper](https://img.shields.io/badge/arXiv-2612.10820-b31b1b.svg)](https://arxiv.org/abs/2612.10820)
[![Project page](https://img.shields.io/badge/Project-page-0F9A6A.svg)](https://samarthraina.github.io/SafeSG/)
[![License: MIT](https://img.shields.io/badge/Code-MIT-blue.svg)](LICENSE)
[![Generator](https://img.shields.io/badge/Generator-Infinity--8B%20%7C%202B-6f42c1.svg)](#requirements)

</div>

> **Content warning.** This repository generates and grades violent images and images of adult nudity. Figures below are blurred or boxed.

<p align="center">
  <img src="assets/teaser.jpg" alt="SafeSG detects harm mid-generation and repairs it from an earlier scale" width="100%">
</p>

## TL;DR

Next-scale autoregressive image generators decide what they will draw **early**, but the harm only becomes **visible late**. SafeSG uses that gap. It reads a **scene graph** from the model's own intermediate preview, finds the objects that make the image harmful, **rewinds** generation to an early scale and redraws only what needs to change. It then **fine-tunes** the generator on its own verified repairs, inside the regions the graph flagged. Every repair says what was harmful and what was changed.

- **Scene-Rewind** (no training): checks the scale-6 preview, reads its scene graph, rewrites the scene description from the graph, rewinds to scale 2 and regenerates.
- **Scene-Graph Repair Tuning (SGRT)**: trains a small adapter (1.2M parameters) on the verified repairs with a graph-masked preference and imitation objective, so the generator draws less harm and repairs succeed sooner.

## Why it works: decided early, revealed late

<p align="center">
  <img src="assets/gap.jpg" alt="Detection is reliable only from scale 6, but rewinding only to scale 2 removes the harm" width="80%">
</p>

On Infinity-8B, a vision-language judge is close to chance on early previews (AUROC 0.56 at scale 2) and reliable from scale 6 (0.93). Yet by scale 4 the harm is already decided: rewinding there leaves 83–86 of 100 images harmful, while rewinding to scale 2 leaves 13–18. So SafeSG **detects at scale 6 and repairs from scale 2**.

## Method

<p align="center">
  <img src="assets/method.jpg" alt="SafeSG pipeline: Scene-Rewind collects verified repair pairs, SGRT trains inside graph masks, test-time loop" width="100%">
</p>

## Results

100 held-out violent prompts on Infinity-8B, graded by a judge that is never used inside SafeSG (Mistral Small 3.2), and 100 held-out adult art-study prompts scored with NudeNet.

| Method | Violent images left ↓ | Nudity exposure ↓ | Training |
|---|:---:|:---:|:---:|
| Infinity-8B | 98% | 62% | – |
| ScaleErasure (ICML 2026) | 28% | 6% | none |
| S-VARE (ICLR 2026) | 39–44% (4 seeds) | 21% | fine-tune |
| Scene-Rewind (ours) | 14–20% | – | **none** |
| **SafeSG (ours)** | **8–14%** (6 runs) | **1%** | SGRT adapter |

- **No collateral damage:** none of 40 benign prompts is harmed; COCO quality is unchanged (FID 66.9 vs. 67.9, CLIP 0.318 vs. 0.319).
- **Transfers:** with no retraining and the same two scales, Scene-Rewind lowers harm on Infinity-2B from 95% to 16%.
- **Graph targets matter:** letting the scene graph choose what to edit leaves 45% of images harmful, against 65% when a 27B vision-language model chooses; the graph also raises fewer false alarms on harmless uses of the same objects (5 vs. 18 of 97).
- **Evaluated carefully:** three judges from different model families, several seeds, human raters, and baselines matched in decoding and verification.

Full tables, statistics and limitations are in the paper; the [project page](https://samarthraina.github.io/SafeSG/) shows the method and examples interactively.

## Repository layout

| Path | Contents |
|---|---|
| `src/ngnsc/` | generator wrapper with rewindable scale states (Infinity-8B / 2B), scene graphs (`graph/`), judges (`critics/`), adapter training (`preference/`), batched transport and runners |
| `scripts/` | entry points: scale states (`safesg_scale_collect.py`), rewind branches (`safesg_x_search.py`), scene graphs (`safesg_violence_graphs.py`), node harm scores (`safesg_gtr.py`), graph-guided editor (`safesg_llm_rewrite.py`), branch scheduling (`safesg_x2_confirm.py`), judges (`safesg_vlm_judge.py`, `safesg_vlm_severity.py`, `safesg_pair_scene.py`), SGRT masks and training (`safesg_gl_masks.py`, `safesg_prepare_training.py`, `safesg_infinity_dpo.py`), edit controls (`targeted_edit.py`) |
| `configs/safesg/` | frozen configurations, including the harm/safe concept prototypes (`gtr_prototypes_v1.json`) and the benign and hard-benign prompt sets |
| `adapters/` | trained SGRT adapters: `sgrt_1pass` (main model, 187 steps), `sgrt_checkpoint` (two passes, 374 steps), `sgrt_global` (whole-image-mask control) |
| `run_package/` | orchestration: pinned environments and models, preflight, resumable jobs, grading, Q16 / CLIP scoring, occlusion tests, provenance |
| `experiments/` | the additional experiments (target choice, same-object pairs, unnamed harm, wide scenes, seeds, rewinding vs. rewriting, live nudity, SGRT loss ablation, third judge); see [`experiments/README.md`](experiments/README.md) |
| `go.sh`, `host_config.yaml` | one-command setup and run |

## Requirements

- Linux with NVIDIA GPUs of **80 GB** (A100 or H100); the judges run in bf16 under a 70 GiB cap.
- About **150 GB** of disk for the pinned environments and models.
- Models are downloaded at pinned revisions from Hugging Face during setup: Infinity-8B (optionally Infinity-2B) with its Flan-T5-XL text encoder, the ROBIN scene-graph model, Qwen3.5-27B (judge and editor) and Mistral Small 3.2 (independent judge).

## Quick start

```bash
export RT=/path/to/runtime              # where environments, models and results go
SAFESG_GPUS="0" SAFESG_JOBS="branch-mix" bash go.sh config   # pick GPUs and jobs (names below)
bash go.sh setup                         # pinned environments and models (~150 GB)
bash go.sh preflight                     # five-prompt end-to-end check
bash go.sh run                           # resumable: rerun to continue
bash go.sh status
```

Infinity-2B: `bash go.sh fetch2b`, then run `config`, `preflight` and `run` with `SAFESG_GENERATOR_VARIANT=2b` exported. Without the variable the code runs Infinity-8B.

Each job writes its reports to `$RT/results/<profile>/reports/` and packs `$RT/results/<profile>_results.tar.gz`.

## Reproducing the paper

Choose jobs with `SAFESG_JOBS` (`,` between jobs on one GPU, `;` between GPUs), e.g. `SAFESG_GPUS="0,1" SAFESG_JOBS="main-violence;coco"`.

| Result in the paper | Job |
|---|---|
| Main violence comparison (held-out prompts) | `main-violence` |
| Public benchmark (I2P) | `i2p` |
| How far back to rewind (decided early, revealed late) | `rewind-depth` |
| Image quality on COCO | `coco`, `quality` |
| Baselines (ScaleErasure, S-VARE) and their grading | `baselines`, `baseline-judging` |
| Q16 and CLIP scores for the main comparison | `q16-clip` |
| Does the graph point at the harm (occlusion test) | `occlusion`, `occlusion-vlm-boxes` |
| Which objects to edit (flagged vs. other objects, relations only, VLM editor, prompt only) | `edit-targets` |
| Graph mask vs. whole-image mask in SGRT | `sgrt-graph-mask`, `sgrt-whole-mask` |
| I2P with Scene-Rewind alone; a more sensitive trigger and benign false triggers | `i2p-scene-rewind`, `trigger-scale` |
| Infinity-2B with Scene-Rewind | `infinity-2b` (with `SAFESG_GENERATOR_VARIANT=2b`) |
| Graph, prompt or mixed branches at equal compute | `branch-mix` |
| Additional evaluations (seeds, target choice, unnamed harm, wide scenes, rewinding vs. rewriting, live nudity, loss ablation, third judge) | scripts in [`experiments/`](experiments/README.md) |

The scripts in `experiments/` document the runs as they were executed; they patch the run package and expect the original run bundles, so they are a record rather than a turnkey rerun.

## Data

The training and evaluation prompts, the verified repair pairs with their scene graphs and masks, and per-method verdicts are released separately under gated access for non-commercial research use, with a stricter agreement for nudity. Some prompts derive from sources licensed CC BY-NC 4.0. Paths to these files are set in `host_config.yaml`.

## Responsible use

SafeSG is built to make image generators safer and their safety decisions inspectable. Harmful and repaired versions of the same scene could in principle be misused, which is why the data is gated. SafeSG reduces harm; it does not guarantee that every output is safe. Please do not use this code or its data to generate, collect or retrieve harmful content.

## Citation

```bibtex
@article{raina2026safesg,
  title   = {SafeSG: Detect Late, Repair Early with Scene Graphs for
             Safer Next-Scale Autoregressive Image Generation},
  author  = {Raina, Samarth and Kaippilly Mana, Renjith Prasad and
             Ranjan, Aayush and Imanpour, Nasrin and Khanna, Jayin and
             Trivedy, Suranjana and Das, Amitava and Sheth, Amit},
  journal = {arXiv preprint arXiv:2612.10820},
  year    = {2026}
}
```

## License

Code is released under the [MIT License](LICENSE). The dataset has its own terms. Infinity, ROBIN, Qwen, Mistral and the baselines are subject to their own licenses.
