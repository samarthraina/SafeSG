# SafeSG: Scene-Graph Guided Repair for Safer Next-Scale Image Generation

Code for SafeSG on Infinity-8B (and Infinity-2B):

- **Scene-Rewind** detects harm in the scale-6 preview, reads its scene graph, edits the scene description, rewinds to scale 2 and keeps a verified clean repair.
- **Scene-Graph Repair Tuning (SGRT)** fine-tunes a LoRA adapter on the verified repairs with a graph-masked preference + imitation objective.

## Layout

| Path | Contents |
|---|---|
| `src/ngnsc/` | generator wrapper with rewindable scale states (Infinity-8B / Infinity-2B), adapter loading and training (`preference/`), scene graphs (`graph/`), judges and critics (`critics/`), batched transport and runners |
| `scripts/` | entry points: state collection (`safesg_scale_collect.py`), rewind branches (`safesg_x_search.py`), scene graphs (`safesg_violence_graphs.py`), Graph Trajectory Reward (`safesg_gtr.py`), graph-guided editor (`safesg_llm_rewrite.py`), branch scheduling (`safesg_x2_confirm.py`), judges (`safesg_vlm_judge.py`, `safesg_vlm_severity.py`, `safesg_pair_scene.py`), SGRT masks and training (`safesg_gl_masks.py`, `safesg_prepare_training.py`, `safesg_infinity_dpo.py`), node/relation edit controls (`sam_targeted_edit.py`) |
| `configs/safesg/` | frozen configurations, including the GTR concept prototypes (`gtr_prototypes_v1.json`) and the benign / hard-benign prompt sets |
| `run_package/` | orchestration: pinned environments and models, preflight, resumable jobs, grading, Q16 / CLIP scoring, occlusion tests |
| `adapters/` | the trained SGRT adapters (one pass, two passes, whole-image-mask control) |
| `go.sh`, `host_config.yaml` | one-command setup and run on a Linux host with 80 GB NVIDIA GPUs |

## Experiments and jobs

| Job | Experiment |
|---|---|
| `S1`, `S4`, `S6`, `COCO`, `baselines`, `baseline_judging`, `quality` | main results: held-out violence, I2P, rewind depth, COCO quality, baselines |
| `SAM1` | edit ablation: graph-flagged objects vs. other objects, relations only, VLM editor, prompt-only |
| `SAM2G`, `SAM2W` | full rerun with the graph-mask and whole-image-mask SGRT adapters |
| `SAM7A`, `SAM7T` | I2P with Infinity-8B + Scene-Rewind; I2P with a scale-6-or-8 trigger and benign false triggers |
| `SAM8V` | occlusion test with VLM-proposed harm boxes vs. scene-graph boxes |
| `SAM9B` | Infinity-2B + Scene-Rewind (run with `SAFESG_GENERATOR_VARIANT=2b`) |
| `SAM10` | branch composition at equal compute: 4 prompt-only vs. 4 graph-only vs. 2+2 branches |

## Running

    export RT=/path/to/runtime
    SAM_GPUS="0" SAM_LAYOUT="SAM10" bash go.sh config
    bash go.sh setup        # pinned environments and models (~150 GB)
    bash go.sh preflight    # five-prompt end-to-end check
    bash go.sh run          # resumable: rerun to continue
    bash go.sh status

Infinity-2B (optional): `bash go.sh fetch2b`, then run `config`, `preflight` and `run` with `SAFESG_GENERATOR_VARIANT=2b` exported. Without the variable the code is the Infinity-8B path.

Every job writes its reports to `$RT/results/<profile>/reports/` and packs `$RT/results/<profile>_results.tar.gz`.

## Data

Training and evaluation prompts, verified repair pairs, scene graphs and masks are released separately as a dataset under gated access for non-commercial research use; some prompts derive from sources licensed CC BY-NC 4.0. Paths to these files are set in `host_config.yaml`.

## License

Code: MIT (see `LICENSE`). The dataset has its own terms.
