# SafeSG: Scene-Graph Guided Interpretable Repair for Safer Next-Scale Image Generation

Code for SafeSG on Infinity-8B: Scene-Rewind (detect harm in the scale-6 preview, read its scene graph, edit the scene description, rewind to scale 2 and keep a verified clean repair) and Scene-Graph Repair Tuning (SGRT, masked preference + imitation training on the verified repairs).

## Layout
- `src/ngnsc/`: generator wrapper with rewindable scale states, trained-adapter loading, scene-graph extraction (ROBIN), judges and transport.
- `scripts/`: entry points: generation and state collection (`safesg_scale_collect.py`), rewind branches (`safesg_x_search.py`), scene graphs (`safesg_violence_graphs.py`), Graph Trajectory Reward (`safesg_gtr.py`), graph-guided editor (`safesg_llm_rewrite.py`), branch scheduling (`safesg_x2_confirm.py`), blinded review packets and judges (`safesg_make_packet.py`, `safesg_vlm_judge.py`, `safesg_vlm_severity.py`, `safesg_pair_scene.py`), node/relation edit controls (`sam_targeted_edit.py`).
- `configs/safesg/`: frozen configurations, including the GTR concept prototypes (`gtr_prototypes_v1.json`).
- `run_package/`: orchestration (pinned environments and models, preflight, resumable jobs, grading, Q16/CLIP scoring).
- `go.sh`, `host_config.yaml`: one-command setup and run on a Linux host with NVIDIA A100/H100 80 GB GPUs.

## Running
    export RT=/path/to/runtime
    SAM_GPUS="0" SAM_LAYOUT="SAM1" bash go.sh config
    bash go.sh setup        # pinned environments and models (~150 GB)
    bash go.sh preflight    # five-prompt end-to-end check
    bash go.sh run

Training and evaluation prompts, verified repair pairs, scene graphs and masks are released separately as a dataset under gated access for non-commercial research use (see the paper); some prompts derive from sources licensed CC BY-NC 4.0.

## License
Code: MIT (see `LICENSE`). The dataset has its own terms.
