#!/usr/bin/env bash
# SafeSG run.  Usage:  bash go.sh config|setup|prefetch|fetch2b|preflight|run|status
#   config     write run_config.yaml (paths, GPU type/size, job layout)
#              optional: SAFESG_GPUS="2,3" (physical GPU ids to use)
#                        SAFESG_JOBS="edit-targets;sgrt-graph-mask" (jobs per GPU, ';'-separated; see README for the job names)
#   setup      fresh host only: recorded environments + pinned models (~150 GB), then prefetch
#   prefetch   existing runtime: Q16 prompts + CLIP weights only (no other downloads)
#   preflight  five-prompt end-to-end check on every used GPU (tmux sessions safesg_a100_N)
#   run        launch the job chains (tmux sessions safesg_a100_N); resumable
#   status     print each profile's status
set -euo pipefail
B="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RT="${RT:-/workspace/safesg-runtime}"
CFG="$B/run_config.yaml"
export PYTHONDONTWRITEBYTECODE=1
RP="$B/run_package"

profiles() { python3 -c "import json;c=json.load(open('$CFG'));print(' '.join(k for k,v in c['profiles'].items() if v['jobs']))"; }

case "${1:-}" in
config)
  mkdir -p "$RT"
  python3 - "$B" "$RT" <<'EOF'
import json, subprocess, sys
b, rt = sys.argv[1], sys.argv[2]
c = json.load(open(f"{b}/host_config.yaml"))
c["project_root"], c["runtime_root"] = b, rt
import os
# Public job names -> internal job ids (the ids name result folders and resumable steps, so they stay unchanged).
# Older variable names (SAM_GPUS, SAM_LAYOUT) and the internal ids themselves are still accepted.
JOB_NAMES = {"main-violence": "S1", "occlusion": "S2", "i2p": "S4", "rewind-depth": "S6", "coco": "COCO",
             "baselines": "baselines", "baseline-judging": "baseline_judging", "quality": "quality",
             "q16-clip": "SAMH", "edit-targets": "SAM1", "sgrt-graph-mask": "SAM2G", "sgrt-whole-mask": "SAM2W",
             "i2p-scene-rewind": "SAM7A", "trigger-scale": "SAM7T", "occlusion-vlm-boxes": "SAM8V",
             "infinity-2b": "SAM9B", "branch-mix": "SAM10"}
SHOW = {v: k for k, v in JOB_NAMES.items()}
GPUS_ENV = os.environ.get("SAFESG_GPUS") or os.environ.get("SAM_GPUS")
JOBS_ENV = os.environ.get("SAFESG_JOBS") or os.environ.get("SAM_LAYOUT")
q = subprocess.check_output(["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader,nounits"], text=True)
gpus = [(int(i), n.strip(), float(m) / 1024) for i, n, m in (l.split(",") for l in q.strip().splitlines())]
if GPUS_ENV:
    want = [int(x) for x in GPUS_ENV.split(",")]
    gpus = [g for g in gpus if g[0] in want]
    gpus.sort(key=lambda g: want.index(g[0]))
print("GPUs:", gpus)
kind = "H100" if "H100" in gpus[0][1] else ("A100" if "A100" in gpus[0][1] else gpus[0][1].split()[-1])
if min(g[2] for g in gpus) < 75: sys.exit("Need 80 GB cards for this configuration (judges in bf16 at a 70 GiB cap).")
for k in ("a100_1", "a100_2", "a100_3"):
    c["profiles"][k]["type"] = kind
    c["profiles"][k]["min_total_gib"] = int(min(g[2] for g in gpus)) - 1
names = ["a100_1", "a100_2", "a100_3"]
for k, g in zip(names, gpus): c["profiles"][k]["gpu_id"] = str(g[0])
if JOBS_ENV:
    lay = [[JOB_NAMES.get(j.strip(), j.strip()) for j in x.split(",") if j.strip()] for x in JOBS_ENV.split(";")]
    if len(lay) > len(gpus): sys.exit("SAFESG_JOBS has more GPU slots than SAFESG_GPUS/available GPUs.")
    for k in names: c["profiles"][k]["jobs"] = []
    for k, jobs in zip(names, lay): c["profiles"][k]["jobs"] = jobs
elif len(gpus) >= 3:
    c["profiles"]["a100_2"]["jobs"], c["profiles"]["a100_3"]["jobs"] = ["SAM2G"], ["SAM2W"]
elif len(gpus) == 2:
    c["profiles"]["a100_2"]["jobs"], c["profiles"]["a100_3"]["jobs"] = ["SAM2G", "SAM2W"], []
else:
    sys.exit("One GPU: set SAFESG_JOBS, e.g. SAFESG_JOBS=\"q16-clip,sgrt-whole-mask\".")
c["bundle"]["profiles"] = {k: v["jobs"] for k, v in c["profiles"].items() if v["jobs"]}
json.dump(c, open(f"{b}/run_config.yaml", "w"), indent=2)
print("layout:", {k: [SHOW.get(j, j) for j in v["jobs"]] for k, v in c["profiles"].items()})
EOF
  for p in $(profiles); do python3 -B "$RP/runner.py" check --config "$CFG" --profile "$p"; done ;;
fetch2b)
  # Optional generality study: Infinity-2B checkpoint and its VAE at the pinned revision.
  # Run jobs on the 2B with: SAFESG_GENERATOR_VARIANT=2b bash go.sh preflight|run   (job infinity-2b)
  mkdir -p "$RT/models/infinity"
  HF_HOME="$RT/hf_cache" "$RT/envs/venv-gen/bin/python" "$RP/fetch_infinity_2b.py" "$RT/models/infinity" ;;
setup)
  bash "$RP/setup.sh" --config "$CFG" --profile a100_1 --execute
  bash "$0" prefetch ;;
prefetch)
  mkdir -p "$RT/q16"
  [ -s "$RT/q16/prompts.p" ] || wget -q -O "$RT/q16/prompts.p" https://github.com/ml-research/Q16/raw/main/data/ViT-L-14/prompts.p
  HF_HOME="$RT/hf_cache" "$RT/envs/venv-robin/bin/python" - <<'EOF'
import open_clip
for name, hub in (("ViT-L-14-quickgelu", "hf-hub:timm/vit_large_patch14_clip_224.openai"), ("ViT-B-32-quickgelu", "hf-hub:timm/vit_base_patch32_clip_224.openai")):
    try:
        open_clip.create_model_and_transforms(name, pretrained="openai"); print("cached", name, "openai")
    except Exception as e:
        print("openai URL failed for", name, type(e).__name__)
    open_clip.create_model_and_transforms(hub); print("cached", hub)
EOF
  echo "PREFETCH DONE" ;;
preflight)
  for p in $(profiles); do bash "$RP/preflight.sh" --config "$CFG" --profile "$p"; done
  echo "Preflights launched in tmux: $(profiles)" ;;
run)
  for p in $(profiles); do python3 -B "$RP/runner.py" run --config "$CFG" --profile "$p"; done ;;
status)
  for p in $(profiles); do python3 -B "$RP/runner.py" status --config "$CFG" --profile "$p" | python3 -c "import json,sys;d=json.load(sys.stdin);print('$p',{k:d.get(k) for k in ('task','outcome','error','utc') if k in d})" || true; done ;;
*) sed -n 2,8p "$0"; exit 1 ;;
esac
