#!/usr/bin/env bash
# SAM18 (wide scenes), SAM21 (rewrite and retry at equal compute), SAM22 (SGRT loss ablation) on one GPU.   Resumable: rerun the same command.
# Usage: JOB=wide-scenes HOST=hostB GPU=0 bash ~/wide_rewrite_loss.sh      (JOB = wide-scenes | rewind-vs-rewrite | loss-ablation; one JOB per GPU)
# (internal job ids SAM18 / SAM21 / SAM22 are also accepted; they name the result folders)
# Needs in $HOME: SafeSG_SAM10.tar.gz, wide_rewrite_patch.py, wide_prompts.json, wide_bystanders.py
# (SAM22 also: loss_ablation_patch.py and the unpacked folder $HOME/sam22_pack, see loss_ablation_make_pack.py) and the same host-fix files as vlm_branches.sh.
set -u
BASE=${SAFESG_BASE:-$HOME/safesg}
export RT=${RT:-$BASE/runtime}
export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt
GPU=${GPU:?set GPU}; HOST=${HOST:-hostA}; JOB=${JOB:?set JOB}; TAR=${TAR:-$HOME/SafeSG_SAM10.tar.gz}; FREE_MAX_MIB=${FREE_MAX_MIB:-1000}; PREFLIGHT=${PREFLIGHT:-1}
case "$JOB" in wide-scenes) JOB=SAM18;; rewind-vs-rewrite) JOB=SAM21;; loss-ablation) JOB=SAM22;; esac
case "$JOB" in SAM18) PORT=8940;; SAM21) PORT=8960;; SAM22) PORT=8970;; *) echo "JOB must be wide-scenes, rewind-vs-rewrite or loss-ablation"; exit 1;; esac
SET=$JOB; LJ=$(echo "$JOB" | tr A-Z a-z)
log() { echo "$(date '+%F %T') [$HOST $JOB GPU $GPU] $*"; }
until [ "$(nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -lt "$FREE_MAX_MIB" ]; do
  log "waiting for GPU $GPU (needs < $FREE_MAX_MIB MiB used)"; sleep 120; done
W="$HOME/$LJ"; mkdir -p "$W"; [ -d "$W/SafeSG_SAM10" ] || tar -xzf "$TAR" -C "$W" 2>/dev/null
cd "$W/SafeSG_SAM10" || { log "bundle folder missing"; exit 1; }
find . -name '._*' -delete
python3 -B "$HOME/wide_rewrite_patch.py" . || { log "PATCH_FAILED"; exit 1; }
if [ "$JOB" = SAM22 ]; then python3 -B "$HOME/loss_ablation_patch.py" . "${PACK:-$HOME/sam22_pack}" || { log "SAM22_PATCH_FAILED"; exit 1; }; fi
for f in rewrite_fix1.py rewrite_fix2.py rewrite_fix3.py rewrite_fix4.py; do
  python3 -B "$HOME/$f" . || { log "REWRITE_FIX_FAILED $f"; exit 1; }; done
python3 -B "$HOME/hostA_adapt_bundle.py" . || { log "ADAPT_FAILED"; exit 1; }
if [ "$HOST" = hostB ]; then   # eager vLLM, no FlashInfer sampler, Mistral bf16 (as vlm_branches.sh)
  python3 -B "$HOME/hostB_vllm_extra.py" . || { log "HOSTB_PATCH_FAILED"; exit 1; }
  export SAFESG_VLLM_EXTRA="--enforce-eager" VLLM_USE_FLASHINFER_SAMPLER=0
fi
SAM_GPUS="$GPU" SAM_LAYOUT="$JOB" bash go.sh config || { log "CONFIG_FAILED"; exit 1; }
HOST=$HOST SET=$SET PORT=$PORT python3 - <<'PY'
import json, os
c = json.load(open("run_config.yaml")); p = c["profiles"]["a100_1"]
p["judge_cap_gib"], p["generator_cap_gib"], p["port"] = 63, 60, int(os.environ["PORT"])
c["paths"]["outputs"] = "${runtime_root}/results_" + os.environ["SET"].lower()
if os.environ.get("HOST") == "hostB": c["models"]["mistral-small-3.2-24b"]["quantization"] = "none"; print("hostB: Mistral bf16")
if os.environ["SET"] == "SAM22": c["paths"]["sam22_pack"] = os.environ.get("PACK") or os.path.expanduser("~/sam22_pack")
json.dump(c, open("run_config.yaml", "w"), indent=2)
print("profile a100_1 gpu", p["gpu_id"], "jobs", p["jobs"], "port", p["port"], "outputs", c["paths"]["outputs"])
PY
if [ "$PREFLIGHT" = 1 ] && [ ! -s "$RT/results_$LJ/a100_1/PREFLIGHT_COMPLETE.json" ]; then
  log "preflight"
  python3 -B Code/run_package/runner.py preflight --config run_config.yaml --profile a100_1 --foreground || { log "PREFLIGHT_FAILED"; exit 1; }
fi
log "run"
python3 -B Code/run_package/runner.py run --config run_config.yaml --profile a100_1 --foreground || { log "RUN_FAILED"; exit 1; }
touch "$W/DONE"; log "DONE (packets: $RT/results_$LJ/a100_1/packets)"
