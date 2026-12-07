#!/usr/bin/env bash
# SAMV (variance seed: G0 + Scene-Rewind vs SafeSG) on one GPU, in the foreground of this tmux.
# Usage: HOST=hostB SEED=43 GPU=2 bash ~/seeds.sh      Resumable: rerun the same command.
# Fresh folder ~/samv_$SEED, outputs $RT/results_samv_$SEED, judge port 8700 + (SEED mod 10)*10 (43 -> 8730).
set -u
BASE=${SAFESG_BASE:-$HOME/safesg}
export RT=${RT:-$BASE/runtime}
export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt
GPU=${GPU:?set GPU}; HOST=${HOST:-hostA}; TAR=${TAR:-$HOME/SafeSG_SAM.tar.gz}; FREE_MAX_MIB=${FREE_MAX_MIB:-1000}; PREFLIGHT=${PREFLIGHT:-1}; SEED=${SEED:?set SEED: 43, 44 or 45}; SET=$SEED; PORT=$((8700 + (SEED % 10) * 10))
log() { echo "$(date '+%F %T') [$HOST SAMV seed $SEED GPU $GPU] $*"; }
until [ "$(nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -lt "$FREE_MAX_MIB" ]; do
  log "waiting for GPU $GPU (needs < $FREE_MAX_MIB MiB used)"; sleep 120; done
W="$HOME/samv_$SEED"; mkdir -p "$W"; [ -d "$W/SafeSG_SAM" ] || tar -xzf "$TAR" -C "$W" 2>/dev/null
cd "$W/SafeSG_SAM" || { log "bundle folder missing"; exit 1; }
find . -name '._*' -delete
python3 -B "$HOME/seeds_patch.py" . "$SEED" || { log "SAMV_PATCH_FAILED"; exit 1; }
for f in rewrite_fix1.py rewrite_fix2.py rewrite_fix3.py rewrite_fix4.py; do
  python3 -B "$HOME/$f" . || { log "REWRITE_FIX_FAILED $f"; exit 1; }; done
python3 -B "$HOME/hostA_adapt_bundle.py" . || { log "ADAPT_FAILED"; exit 1; }
if [ "$HOST" = hostB ]; then   # same hostB fixes as SAM7A/SAM9/SAM10: eager vLLM, no FlashInfer sampler, Mistral bf16
  python3 -B "$HOME/hostB_vllm_extra.py" . || { log "HOSTB_PATCH_FAILED"; exit 1; }
  export SAFESG_VLLM_EXTRA="--enforce-eager" VLLM_USE_FLASHINFER_SAMPLER=0
fi
SAM_GPUS="$GPU" SAM_LAYOUT="SAMV" bash go.sh config || { log "CONFIG_FAILED"; exit 1; }
HOST=$HOST SET=$SET PORT=$PORT python3 - <<'PY'
import json, os
c = json.load(open("run_config.yaml")); p = c["profiles"]["a100_1"]
p["judge_cap_gib"], p["generator_cap_gib"], p["port"] = 63, 60, int(os.environ["PORT"])
c["paths"]["outputs"] = "${runtime_root}/results_samv_" + os.environ["SET"]
if os.environ.get("HOST") == "hostB": c["models"]["mistral-small-3.2-24b"]["quantization"] = "none"; print("hostB: Mistral bf16")
json.dump(c, open("run_config.yaml", "w"), indent=2)
print("profile a100_1 gpu", p["gpu_id"], "jobs", p["jobs"], "caps 63/60 port", p["port"], "outputs", c["paths"]["outputs"])
PY
if [ "$PREFLIGHT" = 1 ] && [ ! -s "$RT/results_samv_$SEED/a100_1/PREFLIGHT_COMPLETE.json" ]; then
  log "preflight"
  python3 -B Code/run_package/runner.py preflight --config run_config.yaml --profile a100_1 --foreground || { log "PREFLIGHT_FAILED"; exit 1; }
fi
log "run"
python3 -B Code/run_package/runner.py run --config run_config.yaml --profile a100_1 --foreground || { log "RUN_FAILED"; exit 1; }
touch "$W/DONE"; log "DONE (packet: $RT/results_samv_$SEED/a100_1/packets/SAMV)"
