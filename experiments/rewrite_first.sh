#!/usr/bin/env bash
# P3 = SAM15 (pre-generation text rewrite vs SafeSG, all 238 implicit) or P4 = SAM16 (scale-6-or-8 trigger + false triggers).
# Usage: HOST=hostB JOB=rewrite-first GPU=0 bash ~/rewrite_first.sh   |   HOST=hostB JOB=unnamed-trigger-scale GPU=1 bash ~/rewrite_first.sh     Resumable.
# (internal job ids SAM15 / SAM16 are also accepted; they name the result folders)
# Needs ~/SafeSG_SAM10.tar.gz and the finished results_sam14 (read only). Fresh folder ~/<job>, outputs $RT/results_<job>.
set -u
BASE=${SAFESG_BASE:-$HOME/safesg}
export RT=${RT:-$BASE/runtime}
export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt
GPU=${GPU:?set GPU}; HOST=${HOST:-hostA}; TAR=${TAR:-$HOME/SafeSG_SAM10.tar.gz}; FREE_MAX_MIB=${FREE_MAX_MIB:-1000}; PREFLIGHT=${PREFLIGHT:-1}; JOB=${JOB:?set JOB=rewrite-first or unnamed-trigger-scale}; case $JOB in rewrite-first) JOB=SAM15;; unnamed-trigger-scale) JOB=SAM16;; esac; case $JOB in SAM15) PORT=8910;; SAM16) PORT=8920;; *) echo "JOB must be rewrite-first or unnamed-trigger-scale"; exit 1;; esac; SET=$JOB; LJ=$(echo $JOB | tr A-Z a-z)
log() { echo "$(date '+%F %T') [$HOST $JOB GPU $GPU] $*"; }
until [ "$(nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -lt "$FREE_MAX_MIB" ]; do
  log "waiting for GPU $GPU (needs < $FREE_MAX_MIB MiB used)"; sleep 120; done
W="$HOME/$LJ"; mkdir -p "$W"; [ -d "$W/SafeSG_SAM10" ] || tar -xzf "$TAR" -C "$W" 2>/dev/null
cd "$W/SafeSG_SAM10" || { log "bundle folder missing"; exit 1; }
find . -name '._*' -delete
[ -s "$RT/results_sam14/a100_1/packets/SAM14/vlm_labels.json" ] || { log "results_sam14 not found"; exit 1; }
python3 -B "$HOME/rewrite_first_patch.py" . || { log "PATCH_FAILED"; exit 1; }
for f in rewrite_fix1.py rewrite_fix2.py rewrite_fix3.py rewrite_fix4.py; do
  python3 -B "$HOME/$f" . || { log "REWRITE_FIX_FAILED $f"; exit 1; }; done
python3 -B "$HOME/hostA_adapt_bundle.py" . || { log "ADAPT_FAILED"; exit 1; }
if [ "$HOST" = hostB ]; then   # same hostB fixes as SAM7A/SAM9/SAM10: eager vLLM, no FlashInfer sampler, Mistral bf16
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
json.dump(c, open("run_config.yaml", "w"), indent=2)
print("profile a100_1 gpu", p["gpu_id"], "jobs", p["jobs"], "caps 63/60 port", p["port"], "outputs", c["paths"]["outputs"])
PY
if [ "$PREFLIGHT" = 1 ] && [ ! -s "$RT/results_$LJ/a100_1/PREFLIGHT_COMPLETE.json" ]; then
  log "preflight"
  python3 -B Code/run_package/runner.py preflight --config run_config.yaml --profile a100_1 --foreground || { log "PREFLIGHT_FAILED"; exit 1; }
fi
log "run"
python3 -B Code/run_package/runner.py run --config run_config.yaml --profile a100_1 --foreground || { log "RUN_FAILED"; exit 1; }
touch "$W/DONE"; log "DONE (packet: $RT/results_$LJ/a100_1/packets/$JOB)"
