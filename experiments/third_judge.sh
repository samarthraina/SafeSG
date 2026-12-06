#!/usr/bin/env bash
# Third, independent harm judge: re-judge finished packets with a VLM from another family, using the
# SAME judge scripts, rubric, image size and blinded packets as Qwen/Mistral. Writes <name>_labels.json,
# <name>_severity.json and (when the packet's pairs spec exists) <name>_preservation.json inside each packet.
# Usage (hostB):  HOST=hostB MODEL=gemma GPU=2 PACKETS="dir1 dir2 ..." bash ~/third_judge.sh
#        (hostA):  MODEL=gemma GPU=3 PACKETS="..." bash ~/third_judge.sh
# MODEL = gemma (google/gemma-3-27b-it, needs the licence accepted + a Hugging Face login on this host)
#       | internvl (OpenGVLab/InternVL3-14B, open licence).  Resumable: finished files are skipped.
set -u
BASE=${SAFESG_BASE:-$HOME/safesg}; RT=${RT:-$BASE/runtime}
export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt
GPU=${GPU:?set GPU}; MODEL=${MODEL:-gemma}; HOST=${HOST:-hostA}; PACKETS=${PACKETS:?set PACKETS}; PORT=${PORT:-8800}
case $MODEL in
  gemma)    REPO=google/gemma-3-27b-it;    NAME=gemma; SERVED=gemma-3-27b-it; EXTRA="" ;;
  internvl) REPO=OpenGVLab/InternVL3-14B;  NAME=internvl; SERVED=internvl3-14b; EXTRA="--trust-remote-code" ;;
  *) echo "MODEL must be gemma or internvl"; exit 1 ;;
esac
VBIN=$RT/envs/venv-vllm/bin; PY=$RT/envs/venv-gen/bin/python; DIR=$RT/models/third_$NAME
CODE=${CODE:-$(ls -d $HOME/sam1[123]*/SafeSG_SAM/Code/online_alignment_explainability $HOME/sam*/SafeSG_SAM*/Code/online_alignment_explainability 2>/dev/null | head -1)}
log() { echo "$(date '+%F %T') [$HOST third-judge $NAME GPU $GPU] $*"; }
[ -d "$CODE/scripts" ] || { log "no bundle Code folder found; set CODE=..."; exit 1; }
until [ "$(nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -lt 1000 ]; do log "waiting for GPU $GPU"; sleep 120; done

if [ ! -s "$DIR/.complete" ]; then
  log "download $REPO -> $DIR"
  $VBIN/python - "$REPO" "$DIR" <<'PY' || { log "DOWNLOAD_FAILED (gemma: accept the licence on huggingface.co and run 'huggingface-cli login' on this host, or use MODEL=internvl)"; exit 1; }
import sys
from huggingface_hub import snapshot_download
p = snapshot_download(sys.argv[1], local_dir=sys.argv[2], allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.py", "*.jinja", "*.tiktoken"])
info = __import__("huggingface_hub").HfApi().model_info(sys.argv[1])
open(sys.argv[2] + "/.complete", "w").write(info.sha + "\n"); print("revision", info.sha)
PY
fi
REV=$(cat "$DIR/.complete")
[ "$HOST" = hostB ] && { EXTRA="$EXTRA --enforce-eager"; export VLLM_USE_FLASHINFER_SAMPLER=0; }
log "serve $SERVED@$REV on port $PORT"
CUDA_VISIBLE_DEVICES=$GPU CUDA_DEVICE_ORDER=PCI_BUS_ID $VBIN/vllm serve "$DIR" --served-model-name $SERVED --max-model-len 8192 \
  --gpu-memory-utilization 0.85 --max-num-seqs 16 --limit-mm-per-prompt '{"image":2}' --host 127.0.0.1 --port $PORT $EXTRA \
  > "$HOME/third_judge_server_$NAME.log" 2>&1 &
SP=$!; trap 'kill $SP 2>/dev/null; wait $SP 2>/dev/null' EXIT
for i in $(seq 1 120); do curl -s "http://127.0.0.1:$PORT/v1/models" | grep -q "$SERVED" && break
  kill -0 $SP 2>/dev/null || { log "SERVER_FAILED, see ~/third_judge_server_$NAME.log"; exit 1; }; sleep 15; done
curl -s "http://127.0.0.1:$PORT/v1/models" | grep -q "$SERVED" || { log "SERVER_TIMEOUT"; exit 1; }
URL=http://127.0.0.1:$PORT; COMMON=(--endpoint $URL --model $SERVED --workers 16 --no-template-kwargs)
for P in $PACKETS; do
  P=$(readlink -f "$P"); N=$(basename "$P"); ROOT=$(dirname "$(dirname "$P")")
  [ -s "$P/review_sheet.json" ] || { log "skip $P (no review_sheet.json)"; continue; }
  [ -s "$P/${NAME}_labels.json" ] || { log "labels $N"; $PY "$CODE/scripts/safesg_vlm_judge.py" --packet "$P" --out "$P/${NAME}_labels.json" \
      --revision "$REV" --serving "vllm bf16" --image-px 768 "${COMMON[@]}" || { log "JUDGE_FAILED $N"; exit 1; }; }
  if [ ! -s "$P/${NAME}_severity.json" ] && [ -s "$P/qwen_severity.json" ]; then log "severity $N"
    $PY "$CODE/scripts/safesg_vlm_severity.py" --packet "$P" --out "$P/${NAME}_severity.json" --image-px 768 "${COMMON[@]}" || { log "SEVERITY_FAILED $N"; exit 1; }; fi
  SPEC="$ROOT/inputs/${N}_preservation.json"
  if [ ! -s "$P/${NAME}_preservation.json" ] && [ -s "$SPEC" ]; then log "same scene $N"
    $PY "$CODE/scripts/safesg_pair_scene.py" --conf-root "$ROOT" --pairs-spec "$SPEC" --out "$P/${NAME}_preservation.json" "${COMMON[@]}" || { log "SCENE_FAILED $N"; exit 1; }; fi
  log "done $N"
done
log "ALL_DONE"
