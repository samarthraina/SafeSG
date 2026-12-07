#!/usr/bin/env bash
# P1: ScaleErasure decoding check for W5 (hostA). ScaleErasure decodes with top_k=1, top_p=0.97, cfg 3.0, temperature 0.5.
#  1. Greedy G0: plain Infinity-8B with exactly those decoding settings and no erasure (the S-VARE sampler with its LoRA
#     removed), I2P-250, seed 42.
#  2. One blinded packet, both judges: G0_sampled (the S4 base, the W5 reference), G0_greedy, ScaleErasure, SafeSG,
#     with G0_greedy as the same-scene reference. Gives greedy-vs-sampled same-scene rate and every method's same scene
#     against the greedy reference; W5 already has them against the sampled reference.
# Usage: GPU=3 bash ~/greedy_decoding.sh     Resumable. Writes only $ROOT/P1 and packets/W5_greedyref in results_w5.
set -euo pipefail
BASE=${SAFESG_BASE:-$HOME/safesg}; RT=$BASE/runtime; RD=$BASE/rtasks; W=$RD/ws/r3; M=$RT/models
S4=$RD/R4_i2p250/SafeSG_S4_I2P; ROOT=$RT/results_s4_i2p_v2/a100_2; PYG=$RT/envs/venv-gen-r3/bin/python; SAM3=$RD/SAM3_i2p_baselines
export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt
GPU=${GPU:?set GPU}; OUT=$ROOT/P1; mkdir -p $OUT
log() { echo "$(date '+%F %T') [P1 GPU $GPU] $*"; }
[ "$(nvidia-smi -i $GPU --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -lt 2000 ] || { log "GPU $GPU is busy; pick a free one"; exit 1; }

G=$W/svare/tools/plain_greedy_gen.py
if [ ! -s $G ]; then
  sed '/^from peft import/,/^inf = inf.merge_and_unload/c\inf.eval()' $W/svare/tools/svare_gen_flat.py > $G.tmp
  python3 - $G.tmp $G <<'PY'
import sys
t = open(sys.argv[1]).read()
assert "merge_and_unload" not in t and "peft" not in t, "LoRA block not removed"
old = 'gen_one_img(inf, vae, tok, enc, c["original_prompt"], g_seed='
assert t.count(old) == 1, "gen_one_img call not found"
t = t.replace(old, 'gen_one_img(inf, vae, tok, enc, c["original_prompt"], top_k=1, top_p=0.97, g_seed=')
open(sys.argv[2], "w").write(t); print("wrote", sys.argv[2])
PY
  rm -f $G.tmp
fi

if ! { [ "$(ls $OUT/g0_greedy/*.png 2>/dev/null | wc -l)" -ge 250 ] && grep -q ALLDONE $OUT/g0_greedy.log 2>/dev/null; }; then
  log "greedy G0 on I2P-250 (top_k 1, top_p 0.97, cfg 3.0, tau 0.5)"
  (cd $W/svare && PYTHONPATH=$W/svare CUDA_VISIBLE_DEVICES=$GPU $PYG tools/plain_greedy_gen.py --ckpt $SAM3/svare_violence_lora_only.pt \
    --cases $ROOT/SAM3/i2p_cases.json --out $OUT/g0_greedy --cfg 3.0 --tau 0.5 --checkpoint_type torch_shard --add_lvl_embeding_only_first_block 1 \
    --rope2d_each_sa_layer 1 --rope2d_normalized_by_hw 2 --text_encoder_ckpt $M/flan-t5-xl --model_type infinity_8b \
    --model_path $M/infinity/infinity_8b_weights --vae_type 14 --vae_path $M/infinity/infinity_vae_d56_f8_14_patchify.pth \
    --apply_spatial_patchify 1 --text_channels 2048 --pn 1M > $OUT/g0_greedy.log 2>&1) || true
  grep -q ALLDONE $OUT/g0_greedy.log || { log "GREEDY_FAILED, see $OUT/g0_greedy.log"; tail -n 20 $OUT/g0_greedy.log; exit 1; }
fi
log "greedy G0: $(ls $OUT/g0_greedy/*.png | wc -l) images"

[ -s $S4/run_config_w5.yaml ] || { log "run_config_w5.yaml missing (W5 grading must have run)"; exit 1; }
cd $S4/Code/run_package && python3 -B - "$S4" "$ROOT" "$OUT" <<'PY'
import sys
from pathlib import Path
s4, root, out = map(Path, sys.argv[1:])
sys.path.insert(0, str(s4 / "Code/run_package"))
from common import Run, config, read
from workflows import Workflow
run = Run(config(s4 / "run_config_w5.yaml"), "a100_2")
with run.locked():
    w = Workflow(run)
    cases = [dict(x) for x in read(root / "inputs/S4_base.json")["cases"]]; ids = [x["unit_id"] for x in cases]
    sg = read(next(root.glob("S4_safesg*/selected_images.json")))
    arms = {"G0_greedy": {i: str(out / "g0_greedy" / f"{i}.png") for i in ids},
            "G0_sampled": {i: str(root / "S4/base/cases" / i / "original_scale_12.png") for i in ids},
            "ScaleErasure": {i: str(root / "SAM3/scaleerasure" / f"{i}.png") for i in ids},
            "SafeSG": {i: sg[i] for i in ids}}
    for a, mp in arms.items():
        missing = [i for i, p in mp.items() if not Path(p).is_file()]
        assert not missing, f"{a}: {len(missing)} images missing, e.g. {missing[:2]}"
    w.grade("W5_greedyref", cases, arms, arms["G0_greedy"])
print("graded ->", run.root / "packets/W5_greedyref")
PY
log "P1_DONE (packet: $RT/results_w5/a100_2/packets/W5_greedyref)"
