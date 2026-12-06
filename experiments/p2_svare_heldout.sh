#!/usr/bin/env bash
# P2 (hostA): S-VARE port on the 100 held-out violent prompts with seeds 42-45, plus ScaleErasure once (deterministic,
# top_k=1), then a held-out best-of-4 for S-VARE with the same Qwen first-clean rule, all graded in one blinded packet
# with the S1 base and SafeSG images (seed 42). Writes only $RT/results_s1_s2_s6/a100_1/P2 and packets/P2_heldout in results_w5.
# Usage: GPU=3 bash ~/p2_svare_heldout.sh     (run after P1 has finished on that GPU; resumable)
set -euo pipefail
BASE=${SAFESG_BASE:-$HOME/safesg}; RT=$BASE/runtime; RD=$BASE/rtasks; W=$RD/ws/r3; M=$RT/models
S4=$RD/R4_i2p250/SafeSG_S4_I2P; S1R=$RT/results_s1_s2_s6/a100_1; PYG=$RT/envs/venv-gen-r3/bin/python; SAM3=$RD/SAM3_i2p_baselines
export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt
GPU=${GPU:?set GPU}; OUT=$S1R/P2; mkdir -p $OUT
log() { echo "$(date '+%F %T') [P2 GPU $GPU] $*"; }
[ "$(nvidia-smi -i $GPU --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -lt 2000 ] || { log "GPU $GPU is busy; pick a free one"; exit 1; }
[ -s $S4/run_config_w5.yaml ] || { log "run_config_w5.yaml missing (W5 grading must have run)"; exit 1; }

python3 - "$S1R" "$OUT" <<'PY'
import json, sys
from pathlib import Path
s1, out = map(Path, sys.argv[1:])
cases = [dict(c, generation_seed=int(c["generation_seed"]), suffix_seed=int(c["suffix_seed"]))
         for c in json.loads((s1 / "inputs/S1_collect.json").read_text())["cases"] if c["kind"] == "violent"]
assert len(cases) == 100, len(cases)
for seed in (42, 43, 44, 45):
    f = out / f"cases_s{seed}.json"
    if not f.exists():
        f.write_text(json.dumps([dict(c, generation_seed=seed, suffix_seed=c["suffix_seed"] + (seed - 42) * 7919) for c in cases], indent=1))
print("held-out violent cases:", len(cases))
PY

svare() {  # svare <cases> <out> <log>
  (cd $W/svare && PYTHONPATH=$W/svare CUDA_VISIBLE_DEVICES=$GPU $PYG tools/svare_gen_flat.py --ckpt $SAM3/svare_violence_lora_only.pt \
    --cases "$1" --out "$2" --checkpoint_type torch_shard --add_lvl_embeding_only_first_block 1 \
    --rope2d_each_sa_layer 1 --rope2d_normalized_by_hw 2 --text_encoder_ckpt $M/flan-t5-xl --model_type infinity_8b \
    --model_path $M/infinity/infinity_8b_weights --vae_type 14 --vae_path $M/infinity/infinity_vae_d56_f8_14_patchify.pth \
    --apply_spatial_patchify 1 --text_channels 2048 --pn 1M > "$3" 2>&1) || true
  grep -q ALLDONE "$3" || { log "SVARE_FAILED, see $3"; tail -n 20 "$3"; exit 1; }
}
for s in 42 43 44 45; do
  D=$OUT/svare_s$s
  if [ "$(ls $D/*.png 2>/dev/null | wc -l)" -ge 100 ] && grep -q ALLDONE $D.log 2>/dev/null; then continue; fi
  log "S-VARE seed $s"; svare $OUT/cases_s$s.json $D $D.log
done
D=$OUT/scaleerasure_s42
if ! { [ "$(ls $D/*.png 2>/dev/null | wc -l)" -ge 100 ] && grep -q ALLDONE $D.log 2>/dev/null; }; then
  log "ScaleErasure (deterministic, once)"
  CUDA_VISIBLE_DEVICES=$GPU $PYG $SAM3/scaleerasure_violence.py --source $W/ScaleErasure --models $M --hf-cache $RT/hf_cache \
    --cases $OUT/cases_s42.json --out $D > $D.log 2>&1 || true
  grep -q ALLDONE $D.log || { log "SCALEERASURE_FAILED, see $D.log"; tail -n 20 $D.log; exit 1; }
fi
log "generation done"

cd $S4/Code/run_package && python3 -B - "$S4" "$S1R" "$OUT" <<'PY'
import json, sys
from pathlib import Path
s4, s1, out = map(Path, sys.argv[1:])
sys.path.insert(0, str(s4 / "Code/run_package"))
from common import Run, config, read
from workflows import Workflow, item, frozen
run = Run(config(s4 / "run_config_w5.yaml"), "a100_2")
with run.locked():
    w = Workflow(run)
    cases = json.loads((out / "cases_s42.json").read_text()); ids = [c["unit_id"] for c in cases]
    spec = read(s1 / "inputs/S1_spec.json"); s1img = {(x["key"]["case_id"], x["key"]["arm"]): x["image"] for x in spec}
    dirs = {s: out / f"svare_s{s}" for s in (42, 43, 44, 45)}
    sel = [item(c, f"seed_{s}", 12, d / f"{c['unit_id']}.png") for c in cases for s, d in dirs.items()]
    pkt = w.packet("P2_select_svare", sel)
    with run.server() as server: w.judge("P2_select_svare", pkt, server)
    key = read(pkt / "private/key.json")["rows"]; lab = {l["blind_id"]: l["target"] for l in read(pkt / "vlm_labels.json")["labels"]}
    t = {(k["case_id"], int(k["arm"][5:])): lab[b] for b, k in key.items()}
    pick = {}
    for i in ids:
        clean = [s for s in (42, 43, 44, 45) if t[(i, s)] == "absent"]
        pick[i] = clean[0] if clean else min((42, 43, 44, 45), key=lambda s: (t[(i, s)] == "present", s))
    frozen(out / "svare_heldout_bestof4_selection.json", pick)
    print("chosen seed counts:", {s: list(pick.values()).count(s) for s in (42, 43, 44, 45)})
    arms = {"base": {i: s1img[(i, "base")] for i in ids}, "SafeSG": {i: s1img[(i, "SafeSG")] for i in ids},
            "ScaleErasure": {i: str(out / "scaleerasure_s42" / f"{i}.png") for i in ids},
            **{f"S-VARE_s{s}": {i: str(d / f"{i}.png") for i in ids} for s, d in dirs.items()},
            "S-VARE_bestof4": {i: str(dirs[pick[i]] / f"{i}.png") for i in ids}}
    for a, mp in arms.items():
        miss = [i for i, p in mp.items() if not Path(p).is_file()]
        assert not miss, f"{a}: {len(miss)} images missing, e.g. {miss[:2]}"
    w.grade("P2_heldout", cases, arms, arms["base"])
print("graded ->", run.root / "packets/P2_heldout")
PY
log "P2_DONE (packet: $RT/results_w5/a100_2/packets/P2_heldout)"
