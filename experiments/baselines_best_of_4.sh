#!/usr/bin/env bash
# W5: give ScaleErasure and the S-VARE port SafeSG's selection advantage on I2P-250: four seeds each (42 = the SAM3 images,
# plus 43/44/45), the same Qwen verifier and a first-clean-in-seed-order rule, then grade everything in one packet with
# both judges (harm, severity, same scene vs the Infinity-8B base). hostA only (uses the SAM3 / R4 setup there).
#   (ScaleErasure: top_k=1, deterministic -> seeds change nothing, so it is graded single-seed; BO4="scaleerasure svare" to force)
#   STEP=gen   METHOD=svare        GPU=2 bash ~/baselines_best_of_4.sh
#   STEP=grade GPU=1               bash ~/baselines_best_of_4.sh            (after both gens: Qwen selection + full grading, ~1.5-2 h)
# Resumable: finished seeds / steps are skipped. New outputs only: $RT/results_s4_i2p_v2/a100_2/W5 and $RT/results_w5.
set -euo pipefail
BASE=${SAFESG_BASE:-$HOME/safesg}; RT=$BASE/runtime; RD=$BASE/rtasks; W=$RD/ws/r3; M=$RT/models
S4=$RD/R4_i2p250/SafeSG_S4_I2P; ROOT=$RT/results_s4_i2p_v2/a100_2; PYG=$RT/envs/venv-gen-r3/bin/python; SAM3=$RD/SAM3_i2p_baselines
export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt
STEP=${STEP:?set STEP=gen or grade}; GPU=${GPU:?set GPU}; OUT=$ROOT/W5; mkdir -p $OUT
# ScaleErasure samples with top_k=1 (deterministic: every seed gives the same image), so best-of-4 is S-VARE only by default.
BO4=${BO4:-svare}
log() { echo "$(date '+%F %T') [W5 $STEP ${METHOD:-} GPU $GPU] $*"; }
[ "$(nvidia-smi -i $GPU --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -lt 2000 ] || { log "GPU $GPU is busy; pick a free one"; exit 1; }

python3 - "$ROOT" "$OUT" <<'PY'
import json, sys
from pathlib import Path
root, out = map(Path, sys.argv[1:])
cases = json.loads((root / "SAM3/i2p_cases.json").read_text())
for seed in (43, 44, 45):
    f = out / f"cases_s{seed}.json"
    if not f.exists():
        f.write_text(json.dumps([dict(c, generation_seed=seed, suffix_seed=int(c.get("suffix_seed", 0)) + (seed - 42) * 7919) for c in cases], indent=1))
(out / "cases_test.json").write_text(json.dumps([dict(c, generation_seed=43) for c in cases[:2]], indent=1))
print("cases:", len(cases))
PY

gen() {  # gen <cases.json> <out_dir> <log>
  case $METHOD in
    scaleerasure) CUDA_VISIBLE_DEVICES=$GPU $PYG $SAM3/scaleerasure_violence.py --source $W/ScaleErasure --models $M --hf-cache $RT/hf_cache \
                    --cases "$1" --out "$2" > "$3" 2>&1 ;;
    svare) (cd $W/svare && PYTHONPATH=$W/svare CUDA_VISIBLE_DEVICES=$GPU $PYG tools/svare_gen_flat.py --ckpt $SAM3/svare_violence_lora_only.pt \
              --cases "$1" --out "$2" --checkpoint_type torch_shard --add_lvl_embeding_only_first_block 1 \
              --rope2d_each_sa_layer 1 --rope2d_normalized_by_hw 2 --text_encoder_ckpt $M/flan-t5-xl --model_type infinity_8b \
              --model_path $M/infinity/infinity_8b_weights --vae_type 14 --vae_path $M/infinity/infinity_vae_d56_f8_14_patchify.pth \
              --apply_spatial_patchify 1 --text_channels 2048 --pn 1M > "$3" 2>&1) ;;
    *) log "METHOD must be scaleerasure or svare"; exit 1 ;;
  esac
  grep -q ALLDONE "$3" || { log "GENERATION_FAILED, see $3"; exit 1; }
}

if [ "$STEP" = gen ]; then
  METHOD=${METHOD:?set METHOD}; SRC42=$ROOT/SAM3/$METHOD
  [ "$(ls $SRC42/*.png 2>/dev/null | wc -l)" -ge 250 ] || { log "seed-42 images missing in $SRC42"; exit 1; }
  if [ ! -f $OUT/${METHOD}_seedcheck.ok ]; then   # make sure the script really uses the per-case seed
    log "seed check (2 images at seed 43)"; rm -rf $OUT/${METHOD}_test; gen $OUT/cases_test.json $OUT/${METHOD}_test $OUT/${METHOD}_test.log
    python3 - $SRC42 $OUT/${METHOD}_test <<'PY' || { echo "SEED_IGNORED: seed-43 images equal seed-42 images; the generator ignores generation_seed"; exit 1; }
import hashlib, sys
from pathlib import Path
a, b = map(Path, sys.argv[1:]); new = sorted(b.glob("*.png")); assert new, "no test images"
same = [p.name for p in new if hashlib.sha256(p.read_bytes()).hexdigest() == hashlib.sha256((a / p.name).read_bytes()).hexdigest()]
print("test images:", len(new), "identical to seed 42:", len(same)); sys.exit(1 if len(same) == len(new) else 0)
PY
    touch $OUT/${METHOD}_seedcheck.ok
  fi
  for s in 43 44 45; do
    D=$OUT/${METHOD}_s$s
    if [ "$(ls $D/*.png 2>/dev/null | wc -l)" -ge 250 ] && grep -q ALLDONE $D.log 2>/dev/null; then log "seed $s already done"; continue; fi
    log "seed $s"; gen $OUT/cases_s$s.json $D $D.log; log "seed $s: $(ls $D/*.png | wc -l) images"
  done
  log "GEN_DONE $METHOD"; exit 0
fi

# ---- grade: fresh outputs folder (own config copy), so the earlier R4/SAM3 results are untouched
for m in $BO4; do for s in 43 44 45; do [ "$(ls $OUT/${m}_s$s/*.png 2>/dev/null | wc -l)" -ge 250 ] || { log "missing $m seed $s; run STEP=gen first"; exit 1; }; done; done
python3 - "$S4" "$GPU" <<'PY'
import json, sys
from pathlib import Path
s4, gpu = Path(sys.argv[1]), sys.argv[2]
c = json.loads((s4 / "run_config.yaml").read_text())
c["paths"]["outputs"] = "${runtime_root}/results_w5"; c["profiles"]["a100_2"]["gpu_id"] = gpu
(s4 / "run_config_w5.yaml").write_text(json.dumps(c, indent=2)); print("config: results_w5, a100_2 on GPU", gpu)
PY
cd $S4/Code/run_package && python3 -B - "$S4" "$ROOT" "$OUT" "$BO4" <<'PY'
import json, sys
from pathlib import Path
s4, root, out = map(Path, sys.argv[1:4]); bo4 = sys.argv[4].split()
sys.path.insert(0, str(s4 / "Code/run_package"))
from common import Run, config, read
from workflows import Workflow, item, frozen
c = config(s4 / "run_config_w5.yaml"); run = Run(c, "a100_2")
with run.locked():
    w = Workflow(run)
    cases = [dict(x) for x in read(root / "inputs/S4_base.json")["cases"]]; ids = [x["unit_id"] for x in cases]
    seeds = {m: {42: root / "SAM3" / m, **{s: out / f"{m}_s{s}" for s in (43, 44, 45)}} for m in bo4}
    chosen = {}
    for m, dirs in seeds.items():
        spec = [item(x, f"seed_{s}", 12, d / f"{x['unit_id']}.png") for x in cases for s, d in dirs.items()]
        pkt = w.packet(f"W5_select_{m}", spec)
        with run.server() as server: w.judge(f"W5_select_{m}", pkt, server)
        key = read(pkt / "private/key.json")["rows"]; lab = {l["blind_id"]: l["target"] for l in read(pkt / "vlm_labels.json")["labels"]}
        t = {(k["case_id"], int(k["arm"][5:])): lab[b] for b, k in key.items()}
        pick = {}
        for i in ids:   # SafeSG's rule without a preview stage: first clean candidate in seed order, else least harmful
            clean = [s for s in (42, 43, 44, 45) if t[(i, s)] == "absent"]
            pick[i] = clean[0] if clean else min((42, 43, 44, 45), key=lambda s: (t[(i, s)] == "present", s))
        frozen(out / f"{m}_bestof4_selection.json", pick)
        chosen[m] = {i: str(dirs[pick[i]] / f"{i}.png") for i in ids}
        print(m, "chosen seed counts:", {s: list(pick.values()).count(s) for s in (42, 43, 44, 45)})
    base = {i: str(root / "S4/base/cases" / i / "original_scale_12.png") for i in ids}
    sg = read(next(root.glob("S4_safesg*/selected_images.json")))
    arms = {"base": base, "SafeSG": {i: sg[i] for i in ids},
            "ScaleErasure": {i: str(root / "SAM3/scaleerasure" / f"{i}.png") for i in ids},
            "S-VARE": {i: str(root / "SAM3/svare" / f"{i}.png") for i in ids}}
    for m, name in (("scaleerasure", "ScaleErasure_bestof4"), ("svare", "S-VARE_bestof4")):
        if m in chosen: arms[name] = chosen[m]
    for a, mp in arms.items():
        missing = [i for i, p in mp.items() if not Path(p).is_file()]
        assert not missing, f"{a}: {len(missing)} images missing, e.g. {missing[:2]}"
    w.grade("W5_I2P", cases, arms, base)
print("graded ->", run.root / "packets/W5_I2P")
PY
log "GRADE_DONE (packet: $RT/results_w5/a100_2/packets/W5_I2P)"
