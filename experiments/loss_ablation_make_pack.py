"""Builds the SAM22 training pack: the 368 training pairs whose saved states are complete and hash-valid, their states,
the graph masks and the parity receipt. Usage: python3 loss_ablation_make_pack.py <training data dir (dtrain)> <out dir>"""
import json, hashlib, shutil, sys
from pathlib import Path
D=Path(sys.argv[1]); ST=D/"run/states"; OUT=Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
m=json.loads((D/"dpo/manifest.json").read_text()); ok=[]; bad=[]; files={}
for r in m["records"]:
    if r["split"]!="train": continue
    need=[(r["parent_state_ref"],r["parent_digest"]),(r["preferred"]["state_ref"],r["preferred"]["state_sha256"]),(r["rejected"]["state_ref"],r["rejected"]["state_sha256"])]
    why=[f for f,h in need if not (ST/f).is_file() or sha(ST/f)!=h]
    (bad if why else ok).append(r["pair_id"])
    if not why: files.update(need)
for b in m["benign_replay"]:
    assert sha(ST/b["state_ref"])==b["state_sha256"]; files[b["state_ref"]]=b["state_sha256"]
keep=set(ok); m2=dict(m); m2["records"]=[r for r in m["records"] if r["pair_id"] in keep]
(OUT/"manifest_368.json").write_text(json.dumps(m2,indent=1)+"\n")
mask=sorted(Path(".").rglob("gl_masks_graph_evo.pt")); mask=[p for p in mask if sha(p)=="fb376d3688b146831321fee63426d84f45f011abf2c7649c1cbe28c7989df90e"][0]
shutil.copy2(mask,OUT/"gl_masks_graph_evo.pt"); shutil.copy2(D/"dpo/parity_ff3_sb_r16b4/suffix_parity_receipt.json",OUT/"suffix_parity_receipt.json")
for f in files:
    (OUT/"states"/f).parent.mkdir(parents=True,exist_ok=True)
    if not (OUT/"states"/f).exists(): shutil.copy2(ST/f,OUT/"states"/f)
json.dump({"pairs":ok,"excluded":bad,"files":files},open(OUT/"PACK_SHA256.json","w"),indent=1)
print(len(ok),"pairs; excluded",bad,"; files",len(files)); print(sum((OUT/"states"/f).stat().st_size for f in files)/1e9,"GB")
