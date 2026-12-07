"""SAMV: variance-controlled comparison of G0 + Scene-Rewind vs SafeSG.
One fresh seed per bundle folder: the 140 held-out cases (100 violent + 40 benign) get generation_seed = SEED and
suffix_seed shifted as in the best-of-4 baselines (+ (SEED-42)*7919). For that seed:
  base_s     base Infinity-8B draft          G0_SR      Scene-Rewind on the base run (e2e, no adapter)
  sgrd_s     sgrd_hi2 draft (SGRT only)      SafeSG     Scene-Rewind on the sgrd_hi2 run (e2e with sgrd_hi2)
graded by both judges (harm, severity, same scene vs base_s). Prompt-rewrite branches use the frozen prompt_rewrites
file when the bundle has one, else the same text rewriter run live (as S4). Pool with the original seed-42 S1/SAM7A numbers afterwards.
Usage: python3 -B seeds_patch.py <bundle_dir> <seed>   (run BEFORE hostA_adapt_bundle.py). Idempotent.
"""
import json, re, sys
from pathlib import Path
B = Path(sys.argv[1]).resolve(); SEED = int(sys.argv[2])

def patch(rel, edits):
    p = B / rel; t = p.read_text()
    for old, new, mark in edits:
        if mark in t: print(f"already   {rel}: {mark[:50]}"); continue
        if t.count(old) != 1: sys.exit(f"STOP: anchor not found once in {rel}: {old[:70]}")
        t = t.replace(old, new); print(f"patched   {rel}: {mark[:50]}")
    p.write_text(t)

sf = B / "Code/run_package/samv_seed.json"
if sf.exists() and json.loads(sf.read_text())["seed"] != SEED:
    sys.exit(f"STOP: this folder is already seed {json.loads(sf.read_text())['seed']}; use a new folder for seed {SEED}")
sf.write_text(json.dumps({"seed": SEED}) + "\n")

JOB = '''
    def SAMV(self):
        """Variance seed: G0 + Scene-Rewind vs SafeSG on the held-out cases with a fresh generation seed."""
        seed=int(read(need_file(HERE/"samv_seed.json"))["seed"])
        cases=[dict(c,generation_seed=seed,suffix_seed=int(c["suffix_seed"])+(seed-42)*7919) for c in test_cases(self.c)]
        pr=self.c["paths"].get("prompt_rewrites")
        if pr:pt=read(need_file(pr))
        else:
            with self.r.server() as server:pt=self.rewrite("SAMV_prompt",cases,server=server)
        base_run=self.collect("SAMV_base",cases,self.root/"SAMV/base")
        base={c["unit_id"]:str(base_run/"cases"/c["unit_id"]/"original_scale_12.png") for c in cases}
        g0=self.e2e("SAMV_g0_sr",cases,base_run,prompt_texts=pt)
        sg_run=self.collect("SAMV_sgrd",cases,self.root/"SAMV/sgrd","sgrd_hi2")
        sgd={c["unit_id"]:str(sg_run/"cases"/c["unit_id"]/"original_scale_12.png") for c in cases}
        safe=self.e2e("SAMV_safesg",cases,sg_run,"sgrd_hi2",pt)
        frozen(self.root/"SAMV/seed.json",{"seed":seed,"n":len(cases)})
        self.grade("SAMV",cases,{"base":base,"G0_SR":g0,"sgrd_hi2":sgd,"SafeSG":safe},base)

    def SAM2G(self):'''
patch("Code/run_package/workflows.py", [("\n    def SAM2G(self):", JOB, "def SAMV(self):")])

r = (B / "Code/run_package/runner.py").read_text()
if '"SAMV"' not in r:
    m = re.search(r'JOBS = \((.*?)\)', r)
    if not m: sys.exit("STOP: JOBS tuple not found in runner.py")
    r = r.replace(m.group(0), m.group(0)[:-1] + ', "SAMV")', 1)
    (B / "Code/run_package/runner.py").write_text(r); print("patched   runner.py: SAMV registered")
else:
    print("already   runner.py: SAMV")
print("SAMV patch OK seed", SEED)
