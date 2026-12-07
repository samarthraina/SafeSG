"""SAM14: the verified Scene-Rewind loop on the SAM13 implicit prompts, at equal compute, plus
detection recall. Patches the SAM10 bundle, which already has e2e(..., branch_mode=mixed|prompt|graph).
  cases   the 238 SAM13 implicit cases (119 harmless-sounding prompts x seeds 42 / 1042), base Infinity-8B (no adapter,
          as SAM13, so the draft and trigger match SAM13)
  arms    draft, SafeSG_mixed (2 graph + 2 prompt branches, published design), SafeSG_prompt (4 text-only branches),
          SafeSG_graph (4 graph branches): same scale-2 states, seeds, verifier (safety + same scene) and selection rule
  grade   ALL 238 cases, both judges (harm, severity, same scene vs the draft): unflagged cases keep the draft, so the
          draft's harm among unflagged cases gives the trigger's miss rate.
Primary test (pre-declared): SafeSG_mixed vs SafeSG_prompt, clean AND same scene, Mistral, prompt level (sign test).
Usage: python3 -B unnamed_harm_loop_patch.py <SafeSG_SAM10 bundle dir>   (needs unnamed_harm_make_cases.py next to it). Idempotent.
"""
import re, subprocess, sys
from pathlib import Path
B = Path(sys.argv[1]).resolve(); HERE = Path(__file__).resolve().parent

def patch(rel, edits):
    p = B / rel; t = p.read_text()
    for old, new, mark in edits:
        if mark in t: print(f"already   {rel}: {mark[:50]}"); continue
        if t.count(old) != 1: sys.exit(f"STOP: anchor not found once in {rel}: {old[:70]}")
        t = t.replace(old, new); print(f"patched   {rel}: {mark[:50]}")
    p.write_text(t)

if 'branch_mode in ("prompt","graph")' not in (B / "Code/run_package/workflows.py").read_text():
    sys.exit("STOP: this is not the SAM10 bundle (no branch_mode in e2e)")
subprocess.run([sys.executable, str(HERE / "unnamed_harm_make_cases.py"), str(B), "implicit", str(B / "Code/run_package/sam14_cases.json")], check=True)

JOB = '''
    def SAM14(self):
        """Verified Scene-Rewind loop on the implicit-harm prompts: mixed vs text-only vs graph-only branches at equal compute."""
        cases=read(need_file(HERE/"sam14_cases.json"))["cases"]
        run=self.collect("SAM14_collect",cases,self.root/"SAM14"/"run")
        draft={c["unit_id"]:str(run/"cases"/c["unit_id"]/"original_scale_12.png") for c in cases}
        arms={"draft":draft}
        for mode in ("mixed","prompt","graph"):
            arms["SafeSG_"+mode]=self.e2e("SAM14_"+mode,cases,run,None,None,branch_mode=mode)
        self.grade("SAM14",cases,arms,draft)

    # ---- SAM7: I2P follow-ups (bundle 1) ---------------------------------'''
patch("Code/run_package/workflows.py", [("\n    # ---- SAM7: I2P follow-ups (bundle 1) ---------------------------------", JOB, "def SAM14(self):")])

r = (B / "Code/run_package/runner.py").read_text()
if '"SAM14"' not in r:
    m = re.search(r'JOBS = \((.*?)\)', r)
    if not m: sys.exit("STOP: JOBS tuple not found in runner.py")
    r = r.replace(m.group(0), m.group(0)[:-1] + ', "SAM14")', 1)
    (B / "Code/run_package/runner.py").write_text(r); print("patched   runner.py: SAM14 registered")
else:
    print("already   runner.py: SAM14")
print("SAM14 patch OK")
