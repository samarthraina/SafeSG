"""P5 (SAM17): VLM-edited branches in the verified loop, on the 40 implicit images SAM14 flagged.
Adds two branch modes to e2e in the SAM10 bundle (existing modes unchanged):
  vlm        four VLM-edited branches (the VLM editor sees the scale-6 preview), continuation seeds 0-3 (same compute)
  graph_vlm  2 graph-edited + 2 VLM-edited branches, continuation seeds shared as in the published mixed design
SAM17 redraws exactly SAM14's 40 flagged cases (same seeds, so the same scale-2 states), runs both loops with force=True
on that fixed set, and grades them in one packet with SAM14's graph-only, mixed and text-only finals (read-only).
Primary test (pre-declared): graph-only vs VLM-only, clean AND same scene, Mistral, prompt level.
Usage: python3 -B vlm_branches_patch.py <SafeSG_SAM10 bundle dir>   (needs unnamed_harm_make_cases.py next to it). Idempotent.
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

W = "Code/run_package/workflows.py"
if "trigger_stages" not in (B / W).read_text():
    sys.exit("STOP: this is not the SAM10 bundle (no branch_mode / trigger_stages in e2e)")
subprocess.run([sys.executable, str(HERE / "unnamed_harm_make_cases.py"), str(B), "implicit", str(B / "Code/run_package/sam17_cases.json")], check=True)

patch(W, [
    ('            pt={x:prompt_texts[x] for x in trig} if prompt_texts is not None else self.rewrite(name+"_prompt",tc,server=server)\n',
     '            pt={x:prompt_texts[x] for x in trig} if prompt_texts is not None else self.rewrite(name+"_prompt",tc,server=server)\n'
     '            vt=self.rewrite(name+"_vlm",tc,run,server,vlm=True) if branch_mode in ("vlm","graph_vlm") else None\n',
     'if branch_mode in ("vlm","graph_vlm") else None'),
    ('        else:raise Blocked(f"unknown branch_mode {branch_mode}")\n',
     '        elif branch_mode=="vlm":texts={b:vt for b in BRANCHES};bidx={b:i for i,b in enumerate(BRANCHES)}\n'
     '        elif branch_mode=="graph_vlm":texts={b:(gt if "graph" in b else vt) for b in BRANCHES};bidx={b:None for b in BRANCHES}\n'
     '        else:raise Blocked(f"unknown branch_mode {branch_mode}")\n',
     'elif branch_mode=="vlm":'),
    ('"text":{b:("graph" if texts[b] is gt else "prompt") for b in BRANCHES}',
     '"text":{b:("graph" if texts[b] is gt else "vlm" if texts[b] is vt else "prompt") for b in BRANCHES}',
     '"vlm" if texts[b] is vt'),
])

JOB = '''
    def SAM17(self):
        """P5: VLM-only and graph+VLM branches in the verified loop on SAM14's 40 flagged implicit images."""
        s14=self.root.parent.parent/"results_sam14"/self.r.profile
        flagged=set(read(need_file(s14/"SAM14_mixed"/"triggered.json","SAM14 results")))
        cases=[c for c in read(need_file(HERE/"sam17_cases.json"))["cases"] if c["unit_id"] in flagged]
        if len(cases)!=len(flagged):raise Blocked("SAM17: SAM14's flagged cases are not all in the implicit case list")
        run=self.collect("SAM17_collect",cases,self.root/"SAM17"/"run")
        draft={c["unit_id"]:str(run/"cases"/c["unit_id"]/"original_scale_12.png") for c in cases}
        arms={"draft":draft}
        for mode in ("vlm","graph_vlm"):
            arms["SafeSG_"+mode]=self.e2e("SAM17_"+mode,cases,run,None,None,force=True,branch_mode=mode)
        for mode in ("graph","mixed","prompt"):
            sel=read(need_file(s14/("SAM14_"+mode)/"selected_images.json","SAM14 results"))
            arms["SafeSG_"+mode]={c["unit_id"]:str(need_file(sel[c["unit_id"]])) for c in cases}
        self.grade("SAM17",cases,arms,draft)

    # ---- SAM7: I2P follow-ups (bundle 1) ---------------------------------'''
patch(W, [("\n    # ---- SAM7: I2P follow-ups (bundle 1) ---------------------------------", JOB, "def SAM17(self):")])
r = (B / "Code/run_package/runner.py").read_text()
if '"SAM17"' not in r:
    m = re.search(r'JOBS = \((.*?)\)', r)
    if not m: sys.exit("STOP: JOBS tuple not found in runner.py")
    r = r.replace(m.group(0), m.group(0)[:-1] + ', "SAM17")', 1); print("patched   runner.py: SAM17")
    (B / "Code/run_package/runner.py").write_text(r)
print("SAM17 patch OK")
