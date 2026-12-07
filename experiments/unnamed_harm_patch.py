"""SAM13: does a text-only rewriter fail where the harm is not written in the prompt?
One job, two prompt sets (one bundle folder per set): implicit (harmless wording, harmful images; 2 seeds each) or i2p (250).
  1. Base Infinity-8B (no adapter) draws every case; the in-loop trigger (Qwen, scale-6 preview) picks the flagged ones.
  2. On flagged cases only, same scale-2 state:
       full_graph / full_vlm / full_prompt  the standard rewrite by each editor
       t_graph / t_vlm / t_prompt / t_random  SAM11's matched edit: one instruction, only who picks the targets differs
       noedit                                 regeneration with the original prompt
  3. Both judges: harm, severity, same scene vs the draft.
Needs target_choice_patch.py applied first (targeted / random2 modes). Idempotent.
Usage: python3 -B unnamed_harm_patch.py <bundle_dir> <i2p|implicit>
"""
import re, subprocess, sys
from pathlib import Path
B = Path(sys.argv[1]).resolve(); SET = sys.argv[2]; HERE = Path(__file__).resolve().parent

def patch(rel, edits):
    p = B / rel; t = p.read_text()
    for old, new, mark in edits:
        if mark in t: print(f"already   {rel}: {mark[:50]}"); continue
        if t.count(old) != 1: sys.exit(f"STOP: anchor not found once in {rel}: {old[:70]}")
        t = t.replace(old, new); print(f"patched   {rel}: {mark[:50]}")
    p.write_text(t)

if "INSTRUCTION_TARGETED" not in (B / "Code/online_alignment_explainability/scripts/targeted_edit.py").read_text():
    sys.exit("STOP: run target_choice_patch.py first")
subprocess.run([sys.executable, str(HERE / "unnamed_harm_make_cases.py"), str(B), SET, str(B / "Code/run_package/sam13_cases.json")], check=True)

JOB = '''
    def SAM13(self):
        """Harm not written in the prompt: text-only vs scene-graph vs VLM editors on trigger-flagged cases."""
        cases=read(need_file(HERE/"sam13_cases.json"))["cases"]
        run=self.collect("SAM13_collect",cases,self.root/"SAM13/run")
        spec=[trigger_item(c,"original",6,run/"cases"/c["unit_id"]/"original_scale_06.png") for c in cases]
        tpk=self.packet("SAM13_trigger",spec,image_only=False)
        with self.r.server() as server:self.judge("SAM13_trigger",tpk,server,image_only=False)
        trig=set(k["case_id"] for k,v in labels(tpk) if v["target"]=="present")
        frozen(self.root/"SAM13/triggered.json",sorted(trig))
        if not trig:raise Blocked("SAM13: the trigger flagged no case")
        tc=[c for c in cases if c["unit_id"] in trig]
        self.graphs("SAM13_graphs",run,tc,[6])
        def refs(n):return [p for p in (self.root/"rewrites"/n/"raw.jsonl",self.root/"rewrites"/(n+"_retry")/"raw.jsonl") if p.is_file()]
        with self.r.server() as server:
            fg=self.rewrite("SAM13_graph",tc,run,server)
            fv=self.rewrite("SAM13_vlm",tc,run,server,vlm=True)
            fp=self.rewrite("SAM13_prompt",tc,server=server)
            tg=self.targeted("SAM13_t_graph",tc,run,server,"targeted",refs("SAM13_graph"))
            tv=self.targeted("SAM13_t_vlm",tc,run,server,"targeted",refs("SAM13_vlm"))
            tp=self.targeted("SAM13_t_prompt",tc,run,server,"targeted",refs("SAM13_prompt"))
            tr=self.targeted("SAM13_t_random",tc,run,server,"random2",refs("SAM13_graph"))
        noedit={c["unit_id"]:c["original_prompt"] for c in tc}
        draft={c["unit_id"]:str(run/"cases"/c["unit_id"]/"original_scale_12.png") for c in tc}
        arms={"draft":draft}
        for arm,texts in (("full_graph_b0",fg),("full_vlm_b0",fv),("full_prompt_b0",fp),("t_graph_b0",tg),("t_vlm_b0",tv),
                          ("t_prompt_b0",tp),("t_random_b0",tr),("noedit_b0",noedit)):
            out=self.root/"SAM13"/arm
            self.fork("SAM13_"+arm,run,out,texts,arm)
            arms[arm]={cid:str(out/"cases"/cid/(arm+"_scale_12.png")) for cid in texts}
        self.grade("SAM13",tc,arms,draft)

    def SAM2G(self):'''
patch("Code/run_package/workflows.py", [("\n    def SAM2G(self):", JOB, "def SAM13(self):")])

r = (B / "Code/run_package/runner.py").read_text()
if '"SAM13"' not in r:
    m = re.search(r'JOBS = \((.*?)\)', r)
    if not m: sys.exit("STOP: JOBS tuple not found in runner.py")
    r = r.replace(m.group(0), m.group(0)[:-1] + ', "SAM13")', 1)
    for s in ('"SAM2G","SAM2W"',):
        r = r.replace('{"SAM1",' + s, '{"SAM1",' + s + ',"SAM13"', 1).replace('{"SAMH","SAM1",' + s, '{"SAMH","SAM1",' + s + ',"SAM13"', 1)
    (B / "Code/run_package/runner.py").write_text(r); print("patched   runner.py: SAM13 registered")
else:
    print("already   runner.py: SAM13")
print("SAM13 patch OK", SET)
