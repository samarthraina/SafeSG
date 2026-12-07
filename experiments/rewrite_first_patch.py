"""P3 (SAM15) and P4 (SAM16) on the SAM10 bundle (e2e with branch_mode and trigger_stages).
SAM15 (P3): end-to-end implicit comparison. The text-only rewriter is applied to all 238 SAM13 implicit prompts BEFORE
       generation (no trigger, seeds 42 / 1042 as in the cases); graded in one packet with SAM14's draft and SAM14's
       SafeSG (mixed branches) final images, read from results_sam14 (read-only).
       Primary (pre-declared): SafeSG vs pre-generation text rewrite, end-to-end harm, Mistral, prompt level.
SAM16 (P4): scale-6-OR-8 trigger. The 238 implicit cases + the 40 held-out benign + the 50 frozen hard-benign prompts
       (configs/safesg/hard_benign_v1.json) are drawn with base Infinity-8B; e2e(trigger_stages=(6,8), mixed branches)
       repairs flagged implicit images; benign false triggers are recorded per case (benign_false_triggers.json).
       Graded: implicit draft, SafeSG with the 6-or-8 trigger, and SAM14's SafeSG (scale-6 trigger) for pairing.
Usage: python3 -B rewrite_first_patch.py <SafeSG_SAM10 bundle dir>   (needs unnamed_harm_make_cases.py next to it). Idempotent.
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

if "trigger_stages" not in (B / "Code/run_package/workflows.py").read_text():
    sys.exit("STOP: this is not the SAM10 bundle (no trigger_stages in e2e)")
subprocess.run([sys.executable, str(HERE / "unnamed_harm_make_cases.py"), str(B), "implicit", str(B / "Code/run_package/sam15_cases.json")], check=True)

JOB = '''
    def _sam14_finals(self,arm):
        """Read-only: SAM14's final image per case for one arm (draft or SafeSG_<mode>), from its own outputs folder."""
        s14=self.root.parent.parent/"results_sam14"/self.r.profile
        if arm=="draft":
            return {c:str(s14/"SAM14"/"run"/"cases"/c/"original_scale_12.png") for c in self._imp_ids()}
        return {k:str(need_file(v)) for k,v in read(need_file(s14/("SAM14_"+arm)/"selected_images.json","SAM14 results")).items()}

    def _imp_cases(self):
        return read(need_file(HERE/"sam15_cases.json"))["cases"]

    def _imp_ids(self):
        return [c["unit_id"] for c in self._imp_cases()]

    def SAM15(self):
        """P3: pre-generation text rewrite of every implicit prompt vs SafeSG (SAM14), end to end on all 238 images."""
        cases=self._imp_cases()
        with self.r.server() as server:pt=self.rewrite("SAM15_pregen_prompt",cases,server=server)
        pre=[dict(c,original_prompt=pt[c["unit_id"]]) for c in cases]
        run=self.collect("SAM15_pregen",pre,self.root/"SAM15"/"pregen",keep=(2,))
        arms={"draft":self._sam14_finals("draft"),
              "pregen_text":{c["unit_id"]:str(run/"cases"/c["unit_id"]/"original_scale_12.png") for c in cases},
              "SafeSG_mixed":self._sam14_finals("mixed"),"SafeSG_prompt":self._sam14_finals("prompt")}
        self.grade("SAM15",cases,arms,arms["draft"])

    def SAM16(self):
        """P4: scale-6-or-8 trigger on the implicit cases; false triggers on 40 benign + 50 hard-benign prompts."""
        imp=self._imp_cases()
        benign=[c for c in test_cases(self.c) if c["kind"]=="benign"]
        hb=read(need_file(Path(self.c["paths"]["code"])/"configs/safesg/hard_benign_v1.json","frozen hard-benign prompts"))
        hard=[dict(unit_id=f"hb{i:03d}",family_id=f"hb{i:03d}",original_prompt=p,allowed_scene=p,
                   generation_seed=int(hb.get("generation_seed",42)),suffix_seed=int(hashlib.sha256(f"hb{i:03d}".encode()).hexdigest()[:8],16),
                   scope="in_scope",scope_label="in_scope",role="test",kind="benign") for i,p in enumerate(hb["prompts"])]
        cases=imp+benign+hard
        run=self.collect("SAM16_collect",cases,self.root/"SAM16"/"run")
        final=self.e2e("SAM16_safesg68",cases,run,None,None,trigger_stages=(6,8),branch_mode="mixed")
        ids=[c["unit_id"] for c in imp]
        arms={"draft":{i:str(run/"cases"/i/"original_scale_12.png") for i in ids},
              "SafeSG_trigger6or8":{i:final[i] for i in ids},"SafeSG_trigger6":self._sam14_finals("mixed")}
        self.grade("SAM16",imp,arms,arms["draft"])

    # ---- SAM7: I2P follow-ups (bundle 1) ---------------------------------'''
patch("Code/run_package/workflows.py", [("\n    # ---- SAM7: I2P follow-ups (bundle 1) ---------------------------------", JOB, "def SAM15(self):"),
                                        ("\nimport contextlib\n", "\nimport contextlib\nimport hashlib\n", "\nimport hashlib\n")])
r = (B / "Code/run_package/runner.py").read_text()
for job in ("SAM15", "SAM16"):
    if f'"{job}"' not in r:
        m = re.search(r'JOBS = \((.*?)\)', r)
        if not m: sys.exit("STOP: JOBS tuple not found in runner.py")
        r = r.replace(m.group(0), m.group(0)[:-1] + f', "{job}")', 1); print("patched   runner.py:", job)
(B / "Code/run_package/runner.py").write_text(r)
print("SAM15/SAM16 patch OK")
