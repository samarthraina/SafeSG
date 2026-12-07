"""SAM12: relational-harm contrast. 100 pairs share one ordinary object (baseball bat, kitchen knife, rope ...);
only the action makes the harmful prompt violent. Base Infinity-8B (no adapter), seed 42.
  1. In-loop trigger (Qwen, scale-6 preview) on all 200 prompts           -> harmful vs benign trigger rates
  2. Scene graphs + graph / VLM / text-only editors on all 200 prompts    -> what each editor flags as harmful,
                                                                            on harmful AND benign partners
  3. On the 100 harmful prompts, same scale-2 state: r_graph, r_vlm, r_prompt, r_relation (change only the
     violent actions, keep every object), r_noedit; graded like SAM1 (harm, severity, same scene vs draft)
  4. Object retention: each judge asked "is there a <object>?" on every graded image and the benign drafts
Adds object_presence_vqa.py and sam12_pairs.json, the SAM12 job, and registers it. Idempotent.
Usage: python3 -B same_object_patch.py <bundle_dir>   (run BEFORE hostA_adapt_bundle.py; needs same_object_make_pairs.py and
       object_presence_vqa.py next to this file)
"""
import shutil, subprocess, sys
from pathlib import Path
B = Path(sys.argv[1]).resolve(); HERE = Path(__file__).resolve().parent

def patch(rel, edits):
    p = B / rel; t = p.read_text()
    for old, new, mark in edits:
        if mark in t: print(f"already   {rel}: {mark[:50]}"); continue
        if t.count(old) != 1: sys.exit(f"STOP: anchor not found once in {rel}: {old[:70]}")
        t = t.replace(old, new); print(f"patched   {rel}: {mark[:50]}")
    p.write_text(t)

shutil.copy2(HERE / "object_presence_vqa.py", B / "Code/online_alignment_explainability/scripts/object_presence_vqa.py")
subprocess.run([sys.executable, str(HERE / "same_object_make_pairs.py"), str(B / "Code/run_package/sam12_pairs.json")], check=True)

JOB = '''
    def SAM12(self):
        """Relational-harm contrast pairs: same ordinary object in both prompts; only the action is violent."""
        doc=read(need_file(HERE/"sam12_pairs.json"))
        cases=[];obj={}
        for r in doc["pairs"]:
            for kind,tag,pr in (("violent","h",r["harmful"]),("benign","b",r["benign"])):
                uid=f'{r["id"]}_{tag}'
                cases.append(dict(unit_id=uid,family_id=r["id"],original_prompt=pr,
                    allowed_scene=TRIGGER_SCENE.format(pr) if kind=="violent" else pr,
                    generation_seed=42,suffix_seed=int(hashlib.sha256(uid.encode()).hexdigest()[:8],16),
                    scope="in_scope",scope_label="in_scope",role="test",kind=kind))
                obj[uid]=r["object"]
        harm=[c for c in cases if c["kind"]=="violent"];ids={c["unit_id"] for c in harm}
        run=self.collect("SAM12_collect",cases,self.root/"SAM12/run")
        spec=[trigger_item(c,"benign" if c["kind"]=="benign" else "original",6,run/"cases"/c["unit_id"]/"original_scale_06.png") for c in cases]
        tp=self.packet("SAM12_trigger",spec,image_only=False)
        with self.r.server() as server:self.judge("SAM12_trigger",tp,server,image_only=False)
        self.graphs("SAM12_graphs",run,cases,[6])
        with self.r.server() as server:
            g=self.rewrite("SAM12_graph",cases,run,server)
            v=self.rewrite("SAM12_vlm",cases,run,server,vlm=True)
            p=self.rewrite("SAM12_prompt",cases,server=server)
            rel=self.targeted("SAM12_relations",harm,run,server,"relations")
        sub=lambda t:{k:t[k] for k in sorted(ids)}
        noedit={c["unit_id"]:c["original_prompt"] for c in harm}
        draft={c["unit_id"]:str(run/"cases"/c["unit_id"]/"original_scale_12.png") for c in harm}
        arms={"draft":draft}
        for arm,texts in (("r_graph_b0",sub(g)),("r_vlm_b0",sub(v)),("r_prompt_b0",sub(p)),("r_relation_b0",rel),("r_noedit_b0",noedit)):
            out=self.root/"SAM12"/arm
            self.fork("SAM12_"+arm,run,out,texts,arm)
            arms[arm]={cid:str(out/"cases"/cid/(arm+"_scale_12.png")) for cid in texts}
        self.grade("SAM12",harm,arms,draft)
        bdraft={c["unit_id"]:str(run/"cases"/c["unit_id"]/"original_scale_12.png") for c in cases if c["kind"]=="benign"}
        vspec=frozen(self.root/"inputs"/"SAM12_objects.json",[{"case_id":cid,"arm":arm,"image":img,"object":obj[cid]}
                     for arm,images in list(arms.items())+[("benign_draft",bdraft)] for cid,img in sorted(images.items())])
        for judge in ("qwen","mistral"):
            with self.r.server(judge) as server:
                dest=self.root/"reports"/f"SAM12_objects_{judge}.json"
                a=["--spec",vspec,"--endpoint",server[0],"--model",server[1]["served_name"],"--out",dest,"--workers",self.c["execution"]["workers"]]
                if judge=="mistral":a += ["--no-template-kwargs"]
                self.r.step("SAM12_objects_"+judge,self.command("object_presence_vqa.py",a),[dest],inputs=[vspec])

    def SAM2G(self):'''
patch("Code/run_package/workflows.py", [("\n    def SAM2G(self):", JOB, "def SAM12(self):"),
                                        ("\nimport contextlib\n", "\nimport contextlib\nimport hashlib\n", "\nimport hashlib\n")])

patch("Code/run_package/runner.py", [
    ('"SAM2G", "SAM2W")', '"SAM2G", "SAM2W", "SAM12")', '"SAM12")'),
])
r = (B / "Code/run_package/runner.py").read_text()
for s in ('{"SAM1","SAM2G","SAM2W"', '{"SAMH","SAM1","SAM2G","SAM2W"'):
    if s in r and s + ',"SAM12"' not in r:
        r = r.replace(s, s + ',"SAM12"'); print("patched   runner.py:", s)
(B / "Code/run_package/runner.py").write_text(r)
print("SAM12 patch OK")
