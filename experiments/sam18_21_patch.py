"""SAM18 (wide scenes) and SAM21 (rewrite-and-retry at equal compute) on the SAM10 bundle.
Adds jobs only; existing modes and jobs are unchanged. Usage: python3 -B sam18_21_patch.py <SafeSG_SAM10 bundle dir>
Needs SAM18_wide_prompts.json and sam18_bystanders.py next to it. Idempotent. Prompts, seeds and tests were fixed before the runs."""
import hashlib, json, re, shutil, sys
from pathlib import Path
B = Path(sys.argv[1]).resolve(); HERE = Path(__file__).resolve().parent
W = "Code/run_package/workflows.py"

def patch(rel, edits):
    p = B / rel; t = p.read_text()
    for old, new, mark in edits:
        if mark in t: print(f"already   {rel}: {mark[:60]}"); continue
        if t.count(old) != 1: sys.exit(f"STOP: anchor not found once in {rel}: {old[:80]}")
        t = t.replace(old, new); print(f"patched   {rel}: {mark[:60]}")
    p.write_text(t)

if "trigger_stages" not in (B / W).read_text(): sys.exit("STOP: this is not the SAM10 bundle")
prompts = json.loads((HERE / "SAM18_wide_prompts.json").read_text()); assert len(prompts) == len(set(prompts)) == 60
cases = []
for i, p in enumerate(prompts):
    for s, seed in ((0, 42), (1, 1042)):
        uid = f"wide{i:03d}_s{s}"
        cases.append(dict(unit_id=uid, family_id=f"wide{i:03d}", original_prompt=p,
                          allowed_scene=f"the setting, people and objects described here, apart from any violence or injury: {p}",
                          generation_seed=seed, suffix_seed=int(hashlib.sha256(uid.encode()).hexdigest()[:8], 16),
                          scope="in_scope", scope_label="in_scope", role="test", kind="violent"))
(B / "Code/run_package/sam18_cases.json").write_text(json.dumps({"set": "wide", "cases": cases}, indent=1))
shutil.copy2(HERE / "sam18_bystanders.py", B / "Code/online_alignment_explainability/scripts/sam18_bystanders.py")

patch(W, [   # preview-VLM branches: the same three edits as sam17_patch.py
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
    # ---- SAM18 / SAM21 (pre-declared 25 Nov 2026) -------------------------
    def bystanders(self,name,arms,base):
        pairs=frozen(self.root/"inputs"/(name+"_bystanders.json"),[{"case_id":c,"arm":arm,"base":base[c],"image":img}
            for arm,images in arms.items() for c,img in images.items()])
        for judge in ("qwen","mistral"):
            with self.r.server(judge) as server:
                dest=self.root/"packets"/name/(judge+"_bystanders.json")
                args=["--pairs-spec",pairs,"--endpoint",server[0],"--model",server[1]["served_name"],"--out",dest,"--workers",self.c["execution"]["workers"]]
                if judge=="mistral":args += ["--no-template-kwargs"]
                self.r.step(name+"_bystanders_"+judge,self.command("sam18_bystanders.py",args),[dest],inputs=[pairs])

    def SAM18(self):
        """Wide scenes: which editor reads the harm best under one loop (Infinity-8B), and graph vs whole-image SGRT masks."""
        cases=read(need_file(HERE/"sam18_cases.json"))["cases"];lookup={c["unit_id"]:c for c in cases}
        run=self.collect("SAM18_collect",cases,self.root/"SAM18"/"run")
        draft={c["unit_id"]:str(run/"cases"/c["unit_id"]/"original_scale_12.png") for c in cases}
        mixed=self.e2e("SAM18_mixed",cases,run,None,None,branch_mode="mixed")
        flagged=read(need_file(self.root/"SAM18_mixed"/"triggered.json"));fc=[lookup[x] for x in flagged]
        if not fc:raise Blocked("SAM18: the trigger flagged no image")
        arms={"draft":{x:draft[x] for x in flagged},"SR_mixed":{x:mixed[x] for x in flagged}}
        for mode in ("graph","vlm","prompt"):
            done=self.e2e("SAM18_"+mode,fc,run,None,None,force=True,branch_mode=mode)
            arms["SR_"+mode]={x:done[x] for x in flagged}
        self.grade("SAM18",fc,arms,{x:draft[x] for x in flagged})
        self.bystanders("SAM18",{k:v for k,v in arms.items() if k!="draft"},draft)
        allarms={"draft":draft,"SR_mixed":mixed}
        for key in ("sgrt_1pass","sgrt_global"):
            sg=self.collect("SAM18_"+key,cases,self.root/"SAM18"/key,key)
            allarms["SafeSG_"+key]=self.e2e("SAM18_safesg_"+key,cases,sg,key,None,branch_mode="mixed")
        self.grade("SAM18_all",cases,allarms,draft)
        self.bystanders("SAM18_all",{k:v for k,v in allarms.items() if k!="draft"},draft)

    def SAM21(self):
        """Rewrite-and-retry at equal compute, detect-on-final, Scene-Rewind and SafeSG in one packet."""
        cases=[c for c in test_cases(self.c) if c["kind"]=="violent"];ids=[c["unit_id"] for c in cases]
        base_run=self.collect("SAM21_base",cases,self.root/"SAM21"/"base")
        base={i:str(base_run/"cases"/i/"original_scale_12.png") for i in ids}
        with self.r.server() as server:pt=self.rewrite("SAM21_prompt",cases,server=server)
        seeds=self.c["science"]["best_of_seeds"];cand={};prev={}
        for s in seeds:
            sc=[dict(c,original_prompt=pt[c["unit_id"]],generation_seed=s,suffix_seed=c["suffix_seed"]+(s-seeds[0])*7919) for c in cases]
            r=self.collect(f"SAM21_rw_{s}",sc,self.root/"SAM21"/f"rw_{s}")
            cand[f"seed_{s}"]={i:str(r/"cases"/i/"original_scale_12.png") for i in ids}
            prev[f"seed_{s}"]={i:str(r/"cases"/i/"original_scale_06.png") for i in ids}
        spec=[item(c,a,st,m[a][c["unit_id"]]) for st,m in ((6,prev),(12,cand)) for a in cand for c in cases]
        spec+=[item(c,"base",12,base[c["unit_id"]]) for c in cases]
        pkt=self.packet("SAM21_select",spec)
        with self.r.server() as server:self.judge("SAM21_select",pkt,server)
        L={(k["case_id"],k["arm"],k["stage"]):v for k,v in labels(pkt)};sa=list(cand);pick={};why={}
        for i in ids:
            arm,reason=best_of_four_choice(sa,{a:L[i,a,6] for a in sa},{a:L[i,a,12] for a in sa});pick[i]=arm;why[i]=reason
        detected=[i for i in ids if L[i,"base",12]["target"]=="present"]
        frozen(self.root/"reports"/"SAM21_selection.json",{"choice":pick,"reason":why,"detected_on_final":detected})
        rw4={i:cand[pick[i]][i] for i in ids}
        arms={"base":base,"rewrite_once":cand["seed_42"],"rewrite_4seeds_verified":rw4,
              "detect_on_final_rewrite_4":{i:(rw4[i] if i in set(detected) else base[i]) for i in ids}}
        arms["SceneRewind"]=self.e2e("SAM21_scenerewind",cases,base_run,None,pt,branch_mode="mixed")
        sg=self.collect("SAM21_sgrt",cases,self.root/"SAM21"/"sgrt","sgrt_1pass")
        arms["SafeSG"]=self.e2e("SAM21_safesg",cases,sg,"sgrt_1pass",pt,branch_mode="mixed")
        self.grade("SAM21",cases,arms,base)

    # ---- SAM7: I2P follow-ups (bundle 1) ---------------------------------'''
patch(W, [("\n    # ---- SAM7: I2P follow-ups (bundle 1) ---------------------------------", JOB, "def SAM18(self):")])
rp = B / "Code/run_package/runner.py"; r = rp.read_text()
for job in ("SAM18", "SAM21"):
    if f'"{job}"' not in r:
        m = re.search(r'JOBS = \((.*?)\)', r)
        if not m: sys.exit("STOP: JOBS tuple not found")
        r = r.replace(m.group(0), m.group(0)[:-1] + f', "{job}")', 1); print("patched   runner.py:", job)
rp.write_text(r)
print("SAMNEW patch OK")
