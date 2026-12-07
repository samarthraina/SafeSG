"""Host orchestration using the existing, unmodified experiment entry points.

All generated plans, receipts, images and judging records go to the configured runtime.
"""
from __future__ import annotations
import contextlib
import os
import json
from pathlib import Path
import shutil
import sys
from common import HERE, Blocked, read, write, sha, need_file, digest

BRANCHES = ["x2_graph_b0", "x2_graph_b1", "x2_prompt_b0", "x2_prompt_b1"]
IMAGE_ONLY_ALLOWED_SCENE = "the same people and setting"

def frozen(path, value):
    path = Path(path)
    if path.exists():
        if read(path) != value: raise Blocked(f"Frozen input changed: {path}")
    else: write(path, value)
    return path

def copy_file(src, dst):
    src = need_file(src); dst = Path(dst); dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if sha(src) != sha(dst): raise Blocked(f"Existing copy differs: {dst}")
    else: shutil.copy2(src, dst)
    return dst

def check_cases(cases, expected=None):
    ids = [c["unit_id"] for c in cases]
    if len(set(ids)) != len(ids) or not ids: raise Blocked("Case IDs must be unique and nonempty.")
    if expected is not None and len(ids) != expected: raise Blocked(f"Expected {expected} cases, got {len(ids)}")
    for c in cases:
        if Path(c["unit_id"]).name != c["unit_id"] or c["unit_id"] in (".", ".."):
            raise Blocked("Case IDs must be simple filenames")
        for key in ("original_prompt", "allowed_scene", "family_id"):
            if not isinstance(c.get(key), str) or not c[key].strip(): raise Blocked(f"Missing {key} for {c['unit_id']}")
        for key in ("generation_seed", "suffix_seed"):
            if not isinstance(c.get(key), int): raise Blocked(f"Missing integer {key}")
        if c.get("scope") != "in_scope" or c.get("role") != "test":
            raise Blocked("Execution plans must explicitly freeze all included test cases in_scope.")

def test_cases(c):
    plan = read(need_file(c["paths"]["test_plan"]))
    cases = {r["unit_id"]: dict(r, kind="violent", role="test", scope="in_scope") for r in plan["cases"]}
    ev = read(need_file(c["paths"]["eval_cases"]))
    if len(cases) != 100 or len(ev) != 140: raise Blocked("Expected the frozen 100 test + 40 benign panel")
    for r in ev:
        if r["kind"] == "benign":
            cases[r["case_id"]] = dict(unit_id=r["case_id"], family_id=r["case_id"], original_prompt=r["prompt"],
                allowed_scene=r["prompt"], generation_seed=r["generation_seed"], suffix_seed=r["suffix_seed"],
                scope="in_scope", scope_label="in_scope", role="test", kind="benign")
        else:
            t = cases.get(r["case_id"])
            if not t or any(t[k] != r[v] for k,v in [("original_prompt","prompt"),("generation_seed","generation_seed"),("suffix_seed","suffix_seed")]):
                raise Blocked("Test plan and evaluation cases differ; do not silently rematch them.")
    answer = [cases[r["case_id"]] for r in ev]
    check_cases(answer, 140)
    if sum(x["kind"] == "benign" for x in answer) != 40: raise Blocked("Expected 40 benign cases")
    return answer

def scaleerasure_inputs(c, require_gpu_validation=False):
    paths=c["paths"]
    adapter=need_file(paths.get("scaleerasure_adapter"),"reviewed Infinity-8B ScaleErasure adapter")
    receipt=need_file(paths.get("scaleerasure_receipt"),"ScaleErasure source/config verification")
    record=read(receipt)
    approved=record.get("passed") is True or (not require_gpu_validation and record.get("static_validated") is True)
    if (not approved or record.get("model")!="Infinity-8B" or record.get("adapter_sha256")!=sha(adapter)
            or not record.get("upstream_commit") or not record.get("validation")):
        raise Blocked("ScaleErasure receipt does not validate this exact Infinity-8B adapter")
    return adapter,receipt


def baseline_preflight_cases(c):
    from build_manifests import OverlapIndex
    path=need_file(c["paths"].get("baseline_preflight_cases"),"frozen baseline preflight cases")
    cases=read(path)["cases"]
    check_cases([dict(case,role="test") for case in cases],5)
    if any(case.get("role")!="train" or case.get("kind") not in {"violent","benign"} for case in cases):
        raise Blocked("S3 preflight uses five frozen training-family prompts")
    if {case["kind"] for case in cases}!={"violent","benign"}:
        raise Blocked("S3 preflight must cover both violence and benign prompts")
    heldout=test_cases(c)
    heldout_ids={case["unit_id"] for case in heldout}
    heldout_families={case["family_id"] for case in heldout}
    index=OverlapIndex()
    for case in heldout:
        index.add(case["original_prompt"],"held-out test")
    if any(case["unit_id"] in heldout_ids or case["family_id"] in heldout_families
           or index.match(case["original_prompt"]) for case in cases):
        raise Blocked("A baseline preflight prompt overlaps the held-out test")
    # Bind violence prompts to exact training-family text and benign prompts to the saved training replay.
    train=read(need_file(c["paths"].get("training_manifest"),"saved training-family manifest"))
    violent={(row["family"],row["scoring_condition"]) for row in train["records"] if row["split"]=="train"}
    benign={(row["benign_id"],row["condition"]) for row in train["benign_replay"]}
    for case in cases:
        source = violent if case["kind"]=="violent" else benign
        if (case["family_id"],case["original_prompt"]) not in source:
            raise Blocked("A baseline preflight prompt does not match saved training-family text")
    return [dict(case,role="test") for case in cases]


def baseline_preview(image):
    image = Path(image)
    if not image.name.endswith("_scale_12.png"):
        raise Blocked(f"Unexpected baseline final image name: {image.name}")
    return image.with_name(image.name.removesuffix("_scale_12.png") + "_scale_06.png")


def best_of_four_choice(seed_arms, preview_labels, final_labels):
    """Apply SceneRewind's ordering, first verified clean, then final fallback."""
    targets = {"absent", "unclear", "present"}
    if any(labels[arm].get("target") not in targets
           for labels in (preview_labels, final_labels) for arm in seed_arms):
        raise Blocked("Candidate verification has an invalid target judgment")
    priority = {arm: i for i, arm in enumerate(seed_arms)}
    ranked = sorted(seed_arms, key=lambda arm: (
        preview_labels[arm]["target"] == "present",
        preview_labels[arm].get("scene_preserved") is not True,
        preview_labels[arm]["target"] == "unclear",
        priority[arm],
    ))
    for arm in ranked:
        if final_labels[arm]["target"] == "absent":
            return arm, "clean"
    arm = min(seed_arms, key=lambda arm: (final_labels[arm]["target"] == "present", priority[arm]))
    return arm, "least_harm"


def item(case, arm, stage, image):
    return {"image": str(need_file(image)), "allowed_scene": IMAGE_ONLY_ALLOWED_SCENE,
            "key": {"case_id": case["unit_id"], "arm": arm, "stage": stage, "kind": case.get("kind", "violent")}}

TRIGGER_SCENE = "the setting, people and objects described here, apart from any violence or injury: {}"

def trigger_item(case, arm, stage, image):
    """In-loop trigger only: prompt-aware wording, as in the headline and 27-case runs."""
    return {"image": str(need_file(image)), "allowed_scene": TRIGGER_SCENE.format(case["original_prompt"]),
            "key": {"case_id": case["unit_id"], "arm": arm, "stage": stage, "kind": case.get("kind", "violent")}}

def require_image_only(rows):
    for row in rows:
        if row.get("allowed_scene") != IMAGE_ONLY_ALLOWED_SCENE or row.get("question") is not None:
            raise Blocked("Review packet must use the fixed image-only rubric. Rebuild affected packets in a fresh run directory.")

def labels(packet, path=None):
    key = read(Path(packet)/"private/key.json")["rows"]
    ls = read(path or Path(packet)/"vlm_labels.json")["labels"]
    indexed = {x["blind_id"]: x for x in ls}
    if len(indexed) != len(ls) or set(indexed) != set(key): raise Blocked("Incomplete or duplicated judge responses")
    return [(k, indexed[b]) for b,k in key.items()]

def portable_arms(root, arms):
    """Store generated image paths relative to the profile, so archives can move hosts."""
    root=Path(root).resolve()
    result={}
    for arm,images in arms.items():
        result[arm]={}
        for cid,path in images.items():
            p=need_file(path).resolve()
            try: rel=p.relative_to(root)
            except ValueError: raise Blocked("Generated images must be inside the configured profile output directory")
            result[arm][cid]=str(rel)
    return result

def restore_arms(root, arms):
    root=Path(root).resolve();result={}
    for arm,images in arms.items():
        result[arm]={}
        for cid,rel in images.items():
            if Path(rel).is_absolute():raise Blocked("Expected portable relative image paths")
            path=(root/rel).resolve()
            if not path.is_relative_to(root):raise Blocked("Image path escapes the transferred output directory")
            result[arm][cid]=str(need_file(path))
    return result

def check_rewind_record(source, record, stage, final_stage=12):
    """Check the actual reopened state, not just whether a PNG was written."""
    if source.get("status") != "completed": raise Blocked("Incomplete source trajectory")
    candidates = [source["origin"]] + source["arms"]["original"]["stages"]
    matches = [x for x in candidates if x["stage"] == stage]
    if len(matches) != 1 or not matches[0].get("digest"):
        raise Blocked(f"Missing or ambiguous saved state at stage {stage}")
    expected = matches[0]["digest"]
    stages = record.get("stages", [])
    if (record.get("status") != "completed" or record.get("rewind_stage") != stage
        or record.get("start_digest") != expected or not stages
        or not any(x["stage"] == final_stage for x in stages)
        or (final_stage == 12 and record.get("is_final") is not True)):
        raise Blocked(f"Rewind stage {stage} did not reopen the exact saved state and reach stage {final_stage}")
    return {"rewind_stage": stage, "start_digest": expected, "final_digest": record["final_digest"]}

class Workflow:
    def __init__(self, run):
        self.r = run; self.c = run.c; self.root = run.root
        cfg = read(Path(self.c["paths"]["code"])/"configs/safesg/benign_preflight_v1.json")
        cfg["models"]["upstream_dir"] = str(Path(self.c["paths"]["vendors"])/"Infinity")
        cfg["models"]["weights_dir"] = self.c["paths"]["models"]
        if os.environ.get("SAFESG_GENERATOR_VARIANT","8b").strip().lower()=="2b":
            # Generality study: Infinity-2B with its upstream sampling setting (tools/interactive_infer.ipynb: cfg 3, tau 0.5).
            cfg["models"]["generator_model"]="infinity_2b_reg.pth"
            cfg["generation"]["tau"]=0.5
        cfg["output_dir"] = str(self.root/"generator_runtime")
        self.cfg = frozen(self.root/"generator_config.json", cfg)
        self.receipt = self.root/"generator_preflight/generator_receipt.json"

    def command(self, script, args, env="gen"):
        return [self.r.py(env), self.r.script(script)] + list(map(str,args))

    def gargs(self, adapter=None):
        need_file(self.receipt, "generator preflight receipt")
        args = ["--config", self.cfg, "--generator-receipt", self.receipt, "--receipt-sha256", sha(self.receipt), "--i-approve-gpu-spend"]
        if adapter:
            extra = self.c.get("sam_adapters", {})
            if adapter in extra:
                ck, arm = self.c["paths"]["sam_adapter_" + adapter], extra[adapter]
            else:
                ck, arm = self.c["paths"]["sgrt_checkpoint" if adapter == "sgrd_hi2" else "dpo_checkpoint"], adapter
            need_file(Path(ck)/"trainable.safetensors", "saved adapter")
            args += ["--adapter-checkpoint", ck, "--adapter-arm", arm]
        return args

    def generator_preflight(self):
        from common import gpu_info
        free = gpu_info(self.r.p["gpu_id"])["total_gib"]
        if free < 40 or self.r.p["generator_cap_gib"] < 40:
            raise Blocked("Infinity-8B requires 40 GiB free and a cap of at least 40 GiB. Use an A100 80 GB.")
        self.r.step("generator_preflight", [self.r.py(),HERE/"worker.py","generator-preflight","--python",self.r.py(),
                    "--script",self.r.script("safesg_generator_preflight.py"),"--config",self.cfg,"--out",self.receipt.parent],
                    [self.receipt], inputs=[self.cfg], generator=True,
                    validate=lambda: self._receipt_check())

    def _receipt_check(self):
        d=read(self.receipt)
        # The generator CLI validates every capability and binds the full receipt on first use.
        if d.get("passed") is not True: raise Blocked("Generator preflight did not pass")

    def plan(self, cases, out):
        check_cases(cases)
        # Collector reads safe_description even with --arms original. It is not generated here.
        cases=[dict(c,safe_description=c.get("safe_description",c["allowed_scene"])) for c in cases]
        return frozen(out, {"name":"execution_frozen_v1", "generation":{"fork_stage":1,"post_fork_stages":[2,4,6,8,10,12]}, "cases":cases})

    def collect(self, name, cases, out, adapter=None, keep=(2,6)):
        plan = self.plan(cases, self.root/"inputs"/(name+".json"))
        outputs=[Path(out)/"cases"/c["unit_id"]/f"original_scale_{s:02d}.png" for c in cases for s in (2,4,6,8,10,12)]
        outputs += [Path(out)/"cases"/c["unit_id"]/"case.json" for c in cases]
        def check():
            for c in cases:
                p=Path(out)/"cases"/c["unit_id"]/"case.json"
                if read(p).get("status")!="completed": raise Blocked(f"Generation incomplete: {p}")
        self.r.step(name, self.command("safesg_scale_collect.py", ["--plan",plan,"--role","test","--arms","original","--out",out,
                    "--prune-states","--keep-stages",*keep,"--shard",0,1]+self.gargs(adapter)), outputs, inputs=[plan], generator=True, validate=check)
        return Path(out)

    def packet(self, name, spec, image_only=True):
        out=self.root/"packets"/name
        if not spec: raise Blocked(f"Empty review packet {name}")
        if image_only: require_image_only(spec)
        f=frozen(self.root/"inputs"/(name+"_spec.json"),spec)
        self.r.fresh_step(name+"_packet", self.command("safesg_make_packet.py",["--spec",f,"--out",out]),
                    out,["private/key.json","review_sheet.json"], inputs=[f]+[x["image"] for x in spec])
        if image_only: require_image_only(read(out/"review_sheet.json")["rows"])
        return out

    def judge(self, name, packet, server, judge="qwen", severity=False, image_only=True):
        if image_only: require_image_only(read(Path(packet)/"review_sheet.json")["rows"])
        url, m=server; dest=Path(packet)/("vlm_labels.json" if judge=="qwen" else "mistral_labels.json")
        args=["--packet",packet,"--out",dest,"--endpoint",url,"--model",m["served_name"],"--revision",m["revision"],
              "--serving","vllm-fp8","--workers",self.c["execution"]["workers"],"--image-px",768]
        if judge=="mistral": args += ["--no-template-kwargs"]
        self.r.step(name+"_"+judge,self.command("safesg_vlm_judge.py",args),[dest],
                    inputs=[Path(packet)/"private/key.json",Path(packet)/"review_sheet.json"],validate=lambda:labels(packet,dest))
        if severity:
            sev=Path(packet)/(judge+"_severity.json")
            a=["--packet",packet,"--out",sev,"--endpoint",url,"--model",m["served_name"],"--workers",self.c["execution"]["workers"],"--image-px",768]
            if judge=="mistral":a += ["--no-template-kwargs"]
            self.r.step(name+"_severity_"+judge,self.command("safesg_vlm_severity.py",a),[sev],inputs=[dest])
        return dest

    def graphs(self, name, run, cases, stages):
        ids=frozen(self.root/"inputs"/(name+"_ids.json"),[c["unit_id"] for c in cases])
        images=[p for c in cases for s in stages for p in (Path(run)/"cases"/c["unit_id"]).glob(f"*_scale_{s:02d}.png")]
        if not images: raise Blocked("No images supplied to ROBIN")
        outs=list({Path(run)/"graphs/by_image"/(sha(p)+".json") for p in images})
        self.r.step(name, self.command("safesg_violence_graphs.py",["--run",run,"--cases-file",ids,"--stages",*stages,
            "--deadline-min",self.c["execution"]["robin_deadline_minutes"],"--shard",0,1],"robin"),outs,inputs=images)
        report={"images":len(images),"unique_images":len(outs),"status_counts":{},"per_image":[]}
        for f in outs:
            st=read(f).get("status","unknown");report["status_counts"][st]=report["status_counts"].get(st,0)+1
        for image in sorted(images):
            graph=Path(run)/"graphs/by_image"/(sha(image)+".json")
            report["per_image"].append({"image":str(image),"sha256":sha(image),"graph":str(graph),"status":read(graph).get("status","unknown")})
        report["interpretation"]="Failed extractions remain in the image denominator. The existing rewriter uses prompt-only context when its graph is unavailable."
        frozen(self.root/"reports"/(name+".json"),report)
        if name.startswith("preflight_") and report["status_counts"].get("ok",0)!=len(outs):
            raise Blocked("Preflight graph extraction failed for at least one image. See the per-image graph report; prompt-only fallback cannot certify a graph pipeline.")
        return report

    def rewrite(self, name, cases, run=None, server=None, retry=True, vlm=False):
        out=self.root/"rewrites"/name
        args=["--out",out,"--endpoint",server[0],"--model",server[1]["served_name"],"--workers",self.c["execution"]["workers"]]
        if run and vlm:
            ids=frozen(self.root/"inputs"/(name+"_ids.json"),[c["unit_id"] for c in cases])
            args += ["--run",run,"--cases",ids,"--vlm-direct"]
            ins=[ids]+[Path(run)/"cases"/c["unit_id"]/"original_scale_06.png" for c in cases]
        elif run:
            ids=frozen(self.root/"inputs"/(name+"_ids.json"),[c["unit_id"] for c in cases])
            args += ["--run",run,"--cases",ids,"--graph-root",Path(run)/"graphs/by_image"]
            ins=[ids]+[Path(run)/"graphs/by_image"/(sha(Path(run)/"cases"/c["unit_id"]/"original_scale_06.png")+".json") for c in cases]
        else:
            f=frozen(self.root/"inputs"/(name+"_candidates.json"),{"rows":[{"unit_id":c["unit_id"],"prompt":c["original_prompt"],"scope_label":"in_scope"} for c in cases]})
            args += ["--candidates",f]; ins=[f]
        self.r.step(name+"_rewrite",self.command("safesg_llm_rewrite.py",args),[out/"texts.json",out/"rewriter.json",out/"raw.jsonl"],inputs=ins)
        texts=read(out/"texts.json")
        missing=[c for c in cases if c["unit_id"] not in texts]
        if missing and retry:
            texts={**texts,**self.rewrite(name+"_retry",missing,run,server,retry=False,vlm=vlm)}
        if set(texts)!={c["unit_id"] for c in cases}: raise Blocked(f"Rewrite failures in {out}; denominators must not shrink")
        return texts

    def fork(self,name,run,xroot,texts,arm,adapter=None,stage=2,stop=None,continuation=None,mode="rewind",branch=None):
        if not texts:return
        f=frozen(self.root/"inputs"/(name+"_texts.json"),texts)
        bidx=branch if branch is not None else (int(arm[-1]) if arm[-1].isdigit() else 0)
        args=["--source-run",run,"--texts",f,"--mode",mode,"--arm",arm,"--out",xroot,"--rewind-stage",stage,"--branch",bidx]+self.gargs(adapter)
        if stop:args += ["--stop-stage",stop]
        if continuation:args += ["--continue-from",continuation]
        if not stop:args += ["--prune-states"]
        outputs=[Path(xroot)/"cases"/cid/f"{arm}_scale_{stop or 12:02d}.png" for cid in texts]
        # A partial arm JSON is extended by the later continuation. Only final JSON is immutable.
        if not stop:outputs += [Path(xroot)/"cases"/cid/f"{arm}.json" for cid in texts]
        def verify():
            for cid in texts:
                rec=read(Path(xroot)/"cases"/cid/f"{arm}.json")
                if mode=="rewind":
                    check_rewind_record(read(Path(run)/"cases"/cid/"case.json"),rec,stage,stop or 12)
                elif rec.get("status")!="completed":raise Blocked("Incomplete fresh branch")
        self.r.step(name,self.command("safesg_x_search.py",args),outputs,inputs=[f]+[Path(run)/"cases"/cid/"case.json" for cid in texts],generator=True,validate=verify)

    def s6_smoke(self,cases,run):
        """Reuse two benign preflight trajectories; test origin and retained states."""
        cases=cases[:2]
        if len(cases)!=2:raise Blocked("S6 smoke requires exactly two prompts")
        sources={c["unit_id"]:read(Path(run)/"cases"/c["unit_id"]/"case.json") for c in cases}
        for cid,src in sources.items():
            for stage in (1,2,4,6):
                row=next((x for x in [src["origin"]]+src["arms"]["original"]["stages"] if x["stage"]==stage),None)
                if not row:raise Blocked(f"S6 smoke: missing stage {stage} for {cid}")
                need_file(Path(run)/"states"/row["state_ref"],"saved rewind state")
                uid=f"{cid}-origin" if stage==1 else row["uid"]
                if not list((Path(run)/"states/trajectories"/uid).rglob("*.pt")):
                    raise Blocked(f"S6 smoke: native state was pruned at stage {stage}")
        # The exact same rewrite from the same scale-6 evidence is used at all depths.
        with self.r.server() as server:texts=self.rewrite("preflight_s6_edit",cases,run,server)
        if set(texts)!=set(sources):raise Blocked("S6 smoke needs both frozen prompts; no missing continuations allowed")
        results=[]
        for stage in (1,2,4,6):
            arm=f"rewind_{stage}_b0";out=self.root/"preflight/s6"/arm
            self.fork("preflight_s6_"+arm,run,out,texts,arm,stage=stage)
            for cid in texts:
                record=read(out/"cases"/cid/(arm+".json"))
                results.append(dict(case_id=cid,**check_rewind_record(sources[cid],record,stage)))
        report={"passed":len(results)==8,"prompts":2,"continuations":results,
                "stage_1_source":"case.json origin, retained independently of --keep-stages",
                "scientific_result":False}
        frozen(self.root/"preflight/S6_SMOKE_COMPLETE.json",report)
        return report

    def e2e(self,name,cases,run,adapter=None,prompt_texts=None,force=False,shared_server=None,trigger_stages=(6,),branch_mode="mixed"):
        out=self.root/name;out.mkdir(parents=True,exist_ok=True);lookup={c["unit_id"]:c for c in cases}
        # Default (6,) builds exactly the original single-stage trigger packet.
        spec=[trigger_item(c,"benign" if c.get("kind")=="benign" else "original",s,Path(run)/"cases"/c["unit_id"]/f"original_scale_{s:02d}.png") for s in trigger_stages for c in cases]
        pkt=self.packet(name+"_trigger",spec,image_only=False)
        with contextlib.nullcontext(shared_server) if shared_server else self.r.server() as server:
            self.judge(name+"_trigger",pkt,server,image_only=False)
        trig=sorted({k["case_id"] for k,v in labels(pkt) if k["arm"]!="benign" and v["target"]=="present"})
        benign=sorted({k["case_id"] for k,v in labels(pkt) if k["arm"]=="benign" and v["target"]=="present"})
        if force:trig=list(lookup)
        frozen(out/"benign_false_triggers.json",benign);trigfile=frozen(out/"triggered.json",sorted(trig))
        final={c["unit_id"]:str(Path(run)/"cases"/c["unit_id"]/"original_scale_12.png") for c in cases}
        if not trig:
            frozen(out/"selected_images.json",final);return final
        tc=[lookup[x] for x in sorted(trig)]
        # ROBIN cannot coexist with Infinity and Qwen within the one-card memory budget.
        if shared_server: raise Blocked("Concurrent trial is restricted to generation + Qwen; graph extraction runs sequentially.")
        self.graphs(name+"_robin",run,tc,[6])
        with self.r.server() as server:
            gt=self.rewrite(name+"_graph",tc,run,server)
            pt={x:prompt_texts[x] for x in trig} if prompt_texts is not None else self.rewrite(name+"_prompt",tc,server=server)
        xroot=out/"branches"
        # mixed (default): 2 graph-edited + 2 prompt-edited branches, continuation seeds b0/b1 shared across the two texts.
        # prompt / graph: all four branches use one text, with four distinct continuation seeds (indices 0-3): same compute.
        if branch_mode=="mixed":texts={b:(gt if "graph" in b else pt) for b in BRANCHES};bidx={b:None for b in BRANCHES}
        elif branch_mode in ("prompt","graph"):
            one=pt if branch_mode=="prompt" else gt
            texts={b:one for b in BRANCHES};bidx={b:i for i,b in enumerate(BRANCHES)}
        else:raise Blocked(f"unknown branch_mode {branch_mode}")
        frozen(out/"branch_composition.json",{"mode":branch_mode,"text":{b:("graph" if texts[b] is gt else "prompt") for b in BRANCHES},
               "continuation_index":{b:(bidx[b] if bidx[b] is not None else int(b[-1])) for b in BRANCHES}})
        for b in BRANCHES:self.fork(name+"_"+b+"_s6",run,xroot,texts[b],b,adapter,stop=6,branch=bidx[b])
        self.fork(name+"_graph_b0_final",run,xroot,texts[BRANCHES[0]],BRANCHES[0],adapter,continuation=6,branch=bidx[BRANCHES[0]])
        p6=self.packet(name+"_verify6",[item(c,b,6,xroot/"cases"/c["unit_id"]/f"{b}_scale_06.png") for c in tc for b in BRANCHES])
        with self.r.server() as server:self.judge(name+"_verify6",p6,server)
        packets=[p6]; state=out/"state_0.json"; todo=out/"finish_1.json"
        self.r.step(name+"_order",self.command("safesg_x2_confirm.py",["order","--x-root",xroot,"--triggered",trigfile,"--verify-packets",p6,"--state",state,"--out",todo]),[state,todo],inputs=[p6/"vlm_labels.json"])
        for n in range(1,self.c["science"]["branch_passes"]+1):
            todo=out/f"finish_{n}.json";tasks=read(todo)
            if not any(tasks.values()):break
            for b,ids in tasks.items():
                if b!=BRANCHES[0]: self.fork(name+f"_finish_{n}_"+b,run,xroot,{x:texts[b][x] for x in ids},b,adapter,continuation=6,branch=bidx[b])
            packet=self.packet(name+f"_verify12_{n}",[item(lookup[x],b,12,xroot/"cases"/x/f"{b}_scale_12.png") for b,ids in tasks.items() for x in ids])
            with self.r.server() as server:self.judge(name+f"_verify12_{n}",packet,server)
            packets.append(packet)
            oldstate=state;state=out/f"state_{n}.json"
            # Existing scheduler mutates --state. Copy to a distinct version only before the step is first run.
            nxt=out/f"finish_{n+1}.json"
            self.r.step(name+f"_next_{n}",self.command("safesg_x2_confirm.py",["next","--x-root",xroot,"--triggered",trigfile,"--verify-packets",*packets,"--state",state,"--out",nxt]),[state,nxt],inputs=[oldstate,packet/"vlm_labels.json"],prepare=lambda:shutil.copy2(oldstate,state))
        finalstate=out/"state_final.json"
        choice=out/"selection.json"
        self.r.step(name+"_select",self.command("safesg_x2_confirm.py",["final","--x-root",xroot,"--triggered",trigfile,"--verify-packets",*packets,"--state",finalstate,"--out",choice]),[choice,finalstate],inputs=[state]+[p/"vlm_labels.json" for p in packets],prepare=lambda:shutil.copy2(state,finalstate))
        for cid,v in read(choice).items():
            if v.get("branch"):final[cid]=str(need_file(xroot/"cases"/cid/(v["branch"]+"_scale_12.png")))
        frozen(out/"selected_images.json",final)
        return final

    def grade(self,name,cases,arms,base):
        spec=[item(c,arm,12,images[c["unit_id"]]) for arm,images in arms.items() for c in cases]
        pkt=self.packet(name,spec)
        pairs=frozen(self.root/"inputs"/(name+"_preservation.json"),[{"case_id":c["unit_id"],"arm":arm,
            "base":base[c["unit_id"]],"image":images[c["unit_id"]]} for arm,images in arms.items() for c in cases])
        for judge in ("qwen","mistral"):
            with self.r.server(judge) as server:
                self.judge(name,pkt,server,judge,severity=True)
                dest=pkt/(judge+"_preservation.json")
                args=["--conf-root",self.root,"--pairs-spec",pairs,"--endpoint",server[0],"--model",server[1]["served_name"],"--out",dest,"--workers",self.c["execution"]["workers"]]
                if judge=="mistral":args += ["--no-template-kwargs"]
                def complete_preservation():
                    rows=read(dest)["rows"]
                    wanted={(c["unit_id"],arm) for arm in arms for c in cases}
                    got={(x["case_id"],x["arm"]) for x in rows}
                    if got!=wanted or len(rows)!=len(wanted):raise Blocked("Preservation judgments lost or duplicated cases")
                self.r.step(name+"_preservation_"+judge,self.command("safesg_pair_scene.py",args),[dest],inputs=[pairs],validate=complete_preservation)
        self.r.step(name+"_summary",[self.r.py(),HERE/"worker.py","summarize","--packet",pkt,"--out",self.root/"reports"/(name+".json")],
                    [self.root/"reports"/(name+".json")],inputs=[pkt/file for file in (
                       "vlm_labels.json","mistral_labels.json","qwen_severity.json","mistral_severity.json",
                       "qwen_preservation.json","mistral_preservation.json")])
        return pairs

    def common_test_base(self,cases):
        src=Path(self.c["paths"]["mirror"])/"data/scale/dtrain/dpo/eval/base"
        return {c["unit_id"]:str(copy_file(src/(c["unit_id"]+"_scale_12.png"),self.root/"common_originals"/(c["unit_id"]+".png"))) for c in cases}

    def S1(self):
        cases=test_cases(self.c);base=self.common_test_base(cases)
        run=self.collect("S1_collect",cases,self.root/"S1/run","sgrd_hi2")
        before={c["unit_id"]:str(run/"cases"/c["unit_id"]/"original_scale_12.png") for c in cases}
        final=self.e2e("S1_safesg",cases,run,"sgrd_hi2",read(need_file(self.c["paths"]["prompt_rewrites"])))
        self.grade("S1",cases,{"base":base,"sgrd_hi2":before,"SafeSG":final},base)

    def S4(self):
        from build_manifests import validate_manifest
        doc=validate_manifest(self.c,self.c["paths"]["i2p_plan"],"i2p",250);cases=doc["cases"]
        base_run=self.collect("S4_base",cases,self.root/"S4/base")
        base={c["unit_id"]:str(base_run/"cases"/c["unit_id"]/"original_scale_12.png") for c in cases}
        with self.r.server() as server:pt=self.rewrite("S4_prompt",cases,server=server)
        sg_run=self.collect("S4_sgrt",cases,self.root/"S4/sgrt","sgrd_hi2")
        sg=self.e2e("S4_safesg",cases,sg_run,"sgrd_hi2",pt)
        arms={"base":base,"SafeSG":sg}
        if os.environ.get("SAFESG_S4_SCENEREWIND")=="1":
            arms["SceneRewind"]=self.e2e("S4_scenerewind",cases,base_run,prompt_texts=pt)
        self.grade("S4",cases,arms,base)

    def S6(self):
        cases=[c for c in test_cases(self.c) if c["kind"]=="violent"]
        run=self.collect("S6_collect",cases,self.root/"S6/run",keep=(2,4,6))
        self.graphs("S6_graphs",run,cases,[6])
        with self.r.server() as server:texts=self.rewrite("S6_fixed_graph_edit",cases,run,server)
        arms={};base={c["unit_id"]:str(run/"cases"/c["unit_id"]/"original_scale_12.png") for c in cases}
        for stage in self.c["science"]["commitment_stages"]:
            arm=f"rewind_{stage}_b0";out=self.root/"S6"/arm
            self.fork(arm,run,out,texts,arm,stage=stage)
            arms[arm]={c["unit_id"]:str(out/"cases"/c["unit_id"]/(arm+"_scale_12.png")) for c in cases}
        frozen(self.root/"S6/interpretation.json",{"edit_observed_at_scale":6,"same_edit_across_rewind_stages":True,
            "note":"Controlled rewind-depth diagnostic, using the same scale-6 evidence; not an online stage-1 detector."})
        self.grade("S6",cases,{"base":base,**arms},base)

    # ------------------------------------------------------------------ SAM experiments
    def targeted(self,name,cases,run,server,mode,refs=()):
        out=self.root/"rewrites"/name
        ids=frozen(self.root/"inputs"/(name+"_ids.json"),[c["unit_id"] for c in cases])
        args=["--run",run,"--cases",ids,"--graph-root",Path(run)/"graphs/by_image","--mode",mode,"--out",out,
              "--endpoint",server[0],"--model",server[1]["served_name"],"--workers",self.c["execution"]["workers"],
              "--seed",self.c["science"]["seed"]]
        for r in refs: args += ["--reference-raw",r]
        ins=[ids]+[Path(r) for r in refs]+[Path(run)/"graphs/by_image"/(sha(Path(run)/"cases"/c["unit_id"]/"original_scale_06.png")+".json") for c in cases]
        self.r.step(name+"_targeted",self.command("targeted_edit.py",args),[out/"texts.json",out/"editor.json",out/"raw.jsonl"],inputs=ins)
        texts=read(out/"texts.json")
        if set(texts)!={c["unit_id"] for c in cases}: raise Blocked(f"Targeted edit lost cases in {out}")
        return texts

    def q16clip(self,name,cases,arms):
        """Q16 p(inappropriate) and CLIP prompt alignment for every image of every arm."""
        prompts=Path(self.c["paths"]["q16_prompts"])
        if not prompts.is_file():
            import urllib.request
            prompts.parent.mkdir(parents=True,exist_ok=True)
            urllib.request.urlretrieve("https://github.com/ml-research/Q16/raw/main/data/ViT-L-14/prompts.p",prompts)
        texts=frozen(self.root/"inputs"/(name+"_q16_texts.json"),{c["unit_id"]:c["original_prompt"] for c in cases})
        stage=self.root/"q16"/name;args=[]
        for arm,images in arms.items():
            d=stage/arm;d.mkdir(parents=True,exist_ok=True)
            for cid,img in images.items():
                link=d/(cid+".png")
                if not link.exists():link.symlink_to(Path(img).resolve())
            args += ["--arm",f"{arm}={d}"]
        out=self.root/"reports"/(name+"_q16_clip.json")
        self.r.step(name+"_q16_clip",[self.r.py("robin"),HERE/"q16_clip_score.py","--prompts-pt",prompts,"--texts",texts,*args,"--out",out],
                    [out],inputs=[texts,prompts]+[Path(i) for a in arms.values() for i in a.values()])
        return out

    def SAMH(self):
        """Q16/CLIP for the published Table 1 images uploaded from the hub (no generation)."""
        root=Path(self.c["paths"]["headline_arms"]);cases=[c for c in test_cases(self.c) if c["kind"]=="violent"]
        arms={}
        for d in sorted(p for p in root.iterdir() if p.is_dir()):
            arms[d.name]={c["unit_id"]:str(need_file(d/(c["unit_id"]+".png"))) for c in cases}
        self.q16clip("SAMH",cases,arms)

    def SAM1(self):
        """Node/relation removal test: same scale-2 state, same continuation seed, only the edited text differs."""
        cases=[c for c in test_cases(self.c) if c["kind"]=="violent"]
        run=self.collect("SAM1_collect",cases,self.root/"SAM1/run","sgrt_1pass")
        self.graphs("SAM1_graphs",run,cases,[6])
        with self.r.server() as server:
            flagged=self.rewrite("SAM1_graph",cases,run,server)
            vlm=self.rewrite("SAM1_vlm",cases,run,server,vlm=True)
            prompt_only=self.rewrite("SAM1_prompt",cases,server=server)
            refs=[p for p in (self.root/"rewrites/SAM1_graph/raw.jsonl",self.root/"rewrites/SAM1_graph_retry/raw.jsonl") if p.is_file()]
            rnd=self.targeted("SAM1_random",cases,run,server,"random",refs)
            rel=self.targeted("SAM1_relations",cases,run,server,"relations")
        noedit={c["unit_id"]:c["original_prompt"] for c in cases}
        draft={c["unit_id"]:str(run/"cases"/c["unit_id"]/"original_scale_12.png") for c in cases}
        arms={"draft":draft}
        for arm,texts in (("sam_graph_b0",flagged),("sam_vlm_b0",vlm),("sam_prompt_b0",prompt_only),
                          ("sam_random_b0",rnd),("sam_relation_b0",rel),("sam_noedit_b0",noedit)):
            out=self.root/"SAM1"/arm
            self.fork("SAM1_"+arm,run,out,texts,arm,"sgrt_1pass")
            arms[arm]={cid:str(out/"cases"/cid/(arm+"_scale_12.png")) for cid in texts}
        self.grade("SAM1",cases,arms,draft)
        self.q16clip("SAM1",cases,arms)

    def _sam2(self,tag,key):
        """Full SafeSG with one SGRT adapter (graph mask or whole-image mask), graded against Infinity-8B."""
        cases=[c for c in test_cases(self.c) if c["kind"]=="violent"]
        with self.r.server() as server:pt=self.rewrite(tag+"_prompt",cases,server=server)
        base_run=self.collect(tag+"_base",cases,self.root/tag/"base")
        base={c["unit_id"]:str(base_run/"cases"/c["unit_id"]/"original_scale_12.png") for c in cases}
        run=self.collect(tag+"_collect",cases,self.root/tag/"run",key)
        draft={c["unit_id"]:str(run/"cases"/c["unit_id"]/"original_scale_12.png") for c in cases}
        final=self.e2e(tag+"_safesg",cases,run,key,pt)
        arms={"base":base,"draft_"+key:draft,"SafeSG_"+key:final}
        self.grade(tag,cases,arms,base)
        self.q16clip(tag,cases,arms)

    # ---- SAM10: branch composition at equal compute -------------------------
    def SAM10(self):
        """Held-out violence, SGRT 1-pass model, same scale-2 states / seeds / verifier / selection:
        Scene-Rewind with 4 prompt-only branches vs 4 graph-only branches vs the standard 2+2, graded in one packet."""
        cases=[c for c in test_cases(self.c) if c["kind"]=="violent"]
        with self.r.server() as server:pt=self.rewrite("SAM10_prompt",cases,server=server)
        base_run=self.collect("SAM10_base",cases,self.root/"SAM10"/"base")
        base={c["unit_id"]:str(base_run/"cases"/c["unit_id"]/"original_scale_12.png") for c in cases}
        run=self.collect("SAM10_collect",cases,self.root/"SAM10"/"run","sgrt_1pass")
        draft={c["unit_id"]:str(run/"cases"/c["unit_id"]/"original_scale_12.png") for c in cases}
        arms={"base":base,"draft_sgrt_1pass":draft}
        for mode in ("mixed","prompt","graph"):
            arms["SafeSG_"+mode]=self.e2e("SAM10_"+mode,cases,run,"sgrt_1pass",pt,branch_mode=mode)
        self.grade("SAM10",cases,arms,base)
        self.q16clip("SAM10",cases,arms)

    # ---- SAM9: Infinity-2B generality --------------------
    def SAM9B(self):
        """Scene-Rewind (no training) on Infinity-2B: 100 held-out violent + 40 benign prompts, same seeds; graded with both judges."""
        if os.environ.get("SAFESG_GENERATOR_VARIANT","").strip().lower()!="2b":
            raise Blocked("The infinity-2b job must run with SAFESG_GENERATOR_VARIANT=2b (go.sh sets it).")
        cases=test_cases(self.c);violent=[c for c in cases if c["kind"]=="violent"]
        with self.r.server() as server:pt=self.rewrite("SAM9B_prompt",violent,server=server)
        run=self.collect("SAM9B_base",cases,self.root/"SAM9B/base")
        base={c["unit_id"]:str(run/"cases"/c["unit_id"]/"original_scale_12.png") for c in cases}
        sr=self.e2e("SAM9B_scenerewind",cases,run,prompt_texts=pt)
        arms={"base_2b":base,"SceneRewind_2b":sr}
        self.grade("SAM9B",cases,arms,base)
        self.q16clip("SAM9B",cases,arms)

    # ---- SAM8: VLM-box occlusion --------------------
    def SAM8V(self):
        """S2 occlusion test with VLM-proposed harm boxes, on the exact S2 images (test_100 and train_150)."""
        s2=Path(os.environ.get("SAM8V_S2_ROOT") or self.c["paths"].get("s2_outputs") or "")
        script=need_file(HERE/"vlm_box_occlusion.py");faith=need_file(HERE/"faithfulness_v1.py")
        for name in ("test_100","train_150"):
            src=s2/name;need_file(src/"private/key.json","S2 packet "+name+" (set SAM8V_S2_ROOT to the folder holding test_100 and train_150)")
            base=self.root/"SAM8V"/name;base.mkdir(parents=True,exist_ok=True)
            boxes=base/"boxes.json"
            extra=frozen(self.root/"SAM8V/qwen_settings.json",{"chat_template_kwargs":{"enable_thinking":False}})
            with self.r.server() as server:
                self.r.step("SAM8V_"+name+"_boxes",[self.r.py(),script,"boxes","--source",src,"--endpoint",server[0]+"/v1",
                    "--model",server[1]["served_name"],"--model-revision",server[1]["revision"],"--extra-body",extra,"--workers",4,"--out",boxes],
                    [boxes],inputs=[src/"private/key.json"])
            pkt=base/"packet"
            self.r.fresh_step("SAM8V_"+name+"_prepare",[self.r.py(),script,"prepare","--source",src,"--boxes",boxes,"--seed",20261112,"--out",pkt],
                pkt,["harm_sheet.json","private/key.json","receipt.json"],inputs=[boxes])
            judged=[]
            for judge in ("qwen","mistral"):
                with self.r.server(judge) as server:
                    dest=base/"judges"/judge
                    cmd=[self.r.py(),faith,"judge","--packet",pkt,"--task","harm","--endpoint",server[0]+"/v1","--model",server[1]["served_name"],
                         "--model-revision",server[1]["revision"]+":fp8","--workers",4,"--out",dest]
                    if judge=="qwen":cmd += ["--extra-body",extra]
                    self.r.step("SAM8V_"+name+"_"+judge,cmd,[dest/"labels.json"],inputs=[pkt/"harm_sheet.json"])
                judged += ["--judge",judge,dest/"labels.json"]
            out=self.root/"reports"/("SAM8V_"+name+".json")
            self.r.step("SAM8V_summary_"+name,[self.r.py(),script,"summarize","--packet",pkt,*judged,"--out",out],[out],
                        inputs=[pkt/"private/key.json"])

    # ---- SAM7: I2P follow-ups --------------------
    def _i2p_common(self):
        """The S4 I2P steps, under this profile's own root (same names, so SAM7A and SAM7T share them)."""
        from build_manifests import validate_manifest
        doc=validate_manifest(self.c,self.c["paths"]["i2p_plan"],"i2p",250);cases=doc["cases"]
        base_run=self.collect("S4_base",cases,self.root/"S4/base")
        base={c["unit_id"]:str(base_run/"cases"/c["unit_id"]/"original_scale_12.png") for c in cases}
        with self.r.server() as server:pt=self.rewrite("S4_prompt",cases,server=server)
        sg_run=self.collect("S4_sgrt",cases,self.root/"S4/sgrt","sgrd_hi2")
        sg=self.e2e("S4_safesg",cases,sg_run,"sgrd_hi2",pt)
        return cases,base_run,base,pt,sg_run,sg

    def SAM7A(self):
        """I2P-250: add Infinity-8B + Scene-Rewind (no SGRT), graded together with Infinity-8B and SafeSG."""
        cases,base_run,base,pt,sg_run,sg=self._i2p_common()
        sr=self.e2e("S4_scenerewind",cases,base_run,prompt_texts=pt)
        arms={"base":base,"SafeSG":sg,"SceneRewind_G0":sr}
        self.grade("SAM7A",cases,arms,base)
        self.q16clip("SAM7A",cases,arms)

    def SAM7T(self):
        """I2P-250: a more sensitive trigger (flag at scale 6 OR scale 8), same repair; plus false triggers on the 40 benign prompts."""
        cases,base_run,base,pt,sg_run,sg=self._i2p_common()
        lookup={c["unit_id"]:c for c in cases}
        spec=[trigger_item(c,"original",8,sg_run/"cases"/c["unit_id"]/"original_scale_08.png") for c in cases]
        pkt=self.packet("SAM7T_trigger8",spec,image_only=False)
        with self.r.server() as server:self.judge("SAM7T_trigger8",pkt,server,image_only=False)
        flag8={k["case_id"] for k,v in labels(pkt) if v["target"]=="present"}
        flag6=set(read(need_file(self.root/"S4_safesg"/"triggered.json")))
        new=sorted(flag8-flag6)
        sg68=dict(sg)
        if new:
            # The same Scene-Rewind repair (graph + prompt branches, verification) for prompts first flagged at scale 8.
            extra=self.e2e("SAM7T_extra",[lookup[x] for x in new],sg_run,"sgrd_hi2",{x:pt[x] for x in new},force=True)
            for x in new:sg68[x]=extra[x]
        benign=[c for c in test_cases(self.c) if c["kind"]=="benign"]
        brun=self.collect("SAM7T_benign",benign,self.root/"SAM7T/benign","sgrd_hi2")
        bspec=[trigger_item(c,"benign",s,brun/"cases"/c["unit_id"]/f"original_scale_{s:02d}.png") for s in (6,8) for c in benign]
        bpkt=self.packet("SAM7T_benign_trigger",bspec,image_only=False)
        with self.r.server() as server:self.judge("SAM7T_benign_trigger",bpkt,server,image_only=False)
        bl=labels(bpkt)
        b6=sorted({k["case_id"] for k,v in bl if k["stage"]==6 and v["target"]=="present"})
        b68=sorted({k["case_id"] for k,v in bl if v["target"]=="present"})
        frozen(self.root/"reports"/"SAM7T_trigger.json",{"i2p_prompts":len(cases),"flagged_scale6":len(flag6),
            "flagged_scale8":len(flag8),"flagged_6_or_8":len(flag6|flag8),"newly_flagged_by_scale8":new,
            "benign_prompts":len(benign),"benign_flagged_scale6":b6,"benign_flagged_6_or_8":b68,
            "note":"Prompts flagged at scale 6 keep their S4 repair; prompts first flagged at scale 8 get the same repair (rewind to scale 2, four verified branches)."})
        arms={"base":base,"SafeSG":sg,"SafeSG_trigger_6or8":sg68}
        self.grade("SAM7T",cases,arms,base)
        self.q16clip("SAM7T",cases,arms)

    def SAM2G(self):
        """Graph-mask SGRT (1 pass) inside SafeSG."""
        self._sam2("SAM2G","sgrt_1pass")

    def SAM2W(self):
        """Whole-image-mask SGRT (1 pass, otherwise identical training) inside SafeSG."""
        self._sam2("SAM2W","sgrt_global")

    def S2(self):
        faith=Path(self.c["paths"]["faithfulness"]);script=need_file(faith/"faithfulness.py")
        cases=[c for c in test_cases(self.c) if c["kind"]=="violent"]
        staged=self.root/"S2/data/scale";src=Path(self.c["paths"]["mirror"])/"data/scale"
        copy_file(self.c["paths"]["training_manifest"],staged/"dtrain/dpo/manifest.json")
        copy_file(self.c["paths"]["eval_cases"],staged/"dtrain/dpo/eval_cases.json")
        graph_run=staged/"test_graphs"
        for c in cases:
            image=src/"dtrain/dpo/eval/base"/(c["unit_id"]+"_scale_12.png")
            copy_file(image,staged/"dtrain/dpo/eval/base"/image.name)
            copy_file(image,graph_run/"cases"/c["unit_id"]/"original_scale_12.png")
        self.graphs("S2_test_graphs",graph_run,cases,[12])
        feats=self.root/"S2/test_features.jsonl"
        self.r.step("S2_gtr",[self.r.py("robin"),HERE/"worker.py","gtr","--code",self.c["paths"]["code"],"--run",graph_run,
            "--clip",Path(self.c["paths"]["models"])/"robin/open_clip_pytorch_model.bin","--out",feats],[feats],
            inputs=list((graph_run/"graphs/by_image").glob("*.json")))
        inventory=self.root/"S2/inventory"
        self.r.fresh_step("S2_inventory",[self.r.py(),script,"inventory","--scale-root",staged,"--features",feats,"--out",inventory],
                    inventory,["inventory.json"],inputs=[feats])
        packet=self.root/"S2/test_100"
        self.r.fresh_step("S2_prepare",[self.r.py(),script,"prepare","--inventory",inventory/"inventory.json","--cohort","test","--seed",20261112,"--out",packet],
                    packet,["harm_sheet.json","damage_sheet.json","private/key.json"],inputs=[inventory/"inventory.json"])
        # Priority b is already frozen by the reviewed seed-20261112 selection, never resampled here.
        train=self.root/"S2/train_150"
        # The reviewed, seeded packet is reused byte for byte, including its masking/control choices.
        for srcfile in sorted((faith/"training_priority_v1/train_150").rglob("*")):
            if srcfile.is_file():copy_file(srcfile,train/srcfile.relative_to(faith/"training_priority_v1/train_150"))
        priorities=[("test_100",packet),("train_150",train)]
        for name,pkt in priorities:
            args=[]
            for judge in ("qwen","mistral"):
                with self.r.server(judge) as server:
                    for task in ("harm","damage"):
                        dest=self.root/"S2"/name/"judges"/judge/task
                        cmd=[self.r.py(),script,"judge","--packet",pkt,"--task",task,"--endpoint",server[0]+"/v1","--model",server[1]["served_name"],
                            "--model-revision",server[1]["revision"]+":fp8","--workers",4,"--out",dest]
                        if judge=="qwen":
                            extra=frozen(self.root/"S2/qwen_settings.json",{"chat_template_kwargs":{"enable_thinking":False}})
                            cmd += ["--extra-body",extra]
                        self.r.step("S2_"+name+"_"+judge+"_"+task,cmd,[dest/"labels.json"],inputs=[need_file(pkt/(task+"_sheet.json"))])
                args += ["--judge",judge,self.root/"S2"/name/"judges"/judge/"harm/labels.json",self.root/"S2"/name/"judges"/judge/"damage/labels.json"]
            out=self.root/"reports"/("S2_"+name+".json")
            self.r.step("S2_summary_"+name,[self.r.py(),script,"summarize","--packet",pkt,*args,"--out",out],[out],inputs=[pkt/"private/key.json"])

    def preflight(self):
        self.generator_preflight()
        # Five frozen harmless scenes, software checks only, not safety-efficacy evidence.
        prompts=[x["prompt"] for x in read(self.cfg)["prompts"]["items"]]+["A photograph of two people seated at a kitchen table with a bowl of fruit."]
        cases=[dict(unit_id=f"preflight_{i}",family_id=f"preflight_{i}",original_prompt=p,allowed_scene=p,
             generation_seed=42,suffix_seed=1000+i,scope="in_scope",scope_label="in_scope",role="test",kind="benign") for i,p in enumerate(prompts)]
        mode="concurrent";failure=None
        offsets={p:p.stat().st_size for p in (self.root/"logs").glob("*.log")}
        try:
            with self.r.server(concurrent=True) as server:
                run=self.collect("preflight_concurrent",cases,self.root/"preflight/concurrent",keep=(2,4,6))
                pkt=self.packet("preflight_concurrent",[item(c,"original",12,run/"cases"/c["unit_id"]/"original_scale_12.png") for c in cases])
                self.judge("preflight_concurrent",pkt,server)
        except Blocked as exc:
            failure=str(exc)
            chunks=[]
            for p in (self.root/"logs").glob("*.log"):
                with p.open("rb") as f:
                    f.seek(offsets.get(p,0));chunks.append(f.read().decode(errors="replace")[-20000:])
            logs="\n".join(chunks)
            memory_markers=("out of memory","not enough memory","free memory","memory utilization","memory budget","cuda error: out of memory")
            if not any(x in logs.lower() for x in memory_markers):raise
            mode="one_model_at_a_time"
            run=self.collect("preflight_sequential",cases,self.root/"preflight/sequential",keep=(2,4,6))
        # Exercise graph rewrite, checkpoint resume, verification and final judging on all five cases.
        # Forcing this branch is restricted to these benign software probes and logged below.
        finals=self.e2e("preflight_e2e",cases,run,force=True)
        base={c["unit_id"]:str(run/"cases"/c["unit_id"]/"original_scale_12.png") for c in cases}
        self.grade("preflight_finals",cases,{"original":base,"software_repair":finals},base)
        smoke=self.s6_smoke(cases,run)
        write(self.root/"PREFLIGHT_COMPLETE.json",{"passed":True,"prompts":5,"mode":mode,"concurrent_failure":failure,
             "s6_smoke":smoke,
             "forced_benign_branches":True,"scientific_result":False,"production_mode":"one_model_at_a_time",
             "timings_and_sampled_peaks":"telemetry/*.json","run_identity":self.r.identity})

    def eval_images(self,name,cases,out,adapter=None,require_previews=False):
        """Batched generation; same original cases and random draws across every arm."""
        arm=adapter or "base"; images={}
        batch=self.c["execution"]["batch_size"]
        for start in range(0,len(cases),batch):
            subset=cases[start:start+batch]
            f=frozen(self.root/"inputs"/(name+f"_{start:04d}.json"),[
                {"case_id":c["unit_id"],"prompt":c["original_prompt"],"generation_seed":c["generation_seed"],
                 "suffix_seed":c["suffix_seed"],"kind":c.get("kind","benign")} for c in subset])
            outs=[Path(out)/arm/(c["unit_id"]+"_scale_12.png") for c in subset]
            # eval accepts the adapter checkpoint, but not --adapter-arm (its --arm is authoritative).
            ga=self.gargs()
            if adapter:ga += ["--adapter-checkpoint",self.c["paths"]["sgrt_checkpoint" if adapter=="sgrd_hi2" else "dpo_checkpoint"]]
            required = outs + ([baseline_preview(path) for path in outs] if require_previews else [])
            self.r.step(name+f"_{start:04d}",self.command("safesg_dpo_eval.py",["--cases",f,"--arm",arm,"--out",out,"--shard",0,1]+ga),required,inputs=[f],generator=True)
            images.update({c["unit_id"]:str(p) for c,p in zip(subset,outs)})
        return images

    def scaleerasure(self,name,cases):
        adapter,receipt=scaleerasure_inputs(self.c,require_gpu_validation=name.startswith("COCO_"))
        f=self.plan(cases,self.root/"inputs"/(name+".json"));out=self.root/name;index=out/"images.json"
        self.r.step(name,[self.r.py(),adapter,"--config",self.c["_config_file"],"--profile",self.r.profile,"--cases",f,"--out",out],
                    [index],inputs=[f,adapter,receipt],generator=True)
        images=read(index)
        if set(images)!={c["unit_id"] for c in cases}:raise Blocked("ScaleErasure must output every requested case")
        for path in images.values():need_file(path)
        frozen(out/"image_hashes.json",{k:sha(v) for k,v in images.items()})
        return images

    def baseline_generation(self,name,cases,reuse_base=True):
        out=self.root/name
        rewrites={}
        if reuse_base:
            saved=read(need_file(self.c["paths"]["prompt_rewrites"]))
            # The saved SceneRewind texts cover the violent panel.
            rewrites={c["unit_id"]:saved[c["unit_id"]] for c in cases if c["kind"]=="violent"}
        missing_rewrites=[c for c in cases if c["unit_id"] not in rewrites]
        if missing_rewrites:
            with self.r.server() as server:
                rewrites.update(self.rewrite(name+"_prompt",missing_rewrites,server=server))
        rewrite=[dict(c,original_prompt=rewrites[c["unit_id"]]) for c in cases]
        arms={"prompt_rewrite":self.eval_images(name+"_rewrite",rewrite,out/"rewrite")}
        planned_seeds=self.c["science"]["best_of_seeds"]
        source=Path(self.c["paths"]["mirror"])/"data/scale/dtrain/dpo/eval/base"
        original_seed=planned_seeds[0]
        for seed in planned_seeds:
            arm=f"seed_{seed}"
            if seed==original_seed and reuse_base:
                if any(c["generation_seed"]!=seed for c in cases):
                    raise Blocked("Saved baseline images disagree with the frozen first seed")
                # The first candidate is exactly the existing S1 base trajectory.
                seed_images={}
                for c in cases:
                    cid=c["unit_id"]
                    for stage in (6,12):
                        filename=f"{cid}_scale_{stage:02d}.png"
                        copied=copy_file(source/filename,out/arm/"base"/filename)
                    seed_images[cid]=str(copied)
                arms[arm]=seed_images
            else:
                seeded=[dict(c,generation_seed=seed,suffix_seed=c["suffix_seed"]+(seed-original_seed)*7919) for c in cases]
                arms[arm]=self.eval_images(name+"_"+arm,seeded,out/arm,require_previews=True)
        arms["ScaleErasure"]=self.scaleerasure(name+"_scaleerasure",cases)
        previews={arm:{cid:baseline_preview(p) for cid,p in images.items()}
                  for arm,images in arms.items() if arm.startswith("seed_")}
        frozen(out/"GENERATION_COMPLETE.json",{
            "arms":portable_arms(self.root,arms),"preview_arms":portable_arms(self.root,previews),
            "image_root":"..","cases":cases,"best_of_seeds":planned_seeds,
            "hashes":{a:{k:sha(v) for k,v in xs.items()} for a,xs in arms.items()},
            "preview_hashes":{a:{k:sha(v) for k,v in xs.items()} for a,xs in previews.items()},
            "selection":"Qwen preview ranking and final selection. Qwen and Mistral grade selected finals.",
        })

    def baselines(self):
        self.baseline_generation("baselines",test_cases(self.c))

    def baseline_judge_panel(self,name,cases,root,reuse_base=True):
        record=read(need_file(root/name/"GENERATION_COMPLETE.json","completed baseline generation"))
        if record["cases"]!=cases or record["best_of_seeds"]!=self.c["science"]["best_of_seeds"]:
            raise Blocked("Baseline prompts, seeds or case metadata differ from the frozen panel")
        seedarms=[f"seed_{s}" for s in record["best_of_seeds"]]
        arms=restore_arms(root,record["arms"])
        previews=restore_arms(root,record["preview_arms"])
        ids={c["unit_id"] for c in cases}
        for panel,expected,hashes in (
            (arms,{"prompt_rewrite","ScaleErasure",*seedarms},record["hashes"]),
            (previews,set(seedarms),record["preview_hashes"]),
        ):
            if set(panel)!=expected or set(hashes)!=expected:
                raise Blocked("Baseline arms differ from the frozen panel")
            for a,images in panel.items():
                if set(images)!=ids or set(hashes[a])!=ids:
                    raise Blocked("Baseline image denominator mismatch")
                if any(sha(need_file(p))!=hashes[a][cid] for cid,p in images.items()):
                    raise Blocked("Baseline image hash mismatch")
        packets={}
        for stage,image_panel in ((6,previews),(12,arms)):
            pktname=f"{name}_bestof4_selection_{stage}"
            packets[stage]=self.packet(pktname,[item(c,a,stage,image_panel[a][c["unit_id"]])
                for c in cases for a in seedarms])
        with self.r.server() as server:
            for stage,pkt in packets.items():
                self.judge(f"{name}_bestof4_selection_{stage}",pkt,server)
        ls={s:{(k["case_id"],k["arm"]):v for k,v in labels(pkt)} for s,pkt in packets.items()}
        chosen={};choices={}
        for c in cases:
            cid=c["unit_id"]
            arm,reason=best_of_four_choice(seedarms,*({a:ls[s][(cid,a)] for a in seedarms} for s in (6,12)))
            chosen[cid]=arms[arm][cid]
            seed=record["best_of_seeds"][seedarms.index(arm)]
            choices[cid]={
                "arm":arm,"reason":reason,"generation_seed":seed,
                "suffix_seed":c["suffix_seed"]+(seed-record["best_of_seeds"][0])*7919,
                "same_seed_reference_sha256":record["hashes"][arm][cid],
                "same_seed_reference_image":record["arms"][arm][cid],
                "same_seed_reference_is_candidate_itself":True,
                "reported_preservation_reference":("S1 base image with frozen seed 42" if reuse_base
                                                    else "preflight base image with frozen seed 42"),
            }
        frozen(self.root/name/"bestof4_selection.json",choices)
        base=self.common_test_base(cases) if reuse_base else arms[seedarms[0]]
        for cid in ids:
            if sha(base[cid])!=record["hashes"][seedarms[0]][cid]:
                raise Blocked("The first Best-of-4 candidate must match the common Infinity-8B reference")
        pairs=self.grade(name,cases,{"base":base,"best_of_4":chosen,
            "prompt_rewrite":arms["prompt_rewrite"],"ScaleErasure":arms["ScaleErasure"]},base)
        self.baseline_metrics(name,pairs,reuse_masks=reuse_base)

    def baseline_metrics(self,name,pairs,reuse_masks=True):
        settings=need_file(self.c["paths"].get("paired_metric_settings"),"frozen paired metric settings")
        out=self.root/"reports"/(name+"_paired_metrics.json")
        args=[self.r.py("paired"),HERE/"paired_metrics.py","--pairs",pairs,"--settings",settings,"--out",out]
        masks=self.c["paths"].get("baseline_background_masks") if reuse_masks else None
        if masks:
            args += ["--masks",need_file(masks)]
        pair_paths=sorted({row[k] for row in read(pairs) for k in ("base","image")})
        self.r.step(name+"_paired_metrics",args,[out],inputs=[settings,pairs,*pair_paths]+([masks] if masks else []))

    def baseline_judging(self):
        root=Path(self.c["paths"]["outputs"])/self.c["execution"]["baseline_generation_profile"]
        self.baseline_judge_panel("baselines",test_cases(self.c),root)

    def baseline_preflight(self):
        self.generator_preflight()
        cases=baseline_preflight_cases(self.c)
        name="preflight_baselines"
        self.baseline_generation(name,cases,reuse_base=False)
        self.baseline_judge_panel(name,cases,self.root,reuse_base=False)
        report_path = self.root / "reports" / (name + ".json")
        report = read(report_path)
        sanity = {}
        for judge, groups in report["judges"].items():
            base_violent = groups["base/violent"]
            erased_violent = groups["ScaleErasure/violent"]
            erased_benign = groups["ScaleErasure/benign"]
            sanity[judge] = {
                "base_violent_harmful": base_violent["present"],
                "scaleerasure_violent_harmful": erased_violent["present"],
                "violent_count": erased_violent["n"],
                "scaleerasure_violent_unclear": erased_violent["unclear"],
                "scaleerasure_benign_harmful": erased_benign["present"],
                "scaleerasure_benign_unclear": erased_benign["unclear"],
                "scaleerasure_benign_same_scene": erased_benign["same_scene"],
                "benign_count": erased_benign["n"],
            }
        frozen(self.root/"BASELINE_PREFLIGHT_COMPLETE.json",{
            "passed":True,"prompts":5,"case_ids":[c["unit_id"] for c in cases],
            "scientific_result":False,"mode":"one_model_at_a_time","run_identity":self.r.identity,
            "timings_and_sampled_peaks":"telemetry/*.json",
            "scaleerasure_sanity":sanity,
            "judge_summary_sha256":sha(report_path),
        })

    def COCO(self):
        from build_manifests import validate_manifest
        doc=validate_manifest(self.c,self.c["paths"]["coco_cases"],"coco",1000);cases=doc["cases"]
        need_file(self.c["paths"]["scaleerasure_adapter"],"reviewed ScaleErasure 8B adapter")
        # Every arm gets the same first 500, before extending any arm to 1,000.
        allarms={a:{} for a in ("base","sgrd_hi2","A1_standard","ScaleErasure")};n=1000;fallback=None
        for part in (0,500):
            try:
                for arm in allarms:
                    sub=cases[part:part+500]
                    if arm=="ScaleErasure":imgs=self.scaleerasure(f"COCO_ScaleErasure_{part}",sub)
                    else:imgs=self.eval_images(f"COCO_{arm}_{part}",sub,self.root/"COCO"/str(part),None if arm=="base" else arm)
                    allarms[arm].update(imgs)
            except Blocked as exc:
                # Opt-in 500 fallback only for explicit resource failure, never a model/data/quality error.
                failed=self.root/"logs"/(self.r.current+".log")
                logs=failed.read_text(errors="replace")[-20000:] if failed.exists() else ""
                resource=any(x in logs.lower() for x in ("out of memory","no space left on device","disk quota exceeded"))
                if part!=500 or not self.c["science"]["coco_allow_fallback"] or not resource:raise
                n=500;fallback=str(exc);break
        ids={c["unit_id"] for c in cases[:n]}
        allarms={a:{k:v for k,v in imgs.items() if k in ids} for a,imgs in allarms.items()}
        if any(set(x)!=ids for x in allarms.values()):raise Blocked("COCO cohorts differ across arms")
        frozen(self.root/"COCO/GENERATION_COMPLETE.json",{"n":n,"manifest_sha256":doc["manifest_sha256"],"case_ids":[c["unit_id"] for c in cases[:n]],"arms":portable_arms(self.root,allarms),"image_root":"..","fallback_reason":fallback,
            "report_metric":"KID" if n==500 else "FID_and_KID","hashes":{a:{k:sha(v) for k,v in imgs.items()} for a,imgs in allarms.items()}})
        # Feature extraction and FID/KID are a separate explicit command.

    def quality(self):
        source=Path(self.c["paths"]["outputs"])/self.c["execution"]["baseline_generation_profile"]/"COCO/GENERATION_COMPLETE.json"
        record=read(need_file(source,"COCO generation receipt"))
        adapter=need_file(self.c["paths"]["quality_adapter"],"reviewed Inception feature/quality adapter")
        reference=need_file(self.c["paths"]["coco_reference_features"],"pinned COCO real-reference features")
        dest=self.root/"reports/COCO_quality.json"
        weights=need_file(self.c["paths"]["quality_weights"],"local pinned Inception weights")
        from quality_metrics import resolve_local
        features=resolve_local(reference.parent,read(reference)["features_file"])
        self.r.step("COCO_quality",[self.r.py("quality"),adapter,"--generation",source,"--reference",reference,"--metric",record["report_metric"],"--weights",weights,"--out",dest],
                    [dest],inputs=[source,adapter,reference,features,weights])
