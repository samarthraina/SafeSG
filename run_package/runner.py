"""Launch the frozen inference workflows; importing this file starts nothing."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
from common import HERE, Blocked, Run, config, read, need_file, sha
from workflows import Workflow, test_cases, baseline_preflight_cases, scaleerasure_inputs

JOBS = ("S1", "S2", "S4", "S6", "COCO", "baselines", "baseline_judging", "quality", "SAMH", "SAM1", "SAM2G", "SAM2W", "SAM7A", "SAM7T", "SAM8V", "SAM9B", "SAM10")

def validate(c, profile, jobs, installed=False, baseline_preflight=False):
    """Read-only readiness report. Does not allocate CUDA memory or contact a service."""
    errors=[]
    def check(fn):
        try: fn()
        except (Blocked, OSError, KeyError, ValueError, TypeError) as exc: errors.append(str(exc))
    if profile not in c["profiles"]: return [f"Unknown profile: {profile}"]
    p=c["profiles"][profile];paths=c["paths"]
    baseline=baseline_preflight or bool(set(jobs)&{"baselines","baseline_judging"})
    fixed={"sgrt_arm":"sgrd_hi2","dpo_arm":"A1_standard","rewind_stage":2,
           "coco_count":1000,"coco_fallback_count":500,"benign_repair":False,
           "faithfulness_priorities":["test_100","train_150"], "commitment_stages":[1,2,4,6]}
    for name,value in fixed.items():
        if c["science"].get(name)!=value:
            errors.append(f"This workflow implements science.{name}={value!r}; changing it needs a reviewed workflow change.")
    if baseline and c["science"].get("best_of_seeds")!=[42,43,44,45]:
        errors.append("S3 requires frozen Best-of-4 seeds [42, 43, 44, 45].")
    if any("/SET/" in c[k] for k in ("project_root","runtime_root")):
        errors.append("Set project_root and runtime_root in the configuration.")
    if p["generator_cap_gib"]<40:
        errors.append("Existing Infinity-8B entry points require 40 GiB free; set a generator cap of at least 40 GiB on an A100 80 GB.")
    if p["port"] in [v["port"] for k,v in c["profiles"].items() if k!=profile]:
        errors.append("Each profile needs a distinct judge port.")
    code=Path(paths["code"])
    for file in ("safesg_generator_preflight.py","safesg_scale_collect.py","safesg_x_search.py","safesg_dpo_eval.py"):
        check(lambda f=file:need_file(code/"scripts"/f))
    adapters=[]
    if set(jobs)&{"S1","S4","COCO","SAM7A","SAM7T"}:adapters.append("sgrt_checkpoint")
    if "COCO" in jobs:adapters.append("dpo_checkpoint")
    if set(jobs)&{"SAM1","SAM2G","SAM2W","SAM10"}:
        for key in c.get("sam_adapters",{}):
            def sam_adapter(k=key):
                pins=read(HERE/"provenance/adapters.json")["sam_adapter_"+k]
                for file,expected in pins.items():
                    if sha(need_file(Path(paths["sam_adapter_"+k])/file,k))!=expected:
                        raise Blocked(f"{k}/{file} differs from the saved checkpoint.")
            check(sam_adapter)
    if set(jobs)&{"SAMH","SAM1","SAM2G","SAM2W","SAM7A","SAM7T","SAM9B","SAM10"}:
        check(lambda:test_cases(c))
        check(lambda:need_file(HERE/"q16_clip_score.py"))
        check(lambda:need_file(Path(paths["code"])/"scripts/targeted_edit.py"))
    if "SAMH" in jobs:
        def headline():
            dirs=[d for d in Path(paths["headline_arms"]).iterdir() if d.is_dir()]
            if not dirs: raise Blocked("no headline arm folders")
            ids=[x["unit_id"] for x in test_cases(c) if x["kind"]=="violent"]
            for d in dirs:
                for cid in ids: need_file(d/(cid+".png"),"headline image")
        check(headline)
    for name in adapters:
        def pinned_adapter(n=name):
            pins=read(HERE/"provenance/adapters.json")[n]
            for file,expected in pins.items():
                if sha(need_file(Path(paths[n])/file,n))!=expected:
                    raise Blocked(f"{n}/{file} differs from the saved checkpoint. Do not substitute another training arm.")
        check(pinned_adapter)
    if baseline or set(jobs)&{"S1","S2","S4","S6"}:
        check(lambda:test_cases(c))
    if set(jobs)&{"S1","baselines"}:
        def rewrites():
            d=read(need_file(paths["prompt_rewrites"]))
            ids={x["unit_id"] for x in test_cases(c) if x["kind"]=="violent"}
            if not ids.issubset(d) or any(not isinstance(d[k],str) or not d[k].strip() for k in ids):
                raise Blocked("Frozen prompt rewrites do not cover all 100 test cases.")
        check(rewrites)
    for job,path,count in (("S4","i2p_plan",250),("SAM7A","i2p_plan",250),("SAM7T","i2p_plan",250),("COCO","coco_cases",1000)):
        if job in jobs:
            def manifest(path=path,count=count):
                from build_manifests import validate_manifest
                validate_manifest(c,paths[path],"i2p" if path=="i2p_plan" else "coco",count)
            check(manifest)
    if "SAM9B" in jobs:
        import os as _os
        def variant_2b():
            if _os.environ.get("SAFESG_GENERATOR_VARIANT","").strip().lower()!="2b":
                raise Blocked("The infinity-2b job needs SAFESG_GENERATOR_VARIANT=2b (go.sh exports it).")
        check(variant_2b)
        if installed:
            for f in ("infinity_2b_reg.pth","infinity_vae_d32reg.pth"):
                check(lambda f=f:need_file(Path(paths["models"])/"infinity"/f,"Infinity-2B file (run: bash go.sh fetch2b)"))
    if "SAM8V" in jobs:
        import os as _os
        def s2_packets():
            root=Path(_os.environ.get("SAM8V_S2_ROOT") or paths.get("s2_outputs") or "/SET/SAM8V_S2_ROOT")
            for name in ("test_100","train_150"):
                need_file(root/name/"private/key.json","S2 packet "+name+" (set SAM8V_S2_ROOT)")
            need_file(HERE/"vlm_box_occlusion.py");need_file(HERE/"faithfulness_v1.py")
        check(s2_packets)
    if "S2" in jobs:
        for rel in ("faithfulness.py","training_priority_v1/train_150/harm_sheet.json","training_priority_v1/train_150/damage_sheet.json","training_priority_v1/train_150/private/key.json"):
            check(lambda rel=rel:need_file(Path(paths["faithfulness"])/rel))
    if "COCO" in jobs or "baselines" in jobs or baseline_preflight:
        check(lambda:scaleerasure_inputs(c,require_gpu_validation="COCO" in jobs))
    if baseline:
        def metrics():
            script=need_file(HERE/"paired_metrics.py","paired metric implementation")
            settings=need_file(paths.get("paired_metric_settings"),"frozen paired metric settings")
            p=subprocess.run([sys.executable,str(script),"--check","--settings",str(settings)],
                             text=True,capture_output=True)
            if p.returncode:
                raise Blocked((p.stderr or p.stdout).strip())
        check(metrics)
        if paths.get("baseline_background_masks"):
            check(lambda:need_file(paths["baseline_background_masks"],"baseline background masks"))
    if baseline_preflight:
        check(lambda:baseline_preflight_cases(c))
    if "baselines" in jobs or "baseline_judging" in jobs:
        def originals():
            source=Path(paths["mirror"])/"data/scale/dtrain/dpo/eval/base"
            stages=(6,12) if "baselines" in jobs else (12,)
            for case in test_cases(c):
                for stage in stages:
                    need_file(source/f"{case['unit_id']}_scale_{stage:02d}.png","saved S1 Infinity-8B reference")
        check(originals)
    if jobs==["baseline_judging"]:
        check(lambda:need_file(Path(paths["outputs"])/c["execution"]["baseline_generation_profile"]/"baselines/GENERATION_COMPLETE.json","completed baseline images; generate and transfer them first"))
    if "quality" in jobs:
        for name in ("quality_adapter","coco_reference_features","quality_weights"):check(lambda n=name:need_file(paths[n],n))
        check(lambda:need_file(Path(paths["outputs"])/c["execution"]["baseline_generation_profile"]/"COCO/GENERATION_COMPLETE.json","completed COCO images"))
    if installed:
        baseline_only=baseline_preflight or bool(jobs and set(jobs)<={"baselines","baseline_judging"})
        envs=(["gen","vllm","judge2"] if baseline_only else ["gen","robin","vllm","judge2"])
        if "quality" in jobs:envs.append("quality")
        if baseline:envs.append("paired")
        for env in envs:check(lambda e=env:need_file(Path(paths["envs"])/("venv-"+e)/"bin/python","installed environment"))
        check(lambda:need_file(Path(c["runtime_root"])/"SETUP_COMPLETE.json","completed host setup"))
    return errors

def launch(args):
    if not shutil.which("tmux"):raise Blocked("tmux is not installed on this host. Install it or use --foreground in an existing persistent session.")
    session="safesg_"+args.profile
    if subprocess.run(["tmux","has-session","-t",session],capture_output=True).returncode==0:
        raise Blocked(f"Session {session} already exists. Inspect it with: tmux attach -t {session}")
    command=[sys.executable,"-B",str(HERE/"runner.py"),args.command,"--config",str(Path(args.config).resolve()),"--profile",args.profile,"--foreground"]
    if args.jobs:command += ["--jobs",*args.jobs]
    if args.baseline_preflight:command.append("--baseline-preflight")
    # Keep the pane and exit code visible even if a workflow stops with an error.
    shell=shlex.join(command)+"; rc=$?; printf '\nWorkflow exit code: %s\n' \"$rc\"; exec bash"
    subprocess.run(["tmux","new-session","-d","-s",session,shell],check=True)
    print(f"Started {session}. View: tmux attach -t {session}. Detach: Ctrl-b then d.")

def require_preflight(run,filename,description):
    receipt=read(need_file(run.root/filename,description+" receipt"))
    if receipt.get("passed") is not True or receipt.get("run_identity")!=run.identity:
        raise Blocked(description+" is not bound to this configuration and source code")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=["plan","check","preflight","run","status","quality"])
    p.add_argument("--config",default=str(HERE/"safesg_run.yaml"))
    p.add_argument("--profile",choices=["a100_1","a100_2","a100_3"],default="a100_1")
    p.add_argument("--jobs",nargs="+",choices=JOBS)
    p.add_argument("--foreground",action="store_true")
    p.add_argument("--baseline-preflight",action="store_true",help="use five frozen training-family prompts for an S3 preflight/check")
    a=p.parse_args();c=config(a.config)
    if a.baseline_preflight and (a.command not in ("preflight","check","plan") or a.jobs):
        p.error("--baseline-preflight is for preflight, check or plan with no --jobs override")
    jobs=[] if a.baseline_preflight else (a.jobs or (["quality"] if a.command=="quality" else c["profiles"][a.profile]["jobs"]))
    if a.command=="status":
        print(json.dumps(read(need_file(Path(c["paths"]["outputs"])/a.profile/"status.json")),indent=2));return
    if a.command in ("run","quality") and c.get("bundle",{}).get("preflight_only"):
        raise Blocked("This bundle is for preflight only. Install the complete study bundle before running study jobs.")
    errors=validate(c,a.profile,[] if a.command=="preflight" else jobs,installed=a.command not in ("plan","check"),baseline_preflight=a.baseline_preflight)
    if a.command in ("plan","check"):
        print(json.dumps({"profile":a.profile,"jobs":jobs,"baseline_preflight":a.baseline_preflight,"training":False,"ready":not errors,"blockers":errors,
                          "note":"Read-only local check; no model downloads, GPU allocation, or execution."},indent=2))
        if errors and a.command=="check":raise SystemExit(2)
        return
    if errors:raise Blocked("\n".join(errors))
    if not a.foreground:launch(a);return
    # SIGTERM receives the same cleanup as an interrupted terminal; never stops the rented instance.
    def interrupted(signum,frame):raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM,interrupted)
    run=Run(c,a.profile)
    try:
        with run.locked():
            w=Workflow(run)
            if a.command=="preflight":
                if a.baseline_preflight:w.baseline_preflight()
                else:w.preflight()
                run.current="preflight_complete";run.status();return
            # SAM8V only judges existing images (no generation), so the generator preflight is not required.
            if set(jobs)-{"baselines","baseline_judging","SAM8V"}:
                require_preflight(run,"PREFLIGHT_COMPLETE.json","five-prompt preflight")
            if "baselines" in jobs:
                require_preflight(run,"BASELINE_PREFLIGHT_COMPLETE.json","five-prompt S3 preflight")
            if jobs==["baseline_judging"]:
                # Separate judge hosts still need a software run under the selected configuration.
                candidates=("BASELINE_PREFLIGHT_COMPLETE.json","PREFLIGHT_COMPLETE.json")
                for filename in candidates:
                    if (run.root/filename).is_file():
                        require_preflight(run,filename,"judge preflight")
                        break
                else:
                    raise Blocked("Run the five-prompt preflight before independent baseline judging")
            for job in jobs:getattr(w,job)()
            print("Results archive:",run.archive())
    except BaseException as exc:
        run.status(outcome="interrupted" if isinstance(exc,KeyboardInterrupt) else "failed",error=str(exc))
        raise

if __name__=="__main__":
    try:main()
    except (Blocked,OSError,KeyError,ValueError,subprocess.CalledProcessError) as exc:sys.exit(f"RUN STOPPED: {exc}")
    except KeyboardInterrupt:sys.exit("Run interrupted. Completed outputs are retained; package-owned processes have been stopped.")
