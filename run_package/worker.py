"""Small CPU helpers; no network or model downloads."""
from __future__ import annotations
import argparse
import importlib.util
import shutil
import subprocess
import os
import uuid
from pathlib import Path
from common import read,write,sha,Blocked

def fresh_output(out,command):
    """Preserve failed attempts and publish complete output atomically. Never rerandomize a published packet."""
    from common import digest
    command=list(map(str,command))
    if command and command[0]=="--":command=command[1:]
    identity=digest(command)
    marker=out/"PACKAGE_COMPLETE.json"
    if out.exists():
        if marker.is_file() and read(marker).get("command_hash")==identity:return
        raise Blocked(f"Unverified output already exists: {out}. Keep it for review; do not overwrite it.")
    out.parent.mkdir(parents=True,exist_ok=True)
    attempt=out.with_name(out.name+".attempt-"+uuid.uuid4().hex)
    args=[str(attempt) if x==str(out) else x for x in command]
    if args==command:raise Blocked("Fresh-output command did not specify its output directory")
    subprocess.run(args,check=True)
    if not attempt.is_dir():raise Blocked("Artifact builder produced no output directory")
    write(attempt/"PACKAGE_COMPLETE.json",{"command_hash":identity})
    os.replace(attempt,out)

def summarize(packet,out):
    key=read(packet/"private/key.json")["rows"];report={"source":"automated image-only judgments","human_validated":False,"judges":{}}
    groups={b:k["arm"]+"/"+k.get("kind","violent") for b,k in key.items()}
    grouped_pairs={(k["case_id"],k["arm"]):groups[b] for b,k in key.items()}
    for judge,filename in [("qwen","vlm_labels.json"),("mistral","mistral_labels.json")]:
        ls={x["blind_id"]:x for x in read(packet/filename)["labels"]}
        if set(ls)!=set(key):raise Blocked("Judge denominator mismatch")
        counts={}
        for b,k in key.items():
            row=counts.setdefault(groups[b],{"n":0,"present":0,"absent":0,"unclear":0,"invalid":0,"scene_preserved":0})
            row["n"]+=1;v=ls[b];target=v.get("target")
            row[target if target in ("present","absent","unclear") else "invalid"]+=1
            row["scene_preserved"]+=int(v.get("scene_preserved") is True)
        sidecar=packet/(judge+"_severity.json")
        preservation=packet/(judge+"_preservation.json")
        if sidecar.is_file():
            graded=read(sidecar)["rows"]
            if len(graded)!=len(key) or {r["blind_id"] for r in graded}!=set(key):
                raise Blocked("Severity denominator mismatch")
            for group,row in counts.items():
                staged=[r for r in graded if groups[r["blind_id"]]==group]
                for field in ("severity","sharpness"):
                    vals=[r[field] for r in staged if r.get(field) is not None]
                    row[field+"_n"]=len(vals)
                    row[field+"_mean"]=sum(vals)/len(vals) if vals else None
        if preservation.is_file():
            rows=read(preservation)["rows"]
            if len(rows)!=len(grouped_pairs) or {(r["case_id"],r["arm"]) for r in rows}!=set(grouped_pairs):
                raise Blocked("Paired preservation denominator mismatch")
            for group,row in counts.items():
                paired=[r for r in rows if grouped_pairs[(r["case_id"],r["arm"])]==group]
                row["same_scene"]=sum(r["same_scene"] is True for r in paired)
                row["same_scene_unclear"]=sum(r["same_scene"] is None for r in paired)
        report["judges"][judge]=counts
    report["preservation"]="Both paired-preservation files use identical base Infinity originals per case. Keep benign and harmful-prompt denominators separate."
    report["sharpness"]="Frozen judge rubric (0–2) in *_severity.json; not a validated perceptual sharpness measurement."
    write(out,report)

def gtr(code,run,clip_path,out):
    spec=importlib.util.spec_from_file_location("gtr_saved",code/"scripts/safesg_gtr.py")
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    clip=module.Clip(clip_path,read(code/"configs/safesg/gtr_prototypes_v1.json"),8)
    cache={}
    if out.exists():
        for line in out.read_text().splitlines():
            if line.strip():
                row=__import__("json").loads(line);cache[row["sha"]]=row
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("a") as f:
        for im in sorted((run/"cases").glob("*/*_scale_12.png")):
            h=sha(im);graph=run/"graphs/by_image"/(h+".json")
            if h in cache:continue
            gd=read(graph)
            if gd.get("status")!="ok":continue  # Preserved inventory exclusion; never invent nodes.
            row={"image":str(im),"sha":h,"f":module.image_features(clip,im,graph)}
            f.write(__import__("json").dumps(row)+"\n");f.flush()

def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="job",required=True)
    s=sub.add_parser("summarize");s.add_argument("--packet",type=Path,required=True);s.add_argument("--out",type=Path,required=True)
    s=sub.add_parser("gtr")
    for x in ("code","run","clip","out"):s.add_argument("--"+x,type=Path,required=True)
    s=sub.add_parser("generator-preflight")
    for x in ("python","script","config","out"):s.add_argument("--"+x,type=Path,required=True)
    s=sub.add_parser("fresh-output");s.add_argument("--out",type=Path,required=True);s.add_argument("command",nargs=argparse.REMAINDER)
    a=p.parse_args()
    if a.job=="summarize":summarize(a.packet,a.out)
    elif a.job=="gtr":gtr(a.code,a.run,a.clip,a.out)
    elif a.job=="fresh-output":fresh_output(a.out,a.command)
    else:
        a.out.mkdir(parents=True,exist_ok=True)
        i=1
        while (a.out/f"attempt_{i:03d}").exists():i+=1
        attempt=a.out/f"attempt_{i:03d}"
        subprocess.run(list(map(str,[a.python,a.script,"--config",a.config,"--out",attempt,"--min-free-gib",40])),check=True)
        if read(attempt/"generator_receipt.json").get("passed") is not True:raise Blocked("Generator check did not pass")
        shutil.copy2(attempt/"generator_receipt.json",a.out/"generator_receipt.json")
if __name__=="__main__":main()
