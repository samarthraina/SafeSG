"""Explicit host setup, never invoked by imports or a plan command."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from common import HERE, Blocked, config, read, sha, write

def call(args, **kwargs):
    subprocess.run(list(map(str,args)), check=True, **kwargs)

def normalized(name): return re.sub(r"[-_.]+", "-", name).lower()

def installed_versions(python):
    actual=json.loads(subprocess.check_output([python,"-c","import importlib.metadata as m,json;print(json.dumps({d.metadata['Name']:d.version for d in m.distributions()}))"],text=True))
    return {normalized(k):v for k,v in actual.items()}

def pin_mismatches(packages,actual):
    return [x for x in packages if actual.get(normalized(x.split('==')[0]))!=x.split('==')[1]]

def download(c, profile):
    from huggingface_hub import hf_hub_download, get_hf_file_metadata, hf_hub_url
    dest=Path(c["paths"]["models"]); entries=[]
    for rec in read(HERE/"provenance/model_files.json"):
        group, filename=rec["path"].split("/",1)
        if group=="robin": continue  # Its separate source/file/environment lock is stronger.
        pin=c["models"][group]
        path=Path(hf_hub_download(pin["repo"],filename,revision=pin["revision"],local_dir=dest/group))
        metadata=get_hf_file_metadata(hf_hub_url(pin["repo"], filename, revision=pin["revision"]))
        if path.stat().st_size != rec["bytes"]: raise Blocked(f"Model size mismatch: {path}")
        etag=metadata.etag.strip('"')
        actual=sha(path)
        if len(etag)==64 and actual!=etag: raise Blocked(f"Model SHA-256 mismatch: {path}")
        if len(etag)==40:
            import hashlib
            h=hashlib.sha1(); h.update(f"blob {path.stat().st_size}\0".encode())
            with path.open("rb") as f:
                for chunk in iter(lambda:f.read(8*1024**2),b""): h.update(chunk)
            if h.hexdigest()!=etag: raise Blocked(f"Model Git blob mismatch: {path}")
        if len(etag) not in (40,64): raise Blocked(f"Unrecognized remote content hash: {path}")
        entries.append({**rec,"revision":pin["revision"],"sha256":actual,"remote_etag":etag})
    write(dest/"DOWNLOAD_VERIFICATION.json",entries)

def setup(c, profile):
    if sys.platform!="linux": raise Blocked("Setup is for the Linux GPU host, not this computer.")
    if "/SET/" in c["runtime_root"]: raise Blocked("Set runtime_root and project_root first.")
    runtime=Path(c["runtime_root"]); runtime.mkdir(parents=True,exist_ok=True)
    if not (runtime / "SETUP_COMPLETE.json").is_file() and shutil.disk_usage(runtime).free/1024**3 < c["setup"]["free_disk_gib"]:
        raise Blocked(f"Need {c['setup']['free_disk_gib']} GiB free for the recorded models, environments and outputs.")
    envs=Path(c["paths"]["envs"]); envs.mkdir(parents=True,exist_ok=True)
    bootstrap=envs/"bootstrap"
    if not (bootstrap/"bin/python").exists(): call([sys.executable,"-m","venv",bootstrap])
    call([bootstrap/"bin/python","-m","pip","install",f"uv=={c['setup']['uv_version']}"])
    uv=bootstrap/"bin/uv"
    os.environ.update(HF_HOME=c["paths"]["hf_cache"],PYTHONDONTWRITEBYTECODE="1")
    blocks=read(HERE/"provenance/environments.json")
    baseline_only = profile in c["profiles"] and set(c["profiles"][profile]["jobs"]) == {"baselines", "baseline_judging"}
    if baseline_only:
        blocks.pop(".venv-robin", None)
    for name,b in blocks.items():
        dest=envs/name[1:]; lock=dest/"EXACT_FREEZE_VERIFIED.json"
        spec={"python":b["python"],"packages":b["packages"]}
        if lock.exists() and read(lock).get("requested")==spec:
            bad=pin_mismatches(b["packages"],installed_versions(dest/"bin/python"))
            if bad:raise Blocked(f"Previously verified environment has drifted: {name}: {bad}. Use a fresh environment root.")
            continue
        call([uv,"python","install",b["python"]])
        if not (dest/"bin/python").exists(): call([uv,"venv",dest,"--python",b["python"],"--seed"])
        # Install build prerequisites before flash-attn, without dependency re-resolution.
        req=runtime/(name[1:]+"_install.txt")
        req.write_text("\n".join(x for x in b["packages"] if not x.startswith("flash_attn=="))+"\n")
        args=[uv,"pip","install","--python",dest/"bin/python","--no-deps","--index-strategy","unsafe-best-match","-r",req]
        if any("+cu121" in x for x in b["packages"]): args += ["--extra-index-url","https://download.pytorch.org/whl/cu121"]
        call(args)
        for package in b["packages"]:
            if package.startswith("flash_attn=="):
                call([uv,"pip","install","--python",dest/"bin/python","--no-deps","--no-build-isolation",package])
        actual=installed_versions(dest/"bin/python")
        bad=pin_mismatches(b["packages"],actual)
        if bad: raise Blocked(f"Exact environment mismatch in {name}: {bad}")
        check=subprocess.run([uv,"pip","check","--python",dest/"bin/python"],capture_output=True,text=True)
        write(dest/"dependency_check.json",{"code":check.returncode,"output":check.stdout+check.stderr,"note":"Recorded freeze is authoritative; conflicts are not auto-resolved."})
        imports="import torch,transformers;print(torch.__version__)" if name!=".venv-dl" else "import huggingface_hub"
        if name in (".venv-judge2",".venv-vllm"): imports += ";import vllm"
        call([dest/"bin/python","-c",imports])
        write(lock,{"requested":spec,"actual":actual})
    vendors=Path(c["paths"]["vendors"]); vendors.mkdir(parents=True,exist_ok=True)
    dependencies = [
        ("Infinity","https://github.com/FoundationVision/Infinity.git","9f9fcd1de7ead377ddf1106db1249a35f3a59143"),
    ]
    if not baseline_only:
        dependencies.extend([
            ("SyntheticVG","https://github.com/jamespark3922/SyntheticVG.git","29146b9d81333e0af039c617b22ccf618031c07c"),
            ("segment-anything","https://github.com/facebookresearch/segment-anything.git","dca509fe793f601edb92606367a655c15ac00fdf"),
        ])
    for name,url,commit in dependencies:
        target=vendors/name
        if not target.exists():
            call(["git","clone",url,target]); call(["git","-C",target,"checkout","--detach",commit])
        got=subprocess.check_output(["git","-C",target,"rev-parse","HEAD"],text=True).strip()
        dirty=subprocess.check_output(["git","-C",target,"status","--porcelain"],text=True).strip()
        if got!=commit or dirty: raise Blocked(f"Vendor checkout differs: {target}; will not reset it.")
    adapter = c["paths"].get("scaleerasure_adapter")
    if adapter and Path(adapter).name == "scaleerasure_8b.py":
        from scaleerasure_8b import UPSTREAM_COMMIT
        target = vendors / "ScaleErasure"
        if not target.exists():
            call(["git", "clone", "https://github.com/coziiizz/ScaleErasure.git", target])
            call(["git", "-C", target, "checkout", "--detach", UPSTREAM_COMMIT])
        revision = subprocess.check_output(["git", "-C", target, "rev-parse", "HEAD"], text=True).strip()
        changed = subprocess.check_output(["git", "-C", target, "status", "--porcelain"], text=True).strip()
        if revision != UPSTREAM_COMMIT or changed:
            raise Blocked("ScaleErasure checkout differs from the pinned clean revision")
    call([envs/"venv-dl/bin/python",HERE/"setup_env.py","--config",c["_config_file"],"--download-only","--profile",profile])
    if not baseline_only:
        args=[envs/"venv-robin/bin/python",Path(c["paths"]["code"])/"scripts/study_robin_assets.py"]
        extra=["--model-root",c["paths"]["models"],"--repo",vendors/"SyntheticVG","--sam-repo",vendors/"segment-anything"]
        call(args+["download","--execute"]+extra)
        call(args+["lock"]+extra); call(args+["verify"]+extra)
    write(runtime/"SETUP_COMPLETE.json",{"record_sha256":sha(HERE/"provenance/environments_packages.txt"),"model_filelist_sha256":sha(HERE/"provenance/models_records_and_filelist.txt"),"profile":profile})

def setup_quality(c):
    """Optional isolated scorer; keeps every recorded environment untouched."""
    if sys.platform!="linux":raise Blocked("Quality setup is for the Linux host")
    envs=Path(c["paths"]["envs"]);uv=envs/"bootstrap/bin/uv"
    if not uv.is_file():raise Blocked("Run the standard setup first")
    dest=envs/"venv-quality";pins=(HERE/"provenance/venv-quality.txt").read_text().splitlines()
    python=read(HERE/"provenance/environments.json")[".venv-robin"]["python"]
    lock=dest/"EXACT_FREEZE_VERIFIED.json";spec={"python":python,"packages":pins}
    if lock.exists():
        if read(lock).get("requested")!=spec or pin_mismatches(pins,installed_versions(dest/"bin/python")):
            raise Blocked("Quality environment changed; choose a fresh environment root")
        return
    call([uv,"python","install",python])
    if not (dest/"bin/python").exists():call([uv,"venv",dest,"--python",python,"--seed"])
    call([uv,"pip","install","--python",dest/"bin/python","--no-deps","--index-strategy","unsafe-best-match",
          "--extra-index-url","https://download.pytorch.org/whl/cu121","-r",HERE/"provenance/venv-quality.txt"])
    actual=installed_versions(dest/"bin/python")
    if pin_mismatches(pins,actual):raise Blocked("Quality pins do not match")
    call([uv,"pip","check","--python",dest/"bin/python"])
    call([dest/"bin/python","-c","import torch_fidelity, scipy, numpy; from torch_fidelity import FeatureExtractorInceptionV3"])
    write(lock,{"requested":spec,"actual":actual,"source":"Recorded ROBIN numerical dependencies plus torch-fidelity 0.3.0"})

def main():
    p=argparse.ArgumentParser(); p.add_argument("--config",required=True); p.add_argument("--profile",default="a100_1",choices=["a100_1","a100_2","a100_3","all"]); p.add_argument("--execute",action="store_true"); p.add_argument("--download-only",action="store_true"); p.add_argument("--quality-only",action="store_true")
    a=p.parse_args(); c=config(a.config)
    if a.download_only: download(c,a.profile)
    elif a.execute:
        if a.quality_only:setup_quality(c)
        else:setup(c,a.profile)
    else: print("Setup plan only: reproduce five recorded environments and pinned models/vendors, or --quality-only for the isolated scorer. Pass --execute on the GPU host.")

if __name__=="__main__":
    try: main()
    except (Blocked,subprocess.CalledProcessError) as e: sys.exit(f"SETUP STOPPED: {e}")
