"""Execution support. No imports of model libraries and no remote actions on import."""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import tarfile
import threading
import time
import urllib.request
import uuid

HERE = Path(__file__).resolve().parent

class Blocked(RuntimeError):
    pass

def read(path):
    return json.loads(Path(path).read_text())

def write(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()

def config(path):
    c = read(path)  # The distributed YAML uses the JSON subset, for dependency-free bootstrap.
    variables = {k: c[k] for k in ("project_root", "runtime_root")}
    variables.update(c["paths"])
    variables.update(bundle_root=str(Path(path).resolve().parent), package_root=str(HERE))
    for _ in range(12):
        for k, v in variables.items():
            if isinstance(v, str):
                for name, val in variables.items():
                    if isinstance(val, str):
                        v = v.replace("${" + name + "}", val)
                variables[k] = v
    c["paths"] = {k: variables[k] for k in c["paths"]}
    c.update({k: variables[k] for k in ("project_root", "runtime_root")})
    c["_config_file"] = str(Path(path).resolve())
    return c

def need_file(path, description="input"):
    if not path or not Path(path).is_file():
        raise Blocked(f"Missing {description}: {path}. Set its path in host_config.yaml (or the file passed with --config); no substitute will be selected.")
    return Path(path)

def tree_hash(root, suffixes=None):
    root = Path(root)
    return digest({str(p.relative_to(root)): sha(p) for p in sorted(root.rglob("*"))
                   if p.is_file() and "__pycache__" not in p.parts and (suffixes is None or p.suffix in suffixes)})

def source_identity(c):
    code = Path(c["paths"]["code"])
    return {"src": tree_hash(code / "src", {".py", ".json"}),
            "scripts": tree_hash(code / "scripts", {".py", ".sh"}),
            "configs": tree_hash(code / "configs", {".json", ".yaml"}),
            "package": tree_hash(HERE, {".py", ".sh"})}

def gpu_info(gpu):
    cmd = ["nvidia-smi", "-i", str(gpu), "--query-gpu=uuid,name,memory.total,memory.used,utilization.gpu", "--format=csv,noheader,nounits"]
    out = subprocess.check_output(cmd, text=True).strip().split(",")
    if len(out) != 5: raise Blocked("Expected exactly one GPU; use one GPU id or UUID per profile.")
    return {"uuid": out[0].strip(), "name": out[1].strip(), "total_gib": float(out[2])/1024,
            "used_gib": float(out[3])/1024, "utilization": float(out[4])}

class Run:
    def __init__(self, c, profile):
        self.c, self.p = c, c["profiles"][profile]
        self.profile = profile
        self.root = Path(c["paths"]["outputs"]) / profile
        self.root.mkdir(parents=True, exist_ok=True)
        self.stop = threading.Event(); self.current = "starting"; self.children = set()
        self.identity = digest({"config": {k:v for k,v in c.items() if not k.startswith("_")}, "sources": source_identity(c)})
        frozen = self.root / "run_identity.json"
        if frozen.exists() and read(frozen)["identity"] != self.identity:
            raise Blocked(f"Configuration or implementation changed. Use a new outputs directory; old results remain at {self.root}.")
        write(frozen, {"identity": self.identity, "config": c, "sources": source_identity(c)})

    def py(self, env="gen"):
        return str(Path(self.c["paths"]["envs"]) / ("venv-" + env) / "bin/python")

    def script(self, name):
        return str(Path(self.c["paths"]["code"]) / "scripts" / name)

    def env(self, generator=False):
        c = self.c; m = Path(c["paths"]["models"]); v = Path(c["paths"]["vendors"])
        env = os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES=str(self.p["gpu_id"]), CUDA_DEVICE_ORDER="PCI_BUS_ID",
                   PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1", HF_HOME=c["paths"]["hf_cache"],
                   HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                   SAFESG_MODEL_ROOT=str(m), SAFESG_ROBIN_REPO=str(v/"SyntheticVG"),
                   SAFESG_ROBIN_SAM_REPO=str(v/"segment-anything"), SAFESG_ROBIN_MODEL=str(m/"robin/model"),
                   SAFESG_ROBIN_SAM=str(m/"robin/sam_vit_h_4b8939.pth"),
                   SAFESG_ROBIN_VISION=str(m/"robin/open_clip_pytorch_model.bin"),
                   SAFESG_ROBIN_ASSET_LOCK=str(m/"robin/ASSET_LOCK.json"))
        env["PYTHONPATH"] = os.pathsep.join([str(HERE / "runtime_hooks"), str(Path(c["paths"]["code"])/"src"), str(v/"SyntheticVG"), str(v/"segment-anything")])
        if generator: env["SAFESG_ALLOCATOR_CAP_GIB"] = str(self.p["generator_cap_gib"])
        else: env.pop("SAFESG_ALLOCATOR_CAP_GIB", None)
        return env

    @contextlib.contextmanager
    def locked(self):
        info = gpu_info(self.p["gpu_id"])
        if self.p["type"] not in info["name"] or info["total_gib"] < self.p["min_total_gib"]:
            raise Blocked(f"GPU does not match profile {self.profile}: {info}")
        lock = Path(self.c["paths"]["locks"]) / (info["uuid"] + ".lock")
        lock.parent.mkdir(parents=True, exist_ok=True)
        with lock.open("a+") as f:
            try: fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError: raise Blocked("Another package job owns this physical GPU. Assign distinct GPU ids or wait.")
            if info["used_gib"] > 2:
                raise Blocked(f"GPU already uses {info['used_gib']:.1f} GiB. Existing jobs will not be stopped.")
            write(self.root/"hardware.json", info)
            thread = threading.Thread(target=self.heartbeat, daemon=True); thread.start()
            try: yield
            finally:
                self.stop.set(); thread.join(timeout=2)
                for proc in list(self.children): self.end_process(proc)
                self.status()

    def status(self, **extra):
        write(self.root/"status.json", {"profile": self.profile, "task": self.current, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **extra})

    def heartbeat(self):
        while not self.stop.is_set():
            self.status()
            self.stop.wait(self.c["execution"]["heartbeat_seconds"])

    def end_process(self, proc):
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try: proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL); proc.wait()
        self.children.discard(proc)

    def step(self, name, argv, outputs, *, inputs=(), generator=False, validate=None, prepare=None):
        """Skip only a completed, hash-matching step. Commands must themselves resume partial work."""
        outputs = [Path(p) for p in outputs]
        key = digest({"run": self.identity, "argv": [str(x) for x in argv],
                      "inputs": {str(p): sha(need_file(p)) for p in inputs}})
        receipt = self.root/"receipts"/(name + ".json")
        if receipt.exists():
            old = read(receipt)
            if old["key"] != key: raise Blocked(f"Inputs changed for {name}; use a fresh run directory.")
            if all(p.is_file() and sha(p) == old["outputs"].get(str(p)) for p in outputs):
                if validate: validate()
                return
            raise Blocked(f"Completed outputs were removed/changed for {name}. Restore them or use a fresh run directory.")
        self.current = name; self.status(); (self.root/"logs").mkdir(exist_ok=True)
        if prepare: prepare()
        started = time.monotonic(); peak = 0; samples = 0
        with (self.root/"logs"/(name+".log")).open("a") as log:
            log.write(json.dumps({"argv": list(map(str,argv)), "start_unix": time.time()})+"\n"); log.flush()
            proc = subprocess.Popen(list(map(str,argv)), cwd=self.c["paths"]["code"], env=self.env(generator), stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            self.children.add(proc)
            try:
                while proc.poll() is None:
                    try: peak = max(peak, gpu_info(self.p["gpu_id"])["used_gib"]); samples += 1
                    except (OSError, subprocess.SubprocessError, ValueError): pass
                    time.sleep(1)
            except BaseException:
                self.end_process(proc); raise
            finally: self.children.discard(proc)
        elapsed = time.monotonic()-started
        telemetry = {"seconds": elapsed, "sampled_device_peak_gib": peak, "samples": samples, "interval_seconds": 1,
                     "includes_concurrent_server": True, "exit_code": proc.returncode}
        write(self.root/"telemetry"/(name+".json"), telemetry)
        if proc.returncode:
            raise Blocked(f"{name} failed (exit {proc.returncode}). See {self.root/'logs'/(name+'.log')}; no downstream results were marked complete.")
        for p in outputs: need_file(p, name+" output")
        if validate: validate()
        write(receipt, {"key": key, "outputs": {str(p):sha(p) for p in outputs}, **telemetry})

    def fresh_step(self, name, argv, out, required, *, inputs=()):
        """Atomic publication of CPU artifacts whose upstream builder requires an empty folder."""
        out=Path(out)
        cmd=[self.py(),HERE/"worker.py","fresh-output","--out",out,"--",*argv]
        self.step(name,cmd,[out/p for p in required],inputs=inputs)

    @contextlib.contextmanager
    def server(self, judge="qwen", concurrent=False):
        key = "qwen35-27b" if judge == "qwen" else "mistral-small-3.2-24b"
        m = self.c["models"][key]; port = int(self.p["port"])
        url = f"http://127.0.0.1:{port}"
        try:
            urllib.request.urlopen(url+"/v1/models", timeout=2)
        except Exception: pass
        else: raise Blocked(f"Port {port} is already serving. Refusing to attach to an unowned server.")
        total = gpu_info(self.p["gpu_id"])["total_gib"]
        cap = self.p["concurrent_judge_cap_gib"] if concurrent else self.p["judge_cap_gib"]
        if not 0 < cap < total: raise Blocked("Invalid vLLM memory cap")
        q = m.get("quantization", "fp8")
        qargs = [] if q in (None, "none", "bf16") else ["--quantization", q]
        argv = [str(Path(self.c["paths"]["envs"])/m["env"]/"bin/vllm"), "serve", str(Path(self.c["paths"]["models"])/key),
                "--served-model-name", m["served_name"], *qargs, "--max-model-len", "8192",
                "--gpu-memory-utilization", str(cap/total), "--max-num-seqs", "16", "--limit-mm-per-prompt", '{"image":2}',
                "--host", "127.0.0.1", "--port", str(port)]
        if judge == "qwen": argv += ["--enable-prefix-caching"]
        else: argv += ["--tokenizer-mode", "mistral", "--config-format", "mistral", "--load-format", "mistral"]
        logs = self.root/"logs"; logs.mkdir(exist_ok=True)
        with (logs/f"server_{judge}.log").open("a") as log:
            proc = subprocess.Popen(argv, cwd=self.c["paths"]["code"], env=self.env(), stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            self.children.add(proc); started=time.monotonic()
            try:
                while True:
                    if proc.poll() is not None: raise Blocked(f"{judge} server failed; see {logs/f'server_{judge}.log'}")
                    try:
                        with urllib.request.urlopen(url+"/v1/models", timeout=3) as response: result=json.load(response)
                        if m["served_name"] in [x["id"] for x in result["data"]]: break
                    except Exception: pass
                    if time.monotonic()-started > self.c["execution"]["server_start_timeout_seconds"]:
                        raise Blocked(f"{judge} server startup timed out; no experiment was started.")
                    time.sleep(3)
                yield url, m
            finally:
                self.end_process(proc)
                for _ in range(30):
                    if gpu_info(self.p["gpu_id"])["used_gib"] < 2: break
                    time.sleep(1)

    def archive(self):
        self.current="complete"; self.status()
        manifest={}
        for p in sorted(self.root.rglob("*")):
            if not p.is_file() or p.is_symlink() or p.name in ("status.json", "RESULTS_MANIFEST.json") or p.name.endswith(".tmp"): continue
            if not self.c["execution"]["archive_native_states"] and p.suffix==".pt": continue
            manifest[str(p.relative_to(self.root))]={"bytes":p.stat().st_size,"sha256":sha(p)}
        write(self.root/"RESULTS_MANIFEST.json",manifest)
        archive=self.root.parent/(self.profile+"_results.tar.gz")
        temp=archive.with_suffix(".partial")
        with tarfile.open(temp,"w:gz",compresslevel=1) as tar:
            for name in manifest: tar.add(self.root/name,arcname=self.profile+"/"+name,recursive=False)
            tar.add(self.root/"RESULTS_MANIFEST.json",arcname=self.profile+"/RESULTS_MANIFEST.json")
        os.replace(temp,archive)
        write(archive.with_suffix(archive.suffix+".sha256.json"),{"sha256":sha(archive),"bytes":archive.stat().st_size})
        return archive
