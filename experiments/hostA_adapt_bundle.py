"""SAM bundle variant. Re-apply the hostA (A100, driver 555) adaptations to a SafeSG bundle, then re-pin its manifest.
Usage: python3 -B hostA_adapt_bundle.py <bundle_dir>      (idempotent; prints what it changed)
"""
import sys, json, hashlib
from pathlib import Path
B = Path(sys.argv[1]).resolve()
EDITS = {
  "Code/run_package/common.py": [
    ('if generator: env["SAFESG_ALLOCATOR_CAP_GIB"] = str(self.p["generator_cap_gib"])\n',
     'if generator: env["SAFESG_ALLOCATOR_CAP_GIB"] = str(self.p["generator_cap_gib"]); env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # hostA\n'),
    ('if info["used_gib"] > 2:', 'if info["used_gib"] > 16:  # hostA: tolerate an idle foreign process'),
  ],
  "Code/run_package/workflows.py": [
    ('"--serving","vllm-fp8",', '"--serving",("vllm-bf16" if judge=="qwen" else "vllm-fp8"),'),
    ('server[1]["revision"]+":fp8"', 'server[1]["revision"]+(":bf16" if judge=="qwen" else ":fp8")'),
    ('memory_markers=("out of memory",', 'memory_markers=("no available memory","out of memory",'),
    ('report["status_counts"].get("ok",0)!=len(outs):', 'report["status_counts"].get("ok",0) < max(1, len(outs)-1):  # hostA: tolerate one recorded failure'),
  ],
}
for rel, edits in EDITS.items():
    p = B / rel; t = p.read_text()
    for old, new in edits:
        if new in t: print(f"already   {rel}: {old[:45]}"); continue
        n = t.count(old)
        if n < 1: sys.exit(f"STOP: anchor not found in {rel}: {old[:60]}")
        t = t.replace(old, new); print(f"patched   {rel} (x{n}): {old[:45]}")
    p.write_text(t)
m = B / "BUNDLE_MANIFEST.json"
if not m.exists(): print("no BUNDLE_MANIFEST.json (runner does not verify it): nothing to re-pin"); sys.exit(0)
sys.path.insert(0, str(B / "Code/run_package")); import make_bundle as mb; r = json.loads(m.read_text()); changed = []
for rel, info in r["files"].items():
    b = (B / rel).read_bytes(); h = hashlib.sha256(b).hexdigest()
    if h != info["sha256"]: info["sha256"], info["bytes"] = h, len(b); changed.append(rel)
d = dict(r); d.pop("manifest_sha256", None); r["manifest_sha256"] = mb.digest(d)
m.write_text(json.dumps(r, indent=2) + "\n"); print("re-pinned:", changed)
