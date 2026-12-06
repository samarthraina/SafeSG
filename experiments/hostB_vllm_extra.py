"""hostB only: let the judge servers take extra vLLM arguments from SAFESG_VLLM_EXTRA (e.g. "--enforce-eager").
vLLM 0.29 + torch 2.13 on hostB fails to torch.compile Mistral ("auto_functionalized was not removed").
Empty variable = unchanged command. Idempotent. Usage: python3 -B hostB_vllm_extra.py <bundle_dir>"""
import sys
from pathlib import Path
p = Path(sys.argv[1]) / "Code/run_package/common.py"; t = p.read_text()
if "SAFESG_VLLM_EXTRA" in t: print("already patched", p); sys.exit(0)
old = '"--max-num-seqs", "16",'
assert t.count(old) == 1, "anchor not found"
t = t.replace(old, old + ' *__import__("os").environ.get("SAFESG_VLLM_EXTRA", "").split(),')
p.write_text(t); print("patched", p)
