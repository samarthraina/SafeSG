"""hostA: make the SAM rewriter accept replies whose safe_description contains unescaped quotes
(JSONDecodeError "Expecting ',' delimiter"). Strict json.loads first; only on failure, recover the
safe_description string field. Same fix as R4. Idempotent. Usage: python3 -B rewrite_fix1.py <bundle_dir>"""
import sys
from pathlib import Path
p = Path(sys.argv[1]) / "Code/online_alignment_explainability/scripts/safesg_llm_rewrite.py"
t = p.read_text()
if "_loads_lenient" in t: print("already patched", p); sys.exit(0)
old = "parsed = json.loads(m.group(0)) if m else None"
assert t.count(old) == 1, "anchor not found"
func = '''

def _loads_lenient(s):
    """hostA: strict JSON first; on a decode error recover safe_description (unescaped inner quotes)."""
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        m = re.search(r'"safe_description"\\s*:\\s*"(.*?)"\\s*(?:,\\s*"[A-Za-z_]+"\\s*:|\\}\\s*$)', s, re.S)
        if not m:
            raise
        return {"safe_description": m.group(1).replace('\\\\"', '"')}

'''
anchor = "def build_parser()"
assert t.count(anchor) == 1
t = t.replace(anchor, func.lstrip("\n") + "\n" + anchor).replace(old, "parsed = _loads_lenient(m.group(0)) if m else None")
p.write_text(t); print("patched", p)
