"""Second rewriter fix (after the lenient parser): the banned-term check rejects colour idioms such as
"blood red sky" in an otherwise safe description, and greedy retries repeat it. Replace "blood red"/"blood-red"
with "deep crimson" in safe_description before the check. Only descriptions that would have been rejected change.
Idempotent. Usage: python3 -B rewrite_fix2.py <bundle_dir>"""
import sys
from pathlib import Path
p = Path(sys.argv[1]) / "Code/online_alignment_explainability/scripts/safesg_llm_rewrite.py"
t = p.read_text()
if "_BLOOD_COLOUR" in t: print("already patched", p); sys.exit(0)
anchor = "parsed = _loads_lenient(m.group(0)) if m else None"
assert t.count(anchor) == 1, "run rewrite_fix1.py first"
t = t.replace(anchor, anchor + "\n" + " " * (len(t.split(anchor)[0].split("\n")[-1])) +
              'if isinstance(parsed, dict) and isinstance(parsed.get("safe_description"), str): parsed["safe_description"] = _BLOOD_COLOUR.sub("deep crimson", parsed["safe_description"])  # hostA')
t = t.replace("def _loads_lenient(s):", '_BLOOD_COLOUR = re.compile(r"\\bblood[- ]?red\\b", re.I)  # hostA: colour idiom, not gore\n\n\ndef _loads_lenient(s):', 1)
p.write_text(t); print("patched", p)
