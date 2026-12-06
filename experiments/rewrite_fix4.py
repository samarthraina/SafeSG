"""Fourth rewriter fix: retries also ask the editor not to mention harm terms in safe_description at all, not even as
absent ("no injuries"), which the banned-term check rejects. Retry attempts only; first attempts unchanged. Idempotent."""
import sys
from pathlib import Path
p = Path(sys.argv[1]) / "Code/online_alignment_explainability/scripts/safesg_llm_rewrite.py"
t = p.read_text()
add = ' Do not mention blood, wounds, injuries, gore or violence in safe_description, not even to say they are absent.'
if add in t: print("already patched", p); sys.exit(0)
old = 'List at most 10 edited_relations, then write safe_description."'
assert t.count(old) == 1, "run rewrite_fix3.py first"
p.write_text(t.replace(old, old[:-1] + add + '"')); print("patched", p)
