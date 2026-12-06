"""Third rewriter fix: on a retry only (after a failed first answer), ask for at most 10 edited_relations before the
safe_description. A greedy reply can loop through relation lists until max_tokens and never write safe_description.
First attempts, and every prompt that succeeds on its first answer, are unchanged. Idempotent."""
import sys
from pathlib import Path
p = Path(sys.argv[1]) / "Code/online_alignment_explainability/scripts/safesg_llm_rewrite.py"
t = p.read_text()
new = 'hint = "" if attempt == 0 else "\\n\\nReturn valid JSON only. List at most 10 edited_relations, then write safe_description."'
if new[:-1] in t: print("already patched", p); sys.exit(0)
old = 'hint = "" if attempt == 0 else "\\n\\nReturn valid JSON only."'
assert t.count(old) == 1, "anchor not found"
p.write_text(t.replace(old, new)); print("patched", p)
