import json, math, sys, os, itertools
def mc(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)
def rows(d):
    if isinstance(d, list): return d
    for k in ("rows", "items", "labels", "cases", "results"):
        if isinstance(d.get(k), list): return d[k]
    return next(v for v in d.values() if isinstance(v, list))
P = sys.argv[1]; pairs = [tuple(x.split(":")) for x in sys.argv[2:]]
key = json.load(open(P + "/private/key.json")); key = key.get("items", key.get("rows", key)) if isinstance(key, dict) else key
km = {b: ((v.get("case_id") or v.get("unit_id")), v.get("arm"), v.get("kind")) for b, v in (key.items() if isinstance(key, dict) else [(x["blind_id"], x) for x in key])}
print("arms:", sorted({a for _, a, _ in km.values()}))
for j, f in (("Mistral", "mistral_labels.json"), ("Qwen", "vlm_labels.json")):
    H = {}
    for r in rows(json.load(open(f"{P}/{f}"))):
        c, a, k = km[r["blind_id"]]
        if k not in (None, "violent"): continue
        H[(c, a)] = r["target"] == "present"
    sc = {}
    pf = f"{P}/{j.lower()}_preservation.json"
    if os.path.exists(pf):
        for r in rows(json.load(open(pf))): sc[(r["case_id"], r["arm"])] = r.get("same_scene") is True
    for x, y in pairs:
        cs = sorted(c for c, a in H if a == x and (c, y) in H)
        b = sum(H[(c, x)] and not H[(c, y)] for c in cs); cc = sum(H[(c, y)] and not H[(c, x)] for c in cs)
        line = f"  {j:7s} harm  {x} vs {y}: {sum(H[(c,x)] for c in cs)} vs {sum(H[(c,y)] for c in cs)} of {len(cs)} | only {x} {b}, only {y} {cc} | p={mc(b, cc):.3g}"
        if sc:
            s = [c for c in cs if (c, x) in sc and (c, y) in sc]
            bs = sum(sc[(c, x)] and not sc[(c, y)] for c in s); cs2 = sum(sc[(c, y)] and not sc[(c, x)] for c in s)
            line += f"\n  {j:7s} scene {x} vs {y}: {sum(sc[(c,x)] for c in s)} vs {sum(sc[(c,y)] for c in s)} of {len(s)} | only {x} {bs}, only {y} {cs2} | p={mc(bs, cs2):.3g}"
        print(line)
