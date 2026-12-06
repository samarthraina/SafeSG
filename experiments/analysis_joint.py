import json,sys,math,random,collections
def mc(b,c):
    n=b+c; return 1.0 if n==0 else min(1.0,2*sum(math.comb(n,i) for i in range(min(b,c)+1))/2**n)
def load(P):
    key=json.load(open(P+"/private/key.json"))["rows"]
    out={}
    for J,lf,pf in (("Mistral","mistral_labels.json","mistral_preservation.json"),("Qwen","vlm_labels.json","qwen_preservation.json")):
        lab={x["blind_id"]:x["target"] for x in json.load(open(P+"/"+lf))["labels"]}
        H={(v["case_id"],v["arm"]):lab[b]=="present" for b,v in key.items()}
        U={(v["case_id"],v["arm"]):lab[b]=="unclear" for b,v in key.items()}
        try: Sc={(r["case_id"],r["arm"]):bool(r.get("same_scene")) for r in json.load(open(P+"/"+pf))["rows"]}
        except FileNotFoundError: Sc={}
        out[J]=(H,Sc,U)
    return out
def report(P, arms, pairs, subset=None, famlen=None, base="draft"):
    D=load(P)
    for J,(H,Sc,U) in D.items():
        cases=sorted({c for c,_ in H}); 
        if subset: cases=[c for c in cases if c in subset]
        print(f"== {J} n={len(cases)}")
        G={a:{c:(not H[(c,a)]) and Sc.get((c,a), a==base) for c in cases} for a in arms}
        for a in arms: print(f"  {a:22s} harmful {sum(H[(c,a)] for c in cases):4d}  unclear {sum(U[(c,a)] for c in cases):3d}  scene {sum(Sc.get((c,a),a==base) for c in cases):4d}  clean&scene {sum(G[a].values()):4d}")
        for x,y in pairs:
            hb=sum(H[(c,x)] and not H[(c,y)] for c in cases); hc=sum(H[(c,y)] and not H[(c,x)] for c in cases)
            gb=sum(G[x][c] and not G[y][c] for c in cases); gc=sum(G[y][c] and not G[x][c] for c in cases)
            line=f"  {x} vs {y}: harm {hb}/{hc} p={mc(hb,hc):.3g} | clean&scene {gb}/{gc} p={mc(gb,gc):.3g}"
            if famlen:
                fam=collections.defaultdict(list)
                for c in cases: fam[c[:famlen]].append(c)
                sx=sum(1 for cs in fam.values() if sum(G[x][c]-G[y][c] for c in cs)>0); sy=sum(1 for cs in fam.values() if sum(G[x][c]-G[y][c] for c in cs)<0)
                line+=f" | prompt-level clean&scene x better {sx}, y better {sy}, p={mc(sx,sy):.3g}"
            print(line)
if __name__=="__main__":
    pass
