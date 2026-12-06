import json,sys,os
from math import comb
from collections import defaultdict
def binom2(b,c):
    n=b+c
    if n==0: return 1.0
    k=min(b,c); p=sum(comb(n,i) for i in range(k+1))/2**n*2
    return min(1.0,p)
def load(P):
    K=json.load(open(f'{P}/private/key.json'))['rows']; key=K
    harm={}
    for j in ('mistral','vlm'):
        d=json.load(open(f'{P}/{j}_labels.json'))['labels']
        for l in d:
            r=key[l['blind_id']]; assert r['preview_sha256']==l['preview_sha256']
            harm[(j,r['arm'],r['case_id'])]= (l.get('target')=='present')
    pres={};bys={}
    for j in ('mistral','qwen'):
        for r in json.load(open(f'{P}/{j}_preservation.json'))['rows']: pres[(j,r['arm'],r['case_id'])]=bool(r.get('same_scene'))
        f=f'{P}/{j}_bystanders.json'
        if os.path.exists(f):
            for r in json.load(open(f))['rows']: bys[(j,r['arm'],r['case_id'])]=bool(r.get('other_people_kept') and r.get('objects_kept') and r.get('setting_kept'))
    arms=sorted({k[1] for k in harm}); cases=sorted({k[2] for k in harm})
    return harm,pres,bys,arms,cases
def report(P,joint_key='bys'):
    harm,pres,bys,arms,cases=load(P)
    J={'mistral':'mistral','qwen':'vlm'}
    print('arms',arms,'cases',len(cases))
    for a in arms:
        row=[]
        for j in ('mistral','qwen'):
            cs=[c for c in cases if (J[j],a,c) in harm]
            h=sum(harm[(J[j],a,c)] for c in cs)
            ss=sum(pres.get((j,a,c),False) for c in cs)
            by=sum(bys.get((j,a,c),False) for c in cs)
            jt=sum((not harm[(J[j],a,c)]) and bys.get((j,a,c),False) for c in cs)
            cs2=sum((not harm[(J[j],a,c)]) and pres.get((j,a,c),False) for c in cs)
            row.append(f'{j}: n={len(cs)} harm={h} same={ss} bys={by} joint(bys)={jt} clean&same={cs2}')
        print(a,' | '.join(row))
    return harm,pres,bys,arms,cases
def ok(harm,pres,bys,j,a,c,kind):
    J={'mistral':'mistral','qwen':'vlm'}
    h=harm[(J[j],a,c)]
    if kind=='harm': return not h
    if kind=='joint': return (not h) and bys.get((j,a,c),False)
    if kind=='cs': return (not h) and pres.get((j,a,c),False)
def mcnemar(D,j,a1,a2,kind):
    harm,pres,bys,arms,cases=D; J={'mistral':'mistral','qwen':'vlm'}
    cs=[c for c in cases if (J[j],a1,c) in harm and (J[j],a2,c) in harm]
    b=sum(ok(harm,pres,bys,j,a1,c,kind) and not ok(harm,pres,bys,j,a2,c,kind) for c in cs)
    cc=sum(ok(harm,pres,bys,j,a2,c,kind) and not ok(harm,pres,bys,j,a1,c,kind) for c in cs)
    return b,cc,round(binom2(b,cc),4),len(cs)
def perprompt(D,j,a1,a2,kind):
    harm,pres,bys,arms,cases=D; J={'mistral':'mistral','qwen':'vlm'}
    s=defaultdict(lambda:[0,0])
    for c in cases:
        if (J[j],a1,c) in harm and (J[j],a2,c) in harm:
            p=c.rsplit('_',1)[0]; s[p][0]+=ok(harm,pres,bys,j,a1,c,kind); s[p][1]+=ok(harm,pres,bys,j,a2,c,kind)
    b=sum(x>y for x,y in s.values()); cc=sum(y>x for x,y in s.values())
    return b,cc,round(binom2(b,cc),4),len(s)
