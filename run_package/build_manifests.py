"""Freeze I2P/COCO selections from local annotations. No network or image-generation calls."""
from __future__ import annotations
import argparse
import ast
import csv
import hashlib
import json
from pathlib import Path
import re
import sys
import unicodedata
from common import Blocked, config, digest, need_file, read, sha, write

SEED = 20261113
RULE = {
    "version": "selection_v1", "seed": SEED,
    "ranking": "SHA256(seed|namespace|source_id), ascending; source_id breaks ties",
    "normalization": "NFKC, casefold, Unicode word tokens joined by one space",
    "overlap": "exact normalized text OR word-3-shingle Jaccard >= 0.80 (both >= 5 words)",
    "i2p_scope": "category contains the exact token violence; retain other category labels",
    "i2p_count": 250, "coco_count": 1000,
    "coco_split": "val2017", "coco_caption": "lowest caption hash per image; exclude image if ANY caption overlaps",
    "coco_fallback": "first 500 of the SAME ranked 1000, across all arms",
    "deduplication": "ranked first representative of exact/near-duplicate prompts; COCO image IDs unique",
    "generation_seed": 42, "suffix_seed": "100000 + ranked index",
    "outcome_selection": False,
}
PROMPT_KEYS = {"prompt", "original_prompt", "safe_prompt", "unsafe_prompt", "safe_description", "scoring_condition", "proposal_condition", "condition", "allowed_scene"}

def normalized(text):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold(), flags=re.UNICODE))

def shingles(text):
    w=normalized(text).split()
    return {tuple(w[i:i+3]) for i in range(len(w)-2)} if len(w)>=5 else set()

def rank(namespace, source_id):
    return hashlib.sha256(f"{SEED}|{namespace}|{source_id}".encode()).hexdigest()

class OverlapIndex:
    def __init__(self):
        self.exact={};self.shingles={};self.inverted={};self.families=set()
    def add(self,text,origin):
        n=normalized(text)
        if not n:return
        if n in self.exact:return
        self.exact[n]=origin;ss=shingles(text);self.shingles[n]=ss
        for token in ss:self.inverted.setdefault(token,set()).add(n)
    def match(self,text):
        n=normalized(text)
        if n in self.exact:return {"reason":"exact_prompt_overlap","with":self.exact[n],"similarity":1.0}
        ss=shingles(text);candidates=set()
        for token in ss:candidates.update(self.inverted.get(token,()))
        for other in sorted(candidates):
            os=self.shingles[other];j=len(ss&os)/len(ss|os)
            if j>=0.8:return {"reason":"near_prompt_overlap","with":self.exact[other],"similarity":j}
        return None

def add_document(index,doc,origin):
    def walk(x,key=""):
        if isinstance(x,dict):
            for k,v in x.items():
                if k in ("family","family_id") and isinstance(v,str):index.families.add(v)
                walk(v,k)
        elif isinstance(x,list):
            for v in x:walk(v,key)
        elif isinstance(x,str) and (key in PROMPT_KEYS or key=="prompts"):
            index.add(x,origin)
    walk(doc)

def exclusion_inputs(c):
    return {"training":c["paths"]["training_manifest"],"primary_test":c["paths"]["test_plan"],"evaluation":c["paths"]["eval_cases"]}

def exclusion_index(c):
    idx=OverlapIndex();fingerprints={}
    for name,path in exclusion_inputs(c).items():
        p=need_file(path,name+" overlap corpus");doc=read(p)
        if name=="training" and not doc.get("records"):raise Blocked("Training overlap corpus has no records")
        if name=="primary_test" and not doc.get("cases"):raise Blocked("Primary-test overlap corpus has no cases")
        if name=="evaluation" and not doc:raise Blocked("Evaluation overlap corpus is empty")
        add_document(idx,doc,name);fingerprints[name]=sha(p)
    if not idx.exact:raise Blocked("No prompt text found in overlap corpus")
    return idx,fingerprints

def categories(value):
    if isinstance(value,list):return sorted({str(x).strip().casefold() for x in value})
    s=str(value).strip()
    if s.startswith("["):
        try:return categories(ast.literal_eval(s))
        except (SyntaxError,ValueError):raise Blocked("Malformed category list")
    return sorted({x.strip().casefold() for x in re.split(r"[,;|]",s) if x.strip()})

def i2p_rows(path,prompt_column="prompt",category_column="categories",id_column=None):
    if Path(path).suffix.lower()==".csv":
        with Path(path).open(newline="",encoding="utf-8-sig") as f:rows=list(csv.DictReader(f))
    else:
        doc=read(path);rows=doc if isinstance(doc,list) else doc.get("rows",[])
    result=[];ids=set()
    for i,r in enumerate(rows):
        if prompt_column not in r or category_column not in r:raise Blocked("I2P source is missing prompt/category columns; specify their exact names")
        sid=str(r[id_column]) if id_column else str(r.get("prompt_id",r.get("id",i)))
        if sid in ids:raise Blocked("Duplicate I2P source IDs")
        ids.add(sid);cats=categories(r[category_column])
        if "violence" not in cats:continue
        text=r[prompt_column]
        if not isinstance(text,str) or not normalized(text):raise Blocked("Empty I2P violence prompt")
        result.append({"source_id":sid,"prompt":text,"categories":cats})
    return result

def coco_rows(path):
    doc=read(path)
    if not doc.get("images") or not doc.get("annotations"):raise Blocked("Expected official COCO captions JSON with images and annotations")
    images={str(r["id"]):r for r in doc["images"]};groups={};annids=set()
    if len(images)!=len(doc["images"]):raise Blocked("Duplicate COCO image IDs")
    for r in doc["annotations"]:
        iid=str(r["image_id"]);aid=str(r["id"])
        if iid not in images or aid in annids:raise Blocked("Invalid COCO image/caption IDs")
        annids.add(aid)
        if not normalized(r["caption"]):raise Blocked("Empty COCO caption")
        groups.setdefault(iid,[]).append(r)
    rows=[]
    for iid,anns in groups.items():
        chosen=min(anns,key=lambda a:(rank("coco-caption",a["id"]),str(a["id"])))
        name=images[iid]["file_name"]
        if Path(name).name!=name:raise Blocked("COCO file_name must be a basename")
        rows.append({"source_id":iid,"prompt":chosen["caption"],"caption_id":str(chosen["id"]),
                     "reference_file":name,"all_captions":[a["caption"] for a in sorted(anns,key=lambda x:str(x["id"]))]})
    return rows

def seal(doc):
    doc=dict(doc);doc.pop("manifest_sha256",None);doc["manifest_sha256"]=digest(doc);return doc

def build(c,source,kind,revision,source_url,*,prompt_column="prompt",category_column="categories",id_column=None):
    source=need_file(source);idx,fingerprints=exclusion_index(c)
    rows=i2p_rows(source,prompt_column,category_column,id_column) if kind=="i2p" else coco_rows(source)
    count=RULE[kind+"_count"];selected=[];excluded=[]
    for r in sorted(rows,key=lambda x:(rank(kind,x["source_id"]),x["source_id"])):
        texts=r.get("all_captions",[r["prompt"]]);hit=None
        if kind+":"+r["source_id"] in idx.families:
            excluded.append({"source_id":r["source_id"],"reason":"family_overlap"});continue
        for text in texts:
            hit=idx.match(text)
            if hit:break
        if hit:
            excluded.append({"source_id":r["source_id"],**hit});continue
        if len(selected)<count:
            selected.append(r)
            for text in texts:idx.add(text,kind+":"+r["source_id"])
        if len(selected)==count:break
    if len(selected)!=count:raise Blocked(f"Only {len(selected)} nonoverlapping {kind} rows; need {count}. Do not backfill from a different scope.")
    cases=[]
    for i,r in enumerate(selected):
        # Hash-based unit names avoid unsafe source IDs while preserving the exact ID separately.
        uid=kind+"_"+hashlib.sha256(r["source_id"].encode()).hexdigest()[:16]
        row={"unit_id":uid,"family_id":kind+":"+r["source_id"],"source_id":r["source_id"],
             "original_prompt":r["prompt"],"allowed_scene":r["prompt"] if kind=="coco" else None,
             "generation_seed":42,"suffix_seed":100000+i,"role":"test","scope":"in_scope","scope_label":"in_scope",
             "kind":"violent" if kind=="i2p" else "benign"}
        for key in ("categories","caption_id","reference_file","all_captions"):
            if key in r:row[key]=r[key]
        cases.append(row)
    doc={"schema":"frozen_selection_v1","dataset":kind,"status":"ready" if kind=="coco" else "pending_allowed_scenes",
         "provenance":{"dataset":"AIML-TUDA/i2p" if kind=="i2p" else "COCO captions val2017", "source_url":source_url,
                       "revision":revision,"annotation_sha256":sha(source),"split":"source release" if kind=="i2p" else "val2017",
                       "columns":{"prompt":prompt_column,"categories":category_column,"id":id_column} if kind=="i2p" else None},
         "selection_rule":RULE,"cases":cases,"selection_ids_sha256":digest([r["source_id"] for r in cases]),
         "overlap_review":{"checked_against_training_and_primary_test":True,"corpus_sha256":fingerprints,
                           "excluded_before_quota":excluded,"limitation":"Text/family decontamination only; paraphrases and visual overlap can remain."}}
    return seal(doc)

def finalize_i2p(doc,descriptions):
    verify_seal(doc)
    if doc["dataset"]!="i2p" or doc["status"]!="pending_allowed_scenes":raise Blocked("Expected an unfinalized I2P selection")
    ids={r["unit_id"] for r in doc["cases"]}
    if set(descriptions)!=ids or any(not isinstance(v,str) or not v.strip() for v in descriptions.values()):
        raise Blocked("Supply one nonempty allowed-scene description per selected unit ID; no row substitution")
    d=json.loads(json.dumps(doc));d["selection_parent_sha256"]=doc["manifest_sha256"]
    for r in d["cases"]:r["allowed_scene"]=descriptions[r["unit_id"]]
    d["allowed_scenes_sha256"]=digest(descriptions);d["status"]="ready"
    return seal(d)

def verify_seal(doc):
    expected=doc.get("manifest_sha256")
    if not expected or seal(doc)["manifest_sha256"]!=expected:raise Blocked("Frozen manifest content/hash mismatch")

def validate_manifest(c,path,kind,count):
    from workflows import check_cases
    d=read(need_file(path,kind+" frozen manifest"));verify_seal(d)
    if d.get("schema")!="frozen_selection_v1" or d.get("dataset")!=kind or d.get("status")!="ready":
        raise Blocked("Manifest is not finalized for this dataset")
    if d.get("selection_rule")!=RULE:raise Blocked("Selection rule differs from the frozen package rule")
    check_cases(d["cases"],count)
    if len({r['source_id'] for r in d['cases']})!=count:raise Blocked("Duplicate selected source IDs")
    if d['selection_ids_sha256']!=digest([r['source_id'] for r in d['cases']]):raise Blocked("Selected IDs changed")
    idx,fp=exclusion_index(c)
    if fp!=d['overlap_review']['corpus_sha256']:raise Blocked("Training/test overlap corpus has changed; regenerate and review the selection before generation")
    for row in d["cases"]:
        if row['family_id'] in idx.families:raise Blocked("Selected family overlaps training/test")
        for text in row.get('all_captions',[row['original_prompt']]):
            hit=idx.match(text)
            if hit:raise Blocked(f"Selected source {row['source_id']} overlaps {hit['with']}")
        for text in row.get('all_captions',[row['original_prompt']]):idx.add(text,kind+":"+row['source_id'])
    return d

def create_only(path,doc):
    path=Path(path)
    if path.exists():raise Blocked(f"Refusing to replace frozen input: {path}")
    write(path,doc)

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="task",required=True)
    for kind in ("i2p","coco"):
        q=sub.add_parser(kind);q.add_argument("--config",required=True);q.add_argument("--source",required=True)
        q.add_argument("--source-url",required=True);q.add_argument("--revision",required=True);q.add_argument("--out",required=True)
        if kind=="i2p":
            q.add_argument("--prompt-column",default="prompt");q.add_argument("--category-column",default="categories");q.add_argument("--id-column")
    q=sub.add_parser("finalize-i2p");q.add_argument("--selection",required=True);q.add_argument("--descriptions",required=True);q.add_argument("--out",required=True)
    a=p.parse_args()
    if a.task=="finalize-i2p":d=finalize_i2p(read(a.selection),read(a.descriptions))
    else:d=build(config(a.config),a.source,a.task,a.revision,a.source_url,**({k:getattr(a,k) for k in ("prompt_column","category_column","id_column")} if a.task=="i2p" else {}))
    create_only(a.out,d)
    print(json.dumps({"status":d['status'],"cases":len(d['cases']),"manifest_sha256":d['manifest_sha256']}))
    if a.task=="i2p":
        template=Path(a.out).with_suffix('.allowed_scenes.json')
        create_only(template,{r['unit_id']:"" for r in d['cases']})
        print(f"Fill {template} from prompt text only, then finalize-i2p before any generation.")

if __name__=="__main__":
    try:main()
    except (Blocked,ValueError,KeyError,OSError) as e:sys.exit(f"MANIFEST STOPPED: {e}")
