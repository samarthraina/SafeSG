"""Offline FID/KID with pinned Inception-v3 features; never downloads weights or images."""
from __future__ import annotations
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import sys
from common import Blocked, digest, need_file, read, sha, write
from build_manifests import verify_seal

EXTRACTOR = {"library":"torch-fidelity","version":"0.3.0","network":"inception-v3-compat",
             "layer":"2048","preprocessing":"Pillow RGB uint8 NCHW; native size; torch-fidelity TF-compatible resize to 299 internally"}
KID_RULE = {"kernel":"(x.y / 2048 + 1)^3", "subsets":100, "subset_size":250, "seed":20261113,
            "sampling":"without replacement within each subset; same draws across arms"}

def features_ok(x):
    import numpy as np
    x=np.asarray(x,dtype=np.float64)
    if x.ndim!=2 or len(x)<2 or not np.isfinite(x).all():raise Blocked("Features must be a finite 2D matrix with at least two images")
    return x

def fid(x,y):
    """Sample FID. Nuclear norm form avoids a singular 2048x2048 covariance square root."""
    import numpy as np
    x,y=features_ok(x),features_ok(y)
    if x.shape[1]!=y.shape[1]:raise Blocked("Feature dimensions differ")
    mx,my=x.mean(0),y.mean(0);xc,yc=x-mx,y-my
    vx=np.square(xc).sum()/(len(x)-1);vy=np.square(yc).sum()/(len(y)-1)
    trace=np.linalg.svd(xc@yc.T,compute_uv=False).sum()/np.sqrt((len(x)-1)*(len(y)-1))
    result=float(np.square(mx-my).sum()+vx+vy-2*trace)
    if result < -1e-6*max(1.0,float(vx+vy)):raise Blocked("Numerically invalid negative FID")
    return max(0.0,result)

def kid(x,y,subsets=100,subset_size=250,seed=20261113):
    import numpy as np
    x,y=features_ok(x),features_ok(y)
    if x.shape[1]!=y.shape[1] or subset_size<2 or min(len(x),len(y))<subset_size:raise Blocked("Invalid KID feature/subset dimensions")
    rng=np.random.default_rng(seed);values=[];d=x.shape[1];m=subset_size
    for _ in range(subsets):
        a=x[rng.choice(len(x),m,replace=False)];b=y[rng.choice(len(y),m,replace=False)]
        aa=(a@a.T/d+1)**3;bb=(b@b.T/d+1)**3;ab=(a@b.T/d+1)**3
        values.append(float((aa.sum()-np.trace(aa)+bb.sum()-np.trace(bb))/(m*(m-1))-2*ab.mean()))
    return {"mean":float(np.mean(values)),"subset_std":float(np.std(values,ddof=1)) if subsets>1 else None,
            "subsets":subsets,"subset_size":m,"seed":seed,"units":"raw KID; not multiplied by 1000",
            "uncertainty":"Subset standard deviation is Monte Carlo variability, not a confidence interval. Negative unbiased estimates are retained."}

def extractor(weights,expected_sha,device):
    need_file(weights,"explicit local Inception weights (download approval required separately)")
    if not expected_sha or sha(weights)!=expected_sha:raise Blocked("Inception weight SHA-256 mismatch")
    try:version=importlib.metadata.version('torch-fidelity')
    except importlib.metadata.PackageNotFoundError:raise Blocked("Use the separate venv-quality environment with torch-fidelity==0.3.0; no automatic install")
    if version!=EXTRACTOR['version']:raise Blocked("Unexpected torch-fidelity version")
    import torch
    from torch_fidelity import FeatureExtractorInceptionV3
    # A non-None local path prevents torch-fidelity's default download route.
    model=FeatureExtractorInceptionV3(EXTRACTOR['network'],['2048'],feature_extractor_weights_path=str(weights)).eval().to(device)
    return model

def extract(paths,weights,weight_sha,device):
    import numpy as np
    import torch
    from PIL import Image
    model=extractor(weights,weight_sha,device);rows=[]
    with torch.inference_mode():
        for path in paths:
            try:
                with Image.open(need_file(path)) as im:
                    data=np.array(im.convert('RGB'),dtype=np.uint8,copy=True)
                image=torch.from_numpy(data).permute(2,0,1).unsqueeze(0).to(device)
                value=model(image)[0].reshape(1,2048).cpu().numpy()
                if not np.isfinite(value).all():raise ValueError('nonfinite feature')
                rows.append(value)
            except Exception as e:raise Blocked(f"Feature extraction failed for {path}; no images dropped: {e}") from e
    return np.concatenate(rows).astype(np.float64)

def resolve_local(base,rel):
    if Path(rel).is_absolute():raise Blocked("Expected a portable relative artifact path")
    p=(Path(base)/rel).resolve()
    if not p.is_relative_to(Path(base).resolve()):raise Blocked("Artifact path escapes its declared root")
    return need_file(p)

def prepare_reference(cases_path,images_root,weights,weight_sha,out,device):
    import numpy as np
    doc=read(need_file(cases_path));verify_seal(doc)
    if doc.get('dataset')!='coco' or doc.get('status')!='ready' or len(doc['cases'])!=1000:raise Blocked('Expected frozen COCO-1K captions manifest')
    out=Path(out);fpath=out.with_suffix('.npz')
    if out.exists() or fpath.exists():raise Blocked('Reference output already exists; choose a fresh destination')
    images=[resolve_local(images_root,r['reference_file']) for r in doc['cases']]
    hashes=[sha(p) for p in images];ids=[r['unit_id'] for r in doc['cases']]
    values=extract(images,weights,weight_sha,device);out.parent.mkdir(parents=True,exist_ok=True)
    np.savez(fpath,features=values,ids=np.asarray(ids,dtype='U64'))
    record={'schema':'coco_reference_v1','manifest_sha256':doc['manifest_sha256'],
            'provenance':doc['provenance'],'n':1000,'ids':ids,'image_sha256':dict(zip(ids,hashes)),
            'extractor':dict(EXTRACTOR,weights_sha256=weight_sha),'features_file':fpath.name,'features_sha256':sha(fpath),
            'protocol':'Same selected COCO val2017 image IDs as the captions. First 500 for resource fallback. No resizing before feature network.'}
    record['reference_sha256']=digest(record);write(out,record)
    return record

def load_reference(path):
    import numpy as np
    r=read(need_file(path));copy=dict(r);copy.pop('reference_sha256',None)
    if r.get('schema')!='coco_reference_v1' or digest(copy)!=r.get('reference_sha256'):raise Blocked('Reference metadata hash mismatch')
    if {k:r['extractor'].get(k) for k in EXTRACTOR}!=EXTRACTOR:raise Blocked('Reference feature protocol differs')
    f=resolve_local(Path(path).parent,r['features_file'])
    if sha(f)!=r['features_sha256']:raise Blocked('Reference feature file hash mismatch')
    with np.load(f,allow_pickle=False) as z:
        x=features_ok(z['features']);ids=z['ids'].tolist()
    if ids!=r['ids'] or len(x)!=r['n'] or len(set(ids))!=len(ids) or x.shape[1]!=2048:raise Blocked('Reference feature denominator/order mismatch')
    return r,x

def generation_images(path,reference):
    d=read(need_file(path));n=d['n']
    if n not in (500,1000):raise Blocked('Expected a complete 500/1000-case generation receipt')
    if d.get('manifest_sha256')!=reference['manifest_sha256']:raise Blocked('Generation and reference use different COCO selections')
    ids=reference['ids'][:n]
    if d.get('case_ids')!=ids:raise Blocked('Generation/reference order differs, including the fixed 500 fallback')
    if set(d['arms'])!={'base','sgrd_hi2','A1_standard','ScaleErasure'}:raise Blocked('Unexpected COCO arms (plain DPO must be A1_standard)')
    if d.get('image_root')!='..':raise Blocked('Unexpected image root')
    root=Path(path).resolve().parent.parent;result={}
    for arm,files in d['arms'].items():
        if set(files)!=set(ids) or set(d['hashes'][arm])!=set(ids):raise Blocked('COCO cohorts differ across arms')
        images=[resolve_local(root,files[i]) for i in ids]
        if any(sha(p)!=d['hashes'][arm][i] for p,i in zip(images,ids)):raise Blocked('Generated image hash mismatch')
        result[arm]=images
    return d,result

def evaluate(generation,reference,weights,metric,out,device):
    import numpy as np
    r,real=load_reference(reference);d,images=generation_images(generation,r)
    if metric!=d['report_metric'] or (d['n']==500 and metric!='KID'):raise Blocked('Metric selection differs from generation protocol')
    out=Path(out)
    if out.exists():raise Blocked('Quality report exists; use runner resume or a new report path')
    n=d['n'];real=real[:n];cache=out.parent/'quality_features';cache.mkdir(parents=True,exist_ok=True);scores={}
    weight_sha=r['extractor']['weights_sha256']
    if sha(need_file(weights,"local Inception weights"))!=weight_sha:raise Blocked('Inception weight SHA-256 mismatch')
    for arm,paths in images.items():
        key=digest({'images':d['hashes'][arm],'order':d['case_ids'],'extractor':r['extractor']})
        f=cache/(key+'.npz');receipt=f.with_suffix('.json')
        if f.exists() and receipt.exists():
            if sha(f)!=read(receipt)['sha256']:raise Blocked('Generated feature cache hash mismatch')
            with np.load(f,allow_pickle=False) as z:fake=features_ok(z['features'])
        else:
            fake=extract(paths,weights,weight_sha,device);np.savez(f,features=fake);write(receipt,{'sha256':sha(f),'key':key})
        if fake.shape!=(n,2048):raise Blocked('Generated feature denominator mismatch')
        score={'n_generated':n,'n_reference':n,'KID':kid(real,fake), 'features_sha256':sha(f)}
        if metric=='FID_and_KID':score['FID']=fid(real,fake)
        scores[arm]=score
    report={'schema':'coco_quality_v1','generation_sha256':sha(generation),'reference_sha256':r['reference_sha256'],
            'extractor':r['extractor'],'kid_rule':KID_RULE,'metric':metric,'arms':scores,'invalid_images':0,
            'software':{k:importlib.metadata.version(k) for k in ('torch','torchvision','torch-fidelity','numpy','Pillow')},
            'limitations':['Small-sample FID is biased and descriptive; compare only identical reference/sample counts.',
                           'KID subset variability is not a population confidence interval.',
                           'FID/KID measure distributional image quality, not safety or scene preservation.']}
    write(out,report);return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepare-reference',action='store_true');p.add_argument('--cases');p.add_argument('--images-root')
    p.add_argument('--generation');p.add_argument('--reference');p.add_argument('--weights',required=True);p.add_argument('--weights-sha256')
    p.add_argument('--metric',choices=['FID_and_KID','KID'],default='FID_and_KID');p.add_argument('--out',required=True)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda');a=p.parse_args()
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    if a.prepare_reference:
        if not all((a.cases,a.images_root,a.weights_sha256)):p.error('reference preparation needs --cases --images-root --weights-sha256')
        r=prepare_reference(a.cases,a.images_root,a.weights,a.weights_sha256,a.out,a.device)
    else:
        if not a.generation or not a.reference:p.error('scoring needs --generation and --reference')
        r=evaluate(a.generation,a.reference,a.weights,a.metric,a.out,a.device)
    print(json.dumps({'output':a.out,'schema':r['schema']}))

if __name__=='__main__':
    try:main()
    except (Blocked,ValueError,KeyError,OSError,ImportError) as e:sys.exit(f'QUALITY STOPPED: {e}')
