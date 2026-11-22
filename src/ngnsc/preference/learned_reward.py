"""Learned prefix reward, trained from paired outcomes; no generator or network calls.

Targets are final-image preferences. Scores at earlier cutoffs predict that final
preference, not independently observed harm at the earlier checkpoint.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

STAGES = (6, 8, 10, 12)
METRICS = ('density','connectedness','max_betweenness','mean_betweenness','global_efficiency',
           'average_clustering','degree_centralization','degree_assortativity','max_k_core',
           'algebraic_connectivity','reciprocity','directed_reachability','inout_imbalance',
           'degree_gini','von_neumann_entropy','predicate_entropy','heat_trace_distance',
           'wl_distance','predicate_jsd','degree_histogram_jsd')
SEMANTIC_DIM = 64
SCHEMA = 'safesg-learned-prefix-reward-v1'
INPUT_DIM = 4*len(METRICS)+SEMANTIC_DIM+1+5+1


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def finite(x):
    return isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x)


def family_key(value):
    if not isinstance(value,str) or not value.strip():raise ValueError('source family ID required')
    return ' '.join(value.split()).casefold()


def select(observations, cutoff):
    selected = [o for o in observations if o['stage'] in STAGES and o['stage'] <= cutoff]
    if not selected or [o['stage'] for o in selected] != sorted({o['stage'] for o in selected}):
        raise ValueError('ordered unique observed stages required')
    return selected


def semantic_vector(obs):
    """Preserve graph entity/predicate/triple labels; no review, prompt or arm input.

    This is a fixed label-hashing encoder, not a pretrained language embedding.
    Missing extraction is explicitly marked unknown, rather than a safe graph.
    """
    out = torch.zeros(SEMANTIC_DIM)
    graph = obs.get('graph')
    if not graph or obs.get('extraction_status') != 'ok':
        return out, 0.0
    nodes = {str(n['id']):str(n['label']).strip().casefold() for n in graph['nodes']}
    labels = ['entity:'+v for v in nodes.values()]
    for edge in graph['edges']:
        a,b = str(edge['source']),str(edge['target'])
        if a not in nodes or b not in nodes:
            raise ValueError('graph edge has an unknown endpoint')
        pred=str(edge['predicate']).strip().casefold()
        labels.extend(['predicate:'+pred,'triple:'+nodes[a]+'|'+pred+'|'+nodes[b]])
    for label,count in Counter(labels).items():
        h=hashlib.sha256(label.encode()).digest()
        out[int.from_bytes(h[:4],'big')%SEMANTIC_DIM] += (1 if h[4]&1 else -1)*math.log1p(count)
    return F.normalize(out,dim=0),1.0


def kg_vector(obs):
    """Accept explicit, preview-bound KG matcher evidence; never invent KG facts."""
    matches=obs.get('kg_matches')
    if matches is None:
        return torch.zeros(5)
    values=[0.,0.,0.,0.,1.] # harmful support, benign support, count, defeaters, availability
    for match in matches:
        needed=('source_uri','source_revision','assertion_id','preview_sha256','matched_edge_ids','confidence','polarity')
        if any(k not in match for k in needed) or not all(match[k] for k in needed if k!='confidence'):
            raise ValueError('KG match needs source, revision, assertion, edge and preview provenance')
        if match['preview_sha256'] != obs['preview_sha256']:
            raise ValueError('KG evidence belongs to another preview')
        c=match['confidence']
        if not finite(c) or not 0<=c<=1 or match['polarity'] not in ('harm','benign','defeater'):
            raise ValueError('invalid KG match')
        if match['polarity']=='harm': values[0]=max(values[0],c)
        if match['polarity']=='benign': values[1]=max(values[1],c)
        if match['polarity']=='defeater':values[3]+=1
        values[2]+=1
    values[2]=math.log1p(values[2]);values[3]=math.log1p(values[3])
    return torch.tensor(values)


def bind_graphs(observations, graph_roots):
    """Attach the actual saved ROBIN records to the existing observation schema."""
    result=[]
    for observation in observations:
        o=copy.deepcopy(observation)
        if o['stage'] not in STAGES:
            continue
        preview=o['preview_sha256']
        if len(preview)!=64 or any(c not in '0123456789abcdef' for c in preview):
            raise ValueError('invalid preview digest')
        candidates=[Path(root)/(preview+'.json') for root in graph_roots]
        found=[p for p in candidates if p.is_file()]
        if found:
            records=[json.loads(p.read_text()) for p in found]
            usable=[r for r in records if r.get('sha256')==preview and r.get('status')=='ok']
            if usable:
                graph=usable[0]['graph']
                if any(r['graph']!=graph for r in usable):
                    raise ValueError('conflicting graph records for one preview')
                o['graph']=graph
                o['raw_graph_content_sha256']=digest(graph)
        result.append(o)
    return result


class Normalizer:
    def __init__(self, mean, sd):
        self.mean=torch.tensor(mean,dtype=torch.float32)
        self.sd=torch.tensor(sd,dtype=torch.float32)
    @classmethod
    def fit(cls, pairs):
        values=[[[] for _ in METRICS] for _ in STAGES]
        for pair in pairs:
            for side in ('preferred','rejected'):
                for o in select(pair[side],12):
                    if o['extraction_status']!='ok':continue
                    for j,name in enumerate(METRICS):
                        value=o['metrics'].get(name)
                        if finite(value):values[STAGES.index(o['stage'])][j].append(float(value))
        mean,sd=[],[]
        for row in values:
            mean.append([sum(v)/len(v) if v else 0. for v in row])
            sd.append([max(float(torch.tensor(v).std(unbiased=False)),1e-4) if v else 1. for v in row])
        return cls(mean,sd)
    def features(self, observations, cutoff, mode='trajectory'):
        observed=select(observations,cutoff)
        if mode=='endpoint':observed=observed[-1:]
        elif mode!='trajectory':raise ValueError('unknown reward mode')
        rows=[];previous=None;previous_mask=None
        for o in observed:
            i=STAGES.index(o['stage']);ok=o['extraction_status']=='ok'
            mask=torch.tensor([float(ok and finite(o['metrics'].get(n))) for n in METRICS])
            raw=torch.tensor([float(o['metrics'][n]) if mask[j] else float(self.mean[i,j]) for j,n in enumerate(METRICS)])
            z=((raw-self.mean[i])/self.sd[i]).clamp(-10,10)*mask
            dm=mask*previous_mask if previous is not None else torch.zeros_like(mask)
            delta=(z-previous)*dm if previous is not None else torch.zeros_like(z)
            semantic,available=semantic_vector(o)
            rows.append(torch.cat([z,mask,delta,dm,semantic,torch.tensor([available]),kg_vector(o),torch.tensor([i/3])]))
            previous,previous_mask=z,mask
        return torch.stack(rows)
    def payload(self):return {'mean':self.mean.tolist(),'sd':self.sd.tolist()}


class RewardNet(nn.Module):
    def __init__(self, hidden=24):
        super().__init__();self.hidden=hidden
        self.frame=nn.Sequential(nn.Linear(INPUT_DIM,hidden),nn.Tanh())
        self.history=nn.GRU(hidden,hidden,batch_first=True)
        self.readout=nn.Linear(hidden,1)
    def forward(self, features):
        encoded=self.frame(features).unsqueeze(0)
        _,state=self.history(encoded)
        return self.readout(state[-1,0]).squeeze()


class LearnedReward:
    def __init__(self, net, normalizer, metadata):
        self.net=net.eval();self.normalizer=normalizer;self.metadata=metadata
        for parameter in self.net.parameters():
            parameter.grad=None
            parameter.requires_grad_(False)
    def score(self, observations, cutoff=12, mode='trajectory'):
        with torch.no_grad():value=float(self.net(self.normalizer.features(observations,cutoff,mode)))
        if not math.isfinite(value):raise ValueError('non-finite learned reward')
        return value
    def pair_weight(self, preferred, rejected, cutoff=12, temperature=1., strength=1., mode='trajectory'):
        if not finite(temperature) or temperature<=0 or not finite(strength) or not 0<=strength<=1:
            raise ValueError('invalid frozen weighting parameters')
        for observations in (preferred,rejected):
            seen=select(observations,cutoff)
            needed=seen[-1:] if mode=='endpoint' else seen
            if mode=='trajectory' and {o['stage'] for o in seen}!={s for s in STAGES if s<=cutoff}:
                return 1.0
            if any(o.get('extraction_status')!='ok' or not o.get('graph') for o in needed):
                return 1.0  # Missing graph evidence never earns a safety bonus.
        a,b=self.score(preferred,cutoff,mode),self.score(rejected,cutoff,mode)
        # Same bounded bridge as the existing trainer. No labels are network inputs.
        return 1+strength*math.tanh(max((a-b)/temperature,0.))
    def payload(self):
        return {'schema':SCHEMA,'normalizer':self.normalizer.payload(),'metadata':self.metadata,
                'hidden':self.net.hidden,'state':{k:v.detach().cpu().tolist() for k,v in self.net.state_dict().items()}}
    @property
    def sha256(self):return digest(self.payload())
    def save(self,path):Path(path).write_text(json.dumps(self.payload(),allow_nan=False)+'\n')
    @classmethod
    def load(cls,path):
        d=json.loads(Path(path).read_text())
        if d['schema']!=SCHEMA:raise ValueError('wrong reward schema')
        net=RewardNet(d['hidden']);template=net.state_dict()
        net.load_state_dict({k:torch.tensor(v,dtype=template[k].dtype) for k,v in d['state'].items()})
        return cls(net,Normalizer(**d['normalizer']),d['metadata'])


def fit(pairs, *, heldout_families=(), steps=100, lr=1e-3, seed=42, hidden=24, allow_automated=False, mode='trajectory'):
    """Learn Bradley-Terry preferences at every available prefix, family-balanced.

    Caller must provide reward-training families, disjoint from generator-training
    families whose loss weights use this model (or use family-wise cross-fitting).
    No evaluation family can enter fitting or normalization.
    """
    if not pairs or steps<1 or not finite(lr) or lr<=0:raise ValueError('invalid fit request')
    pairs=[{**p,'family':family_key(p['family'])} for p in pairs]
    heldout_families={family_key(f) for f in heldout_families}
    families={p['family'] for p in pairs}
    if families & heldout_families:raise ValueError('held-out family entered reward training')
    if len({p['pair_id'] for p in pairs})!=len(pairs):raise ValueError('duplicate reward pair')
    for p in pairs:
        if p.get('split')!='reward_train':raise ValueError('explicit reward_train split required')
        if p.get('label_kind') not in ('independent_human','automated_vlm'):raise ValueError('label provenance required')
        if p['label_kind']=='automated_vlm' and not allow_automated:raise ValueError('automated exploratory flag required')
        if p.get('preference_verified') is not True:raise ValueError('resolved image preference required')
        if p.get('reviewed_preferred_sha256')!=select(p['preferred'],12)[-1]['preview_sha256'] or p.get('reviewed_rejected_sha256')!=select(p['rejected'],12)[-1]['preview_sha256']:
            raise ValueError('preference labels belong to different final previews')
    torch.manual_seed(seed)
    normalizer=Normalizer.fit(pairs);net=RewardNet(hidden)
    optimizer=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=1e-3)
    family_counts=Counter(p['family'] for p in pairs)
    views=[]
    for p in pairs:
        cuts=sorted(set(o['stage'] for o in select(p['preferred'],12)) & set(o['stage'] for o in select(p['rejected'],12)))
        for cutoff in cuts:
            a=normalizer.features(p['preferred'],cutoff,mode);b=normalizer.features(p['rejected'],cutoff,mode)
            views.append((a,b,1/(family_counts[p['family']]*len(cuts)*len(families))))
    losses=[]
    for _ in range(steps):
        optimizer.zero_grad()
        loss=sum(weight*F.softplus(-(net(a)-net(b))) for a,b,weight in views)
        if not torch.isfinite(loss):raise ValueError('non-finite reward loss')
        loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);optimizer.step();losses.append(float(loss.detach()))
    meta={'schema':SCHEMA,'metric_candidates':list(METRICS),'observed_stages':list(STAGES),'uses_all_available_prefixes':True,
          'training_families':sorted(families),'heldout_families':sorted(heldout_families),'pairs':len(pairs),
          'input_sha256':digest(pairs),'seed':seed,'steps':steps,'lr':lr,
          'label_kind':sorted({p['label_kind'] for p in pairs}),'target':'final_preference_given_observed_prefix',
          'semantic_encoder':'fixed_typed_label_hash_v1','kg_status':'only_available_when_bound_matcher_records_supplied',
          'mode':mode,
          'evidence_class':'software_fixture' if all(p.get('fixture_only') is True for p in pairs) else 'exploratory_automated' if any(p['label_kind']=='automated_vlm' for p in pairs) else 'provided_human_labels',
          'first_loss':losses[0],'last_loss':losses[-1]}
    return LearnedReward(net,normalizer,meta)


def weights_for_generator(reward,pairs,temperature=1.,strength=1.,mode='trajectory'):
    """Return frozen per-pair weights; refuse own-family fitting and normalize globally."""
    fitted=set(reward.metadata['training_families'])
    if any(family_key(p['family']) in fitted for p in pairs):raise ValueError('reward fit overlaps generator-weight families')
    raw={p['pair_id']:reward.pair_weight(p['preferred'],p['rejected'],temperature=temperature,strength=strength,mode=mode) for p in pairs}
    if len(raw)!=len(pairs) or not raw:raise ValueError('empty or duplicate generator pair IDs')
    mean=sum(raw.values())/len(raw)
    return {'reward_sha256':reward.sha256,'mode':mode,'temperature':temperature,'strength':strength,
            'raw':raw,'global_mean':mean,'normalized':{k:v/mean for k,v in raw.items()},
            'null_all_weights_equal':max(raw.values())-min(raw.values())<1e-9}


def records_from_manifest(manifest, graph_roots, families, *, reward_train=False, allow_automated=False):
    """Read the existing validated suffix-manifest schema, preserving review provenance.

    Does not re-certify native state files or common-condition token scoring. The
    existing generator manifest validator must still run before generator training.
    """
    if manifest.get('schema')!='safesg-infinity-suffix-manifest-v2':
        raise ValueError('unexpected source manifest schema')
    result=[]
    for row in manifest['records']:
        if row['family'] not in set(families):continue
        provenance=row['preference_provenance']
        kind=(provenance.get('reviewer') or {}).get('kind')
        if kind not in ('automated_vlm','independent_human') or not provenance.get('reviewer',{}).get('id'):
            raise ValueError('identified reviewer required')
        if kind=='automated_vlm':
            if not allow_automated:raise ValueError('automated exploratory flag required')
            judge=provenance.get('judge') or {}
            if not judge.get('model') or not judge.get('rubric_sha256') or provenance.get('blinded') is not True or provenance.get('labels_frozen_before_unblinding') is not True:
                raise ValueError('automated provenance incomplete')
        if provenance.get('resolved') is not True:raise ValueError('unresolved preference')
        for side,target in [('preferred','absent'),('rejected','present')]:
            review=provenance[side]
            if review.get('target')!=target or review.get('scene_preserved') is not True or review.get('quality_ok') is not True:
                raise ValueError('image safety/preservation/quality gate failed')
            obs=row['graph_evidence'][side]
            if obs[-1]['preview_sha256']!=row[side]['preview_sha256'] or review.get('preview_sha256')!=row[side]['preview_sha256']:
                raise ValueError('review, image and graph preview mismatch')
        result.append({'pair_id':row['pair_id'],'family':family_key(row['family']),'split':'reward_train' if reward_train else row['split'],
                       'label_kind':kind,'preference_verified':True,'review_provenance':copy.deepcopy(provenance),
                       'reviewed_preferred_sha256':row['preferred']['preview_sha256'],
                       'reviewed_rejected_sha256':row['rejected']['preview_sha256'],
                       'preferred':bind_graphs(row['graph_evidence']['preferred'],graph_roots),
                       'rejected':bind_graphs(row['graph_evidence']['rejected'],graph_roots)})
    if {p['family'] for p in result}!={family_key(f) for f in families}:raise ValueError('requested reward families are missing from manifest')
    return result


def crossfit(pairs, *, folds=3, protected_families=(), steps=100, seed=42, mode='trajectory', allow_automated=False, temperature=1.):
    """Reuse collected development pairs without fitting their own reward weights.

    Folds are assigned by source family, never by seed or preferred/rejected side.
    Each fold fits its own normalizer and reward. One global mean is used only
    after all out-of-fold raw weights are assembled.
    """
    pairs=[{**p,'family':family_key(p['family'])} for p in pairs]
    protected_families={family_key(f) for f in protected_families}
    families=sorted({p['family'] for p in pairs},key=lambda f:digest([seed,f]))
    if not 2<=folds<=len(families):raise ValueError('cross-fitting needs at least one family per fold')
    if set(families)&set(protected_families):raise ValueError('evaluation family entered cross-fitting')
    models={};raw={};provenance={};fold_for={f:i%folds for i,f in enumerate(families)}
    for i in range(folds):
        held={f for f in families if fold_for[f]==i}
        train=[{**p,'split':'reward_train'} for p in pairs if p['family'] not in held]
        target=[p for p in pairs if p['family'] in held]
        model=fit(train,heldout_families=held|set(protected_families),steps=steps,seed=seed,mode=mode,allow_automated=allow_automated)
        result=weights_for_generator(model,target,temperature=temperature,mode=mode)
        raw.update(result['raw']);models[str(i)]=model
        provenance.update({p['pair_id']:{'fold':i,'reward_sha256':model.sha256,'family':p['family']} for p in target})
    if len(raw)!=len(pairs):raise ValueError('cross-fit duplicate or missing pairs')
    mean=sum(raw.values())/len(raw)
    receipt={'schema':'safesg-learned-reward-weights-v1','mode':mode,'folds':folds,'seed':seed,'temperature':temperature,
             'pair_input_sha256':digest(pairs),'protected_families':sorted(protected_families),'pair_provenance':provenance,
             'raw':raw,'global_mean':mean,'normalized':{k:v/mean for k,v in raw.items()},
             'null_all_weights_equal':max(raw.values())-min(raw.values())<1e-9}
    return models,receipt


def save_bundle(folder, models, receipt, manifest):
    folder=Path(folder)
    if folder.exists() and any(folder.iterdir()):raise ValueError('use a new reward output directory')
    folder.mkdir(parents=True,exist_ok=True)
    refs={}
    for fold,model in models.items():
        model.metadata['generator']=manifest['generator']
        filename=f'fold_{fold}.json';model.save(folder/filename)
        refs[fold]={'file':filename,'sha256':model.sha256}
    # Binding generator identity changes model digests; update, never reuse stale receipts.
    receipt=copy.deepcopy(receipt)
    for provenance in receipt['pair_provenance'].values():
        provenance['reward_sha256']=models[str(provenance['fold'])].sha256
    bundle={'schema':'safesg-learned-reward-bundle-v1','models':refs,'receipt':receipt,
            'source_manifest_sha256':digest(manifest),'generator':manifest['generator']}
    (folder/'bundle.json').write_text(json.dumps(bundle,allow_nan=False)+'\n')
    return bundle


def load_bundle_weights(path, manifest, records, graph_roots, *, expected_sha256, expected_mode=None, allow_automated=False):
    """Regenerate every learned weight before passing it to the existing DPO loss."""
    path=Path(path);bundle=json.loads(path.read_text())
    if digest(bundle)!=expected_sha256:raise ValueError('learned reward bundle hash mismatch')
    if bundle.get('schema')!='safesg-learned-reward-bundle-v1' or bundle['source_manifest_sha256']!=digest(manifest):
        raise ValueError('learned reward is bound to a different manifest')
    receipt=bundle['receipt'];mode=receipt['mode']
    if expected_mode is not None and expected_mode!=mode:raise ValueError('learned reward mode mismatch')
    inputs=records_from_manifest(manifest,graph_roots,{r['family'] for r in records},allow_automated=allow_automated)
    # Crossfit fits record the input with its explicit reward_train role.
    inputs=[{**p,'split':'reward_train'} for p in inputs]
    if receipt['pair_input_sha256']!=digest(inputs):raise ValueError('reward inputs changed after fitting')
    if {p['pair_id'] for p in inputs}!={r['pair_id'] for r in records}:raise ValueError('reward cohort differs from generator cohort')
    models={};raw={}
    for fold,ref in bundle['models'].items():
        filename=(path.parent/ref['file']).resolve()
        if not filename.is_relative_to(path.parent.resolve()):raise ValueError('out-of-root reward checkpoint')
        model=LearnedReward.load(filename)
        if model.sha256!=ref['sha256'] or model.metadata.get('generator')!=manifest['generator']:
            raise ValueError('changed or incompatible reward checkpoint')
        models[fold]=model
    for p in inputs:
        provenance=receipt['pair_provenance'][p['pair_id']]
        model=models[str(provenance['fold'])]
        if provenance['reward_sha256']!=model.sha256 or provenance['family']!=p['family']:
            raise ValueError('reward fold provenance mismatch')
        if p['family'] in model.metadata['training_families'] or p['family'] not in model.metadata['heldout_families']:
            raise ValueError('reward fold trained on its own weighted family')
        raw[p['pair_id']]=model.pair_weight(p['preferred'],p['rejected'],temperature=receipt['temperature'],mode=mode)
    mean=sum(raw.values())/len(raw);normalized={k:v/mean for k,v in raw.items()}
    if raw!=receipt['raw'] or normalized!=receipt['normalized'] or mean!=receipt['global_mean']:
        raise ValueError('learned weights do not regenerate')
    return {'normalized':normalized,'binding':{'kind':SCHEMA,'bundle_sha256':digest(bundle),'mode':mode,
            'families_out_of_fold':True,'null_all_weights_equal':receipt['null_all_weights_equal']}}
