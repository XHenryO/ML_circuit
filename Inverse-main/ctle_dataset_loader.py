"""Read-only loader for the CTLE repository. No interpolation or source mutation.
Requires numpy and pandas. Run validation before using these data for ML.
"""
from pathlib import Path
from dataclasses import dataclass
import hashlib
import json
import numpy as np
import pandas as pd

VERSION = '1.0.0'
TOPOLOGIES = ('SD-CTLE','CTLE-IND','CTLE-RC','CTLE-Path')
BASE = ('w_finger_m','l_m','rl_ohm','rs_ohm','cs_f','ibias_a')
PARAMS = dict(zip(TOPOLOGIES,(BASE,BASE+('ind_h',),BASE+('rlf_ohm','clf_f'),BASE+('ws_finger_m','ls_m','rmul_ohm','cmul_f','ibiass_a'))))
HIST = {
'SD-CTLE': [('3A','SD-CTLE/joint500_v03_g6th_4zh'),('3B','SD-CTLE/stage3b_both_v03_tohupl03'),('pre4','SD-CTLE/rl_cs_pre_stage4_v03_3wd8j1bw')],
'CTLE-IND': [('3A','Ind/stage3_lhs_v03_isyirp2s'),('3B','Ind/stage3b_step1_v03_900xbd0z'),('3B','Ind/stage3b_step2_v03_d458xwdq'),('3B','Ind/stage3b_step3_v03_1b6gh469'),('pre4','Ind/pre_stage4_small_ind_v03_zpkbgh3b')],
'CTLE-RC': [('3A','add_rc/lhs500_v03_urc2h5t2'),('3B','add_rc/stage3b592_v03_3bb9c0ku'),('pre4','add_rc/cs_clf52_v03_jh7icnpx')],
'CTLE-Path': [('3A','Multi-path/lhs_v03_o2rdd1xd'),('3B','Multi-path/followup/lhs_v03_04pspk_w'),('pre4','Multi-path/pre_stage4_highfreq/lhs_v03_rm0pgax0')]}
RULES = ('parameter_valid','dc_success','op_data_pass','saturation_pass','voltage_pass','bias_pass','node_pass','symmetry_pass','power_pass','body_junction_pass')
TABLES = ('parameters','validation','sampling_manifest','circuit_op','mos_op','response_metrics')

def truth(v):
    s=str(v).strip().lower()
    return True if s in ('true','pass','1','yes') else False if s in ('false','fail','0','no') else None

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def jread(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def read_csv(p):
    return pd.read_csv(p,dtype=str,keep_default_na=False,encoding='utf-8-sig')

def numeric(df,cols):
    return df.reindex(columns=cols).apply(pd.to_numeric,errors='coerce').to_numpy(dtype=float)

def digest_numbers(a):
    a=np.array(a,dtype='<f8',copy=True); a[a==0]=0
    return hashlib.sha256(a.tobytes()).hexdigest()

def param_key(t, a, digits=None):
    if not np.isfinite(a).all(): return ''
    return t+'|'+('|'.join(format(x,'.%dg'%digits) for x in a) if digits else digest_numbers(a))

def gate(v):
    if not set(RULES+('run_status','region_pass','failure_reason')).issubset(v.index): return None
    vals=[truth(v[k]) for k in RULES]
    if v['run_status']!='completed' or 'MODEL_RANGE' in v['failure_reason'] or v['region_pass']=='fail' or False in vals: return False
    if all(x is True for x in vals) and v['region_pass'] in ('pass','unknown'): return True
    return None

@dataclass(frozen=True)
class Source:
    topology: str
    stage: str
    root: Path
    data: Path
    metadata: Path
    checkpoint: bool=False


def discover(project, topologies=TOPOLOGIES, stages=('3A','3B','pre4','4A','4B')):
    setup=Path(project).resolve()/'dataset'/'setup'
    sources=[]; issues=[]
    for t in topologies:
        for stage,rel in HIST[t]:
            if stage not in stages: continue
            base=setup/rel/'CTLE_Dataset'; matches=sorted(base.rglob('ac_response.npz'))
            if len(matches)!=1:
                issues.append((t,stage,str(base),'expected exactly one historical NPZ; found '+str(len(matches))))
                continue
            sources.append(Source(t,stage,base,matches[0].parent,base))
        for stage in ('4A','4B'):
            if stage not in stages: continue
            root=setup/'stage4'/t/('stage'+stage.lower())
            parts=sorted((root/'_checkpoints').glob('batch_*/data/ac_response.npz'))
            if (root/'data'/'ac_response.npz').is_file():
                sources.append(Source(t,stage,root,root/'data',root))
            else:
                if len(parts)!=(2 if stage=='4A' else 8): issues.append((t,stage,str(root),'missing merged NPZ; unexpected checkpoint count '+str(len(parts))))
                for p in parts: sources.append(Source(t,stage,root,p.parent,root,True))
    return sources,issues

@dataclass
class Block:
    source: Source
    frequency: np.ndarray
    H_real: np.ndarray
    H_imag: np.ndarray
    magnitude_db: np.ndarray
    phase_deg: np.ndarray
    saved_magnitude: object
    saved_phase: object
    index: pd.DataFrame
    parameters: np.ndarray
    parameter_names: tuple
    tables: dict
    issues: list
    config: dict
    topology: dict


def load_block(source):
    d=source.data; t=source.topology; names=PARAMS[t]; issues=[]
    def issue(level, msg): issues.append((level,msg))
    tables={}
    for name in TABLES:
        p=d/(name+'.csv')
        if not p.is_file():
            if name not in ('sampling_manifest','response_metrics') or source.stage.startswith('4'): issue('NOT_VERIFIED','missing '+p.name)
            continue
        try: df=read_csv(p)
        except Exception as e: issue('FAIL',f'{p.name}: {e}'); continue
        if 'sample_id' not in df: issue('FAIL',f'{p.name}: no sample_id'); continue
        if name!='mos_op' and (df.sample_id.eq('').any() or df.sample_id.duplicated().any()):
            issue('FAIL',f'{p.name}: empty/duplicate sample_id'); continue
        tables[name]=df if name=='mos_op' else df.set_index('sample_id',drop=False)
    fp=next((p for p in (d/'frequency.npy',d.parent/'frequency.npy') if p.is_file()),None)
    if fp is None: raise FileNotFoundError(f'frequency.npy: {d}')
    f=np.load(fp,allow_pickle=False)
    with np.load(d/'ac_response.npz',allow_pickle=False) as z:
        if 'sample_ids' not in z: raise ValueError('NPZ lacks sample_ids; row order cannot be safely assumed')
        ids=z['sample_ids'].astype(str); r=z['H_real']; i=z['H_imag']
        sm=next((z[k] for k in ('magnitude_db','Magnitude_dB','magnitude_dB','mag_db','magnitude') if k in z),None)
        sp=next((z[k] for k in ('phase_deg','Phase_deg','phase_degree') if k in z),None)
    if ids.ndim!=1 or len(set(ids))!=len(ids) or any(x=='' for x in ids): raise ValueError('invalid NPZ sample IDs')
    if f.ndim!=1 or r.shape!=i.shape or r.shape!=(len(ids),len(f)): raise ValueError(f'NPZ array shape mismatch: {r.shape}, {i.shape}, {f.shape}, {len(ids)}')
    idx=pd.DataFrame({'sample_id':ids,'topology':t,'stage':source.stage,'source':str(d),'npz_row':np.arange(len(ids))})
    setup=next((p for p in d.parents if p.name=='setup' and p.parent.name=='dataset'),None)
    rel=d.relative_to(setup).as_posix() if setup else d.as_posix()
    idx['uid']=[f'{t}|{source.stage}|{rel}|{x}' for x in ids]
    ix=pd.Index(ids); a=np.hypot(r.astype(float),i.astype(float)); valid=np.isfinite(r).all(1)&np.isfinite(i).all(1)&np.isfinite(a).all(1)&(a>0).all(1)
    with np.errstate(divide='ignore',invalid='ignore'):
        mag=20*np.log10(a); ph=np.rad2deg(np.arctan2(i.astype(float),r.astype(float)))
    idx['response_numeric_valid']=valid
    v=tables.get('validation',pd.DataFrame()); m=tables.get('sampling_manifest',pd.DataFrame()); p=tables.get('parameters',pd.DataFrame()); c=tables.get('circuit_op',pd.DataFrame())
    for k,df in tables.items():
        if k=='mos_op': continue
        missing=set(ids)-set(df.index)
        if missing: issue('FAIL',f'{k}: {len(missing)} NPZ IDs absent')
        if not v.empty and set(df.index)!=set(v.index): issue('FAIL',f'{k}: attempted ID set differs from validation')
    av=v.reindex(ix); am=m.reindex(ix); ap=p.reindex(ix); ac=c.reindex(ix)
    if 'ac_data_pass' in v:
        declared=set(v.index[v.ac_data_pass.map(truth).eq(True)])
        if declared!=set(ids): issue('FAIL',f'NPZ vs declared AC IDs: missing={len(declared-set(ids))}, extra={len(set(ids)-declared)}')
        idx['ac_valid']=valid & av.ac_data_pass.map(truth).eq(True).to_numpy()
    else: idx['ac_valid']=False; issue('NOT_VERIFIED','AC declaration unavailable')
    idx['sampling_group']=am['sampling_group'].to_numpy() if 'sampling_group' in am else ('global_lhs' if source.stage=='3A' else 'historical_unknown')
    idx['batch_id']=am['batch_id'].to_numpy() if 'batch_id' in am else ''
    idx['op_complete_declared']=av['op_data_pass'].map(truth).to_numpy() if 'op_data_pass' in av else None
    if 'numeric_op_pass' in av:
        idx['numeric_op_pass']=av.numeric_op_pass.map(truth).to_numpy(); idx['op_source']='validation_numeric'
    elif 'numeric_op_pass' in am:
        idx['numeric_op_pass']=am.numeric_op_pass.map(truth).to_numpy(); idx['op_source']='manifest_numeric'
    else:
        idx['numeric_op_pass']=av.apply(gate,axis=1).to_numpy() if len(av.columns) else None; idx['op_source']='historical_reconstructed_flags'
    idx['power_w']=pd.to_numeric(ac['p_vdd_w'],errors='coerce').to_numpy() if 'p_vdd_w' in ac else np.nan
    for k in RULES+('region_pass','run_status','failure_reason','dc_operating_valid','reliability_verified','release_verified','frequency_grid_pass'):
        if k in av: idx[k]=av[k].to_numpy()
    vals=numeric(ap,names)
    if not np.isfinite(vals).all(): issue('FAIL','missing/nonfinite design parameters for NPZ rows')
    for k in names: idx[k]=vals[:,names.index(k)]
    for k in ('numeric_op_pass','ac_data_pass','op_data_pass','run_status'):
        if k in av and k in am:
            a1=av[k].map(truth) if k!='run_status' else av[k]; a2=am[k].map(truth) if k!='run_status' else am[k]
            n=int((a1.fillna('unknown')!=a2.fillna('unknown')).sum())
            if n: issue('FAIL',f'{k} differs in validation/manifest: {n}')
    if all(k in am for k in names):
        mismatch=~np.isclose(vals,numeric(am,names),rtol=1e-12,atol=0).all(1)
        if mismatch.any(): issue('FAIL',f'parameters vs manifest mismatch: {mismatch.sum()}')
    elif source.stage.startswith('4'): issue('NOT_VERIFIED','manifest parameter columns incomplete')
    cfg=source.metadata/'config.json'; top=next((x for x in (d/'topology.json',source.metadata/'topology.json') if x.is_file()),None)
    config=jread(cfg) if cfg.is_file() else {}; topology=jread(top) if top else {}
    if not config or not topology: issue('NOT_VERIFIED','config/topology missing')
    idx['parameter_exact_key']=[param_key(t,x) for x in vals]; idx['parameter_13g_key']=[param_key(t,x,13) for x in vals]
    idx['response_exact_key']=[digest_numbers(np.concatenate([f,rr,ii])) if ok else '' for rr,ii,ok in zip(r,i,valid)]
    idx['data_quality']='UNVALIDATED'
    return Block(source,f,r,i,mag,ph,sm,sp,idx,vals,names,tables,issues,config,topology)


def assign_duplicate_groups(index):
    """Connected components of exact design, 13-digit design, exact response.
    No deletion. 13g is a conservative grouping convention, not exact identity.
    """
    p=list(range(len(index)))
    def find(x):
        while p[x]!=x: p[x]=p[p[x]]; x=p[x]
        return x
    for col in ('parameter_exact_key','parameter_13g_key','response_exact_key'):
        first={}
        for i,k in enumerate(index[col]):
            if not k: continue
            if k in first: p[find(i)]=find(first[k])
            else: first[k]=i
    groups={}
    for i,u in enumerate(index.uid): groups.setdefault(find(i),[]).append(u)
    labels={k:'DG_'+hashlib.sha256(min(v).encode()).hexdigest()[:20] for k,v in groups.items()}
    return [labels[find(i)] for i in range(len(index))]


def load_dataset(project, topologies=TOPOLOGIES, stages=('4A','4B'), subset='all_ac', allow_historical_reconstructed=False, validation_index=None):
    """Return blocks with original row indices; masks in block.index['selected'].
    No zero padding of parameter matrices. By default only recorded OP flags count.
    Provide validation_index CSV to inherit audit quality and duplicate groups.
    """
    if isinstance(topologies,str): topologies=(topologies,)
    if isinstance(stages,str): stages={'4AB':('4A','4B'),'history':('3A','3B','pre4'),'all':('3A','3B','pre4','4A','4B')}.get(stages,(stages,))
    sources,issues=discover(project,topologies,stages)
    if issues: raise RuntimeError(str(issues))
    blocks=[load_block(s) for s in sources]
    if not blocks: raise ValueError('no sources selected')
    for b in blocks:
        if any(l=='FAIL' for l,_ in b.issues): raise ValueError(str(b.issues))
        if not np.array_equal(b.frequency,blocks[0].frequency): raise ValueError('frequency axes differ; no automatic resampling')
    index=pd.concat([b.index for b in blocks],ignore_index=True); index['duplicate_group']=assign_duplicate_groups(index)
    audit=read_csv(validation_index).set_index('uid') if validation_index else None
    n=0
    for b in blocks:
        b.index['duplicate_group']=index.duplicate_group.iloc[n:n+len(b.index)].to_numpy(); n+=len(b.index)
        if audit is not None:
            if not set(b.index.uid)<=set(audit.index): raise ValueError('validation index does not cover requested rows')
            a=audit.loc[b.index.uid]
            for key in ('duplicate_group','data_quality'):
                if key in a: b.index[key]=a[key].to_numpy()
        mask=b.index.ac_valid.to_numpy()
        b.index['ml_ready']=b.index.ac_valid & b.index.data_quality.isin(['PASS','PASS_WITH_WARNINGS'])
        if subset=='numeric_op_pass':
            mask &= b.index.numeric_op_pass.eq(True).to_numpy()
            if not allow_historical_reconstructed: mask &= ~b.index.op_source.eq('historical_reconstructed_flags').to_numpy()
        elif subset!='all_ac': raise ValueError('subset must be all_ac or numeric_op_pass')
        b.index['selected']=mask
    return blocks
