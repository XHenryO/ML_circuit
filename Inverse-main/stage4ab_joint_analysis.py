#!/usr/bin/env python3
"""Stage 4A+B CTLE joint research. Read-only input; all quantitative response distances use native grid.
Requires the existing stage4a_joint_analysis.py from the repository (HIST, PARAMS, metrics).
Run --module audit first, then only after Step 1 review use --audit-approved.
"""
from pathlib import Path
import argparse, hashlib, json, math, os, re, sys, inspect, time
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from scipy.signal import find_peaks
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

VERSION='2.0.1'
T=['SD-CTLE','CTLE-IND','CTLE-RC','CTLE-Path']
COLORS=['tab:blue','tab:orange','tab:green','tab:purple']
MT=np.array([.1,.25,.5,1.,2.,3.]); PT=np.array([2.,5.,10.,20.,30.]); CT=np.array([.01,.025,.05,.1,.2,.5])
BANDS={'all':(1e5,1e11),'1_60':(1e9,60e9),'5_60':(5e9,60e9),'10_40':(10e9,40e9),'20_35':(20e9,35e9),'35_60':(35e9,60e9)}
MODULES=['audit','traditional_metrics','novelty','cross_topology','phase_ablation','parameter_coverage','convergence','visualization','inverse_ambiguity','sampling_decision']

def log(*x): print(*x,flush=True)
def jsonwrite(p,obj):
    tmp=p.with_suffix(p.suffix+'.tmp'); tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=str),encoding='utf-8');tmp.replace(p)
def csvwrite(p,rows):
    tmp=p.with_suffix(p.suffix+'.tmp'); (rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows)).to_csv(tmp,index=False,encoding='utf-8-sig');tmp.replace(p)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def flag(x):
    a=str(x).strip().lower()
    if a in ('true','pass','1','1.0','yes'):return 1.
    if a in ('false','fail','0','0.0','no'):return 0.
    return np.nan

def table(p,ids,required=False):
    if not p.exists():
        if required:raise ValueError(f'Missing required table {p}')
        return pd.DataFrame(index=ids)
    a=pd.read_csv(p,dtype={'sample_id':str},low_memory=False)
    if 'sample_id' not in a or a.sample_id.duplicated().any():raise ValueError(f'Invalid IDs {p}')
    a=a.set_index('sample_id')
    if not set(ids).issubset(a.index):raise ValueError(f'NPZ IDs missing in {p}')
    # Manifest can contain failed simulation attempts; explicitly audit extra rows.
    return a

def sources(setup,old,history):
    for t in T:
        if history:
            for stage,rel in old.HIST[t]:
                a=list((setup/rel/'CTLE_Dataset').rglob('ac_response.npz'))
                if len(a)!=1:raise ValueError(f'Expected one historical NPZ in {rel}: {a}')
                yield t,stage,a[0]
        for st,n in [('4A',2),('4B',8)]:
            root=setup/'stage4'/t/('stage'+st.lower())
            p=root/'data'/'ac_response.npz'
            if p.exists():yield t,st,p
            else:
                ps=sorted((root/'_checkpoints').glob('batch_*/data/ac_response.npz'))
                if len(ps)!=n:raise ValueError(f'{root}: expected merged or {n} checkpoint files; found {len(ps)}')
                for p in ps:yield t,st,p

def config_differences(cfgs, fields):
    # Compare decoded JSON values before pandas converts None to missing data.
    # All explicit JSON nulls are equal; null vs a numeric resistance is not.
    # Missing required keys still raise rather than being silently treated as null.
    if not cfgs:
        raise ValueError('No formal configurations found')
    return [k for k in fields if any(row[k] != cfgs[0][k] for row in cfgs[1:])]

def read_stage4_configs(setup,old):
    fields=['pdk_library','mos_cell','model_section','corner','temperature_c','tnom_c','vdd_v','vin_cm_v','vac_per_side_v','phase_plus_deg','phase_minus_deg','source_resistance_per_side_ohm','cl_per_output_f','output_external_resistance_ohm','number_of_fingers','multiplicity','f_start_hz','f_stop_hz','ac_sweep','points_per_decade','expected_points']
    cfgs=[];plans={}; hashes=[];bounds_rows=[]
    for t in T:
        for st in ['4A','4B']:
            base=setup/'stage4'/t/('stage'+st.lower()); cp=base/'config.json';sp=base/'sampling_plan.json';c=json.loads(cp.read_text(encoding='utf-8-sig')); hashes.append(sha(cp)); hashes.append(sha(sp)); cfgs.append(dict(topology=t,stage=st,**{k:c[k] for k in fields}))
            if st!='4B':continue
            a=json.loads(sp.read_text(encoding='utf-8-sig'));g=a['groups']; g=g if isinstance(g,list) else [dict(name=k,**v) for k,v in g.items()]; groups={};scales=a.get('sampling_scales',a.get('methods',{}))
            if 'parameter_specs' in a:scales={k:v['scale'] for k,v in a['parameter_specs'].items()}
            # RC plan does not encode scale in this schema; document geometric linear / others log convention.
            scale_src='actual_sampling_plan' if scales else 'assumed_RC_geometry_linear_other_log'
            if not scales:scales={k:'linear' if k in ('w_finger_m','l_m','ws_finger_m','ls_m') else 'log' for k in old.PARAMS[t]}
            for x in g:
                b=x.get('bounds',x.get('bounds_si',x.get('parameter_specs')))
                if b is None:b={y['field']:[y['min'],y['max']] for y in x['bounds_and_steps']}
                b={k:([v['min'],v['max']] if isinstance(v,dict) else v) for k,v in b.items()}; groups[x['name']]=dict(count=int(x['count']),bounds=b)
                for k,v in b.items():bounds_rows.append(dict(topology=t,sampling_group=x['name'],planned_n=x['count'],parameter=k,lower=v[0],upper=v[1],scale=scales[k],scale_source=scale_src))
            plans[t]=dict(groups=groups,scales=scales,scale_source=scale_src)
    bad=config_differences(cfgs,fields)
    for k in bad:
        log('Formal config difference',k,':',[(row['topology'],row['stage'],row[k]) for row in cfgs])
    df=pd.DataFrame(cfgs)
    return df,plans,hashes,bounds_rows,bad

class Data:
    def __init__(self,args,old):
        self.args=args; self.old=old; self.out=args.output;self.out.mkdir(parents=True,exist_ok=True);(self.out/'figures').mkdir(exist_ok=True);(self.out/'_cache').mkdir(exist_ok=True)
        setup=args.root/'dataset'/'setup';meta=[];R=[];I=[];audit=[]; rejected=[];f0=None;blockers=[]
        cfg,self.plans,cfg_hashes,bounds,conflicts=read_stage4_configs(setup,old);csvwrite(self.out/'formal_config_comparison.csv',cfg);csvwrite(self.out/'stage4b_sampling_bounds.csv',bounds)
        if conflicts:blockers.append('formal config differences: '+','.join(conflicts))
        for t,st,p in sources(setup,old,args.history_approved):
            log('Load',t,st,p.relative_to(setup)); formal=st in ('4A','4B'); par=p.parent;rel=str(par.relative_to(setup));
            fp=next((x for x in (par/'frequency.npy',par.parent/'frequency.npy') if x.exists()),None)
            if fp is None:raise ValueError(f'Missing frequency {p}')
            f=np.load(fp,allow_pickle=False).astype('float64')
            if f.shape!=(1201,) or not np.allclose(f,np.logspace(5,11,1201),rtol=1e-8,atol=0):raise ValueError(f'Grid mismatch {fp}')
            if f0 is None:f0=f
            if not np.array_equal(f0,f):raise ValueError(f'Non-identical grids: {fp}; no silent interpolation')
            with np.load(p,allow_pickle=False) as z:
                ids=z['sample_ids'].astype(str);r=z['H_real'].astype('float64');i=z['H_imag'].astype('float64')
            if r.shape!=i.shape or r.shape!=(len(ids),1201) or len(set(ids))!=len(ids):raise ValueError(f'NPZ shape or duplicate ID {p}')
            raw={name:table(par/(name+'.csv'),ids,formal) for name in ('parameters','validation','sampling_manifest','circuit_op')}
            a={k:v.reindex(ids) for k,v in raw.items()};s=a['sampling_manifest'];v=a['validation'];c=a['circuit_op'];pa=a['parameters']
            for k in ['ac_data_pass','numeric_op_pass']:
                if k in s and k in v:
                    x=s[k].map(flag).to_numpy();y=v[k].map(flag).to_numpy();both=np.isfinite(x)&np.isfinite(y)
                    if (x[both]!=y[both]).any():raise ValueError(f'Manifest/validation {k} conflict: {p}')
            amp=np.hypot(r,i);valid=np.isfinite(r).all(1)&np.isfinite(i).all(1)&np.isfinite(amp).all(1)&(amp>0).all(1)
            ac=v['ac_data_pass'].map(flag).to_numpy() if 'ac_data_pass' in v else (s['ac_data_pass'].map(flag).to_numpy() if 'ac_data_pass' in s else np.ones(len(ids)))
            if formal and not np.isfinite(ac).all():raise ValueError(f'Unknown formal AC flag {p}')
            valid &= ac==1
            if formal:
                if 'include_in_formal_stage4' not in s or not (s.include_in_formal_stage4.map(flag)==1).all():raise ValueError(f'Nonformal data in {p}')
                if not all(k in s for k in ['batch_id','sampling_group']):raise ValueError(f'Missing batch/group {p}')
            op=np.full(len(ids),np.nan);op_src='unknown'
            for tab,src in [(s,'manifest_numeric'),(v,'validation_numeric')]:
                if 'numeric_op_pass' in tab:op=tab.numeric_op_pass.map(flag).to_numpy();op_src=src
            # Historical flags are NOT assumed equivalent to formal numeric OP.
            batch=s.batch_id.astype(str).str.extract(r'(\d+)$',expand=False).fillna('unknown') if 'batch_id' in s else pd.Series('unknown',index=ids)
            batch=batch.map(lambda x:str(int(x)) if x.isdigit() else x)
            d=pd.DataFrame(dict(sample_id=ids,topology=t,stage=st,batch=batch.to_numpy(),source_path=rel,uid=[f'{t}|{st}|{rel}|{x}' for x in ids],op=op,op_source=op_src,ac_valid=valid,sampling_group=s.sampling_group.fillna('unknown').astype(str).to_numpy() if 'sampling_group' in s else ('global_lhs' if st=='3A' else 'historical_unknown')))
            for k in old.PARAMS[t]:
                x=pd.to_numeric(pa[k],errors='coerce').to_numpy() if k in pa else np.full(len(ids),np.nan)
                if k in s:
                    y=pd.to_numeric(s[k],errors='coerce').to_numpy();both=np.isfinite(x)&np.isfinite(y)
                    if not np.allclose(x[both],y[both],rtol=1e-10,atol=0):raise ValueError(f'Parameter mismatch {k}: {p}')
                    x=np.where(np.isfinite(x),x,y)
                d[k]=x
            if 'p_vdd_w' in c:d['circuit_p_vdd_w']=pd.to_numeric(c.p_vdd_w,errors='coerce').to_numpy()
            if 'vdd_v' in c:d['vdd_v']=pd.to_numeric(c.vdd_v,errors='coerce').to_numpy()
            if formal and (d.loc[valid,old.PARAMS[t]].isna().any().any() or not np.isfinite(op[valid]).all()):raise ValueError(f'Missing formal parameters/OP {p}')
            if formal and ((d.batch=='unknown')|d.sampling_group.isin(['','unknown'])).any():raise ValueError(f'Missing group/batch values {p}')
            missing=set(raw['sampling_manifest'].index)-set(ids)
            # Extra NPZ-missing manifest rows are acceptable only with explicit failed AC.
            if missing and formal:
                sm=raw['sampling_manifest'].loc[sorted(missing)]
                if 'ac_data_pass' not in sm or not (sm.ac_data_pass.map(flag)==0).all():raise ValueError(f'Missing AC records not explicitly failed {p}')
            for x in sorted(missing):rejected.append(dict(topology=t,stage=st,source_path=rel,sample_id=x,reason='manifest_without_npz'))
            for x in ids[~valid]:rejected.append(dict(topology=t,stage=st,source_path=rel,sample_id=x,reason='invalid_or_AC_fail'))
            audit.append(dict(topology=t,stage=st,source_path=rel,npz_n=len(ids),manifest_n=len(raw['sampling_manifest']),valid_n=int(valid.sum()),invalid_n=int((~valid).sum()),missing_npz_n=len(missing),op_known_n=int(np.isfinite(op[valid]).sum()),op_pass_n=int((op[valid]==1).sum()),op_source=op_src,npz_sha=sha(p),grid_sha=sha(fp),**{k+'_sha':sha(par/(k+'.csv')) for k in raw if (par/(k+'.csv')).exists()}))
            meta.append(d.loc[valid].reset_index(drop=True));R.append(r[valid]);I.append(i[valid])
        self.f=f0;self.d=pd.concat(meta,ignore_index=True);self.r=np.concatenate(R);self.i=np.concatenate(I);del R,I
        self.m=20*np.log10(np.hypot(self.r,self.i));self.p=np.arctan2(self.i,self.r);self.d=old.metrics(self.f,self.d,self.m)
        for t in T:
            sel=self.d.topology==t;self.d.loc[sel,'parameter_key']=self.d.loc[sel,old.PARAMS[t]].apply(lambda row:t+'|'+'|'.join(format(float(v),'.15g') for v in row) if row.notna().all() else '',axis=1)
        self.d['stage_order']=self.d.stage.map({'3A':0,'3B':1,'pre4':2,'4A':3,'4B':4});self.d['batch_order']=pd.to_numeric(self.d.batch,errors='coerce').fillna(0)
        if self.d.uid.duplicated().any():raise ValueError('Duplicate global UID')
        formal=self.d.stage.isin(['4A','4B']);
        if self.d.loc[formal].duplicated(['topology','stage','sample_id']).any():raise ValueError('Duplicate formal IDs across checkpoint sources')
        self.audit=pd.DataFrame(audit);csvwrite(self.out/'input_audit.csv',self.audit);csvwrite(self.out/'rejected_samples.csv',pd.DataFrame(rejected,columns=['topology','stage','source_path','sample_id','reason']))
        counts=self.audit.groupby(['topology','stage'])[['npz_n','manifest_n','valid_n','invalid_n','missing_npz_n','op_known_n','op_pass_n']].sum().reset_index();csvwrite(self.out/'input_counts.csv',counts)
        for t in T:
            for st,n in [('4A',1000),('4B',4000)]:
                v=counts[(counts.topology==t)&(counts.stage==st)];actual=int(v.manifest_n.sum())
                if actual!=n:blockers.append(f'{t} {st}: planned {n}, manifest {actual}')
        if self.d.loc[formal,'vdd_v'].dropna().nunique()>1:log('WARNING: formal VDD varies; inspect Step 1 audit')
        self.sig=hashlib.sha256((VERSION+str(cfg_hashes)+str(self.audit.to_json())+sha(Path(old.__file__))+sha(Path(__file__))+str(args.seed)+str(args.repeats)+str(args.holdout)+str(args.skip_tsne)+str(args.pca_max)+str(args.phase_shape)).encode()).hexdigest()[:20]
        for t in T:
            a=self.d[(self.d.topology==t)&(self.d.stage=='4B')];groups=self.plans[t]['groups']
            for g in a.sampling_group.unique():
                if g not in groups:blockers.append(f'Unrecognized sampling group {t} {g}');continue
                x=a[a.sampling_group==g]; b=groups[g]['bounds']
                for k,(lo,hi) in b.items():
                    v=x[k].to_numpy(); outside=(v<lo-abs(lo)*1e-9)|(v>hi+abs(hi)*1e-9)
                    if outside.any():blockers.append(f'{t} {g} {k}: {outside.sum()} outside recorded group bounds')
        self.blockers=blockers; self.sets={'A':self.d.stage.eq('4A').to_numpy(),'B':self.d.stage.eq('4B').to_numpy(),'AB':formal.to_numpy(),'H':(~formal).to_numpy(),'ALL':np.ones(len(self.d),bool)}
        self.op=(self.d.op==1).to_numpy() & formal.to_numpy() # formal-only Numeric OP comparison; historical separately
        self.d['duplicate_parameter']=self.d.parameter_key.ne('')&self.d.parameter_key.duplicated(keep=False)
        csvwrite(self.out/'parameter_duplicates_summary.csv',self.d.groupby(['topology','stage']).agg(n=('uid','size'),duplicate_parameter_n=('duplicate_parameter','sum'),unique_known_parameter_keys=('parameter_key',lambda x:x[x!=''].nunique())).reset_index())
        jsonwrite(self.out/'analysis_config.json',dict(version=VERSION,signature=self.sig,history_included=args.history_approved,step1_approval=args.audit_approved,blockers=blockers,seed=args.seed,repeats=args.repeats,holdout=args.holdout,mag_thresholds=MT.tolist(),phase_thresholds=PT.tolist(),complex_thresholds=CT.tolist(),bands=BANDS,phase_offset='remove phase at 100 kHz; circular difference; not physical polarity correction',op='formal recorded numeric only',distance='native grid float64; exact exhaustive magnitude and phase chord-bound verified candidates',parameter_scaling='actual Stage4B global_lhs bounds, configured transforms; RC transforms documented assumption; no clipping',source_old=str(old.__file__)))
        log('Loaded',len(self.d),'AC-valid rows; blockers:',blockers)
    def ix(self,t=None,ds='AB',op=False,group=None):
        m=self.sets[ds].copy()
        if t is not None:m&=self.d.topology.eq(t).to_numpy()
        if op:m&=self.op
        if group is not None:m&=self.d.sampling_group.eq(group).to_numpy()
        return np.flatnonzero(m)
    def band(self,b):
        a,z=BANDS[b];return np.flatnonzero((self.f>=a)&(self.f<=z))

# Exact nearest search: Euclidean chord distance is a lower bound on circular angle.
# All candidates with lower bound below the current exact upper bound are evaluated.
def circ(x):return (x+np.pi)%(2*np.pi)-np.pi
def sqdist(x,y):
    # Float64 exhaustive GEMM, with direct residual recomputation for cancellation-prone pairs.
    if x.shape[1]<32 or len(x)*len(y)<256:return cdist(x,y,'sqeuclidean')
    xx=np.einsum('ij,ij->i',x,x);yy=np.einsum('ij,ij->i',y,y);d=xx[:,None]+yy[None,:]-2*(x@y.T)
    close=d<=1e-12*(xx[:,None]+yy[None,:])
    for i in np.flatnonzero(close.any(1)):
        js=np.flatnonzero(close[i]);d[i,js]=cdist(x[i:i+1],y[js],'sqeuclidean')[0]
    return np.maximum(d,0)
def euclid(x,y):return np.sqrt(sqdist(x,y)/x.shape[1])
def phase_exact(a,b,lb,mask=None):
    ix=np.flatnonzero(np.isfinite(lb) if mask is None else (mask&np.isfinite(lb)))
    if not len(ix):return np.inf,-1
    j=ix[np.argmin(lb[ix])];best=float(np.sqrt(np.mean(circ(a-b[j])**2)));bestj=j
    cand=ix[lb[ix]<=best+1e-12]
    for k in range(0,len(cand),256):
        jj=cand[k:k+256];d=np.sqrt(np.mean(circ(a-b[jj])**2,axis=1));v=int(d.argmin())
        if d[v]<best:best=float(d[v]);bestj=int(jj[v])
    return np.rad2deg(best),bestj

def pair(D,q,z,band='all',mode='raw',extra=True):
    """Every q, every z considered; self excluded. Joint match min phase at each mag threshold."""
    n=len(q);bi=D.band(band);mp=D.m[:,0,None];
    X=D.m[np.ix_(q,bi)];Y=D.m[np.ix_(z,bi)];P=D.p[np.ix_(q,bi)];Q=D.p[np.ix_(z,bi)]
    if mode=='offset':P=circ(P-D.p[q,0,None]);Q=circ(Q-D.p[z,0,None])
    yc=np.cos(Q);ys=np.sin(Q);qc=np.cos(P);qs=np.sin(P)
    Ynorm=Y-mp[z];Xnorm=X-mp[q]
    result={k:np.full(n,np.inf) for k in ('mag','norm','phase','phase_shape','complex','complex_norm','mag_max','phase_at_mag','joint_mag_at_1_10')}
    result.update({k:np.full(n,-1,dtype=np.int64) for k in ('mag_id','phase_id','joint_id')});result['joint_phase']=np.full((n,len(MT)),np.inf);result['candidate_count_1_10']=np.zeros(n,dtype=np.int64)
    if not n or not len(z):return result
    if extra:
        # Complex normalized by per-response RMS; scale-sensitive complex RMSE retained separately.
        H=np.concatenate([D.r[np.ix_(q,bi)],D.i[np.ix_(q,bi)]],axis=1);K=np.concatenate([D.r[np.ix_(z,bi)],D.i[np.ix_(z,bi)]],axis=1)
        Hn=H/np.maximum(np.linalg.norm(H,axis=1,keepdims=True),1e-300);Kn=K/np.maximum(np.linalg.norm(K,axis=1,keepdims=True),1e-300)
        U=np.unwrap(P,axis=1);V=np.unwrap(Q,axis=1);U-=U[:,:1];V-=V[:,:1]
    for a in range(0,n,D.args.chunk_size):
        b=min(n,a+D.args.chunk_size);selfmask=q[a:b,None]==z[None,:]
        dm=euclid(X[a:b],Y);dm[selfmask]=np.inf
        dn=euclid(Xnorm[a:b],Ynorm);dn[selfmask]=np.inf;result['norm'][a:b]=dn.min(1)
        # chord RMS = sqrt(mean((cos p-cos q)^2+(sin p-sin q)^2))
        lb=np.sqrt(np.maximum(0,(sqdist(qc[a:b],yc)+sqdist(qs[a:b],ys))/len(bi)));lb=np.maximum(0,lb-1e-10);lb[selfmask]=np.inf
        if extra:
            for k,A,B,norm in [('complex',H,K,np.sqrt(len(bi))),('complex_norm',Hn,Kn,1.),('phase_shape',U,V,np.sqrt(len(bi))/ (180/np.pi))]:
                c=np.sqrt(sqdist(A[a:b],B))/norm;c[selfmask]=np.inf;result[k][a:b]=c.min(1)
        for u in range(b-a):
            row=a+u;j=int(dm[u].argmin());val=dm[u,j]
            if not np.isfinite(val):continue
            result['mag'][row]=val;result['mag_id'][row]=z[j];result['mag_max'][row]=np.max(np.abs(X[row]-Y[j]));result['phase_at_mag'][row]=np.rad2deg(np.sqrt(np.mean(circ(P[row]-Q[j])**2)))
            v,jj=phase_exact(P[row],Q,lb[u]);result['phase'][row]=v;result['phase_id'][row]=z[jj] if jj>=0 else -1
            # Exact minimum phase within EACH magnitude threshold; min phase refers to one actual candidate.
            for h,th in enumerate(MT):
                v,jj=phase_exact(P[row],Q,lb[u],dm[u]<=th);result['joint_phase'][row,h]=v
                if th==1 and jj>=0 and v<=10:result['joint_id'][row]=z[jj];result['joint_mag_at_1_10'][row]=dm[u,jj]
            # exact number of joint candidates at nominal threshold; chord lower bound safely filters.
            eligible=(dm[u]<=1)&(lb[u]<=np.deg2rad(10)+1e-12);sure=eligible&((lb[u]+2e-10)*np.pi/2<=np.deg2rad(10)-1e-10);cand=np.flatnonzero(eligible&~sure);count=int(sure.sum())
            for c in range(0,len(cand),256):
                ix=cand[c:c+256];count+=int((np.sqrt(np.mean(circ(P[row]-Q[ix])**2,axis=1))<=np.deg2rad(10)+1e-12).sum())
            result['candidate_count_1_10'][row]=count
        if a==0 or b==n or b//1024!=a//1024:log('  pair',band,mode,b,'/',n,'ref',len(z))
    return result

def cached_pair(D,q,z,band='all',mode='raw',extra=True):
    key=hashlib.sha256((D.sig+band+mode+str(extra)).encode()+np.asarray(q,dtype='int64').tobytes()+b'|'+np.asarray(z,dtype='int64').tobytes()).hexdigest()[:24];p=D.out/'_cache'/f'{key}.npz'
    if p.exists():
        with np.load(p,allow_pickle=False) as f:return {k:f[k] for k in f.files}
    a=pair(D,q,z,band,mode,extra);tmp=p.with_suffix('.tmp.npz');np.savez_compressed(tmp,**a);tmp.replace(p);return a

def stats(a):
    a=np.asarray(a);v=a[np.isfinite(a)];o={'n':len(a),'finite_n':len(v),'mean':float(v.mean()) if len(v) else np.nan}
    for k,x in zip(['min','p5','p25','median','p75','p90','p95','p99','max'],[0,.05,.25,.5,.75,.9,.95,.99,1]):o[k]=float(np.quantile(v,x)) if len(v) else np.nan
    return o

def rate_rows(a,base):
    rows=[]
    if base.get('ref_n',1)==0:return rows
    for field,ths in [('mag',MT),('norm',MT),('phase',PT),('phase_shape',PT),('complex',CT),('complex_norm',CT)]:
        v=a[field]
        if field in ('phase_shape','complex','complex_norm') and not np.isfinite(v).any():continue
        s=stats(v)
        if field=='mag':s.update(mag_max_median=stats(a['mag_max'])['median'],mag_max_p95=stats(a['mag_max'])['p95'],phase_at_mag_median=stats(a['phase_at_mag'])['median'])
        for x in ths:rows.append(dict(**base,representation=field,mag_threshold=x if field in ('mag','norm') else np.nan,phase_threshold=x if field in ('phase','phase_shape') else np.nan,complex_threshold=x if field.startswith('complex') else np.nan,hits=int((v<=x).sum()),rate=float((v<=x).mean()) if len(v) else np.nan,**s))
    for h,x in enumerate(MT):
        v=a['joint_phase'][:,h]
        for y in PT:rows.append(dict(**base,representation='joint',mag_threshold=x,phase_threshold=y,hits=int((v<=y).sum()),rate=float((v<=y).mean()) if len(v) else np.nan,**stats(v)))
    return rows

def wilson(h,n):
    if not n:return (np.nan,np.nan)
    p=h/n;z=1.96;den=1+z*z/n;mid=(p+z*z/(2*n))/den;w=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den;return mid-w,mid+w

def traditional(D):
    metrics=['lf_gain','peak_gain','peaking','peak_ghz','post_3db_ghz','post_3db_width_ghz','slope_5_60_db_dec','gain_10GHz','gain_25GHz','gain_40GHz','gain_50GHz','gain_60GHz','circuit_p_vdd_w']
    for prom in [.5,1.]:
        metrics += [f'{x}_{prom}_{s}' for x in ['peaks','notches'] for s in [10,20,40]]
    rows=[];targets=[];groups=[];grid=[]
    for ds in D.sets:
        for op in [False,True]:
            if op and ds=='H':continue
            for t in T:
                a=D.d.iloc[D.ix(t,ds,op)];
                if a.empty:continue
                parts=[('ALL',a)]+(list(a.groupby('sampling_group')) if ds in ('A','B','AB') else [])
                for g,b in parts:
                    base=dict(dataset=ds,op_subset=op,topology=t,group=g,n_total=len(b));groups.append(dict(**base,op_known=int(b.op.notna().sum()),op_pass=int(b.op.eq(1).sum()),interior=int(b.location.eq('interior').sum()),lower_boundary=int(b.location.eq('lower_boundary').sum()),upper_boundary=int(b.location.eq('upper_boundary').sum()),bandwidth_censored=int(b.post_censored.sum())))
                    for field in metrics:
                        if field in b:rows.append(dict(**base,metric=field,**stats(b[field])))
                    for name in D.old.TARGETS:
                        for gain in [-np.inf,-15,-10,-5,0]:
                            h=int((b[name]&(b.peak_gain>=gain)).sum());lo,hi=wilson(h,len(b));targets.append(dict(**base,target=name,peak_gain_min=gain,hits=h,rate=h/len(b),wilson_low=lo,wilson_high=hi))
                    for k,n in b.cell.value_counts().items():grid.append(dict(**base,cell=k,count=n))
            if ds in ('A','B','AB','ALL'):
                fig,ax=plt.subplots(figsize=(8,5))
                for t,c in zip(T,COLORS):
                    a=D.d.iloc[D.ix(t,ds,op)];a=a[a.location=='interior'];ax.scatter(a.peak_ghz,a.peaking,s=5,alpha=.3,c=c,label=t)
                ax.set(xscale='log',xlabel='Peak frequency (GHz)',ylabel='Peaking (dB)',title=f'{ds} OP={op}');ax.legend();fig.tight_layout();fig.savefig(D.out/'figures'/f'peak_{ds}_{op}.png',dpi=160);plt.close(fig)
    csvwrite(D.out/'traditional_metrics_summary.csv',rows);csvwrite(D.out/'target_coverage_summary.csv',targets);csvwrite(D.out/'traditional_group_counts.csv',groups);csvwrite(D.out/'traditional_grid_counts.csv',grid)


def novelty(D):
    rows=[];group_rows=[];equal_rows=[];rng=np.random.default_rng(D.args.seed)
    for t in T:
        for op in (False,True):
            q=D.ix(t,'B',op);sameA=D.ix(t,'A',op);sameH=D.ix(t,'H',op);ab=D.ix(t,'AB',op);b=D.ix(t,'B',op)
            other=lambda ds: np.setdiff1d(D.ix(None,ds,op),D.ix(t,ds,op),assume_unique=True)
            refs={'same_A':sameA,'same_B_LOO':b,'other_A':other('A'),'other_AB':other('AB')}
            if len(sameH):refs.update(same_H=sameH,same_HA=np.sort(np.r_[sameH,sameA]),other_ALL=other('ALL'))
            elif D.args.history_approved and not op:refs['other_ALL']=other('ALL')
            for tag,z in refs.items():
                if not len(q) or not len(z):continue
                log('Novelty',t,op,tag)
                for band in ('all','10_40'):
                    a=cached_pair(D,q,z,band,extra=False);base=dict(topology=t,op_subset=op,reference=tag,band=band,ref_n=len(z))
                    rows.extend(rate_rows(a,base))
                    for g,ix in D.d.iloc[q].groupby('sampling_group').indices.items():
                        s={k:v[ix] for k,v in a.items()};rr=rate_rows(s,dict(**base,group=g));group_rows.extend(rr)
            # Equal reference count sensitivity: compare independent pools with equal size; exact distances for all q.
            rlist={k:v for k,v in refs.items() if k!='same_B_LOO' and len(v)};nmin=min(map(len,rlist.values())) if rlist else 0
            if nmin:
                for rep in range(min(D.args.repeats,5)):
                    for tag,z in rlist.items():
                        zz=np.sort(rng.choice(z,nmin,replace=False));v=mag_nearest(D.m,q,zz,D.args.chunk_size)[0];equal_rows.append(dict(topology=t,op_subset=op,reference=tag,repeat=rep,ref_n=nmin,rate_le_1=float((v<=1).mean()),**stats(v)))
            # Within/between actual groups and chronological batches.
            if not len(q):continue
            gd=D.d.iloc[q].groupby('sampling_group').indices
            for g,ii in gd.items():
                qq=q[ii]
                for h,jj in gd.items():
                    z=q[jj];a=cached_pair(D,qq,z,extra=False);group_rows.extend(rate_rows(a,dict(topology=t,op_subset=op,reference='group:'+h,band='all',ref_n=len(z),group=g)))
            previous=sameA.copy()
            for bn,ix in D.d.iloc[q].sort_values('batch_order').groupby('batch_order').groups.items():
                qq=np.array(list(ix),dtype=int);a=cached_pair(D,qq,previous,extra=False);rows.extend(rate_rows(a,dict(topology=t,op_subset=op,reference=f'batch_{bn}_vs_previous',band='all',ref_n=len(previous))));previous=np.sort(np.r_[previous,qq])
    csvwrite(D.out/'within_topology_novelty.csv',rows);csvwrite(D.out/'sampling_group_novelty.csv',group_rows);csvwrite(D.out/'reference_size_sensitivity.csv',equal_rows)


def mag_nearest(X,q,z,chunk):
    v=np.full(len(q),np.inf);ids=np.full(len(q),-1,dtype=int)
    if not len(z):return v,ids
    Y=X[z]
    for a in range(0,len(q),chunk):
        qq=q[a:a+chunk];d=euclid(X[qq],Y);d[qq[:,None]==z[None,:]]=np.inf;j=d.argmin(1);vv=d[np.arange(len(qq)),j];v[a:a+len(qq)]=vv;ids[a:a+len(qq)]=np.where(np.isfinite(vv),z[j],-1)
    return v,ids

def cross(D,offset=False):
    rows=[];unique=[];cases=[];phase_mode='offset' if offset else 'raw';datasets=['AB','ALL'] if D.args.history_approved else ['AB'];bands=['all','5_60','10_40'] if offset else list(BANDS)
    for ds in datasets:
        for op in (False,True):
            if op and ds=='ALL':continue # historical OP not comparable
            for band in bands:
                for t in T:
                    q=D.ix(t,ds,op);other=[]
                    if not len(q):continue
                    for u in T:
                        z=D.ix(u,ds,op);
                        if not len(z):continue
                        log('Cross',ds,op,band,t,'->',u,phase_mode)
                        a=cached_pair(D,q,z,band,phase_mode,extra=(not offset));base=dict(dataset=ds,op_subset=op,band=band,source=t,target=u,ref_n=len(z),phase_mode=phase_mode)
                        rows.extend(rate_rows(a,base))
                        if u!=t:other.append(a)
                        if ds=='AB' and band=='all' and not op and not offset:
                            val=a['mag'];valid=np.flatnonzero(np.isfinite(val));
                            if len(valid):
                                order=valid[np.argsort(val[valid])];pick=np.unique(np.r_[order[:2],order[-2:],order[len(order)//2]])
                                for k in pick:
                                    j=a['mag_id'][k];ii=q[k];cases.append(case(D,ii,j,t,u,'magnitude_nearest',float(val[k])))
                                for k in np.flatnonzero(a['joint_id']>=0)[:2]:cases.append(case(D,q[k],a['joint_id'][k],t,u,'joint_candidate',a['joint_mag_at_1_10'][k]))
                    if other:
                        for field,thresholds in [('mag',MT),('norm',MT),('phase',PT)]:
                            for th in thresholds:
                                ct=np.sum([a[field]<=th for a in other],axis=0)
                                for n in range(4):unique.append(dict(dataset=ds,op_subset=op,band=band,source=t,representation=field,threshold=th,phase_threshold=np.nan,other_topologies=n,n_source=len(q),count=int((ct==n).sum()),rate=float((ct==n).mean())))
                        for h,th in enumerate(MT):
                            for ph in PT:
                                ct=np.sum([a['joint_phase'][:,h]<=ph for a in other],axis=0)
                                for n in range(4):unique.append(dict(dataset=ds,op_subset=op,band=band,source=t,representation='joint',threshold=th,phase_threshold=ph,other_topologies=n,n_source=len(q),count=int((ct==n).sum()),rate=float((ct==n).mean())))
    if offset:
        diag=[]
        for t in T:
            ix=D.ix(t);p=np.unwrap(D.p[ix],axis=1);gd=-np.gradient(p,D.f,axis=1)/(2*np.pi)*1e12
            for key,x in [('phase_at_100k_deg',np.rad2deg(D.p[ix,0])),('phase_span_unwrapped_deg',np.rad2deg(p[:,-1]-p[:,0])),('group_delay_10_40GHz_median_ps',np.median(gd[:,D.band('10_40')],axis=1))]:diag.append(dict(topology=t,metric=key,**stats(x)))
        csvwrite(D.out/'phase_physical_diagnostics.csv',diag)
    prefix='phase_ablation' if offset else 'cross_topology';csvwrite(D.out/(prefix+'_summary.csv' if offset else prefix+'_matching.csv'),rows);csvwrite(D.out/(prefix+'_uniqueness.csv'),unique)
    if not offset:
        csvwrite(D.out/'representative_matching_cases.csv',cases)
        for k,c in enumerate(cases):
            if c['source']==c['target']:continue
            i,j=c['source_index'],c['target_index'];fig,ax=plt.subplots(2,1,figsize=(7,6),sharex=True)
            for v in (i,j):
                ax[0].semilogx(D.f,D.m[v],label=D.d.sample_id.iloc[v]);ax[1].semilogx(D.f,np.rad2deg(D.p[v]))
            ax[0].legend();ax[0].set_ylabel('dB');ax[1].set(ylabel='Phase (deg)',xlabel='Hz');fig.tight_layout();fig.savefig(D.out/'figures'/f'pair_{k:03}.png',dpi=130);plt.close(fig)
    # Nominal directional matrices (all other thresholds available in CSV).
    df=pd.DataFrame(rows)
    for rep in ['mag','norm','phase','joint','complex','complex_norm']:
        a=df[(df.dataset=='AB')&(~df.op_subset)&(df.band=='all')&(df.representation==rep)]
        if rep in ('mag','norm','joint'):a=a[a.mag_threshold==1]
        if rep in ('phase','joint'):a=a[a.phase_threshold==10]
        if rep.startswith('complex'):a=a[a.complex_threshold==.1]
        if a.empty:continue
        v=a.pivot(index='source',columns='target',values='rate').reindex(index=T,columns=T).to_numpy();fig,ax=plt.subplots(figsize=(6,5));im=ax.imshow(v,vmin=0,vmax=1);fig.colorbar(im,ax=ax);ax.set_xticks(range(4),T,rotation=30,ha='right');ax.set_yticks(range(4),T);ax.set_title(f'{phase_mode}: {rep}; row -> column')
        for i,j in np.ndindex(v.shape):ax.text(j,i,f'{v[i,j]:.2f}',ha='center',va='center')
        fig.tight_layout();fig.savefig(D.out/'figures'/f'matrix_{phase_mode}_{rep}.png',dpi=160);plt.close(fig)

def case(D,i,j,t,u,kind,dm):
    a=D.d.iloc[i];b=D.d.iloc[j];cols=['sample_id','uid','op','peak_gain','peak_ghz','circuit_p_vdd_w']+sorted(set(D.old.PARAMS[t]+D.old.PARAMS[u]));o=dict(source=t,target=u,kind=kind,source_index=int(i),target_index=int(j),mag_rmse=float(dm),max_mag_error=float(np.max(np.abs(D.m[i]-D.m[j]))),phase_rmse=float(np.rad2deg(np.sqrt(np.mean(circ(D.p[i]-D.p[j])**2)))))
    for x,y in [('source',a),('target',b)]:
        for k in cols:o[x+'_'+k]=y.get(k,np.nan)
    return o

def param_space(D,t,ix):
    names=D.old.PARAMS[t];a=D.d.iloc[ix][names].to_numpy(dtype=float)
    if not np.isfinite(a).all() or (a<=0).any():raise ValueError(f'Invalid parameter vector {t}')
    # Physical scales should be replaced by verified config transforms when available.
    # Defaults mirror common CTLE sweep conventions, explicit in output.
    plan=D.plans[t]; log_vars={k for k,v in plan['scales'].items() if v=='log'};b=plan['groups']['global_lhs']['bounds'];lo=np.array([b[k][0] for k in names],float);hi=np.array([b[k][1] for k in names],float)
    for j,k in enumerate(names):
        if k in log_vars:a[:,j]=np.log10(a[:,j]);lo[j]=np.log10(lo[j]);hi[j]=np.log10(hi[j])
    scale=hi-lo;scale[scale==0]=1
    return (a-lo)/scale,names,lo,hi,[k in log_vars for k in names]

def parameter(D):
    rows=[];groups=[];corr=[];pairs=[];scale_rows=[];pca_rows=[]
    for t in T:
        ix=D.ix(t);a,names,lo,hi,logs=param_space(D,t,ix);m=D.d.iloc[ix].reset_index(drop=True);qa=np.flatnonzero(m.stage=='4A');qb=np.flatnonzero(m.stage=='4B');qall=np.arange(len(ix));
        for k,l,h,lg in zip(names,lo,hi,logs):scale_rows.append(dict(topology=t,parameter=k,transform='log10' if lg else 'linear',configured_global_lhs_min_transformed=l,configured_global_lhs_max_transformed=h))
        for ds,q in [('A',qa),('B',qb),('AB',qall)]:
            for op in [False,True]:
                q=q if not op else q[m.op.iloc[q].eq(1).to_numpy()]
                if len(q)<2:continue
                for j,k in enumerate(names):
                    x=a[q,j];r=m.iloc[q][k].to_numpy(float);rows.append(dict(topology=t,dataset=ds,op_subset=op,parameter=k,**stats(r),near_configured_low=float((x<=.05).mean()),near_configured_high=float((x>=.95).mean()),outside_configured_global=float(((x<0)|(x>1)).mean())))
                cc=pd.DataFrame(a[q],columns=names).corr(method='spearman');
                for k in names:
                    for l in names:corr.append(dict(topology=t,dataset=ds,op_subset=op,parameter1=k,parameter2=l,spearman=cc.loc[k,l]))
                p=PCA().fit(a[q]);ev=p.explained_variance_ratio_;pca_rows.append(dict(topology=t,dataset=ds,op_subset=op,effective_rank=float(np.exp(-np.sum(ev[ev>0]*np.log(ev[ev>0])))),dimension90=int(np.searchsorted(np.cumsum(ev),.9)+1),dimension95=int(np.searchsorted(np.cumsum(ev),.95)+1)))
        for op in [False,True]:
            for g,jj in m.iloc[qb].groupby('sampling_group').indices.items():
                q=qb[jj];q=q[m.op.iloc[q].eq(1).to_numpy()] if op else q
                if not len(q):continue
                refs={'A':qa,'B_LOO':qb}
                for h,kk in m.iloc[qb].groupby('sampling_group').indices.items():refs['group:'+h]=qb[kk]
                for name,z in refs.items():
                    if op:z=z[m.op.iloc[z].eq(1).to_numpy()]
                    v,_=mag_nearest(a,q,z,D.args.chunk_size);groups.append(dict(topology=t,group=g,reference=name,op_subset=op,ref_n=len(z),**stats(v),novel_gt_0_05=float((v>.05).mean()),novel_gt_0_1=float((v>.1).mean())))
        # Pairwise projections and actual group labels; all formal records plotted.
        fig,axs=plt.subplots(len(names),len(names),figsize=(1.5*len(names),1.5*len(names)),squeeze=False)
        for j in range(len(names)):
            for k in range(len(names)):
                ax=axs[j,k]
                if j==k:ax.hist(a[qa,j],bins=25,alpha=.65,label='4A');ax.hist(a[qb,j],bins=25,alpha=.45,label='4B')
                elif j>k:ax.scatter(a[qa,k],a[qa,j],s=1,alpha=.25);ax.scatter(a[qb,k],a[qb,j],s=1,alpha=.15)
                else:ax.axis('off');continue
                if j==len(names)-1:ax.set_xlabel(names[k],fontsize=6,rotation=25)
                if k==0:ax.set_ylabel(names[j],fontsize=6)
                ax.tick_params(labelsize=5)
        fig.tight_layout();fig.savefig(D.out/'figures'/f'parameters_{t}.png',dpi=130);plt.close(fig)
        # RC path: correlations describe association only, not causation.
        for k in names:
            for field in ['lf_gain','peak_gain','peaking','peak_ghz','post_3db_ghz','circuit_p_vdd_w']:
                if field not in m:continue
                good=np.isfinite(m[field]);v=spearmanr(m.loc[good,k],m.loc[good,field]).statistic if good.sum()>2 else np.nan;pairs.append(dict(topology=t,parameter=k,metric=field,n=int(good.sum()),spearman=v))
    csvwrite(D.out/'parameter_coverage_summary.csv',rows);csvwrite(D.out/'parameter_coverage_by_group.csv',groups);csvwrite(D.out/'parameter_correlation.csv',corr);csvwrite(D.out/'parameter_scale.csv',scale_rows);csvwrite(D.out/'parameter_pca_summary.csv',pca_rows);csvwrite(D.out/'parameter_response_associations.csv',pairs)


def fixed_dist(D,q,z,band):
    """Small, bounded dev-reference x pool matrices ONLY; no full-data matrix."""
    bi=D.band(band);M=D.m[np.ix_(q,bi)];N=D.m[np.ix_(z,bi)];P=D.p[np.ix_(q,bi)];Q=D.p[np.ix_(z,bi)]
    dm=np.empty((len(q),len(z)),dtype=np.float64);joint=np.zeros(dm.shape,dtype=bool);pc=np.cos(P);ps=np.sin(P);qc=np.cos(Q);qs=np.sin(Q)
    for s in range(0,len(q),D.args.chunk_size):
        e=min(len(q),s+D.args.chunk_size);d=euclid(M[s:e],N);dm[s:e]=d
        # lower bound chord RMS <= circular RMS. Upper bound (pi/2)*chord RMS.
        lb=np.sqrt(np.maximum(0,(sqdist(pc[s:e],qc)+sqdist(ps[s:e],qs))/len(bi)));th=np.deg2rad(10);cand=(d<=1)&(lb<=th+1e-10);sure=cand&(lb*np.pi/2<=th-1e-10);joint[s:e]=sure
        for j in range(e-s):
            k=np.flatnonzero(cand[j]&~sure[j]);
            for start in range(0,len(k),256):
                kk=k[start:start+256];joint[s+j,kk]=np.sqrt(np.mean(circ(P[s+j]-Q[kk])**2,axis=1))<=th
    return dm,joint

def strat_order(labels,rng):
    # Random independent within-stratum ordering, then interleave to preserve proportions.
    keys=[];inds=[]
    for g in np.unique(labels):
        ix=np.flatnonzero(labels==g);rng.shuffle(ix);inds.extend(ix);keys.extend((np.arange(len(ix))+rng.random(len(ix)))/len(ix))
    return np.asarray(inds)[np.argsort(keys,kind='stable')]

def convergence(D):
    rows=[];chron=[];group_rows=[];rng=np.random.default_rng(D.args.seed);sizes=[250,500,1000,1500,2000,3000,4000,5000]
    for t in T:
        for op in [False,True]:
            ix=D.ix(t,'AB',op);n=len(ix)
            if n<20:continue
            m=D.d.iloc[ix].reset_index(drop=True);a,names,lo,hi,logs=param_space(D,t,ix)
            # Parameter-identical groups never straddle the development reference and pool.
            keys=m.parameter_key.where(m.parameter_key.ne(''),m.uid).to_numpy();uk=np.unique(keys);rng.shuffle(uk);ng=min(D.args.holdout,max(1,len(uk)//5));testkeys=uk[:ng];hold=np.flatnonzero(np.isin(keys,testkeys));pool=np.flatnonzero(~np.isin(keys,testkeys));
            if not len(hold) or not len(pool):continue
            q=ix[hold];z=ix[pool];log('Convergence',t,op,'dev',len(q),'pool',len(z))
            dm,j=fixed_dist(D,q,z,'all');dc,jc=fixed_dist(D,q,z,'10_40');dp=euclid(a[hold],a[pool]);
            stages=m.stage.to_numpy();batch=m.batch_order.to_numpy();labels=m.sampling_group.to_numpy();cells=m.cell.to_numpy();
            # Independent fixed reference (all its responses remain identical across repeats).
            csvwrite(D.out/f'dev_reference_{t}_{op}.csv',m.iloc[hold][['uid','parameter_key','stage','sampling_group']])
            def evaluate(sel,kind,rep,group='ALL'):
                if not len(sel):return
                mag=dm[:,sel].min(1);core=dc[:,sel].min(1);par=dp[:,sel].min(1);base=dict(topology=t,op_subset=op,method=kind,repeat=rep,group=group,n_train=len(sel),n_ref=len(hold),n_pool=len(pool))
                rec=dict(**base,mag_nn_median=float(np.median(mag)),mag_nn_p90=float(np.quantile(mag,.9)),core_nn_median=float(np.median(core)),param_nn_median=float(np.median(par)),joint_1dB_10deg=float(j[:,sel].any(1).mean()),core_joint_1dB_10deg=float(jc[:,sel].any(1).mean()),grid_occupied=len(set(cells[pool[sel]])-{-1}),param_cover_0_05=float((par<=.05).mean()),param_cover_0_1=float((par<=.1).mean()))
                for th in MT:rec[f'mag_cover_{th:g}']=float((mag<=th).mean());rec[f'core_cover_{th:g}']=float((core<=th).mean())
                rows.append(rec)
            # Actual-order development analysis: A then complete B batches.
            evaluate(np.flatnonzero(stages[pool]=='4A'),'chronological_dev',0)
            for b in sorted(set(batch[pool][stages[pool]=='4B'])):evaluate(np.flatnonzero((stages[pool]=='4A')|((stages[pool]=='4B')&(batch[pool]<=b))),'chronological_dev',0)
            for rep in range(D.args.repeats):
                for method,order in [('random',rng.permutation(len(pool))),('stratified',strat_order(labels[pool],rng))]:
                    for k in sorted(set([v for v in sizes if v<=len(order)]+[len(order)])):evaluate(order[:k],method,rep)
                for g in np.unique(labels[pool]):
                    order=rng.permutation(np.flatnonzero(labels[pool]==g));
                    for k in sorted(set([v for v in sizes if v<=len(order)]+[len(order)])):evaluate(order[:k],'within_group',rep,str(g))
            # Complete actual data, descriptive grid and marginal coverage; no self-match coverage.
            prev=np.flatnonzero(stages=='4A');seen=set(cells[prev])-{-1};chron.append(dict(topology=t,op_subset=op,stage='4A',n_new=len(prev),n_cumulative=len(prev),grid_occupied=len(seen),new_grid_cells=len(seen),mag_novel_gt_1=np.nan,joint_novel_1_10=np.nan))
            for b in sorted(set(batch[stages=='4B'])):
                new=np.flatnonzero((stages=='4B')&(batch==b));newcells=(set(cells[new])-{-1})-seen;res=cached_pair(D,ix[new],ix[prev],extra=False);seen.update(set(cells[new])-{-1});chron.append(dict(topology=t,op_subset=op,stage=f'4B_batch_{b:g}',n_new=len(new),n_cumulative=len(prev)+len(new),grid_occupied=len(seen),new_grid_cells=len(newcells),mag_novel_gt_1=float((res['mag']>1).mean()),joint_novel_1_10=float((res['joint_phase'][:,3]>10).mean())));prev=np.r_[prev,new]
            del dm,j,dc,jc,dp
    raw=pd.DataFrame(rows);csvwrite(D.out/'coverage_convergence_runs.csv',raw);csvwrite(D.out/'coverage_actual_sequence.csv',chron)
    if raw.empty:return
    by=['topology','op_subset','method','group','n_train','n_ref','n_pool'];fields=[c for c in raw if c not in by+['repeat']];summary=raw.groupby(by,dropna=False)[fields].agg(['mean','std',lambda x:x.quantile(.05),lambda x:x.quantile(.95)]);summary.columns=['_'.join([c,{'<lambda_0>':'p05','<lambda_1>':'p95'}.get(s,s)]) for c,s in summary.columns];summary=summary.reset_index();csvwrite(D.out/'coverage_convergence_summary.csv',summary[summary.method!='within_group']);csvwrite(D.out/'coverage_convergence_by_group.csv',summary[summary.method=='within_group'])
    for op in [False,True]:
        for field in ['mag_cover_1','joint_1dB_10deg','core_cover_1','param_cover_0_1','mag_nn_median']:
            fig,ax=plt.subplots(figsize=(8,5))
            for t,c in zip(T,COLORS):
                a=summary[(summary.topology==t)&(summary.op_subset==op)&(summary.method=='stratified')].sort_values('n_train');
                if a.empty:continue
                x=a.n_train.to_numpy(float);y=a[field+'_mean'].to_numpy(float);l=a[field+'_p05'].to_numpy(float);h=a[field+'_p95'].to_numpy(float);ax.plot(x,y,'o-',color=c,label=t);ax.fill_between(x,l,h,color=c,alpha=.15)
            ax.set(xlabel='Training pool size (fixed independent dev reference)',ylabel=field,title=f'OP={op}');ax.legend();fig.tight_layout();fig.savefig(D.out/'figures'/f'convergence_{field}_{op}.png',dpi=160);plt.close(fig)


def embedding(D):
    base=D.ix();X=D.m[base];P=D.p[base];Z=np.column_stack([np.cos(P),np.sin(P)]);weight=float(np.sqrt(X.var(0).sum()/max(Z.var(0).sum(),1e-30)));reps={'mag':X,'joint':np.column_stack([X,weight*Z]),'joint_offset':np.column_stack([X,weight*np.cos(circ(P-P[:,:1])),weight*np.sin(circ(P-P[:,:1]))])}
    rows=[];variance=[]
    for tag,F in reps.items():
        if tag=='joint_offset' and not D.args.phase_shape:continue
        nmax=min(D.args.pca_max,F.shape[1],len(F)-1);p=PCA(n_components=nmax,svd_solver='randomized',random_state=D.args.seed);XY=p.fit_transform(F);cum=np.cumsum(p.explained_variance_ratio_)
        for i,v in enumerate(p.explained_variance_ratio_):variance.append(dict(representation=tag,component=i+1,ratio=v,cumulative=cum[i]))
        rows.append(dict(representation=tag,weight=weight if tag!='mag' else 0,computed_components=nmax,**{f'dim_{int(th*100)}':int(np.searchsorted(cum,th)+1) if cum[-1]>=th else f'>{nmax}' for th in [.9,.95,.99]}))
        plot_embed(D,base,XY[:,:2],f'pca_AB_{tag}',stage=False)
        if D.args.skip_tsne:continue
        # Use same preprocessing and global PCA fit. This is visualization only, no rows omitted.
        if tag=='joint_offset':sets=[('AB',np.arange(len(base)))]
        else:sets=[('A',np.flatnonzero(D.d.stage.iloc[base].eq('4A'))),('AB',np.arange(len(base))) ]
        for ds,k in sets:
            if len(k)<4:continue
            key='max_iter' if 'max_iter' in inspect.signature(TSNE).parameters else 'n_iter';ts=TSNE(n_components=2,perplexity=min(30.,(len(k)-1)/3),random_state=D.args.seed,init='pca',learning_rate='auto',**{key:1000});xy=ts.fit_transform(XY[k,:min(50,XY.shape[1])]);plot_embed(D,base[k],xy,f'tsne_{ds}_{tag}',stage=False)
            if ds=='AB':plot_embed(D,base[k],xy,f'tsne_{ds}_{tag}_stage',stage=True)
    csvwrite(D.out/'pca_summary.csv',rows);csvwrite(D.out/'pca_explained_variance.csv',variance);jsonwrite(D.out/'embedding_settings.json',dict(joint_phase_weight=weight,tsne='shared AB PCA max 50 dimensions, all eligible samples, separate A/AB t-SNE fits not metrically comparable',pca_max=D.args.pca_max,seed=D.args.seed))

def plot_embed(D,ix,xy,name,stage):
    fig,ax=plt.subplots(figsize=(8,6));lab=D.d.stage.iloc[ix].to_numpy() if stage else D.d.topology.iloc[ix].to_numpy();labels=['4A','4B'] if stage else T
    for c,t in zip(COLORS,labels):
        k=lab==t;ax.scatter(xy[k,0],xy[k,1],s=5,alpha=.4,label=t,c=c)
    ax.legend();ax.set_title(name);fig.tight_layout();fig.savefig(D.out/'figures'/f'{name}.png',dpi=170);plt.close(fig)


def inverse(D):
    rows=[];down=[];examples=[]
    for t in T:
        for op in [False,True]:
            q=D.ix(t,'AB',op);
            if not len(q):continue
            others=np.setdiff1d(D.ix(None,'AB',op),q);a,names,lo,hi,logs=param_space(D,t,q);idx={v:j for j,v in enumerate(q)}
            for ref,z in [('same_topology',q),('other_topologies',others)]:
                b=cached_pair(D,q,z,extra=False);match=b['joint_id']>=0;js=b['joint_id'][match];isrc=q[match];base=dict(topology=t,op_subset=op,reference=ref,n_source=len(q),n_reference=len(z));o=dict(**base,matched=int(match.sum()),rate=float(match.mean()) if len(match) else np.nan,**{'candidate_count_'+k:v for k,v in stats(b['candidate_count_1_10']).items()})
                if len(js):
                    x=D.d.iloc[isrc];y=D.d.iloc[js];o['known_op_mismatch_rate']=float(((x.op.to_numpy()!=y.op.to_numpy())&x.op.notna().to_numpy()&y.op.notna().to_numpy()).sum()/len(js));o['median_abs_peak_gain_difference']=float(np.median(np.abs(x.peak_gain.to_numpy()-y.peak_gain.to_numpy())));o['median_abs_power_difference_w']=float(np.nanmedian(np.abs(x.circuit_p_vdd_w.to_numpy()-y.circuit_p_vdd_w.to_numpy())))
                    if ref=='same_topology':
                        dd=np.linalg.norm(a[[idx[v] for v in isrc]]-a[[idx[v] for v in js]],axis=1)/np.sqrt(len(names));o['median_parameter_distance']=float(np.median(dd));o['different_parameter_key_rate']=float((x.parameter_key.to_numpy()!=y.parameter_key.to_numpy()).mean())
                        for k in np.argsort(dd)[-3:]:examples.append(case(D,isrc[k],js[k],t,t,'same_response_different_parameters',b['joint_mag_at_1_10'][np.flatnonzero(match)[k]]))
                rows.append(o)
                # 200/400 log-spaced indices; evaluate full-grid interpolation error and NN preservation.
                for n in [200,400]:
                    fi=np.unique(np.rint(np.linspace(0,1200,n)).astype(int));m=D.m[:,fi];v,k=mag_nearest(m,q,z,D.args.chunk_size);valid=k>=0;orig=b['mag_id'];vv=np.full(len(q),np.inf);vv[valid]=np.sqrt(np.mean((D.m[q[valid]]-D.m[k[valid]])**2,axis=1));err=[];phase_err=[]
                    for row in q:
                        mm=np.interp(np.arange(1201),fi,D.m[row,fi]);ph=np.unwrap(D.p[row]);pp=np.interp(np.arange(1201),fi,ph[fi]);err.append(np.sqrt(np.mean((D.m[row]-mm)**2)));phase_err.append(np.rad2deg(np.sqrt(np.mean(circ(D.p[row]-pp)**2))))
                    down.append(dict(**base,points=len(fi),mag_nn_id_retention=float((k==orig).mean()),full_grid_mag_regret_median=float(np.median(vv[valid]-b['mag'][valid])) if valid.any() else np.nan,full_grid_mag_regret_p95=float(np.quantile(vv[valid]-b['mag'][valid],.95)) if valid.any() else np.nan,interpolation_mag_median=float(np.median(err)),interpolation_mag_p95=float(np.quantile(err,.95)),interpolation_phase_median_deg=float(np.median(phase_err)),interpolation_phase_p95_deg=float(np.quantile(phase_err,.95))))
    csvwrite(D.out/'inverse_ambiguity_summary.csv',rows);csvwrite(D.out/'inverse_parameter_examples.csv',examples);csvwrite(D.out/'downsampling_summary.csv',down)


def decision(D):
    required=['traditional_group_counts.csv','target_coverage_summary.csv','sampling_group_novelty.csv','parameter_coverage_by_group.csv','coverage_convergence_by_group.csv','cross_topology_matching.csv','phase_ablation_summary.csv','inverse_ambiguity_summary.csv']
    missing=[x for x in required if not (D.out/x).exists()];
    if missing:raise ValueError('Sampling evidence missing: '+', '.join(missing))
    tab=pd.read_csv(D.out/'sampling_group_novelty.csv');par=pd.read_csv(D.out/'parameter_coverage_by_group.csv');tg=pd.read_csv(D.out/'target_coverage_summary.csv');counts=pd.read_csv(D.out/'traditional_group_counts.csv');rows=[]
    for t in T:
        for g,k in D.d.iloc[D.ix(t,'B')].groupby('sampling_group'):
            o=dict(topology=t,sampling_group=g,n=len(k),op_pass_rate=float(k.op.eq(1).mean()),peak_gain_median=float(k.peak_gain.median()),power_median_w=float(k.circuit_p_vdd_w.median()),main_hit_rate=float(k.main.mean()),core_hit_rate=float(k.core.mean()))
            for ref in ['same_A','same_HA','same_B_LOO','other_AB','other_ALL']:
                for op in [False,True]:
                    a=tab[(tab.topology==t)&(tab.group==g)&(tab.reference==ref)&(tab.band=='all')&(tab.op_subset==op)]
                    for rep in ['mag','phase','joint']:
                        b=a[a.representation==rep];
                        if rep in ['mag','joint']:b=b[b.mag_threshold==1]
                        if rep in ['phase','joint']:b=b[b.phase_threshold==10]
                        if len(b)==1:
                            suffix=f'{ref}_{rep}'+('_op' if op else '');o['novel_rate_'+suffix]=1-float(b.rate.iloc[0]);o['novel_per_100_'+suffix]=100*(1-float(b.rate.iloc[0]))
            a=par[(par.topology==t)&(par.group==g)&(par.reference=='A')&(~par.op_subset)];
            if len(a):o['parameter_novel_gt_0_1']=float(a.novel_gt_0_1.iloc[0])
            o['stage4b_planned_n']=D.plans[t]['groups'][g]['count'];o['stage4b_bounds_json']=json.dumps(D.plans[t]['groups'][g]['bounds']);o['decision_status']='pending_review_of_full_evidence_and_actual_sampling_bounds';rows.append(o)
    csvwrite(D.out/'sampling_group_evaluation.csv',rows)
    # Do not manufacture allocations; final 5,000/topology provisional plan is a research judgment after upload.
    jsonwrite(D.out/'stage4c_decision_status.json',dict(status='pending_research_review',required_new_per_topology={t:5000 for t in T},total_new=20000,reason='Actual group statistics produced. No automatic quotas: requires review of convergence, OP, phase ablation, and verified group parameter bounds. Stage4C final additionally requires ML evidence.',evidence='sampling_group_evaluation.csv'))
    (D.out/'analysis_report.md').write_text('# Stage 4A+B calculation handoff\n\nQuantitative modules completed. See sampling_group_evaluation.csv, directional matching tables, phase ablation, convergence, and figures. Full scientific interpretation and 5,000-per-topology Stage 4C provisional plan are pending review of these actual outputs. No simulation allocation was invented.\n',encoding='utf-8')
    log('Sampling evidence ready; no arbitrary quotas written.')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--output',type=Path);p.add_argument('--module',choices=MODULES+['all'],default='audit');p.add_argument('--audit-approved',action='store_true',help='Use ONLY after reviewing Step1 engineering audit and clearing comparability blockers');p.add_argument('--history-approved',action='store_true',help='Use ONLY when Step1 verified historical compatibility');p.add_argument('--chunk-size',type=int,default=64);p.add_argument('--n-jobs',type=int,default=4);p.add_argument('--seed',type=int,default=42);p.add_argument('--repeats',type=int,default=20);p.add_argument('--holdout',type=int,default=500);p.add_argument('--pca-max',type=int,default=256);p.add_argument('--skip-tsne',action='store_true');p.add_argument('--phase-shape',action='store_true',help='Also plot offset-ablation embedding');p.add_argument('--force',action='store_true');args=p.parse_args();args.root=args.root.resolve();args.output=(args.output or args.root/'dataset'/'analysis'/'stage4ab'/'joint_analysis').resolve()
    if min(args.chunk_size,args.n_jobs,args.repeats,args.holdout,args.pca_max)<1:p.error('positive resource options required')
    sys.path.insert(0,str(args.root));import stage4a_joint_analysis as old
    if args.module!='audit' and not args.audit_approved:p.error('Run Step 1 engineering acceptance and clear blockers, then supply --audit-approved. Do not bypass it.')
    with threadpool_limits(limits=args.n_jobs):
        D=Data(args,old)
        if args.module=='audit':return
        if D.blockers:raise ValueError('Unresolved formal data/configuration blockers: '+str(D.blockers))
        fun={'traditional_metrics':traditional,'novelty':novelty,'cross_topology':cross,'phase_ablation':lambda d:cross(d,True),'parameter_coverage':parameter,'convergence':convergence,'visualization':embedding,'inverse_ambiguity':inverse,'sampling_decision':decision}
        donepath=D.out/'module_status.json';done=json.loads(donepath.read_text()) if donepath.exists() else {};done=done if done.get('signature')==D.sig else {'signature':D.sig,'modules':{}}
        mods=MODULES[1:] if args.module=='all' else [args.module]
        for mod in mods:
            if done['modules'].get(mod)=='completed' and not args.force:log('Resume: skip completed',mod);continue
            if mod=='sampling_decision' and any(done['modules'].get(x)!='completed' for x in MODULES[1:] if x not in ('visualization','sampling_decision')):raise ValueError('All quantitative modules must be completed with same signature before sampling_decision')
            log('Start',mod);done['modules'][mod]='running';jsonwrite(donepath,done);start=time.perf_counter()
            try:fun[mod](D)
            except Exception as exc:
                done['modules'][mod]='failed';done['last_error']=str(exc);jsonwrite(donepath,done);raise
            done['modules'][mod]='completed';done.pop('last_error',None);jsonwrite(donepath,done);log('Done',mod,round(time.perf_counter()-start,1),'s')
        jsonwrite(D.out/'joint_analysis_summary.json',dict(version=VERSION,signature=D.sig,ac_valid=len(D.d),formal_ac_valid=int(D.sets['AB'].sum()),historical_ac_valid=int(D.sets['H'].sum()),formal_numeric_op_pass=int(D.op.sum()),completed_modules=[x for x,y in done['modules'].items() if y=='completed'],status='calculation_outputs_only; research report and provisional allocation after review'))
if __name__=='__main__':main()
