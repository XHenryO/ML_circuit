#!/usr/bin/env python3
"""Read-only CTLE joint analysis, v1.0. Run from Inverse-main.
Requires numpy pandas scipy matplotlib scikit-learn. No Spectre or repo writes
except output directory. All valid records retained; unknown historical OP excluded
only from the numeric-OP subset. Native-grid comparisons, no response normalization.
"""
import argparse, hashlib, inspect, json, itertools, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.signal import find_peaks
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

VERSION='1.0'; SEED=42
T=['SD-CTLE','CTLE-IND','CTLE-RC','CTLE-Path']
COLORS=['tab:blue','tab:orange','tab:green','tab:purple']
HIST={
T[0]: [('3A','SD-CTLE/joint500_v03_g6th_4zh'),('3B','SD-CTLE/stage3b_both_v03_tohupl03'),('pre4','SD-CTLE/rl_cs_pre_stage4_v03_3wd8j1bw')],
T[1]: [('3A','Ind/stage3_lhs_v03_isyirp2s'),('3B','Ind/stage3b_step1_v03_900xbd0z'),('3B','Ind/stage3b_step2_v03_d458xwdq'),('3B','Ind/stage3b_step3_v03_1b6gh469'),('pre4','Ind/pre_stage4_small_ind_v03_zpkbgh3b')],
T[2]: [('3A','add_rc/lhs500_v03_urc2h5t2'),('3B','add_rc/stage3b592_v03_3bb9c0ku'),('pre4','add_rc/cs_clf52_v03_jh7icnpx')],
T[3]: [('3A','Multi-path/lhs_v03_o2rdd1xd'),('3B','Multi-path/followup/lhs_v03_04pspk_w'),('pre4','Multi-path/pre_stage4_highfreq/lhs_v03_rm0pgax0')]}
BASE=['w_finger_m','l_m','rl_ohm','rs_ohm','cs_f','ibias_a']
PARAMS={T[0]:BASE,T[1]:BASE+['ind_h'],T[2]:BASE+['rlf_ohm','clf_f'],T[3]:BASE+['ws_finger_m','ls_m','rmul_ohm','cmul_f','ibiass_a']}
FB=np.array([.0001,.1,1,5,10,20,30,35,40,48,60,np.nextafter(100.,np.inf)])
PB=np.array([0,1,3,6,10,15,20,np.inf]); NC=77
TARGETS={'main':(5,60,3,10),'core':(10,40,3,10),'mid_high':(20,35,3,np.inf),'gap':(35,48,3,np.inf),'extension':(48,60,3,np.inf),'strong':(5,60,10,15),'extreme':(5,60,15,np.inf)}
MT=[.1,.5,1.,2.]; PT=[2,5,10,20]; GT=[-np.inf,-15,-10,-5,0]
RULES=['parameter_valid','dc_success','op_data_pass','saturation_pass','voltage_pass','bias_pass','node_pass','symmetry_pass','power_pass','body_junction_pass']

def truth(x): return str(x).strip().lower() in ('true','pass','1','yes')
def readtable(path):
    if not path.is_file(): return None
    d=pd.read_csv(path,low_memory=False,dtype={'sample_id':str})
    if 'sample_id' not in d: raise ValueError(f'No sample_id in {path}')
    if d.sample_id.duplicated().any(): raise ValueError(f'Duplicate IDs in {path}')
    return d.set_index('sample_id')
def align(d,ids,path):
    if d is None: return pd.DataFrame(index=ids)
    if set(ids)!=set(d.index): raise ValueError(f'ID set mismatch {path}: NPZ {len(ids)} vs CSV {len(d)}')
    return d.loc[ids]
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def source_list(setup):
    for t in T:
        for stage,rel in HIST[t]:
            matches=list((setup/rel/'CTLE_Dataset').rglob('ac_response.npz'))
            if len(matches)!=1: raise RuntimeError(f'Expected one NPZ: {rel}, got {matches}')
            yield t,stage,matches[0]
        root=setup/'stage4'/t/'stage4a'
        merged=root/'data'/'ac_response.npz'
        if merged.is_file(): yield t,'4A',merged
        else:
            parts=sorted((root/'_checkpoints').glob('batch_*/data/ac_response.npz'))
            if len(parts)!=2: raise RuntimeError(f'Expected merged or two checkpoint NPZ: {root}')
            for p in parts: yield t,'4A',p

def load(setup):
    meta=[]; mag=[]; phi=[]; audit=[]; canonical=None
    for t,stage,p in source_list(setup):
        parent=p.parent; rel=str(parent.relative_to(setup)); print('Loading',rel,flush=True)
        fp=next((x for x in [parent/'frequency.npy',parent.parent/'frequency.npy'] if x.is_file()),None)
        if fp is None: raise FileNotFoundError(f'frequency.npy: {p}')
        f=np.load(fp,allow_pickle=False)
        if f.shape!=(1201,) or not np.allclose(f,np.logspace(5,11,1201),rtol=1e-8,atol=0):raise ValueError(f'Unexpected grid: {fp}')
        if canonical is None: canonical=f.copy()
        equal=np.array_equal(f,canonical)
        if not equal: raise ValueError(f'Frequency arrays not elementwise equal: {fp}; inspect before combining')
        with np.load(p,allow_pickle=False) as z:
            r=np.asarray(z['H_real']); i=np.asarray(z['H_imag']); dt=str(r.dtype)+'/'+str(i.dtype)
            if 'sample_ids' not in z: raise ValueError(f'No sample_ids: {p}; do not assume row ordering')
            ids=z['sample_ids'].astype(str)
            if r.shape!=i.shape or r.shape!=(len(ids),len(f)) or len(set(ids))!=len(ids):raise ValueError(f'Array/ID mismatch {p}')
        r=r.astype(np.float64);i=i.astype(np.float64);a=np.hypot(r,i)
        valid=np.isfinite(r).all(1)&np.isfinite(i).all(1)&np.isfinite(a).all(1)&(a>0).all(1)
        tables={name:align(readtable(parent/(name+'.csv')),ids,parent/name) for name in ['parameters','validation','sampling_manifest','circuit_op']}
        v=tables['validation'];s=tables['sampling_manifest'];pars=tables['parameters'];c=tables['circuit_op']
        if 'ac_data_pass' in v: valid &= v.ac_data_pass.map(truth).to_numpy()
        if 'numeric_op_pass' in v: op=v.numeric_op_pass.map(truth).astype(float); op_src='validation_numeric'
        elif 'numeric_op_pass' in s: op=s.numeric_op_pass.map(truth).astype(float);op_src='manifest_numeric'
        elif set(RULES+['run_status','region_pass','failure_reason']).issubset(v.columns):
            # Reconstruct the Stage4A logical gate from recorded flags, not raw OP values.
            # Keep provenance: historical physical threshold equivalence is not established.
            op=(v[RULES].apply(lambda col:col.map(truth)).all(axis=1) & v.run_status.eq('completed') & v.region_pass.isin(['pass','unknown']) & ~v.failure_reason.fillna('').str.contains('MODEL_RANGE',regex=False)).astype(float)
            op_src='historical_reconstructed_flags'
        else:
            op=pd.Series(np.nan,index=ids);op_src='unknown_historical'
        if 'numeric_op_pass' in v and 'numeric_op_pass' in s and not np.array_equal(v.numeric_op_pass.map(truth),s.numeric_op_pass.map(truth)):raise ValueError(f'OP mismatch {p}')
        d=pd.DataFrame({'sample_id':ids,'topology':t,'stage':stage,'batch':rel,'uid':[f'{t}|{stage}|{rel}|{x}' for x in ids],'op':op.to_numpy(),'op_source':op_src,'ac_valid':valid,'sampling_group':s['sampling_group'].to_numpy() if 'sampling_group' in s else ('global_lhs' if stage=='3A' else 'historical_unknown')})
        for k in PARAMS[t]:
            if k in pars:d[k]=pd.to_numeric(pars[k],errors='coerce').to_numpy()
            elif k in s:d[k]=pd.to_numeric(s[k],errors='coerce').to_numpy()
            else:d[k]=np.nan
        for k in c.columns:
            if 'power' in k.lower() or 'vdd' in k.lower():d['circuit_'+k]=c[k].to_numpy()
        if 'op_data_pass' in v:d['op_complete']=v.op_data_pass.map(truth).to_numpy()
        if 'failure_reason' in v:d['failure_reason']=v.failure_reason.to_numpy()
        m=20*np.log10(a[valid]); ph=np.arctan2(i[valid],r[valid]);d=d.loc[valid].reset_index(drop=True)
        if stage=='4A' and (d[PARAMS[t]].isna().any().any() or d.op.isna().any()):raise ValueError(f'Missing Stage4A design/OP data: {p}')
        meta.append(d);mag.append(m);phi.append(ph)
        audit.append(dict(topology=t,stage=stage,batch=rel,records=len(ids),valid=int(valid.sum()),invalid=int((~valid).sum()),invalid_ids=';'.join(ids[~valid]),op_known=int(d.op.notna().sum()),op_pass=int((d.op==1).sum()),op_complete=int(d.op_complete.sum()) if 'op_complete' in d else None,shape=str(r.shape),dtype=dt,grid_equal=equal,npz_sha256=sha(p),frequency_sha256=sha(fp)))
    d=pd.concat(meta,ignore_index=True); assert d.uid.is_unique
    return canonical,d,np.concatenate(mag),np.concatenate(phi),pd.DataFrame(audit)

def metrics(f,d,m):
    ix=m.argmax(1); pk=m[np.arange(len(m)),ix]; d['lf_gain']=m[:,0];d['peak_gain']=pk;d['peaking']=pk-m[:,0];d['peak_ghz']=f[ix]/1e9
    d['location']=np.where(ix==0,'lower_boundary',np.where(ix==len(f)-1,'upper_boundary','interior'))
    logf=np.log10(f)
    for g in [10,25,40,50,60]:d[f'gain_{g}GHz']=[np.interp(np.log10(g*1e9),logf,row) for row in m]
    post=[]; width=[]; slope=[]
    for row,j,p in zip(m,ix,pk):
        below=np.flatnonzero(row[j+1:]<=p-3)
        if len(below):
            k=j+1+below[0]; x=logf[k-1]+(p-3-row[k-1])*(logf[k]-logf[k-1])/(row[k]-row[k-1]);post.append(10**x/1e9);width.append(10**x/1e9-f[j]/1e9)
        else:post.append(np.nan);width.append(np.nan)
        slope.append(np.polyfit(logf[(f>=5e9)&(f<=60e9)],row[(f>=5e9)&(f<=60e9)],1)[0])
    d['post_3db_ghz']=post;d['post_3db_width_ghz']=width;d['post_censored']=np.isnan(post);d['slope_5_60_db_dec']=slope
    for prom in [.5,1.]:
        for dist in [10,20,40]:
            d[f'peaks_{prom}_{dist}']=[len(find_peaks(row,prominence=prom,distance=dist)[0]) for row in m]
            d[f'notches_{prom}_{dist}']=[len(find_peaks(-row,prominence=prom,distance=dist)[0]) for row in m]
    for name,(a,b,c,e) in TARGETS.items():d[name]=(d.location=='interior')&(d.peak_ghz>=a)&(d.peak_ghz<b)&(d.peaking>=c)&(d.peaking<e)
    fi=np.searchsorted(FB,d.peak_ghz,side='right')-1;pi=np.searchsorted(PB,d.peaking,side='right')-1
    d['cell']=np.where((d.location=='interior')&(fi>=0)&(fi<11)&(pi>=0)&(pi<7),pi*11+fi,-1)
    d['parameter_key']=''
    for t in T:
        sel=d.topology==t
        if not sel.any():continue
        p=d.loc[sel,PARAMS[t]]
        # Match repository's .13g tuple convention; missing values cannot match.
        keys=p.apply(lambda r:'|'.join(format(float(x),'.13g') for x in r) if r.notna().all() else '',axis=1)
        d.loc[sel,'parameter_key']=keys.map(lambda x:t+'|'+x if x else '')
    return d

def grids(d,min_n=1):
    counts=np.stack([np.bincount(d.loc[(d.topology==t)&(d.cell>=0),'cell'].astype(int),minlength=NC) for t in T]);g=counts>=min_n; occ=g.sum(0);return counts,g,occ

def matrixplot(a,title,path,labels=T,fmt='.2f'):
    fig,ax=plt.subplots(figsize=(6,5));im=ax.imshow(a,aspect='auto');fig.colorbar(im,ax=ax);ax.set_xticks(range(len(labels)),labels,rotation=30,ha='right');ax.set_yticks(range(len(labels)),labels);ax.set_title(title)
    for i,j in np.ndindex(a.shape):ax.text(j,i,format(a[i,j],fmt),ha='center',va='center',fontsize=8)
    fig.tight_layout();fig.savefig(path,dpi=180);plt.close(fig)

def coverage(d,out,sets):
    target=[];gridrows=[];contrib=[];jacc=[];gains=[]
    for name,mask in sets.items():
        for op in ['all','op']:
            sub=d.loc[mask & ((d.op==1) if op=='op' else True)]
            for t,a in sub.groupby('topology'):
                for k in TARGETS:
                    for g in GT:
                        target.append(dict(dataset=name,op=op,topology=t,target=k,threshold=g,n=len(a),hits=int((a[k]&(a.peak_gain>=g)).sum())))
                for k in ['lf_gain','peak_gain','peaking','peak_ghz','gain_10GHz','gain_25GHz','gain_40GHz','gain_50GHz','gain_60GHz','post_3db_ghz','slope_5_60_db_dec']+(['circuit_p_vdd_w'] if 'circuit_p_vdd_w' in a else []):
                    q=a[k].quantile([0,.25,.5,.75,1]).tolist();gains.append([name,op,t,k,*q,a[k].mean(),a[k].notna().sum()])
            counts,_,_=grids(sub)
            for i,t in enumerate(T):
                for j,n in enumerate(counts[i]):gridrows.append([name,op,t,j,int(n)])
            for th in [1,3,5]:
                _,g,o=grids(sub,th);un=(o>0).sum()
                for i,t in enumerate(T):
                    contrib.append([name,op,th,t,int(g[i].sum()),int((g[i]&(o==1)).sum()),float((g[i]/np.maximum(o,1)).sum()),int(un),*[(o==n).sum() for n in range(5)]])
                    for j,u in enumerate(T):
                        den=(g[i]|g[j]).sum();jacc.append([name,op,th,t,u,(g[i]&g[j]).sum()/den if den else np.nan])
            fig,ax=plt.subplots(1,2,figsize=(15,5));
            for i,t in enumerate(T):
                a=sub[(sub.topology==t)&(sub.location=='interior')];ax[0].scatter(a.peak_ghz,a.peaking,s=5,alpha=.45,color=COLORS[i],label=t)
            ax[0].set(xscale='log',xlim=(1e-4,100),ylim=(0,max(35,d.peaking.max()+1)),xlabel='Peak frequency (GHz)',ylabel='Peaking (dB)');ax[0].legend()
            im=ax[1].imshow((counts>0).sum(0).reshape(7,11),origin='lower',vmin=0,vmax=4,aspect='auto');fig.colorbar(im,ax=ax[1]);ax[1].set(xlabel='Frequency bin',ylabel='Peaking bin');fig.suptitle(f'{name}: {op}');fig.tight_layout();fig.savefig(out/f'coverage_{name}_{op}.png',dpi=180);plt.close(fig)
            fig,axs=plt.subplots(2,2,figsize=(12,8),sharex=True,sharey=True)
            for i,t in enumerate(T):
                a=sub[(sub.topology==t)&(sub.location=='interior')];axs.flat[i].scatter(a.peak_ghz,a.peaking,s=5,alpha=.45,color=COLORS[i]);axs.flat[i].set(title=t,xscale='log',xlim=(1e-4,100),ylim=(0,max(35,d.peaking.max()+1)),xlabel='Peak GHz',ylabel='Peaking dB')
            fig.tight_layout();fig.savefig(out/f'coverage_separate_{name}_{op}.png',dpi=180);plt.close(fig)
            fig,ax=plt.subplots(figsize=(10,5));im=ax.imshow(np.log1p(counts.sum(0).reshape(7,11)),origin='lower',aspect='auto');fig.colorbar(im,ax=ax,label='log(1 + count)');ax.set(xlabel='Frequency bin',ylabel='Peaking bin');fig.tight_layout();fig.savefig(out/f'count_heatmap_{name}_{op}.png',dpi=180);plt.close(fig)
    pd.DataFrame(target).to_csv(out/'targets_gain_thresholds.csv',index=False)
    pd.DataFrame(gridrows,columns=['dataset','op','topology','cell','count']).to_csv(out/'grid_counts.csv',index=False)
    pd.DataFrame(contrib,columns=['dataset','op','min_n','topology','occupied','exclusive','shapley','union','n0','n1','n2','n3','n4']).to_csv(out/'coverage_contribution.csv',index=False)
    pd.DataFrame(jacc,columns=['dataset','op','min_n','source','target','jaccard']).to_csv(out/'jaccard.csv',index=False)
    pd.DataFrame(gains,columns=['dataset','op','topology','metric','min','q25','median','q75','max','mean','n']).to_csv(out/'gain_bandwidth_summary.csv',index=False)

def nearest(m,src,dst,band,exclude_self=True):
    if not len(dst):return np.full(len(src),np.nan),np.full(len(src),-1)
    vals=[];ids=[];b=np.flatnonzero(band);Y=m[np.ix_(dst,b)]
    for q in np.array_split(src,max(1,int(np.ceil(len(src)/128)))):
        D=cdist(m[np.ix_(q,b)],Y,'euclidean')/np.sqrt(len(b))
        if exclude_self:D[q[:,None]==dst[None,:]]=np.inf
        k=D.argmin(1);v=D[np.arange(len(q)),k];vals.extend(v);ids.extend(np.where(np.isfinite(v),dst[k],-1))
    return np.asarray(vals),np.asarray(ids)

def summary(vals):
    v=np.asarray(vals);v=v[np.isfinite(v)]
    if not len(v):return dict(n=0)
    return dict(n=len(v),**{k:float(x) for k,x in zip(['min','q25','median','q75','q90','q95','max'],np.quantile(v,[0,.25,.5,.75,.9,.95,1]))},**{f'le_{x}':float((v<=x).mean()) for x in MT})

def pair_analysis(f,d,m,ph,out,sets):
    rows=[];matches=[];examples=[]; novelty=[]
    bands={'all':np.ones(len(f),bool),'1_60':(f>=1e9)&(f<=60e9),'5_60':(f>=5e9)&(f<=60e9),'10_40':(f>=10e9)&(f<=40e9)}
    labels=d.topology.to_numpy();op=d.op.to_numpy()==1
    # Evaluate every candidate with magnitude RMSE <=2, not just the nearest magnitude candidate.
    for ds in ['A','B','C','D','E']:
        base=np.flatnonzero(sets[ds]);
        for bn,band in bands.items():
            print('Nearest neighbors',ds,bn,flush=True);bi=np.flatnonzero(band);norm=np.sqrt(len(bi))
            for ti,t in enumerate(T):
                src=base[labels[base]==t]
                for u in T+['all_other','all']:
                    dst=base[(labels[base]!=t) if u=='all_other' else np.ones(len(base),bool) if u=='all' else labels[base]==u]
                    for mode in ['all','target_op','both_op']:
                        q=src[op[src]] if mode=='both_op' else src;z=dst[op[dst]] if mode!='all' else dst
                        if not len(q) or not len(z):continue
                        vals,idx=nearest(m,q,z,band);valid=idx>=0;maxerr=np.max(np.abs(m[np.ix_(q[valid],bi)]-m[np.ix_(idx[valid],bi)]),axis=1) if valid.any() else []
                        rows.append(dict(dataset=ds,band=bn,source=t,target=u,op_mode=mode,n_source=len(q),**summary(vals),max_point_median=float(np.median(maxerr)) if len(maxerr) else np.nan))
                        if ds in ['C','D'] and bn=='all' and mode=='all' and u in T and t!=u:
                            order=np.argsort(vals);pick=list(order[:3])+list(order[-1:]);
                            for k in pick:
                                j=idx[k];i=q[k]
                                if j<0:continue
                                phase=np.rad2deg(np.angle(np.exp(1j*(ph[i]-ph[j]))));examples.append(dict(dataset=ds,source=t,target=u,uid_source=d.uid.iloc[i],uid_target=d.uid.iloc[j],mag_rmse=vals[k],phase_rmse=np.sqrt(np.mean(phase**2)),max_mag_error=np.max(np.abs(m[i]-m[j])),type='hard' if k==order[-1] else 'close',power_source_w=d.iloc[i].get('circuit_p_vdd_w',np.nan),power_target_w=d.iloc[j].get('circuit_p_vdd_w',np.nan),op_source=d.op.iloc[i],op_target=d.op.iloc[j]))
                                if ds=='C':
                                    fig,ax=plt.subplots(2,1,figsize=(7,6),sharex=True);ax[0].semilogx(f,m[i],label=d.uid.iloc[i].split('|')[-1]);ax[0].semilogx(f,m[j],label=d.uid.iloc[j].split('|')[-1]);ax[1].semilogx(f,np.rad2deg(ph[i]));ax[1].semilogx(f,np.rad2deg(ph[j]));ax[0].set_ylabel('dB');ax[1].set(ylabel='Phase deg',xlabel='Hz');ax[0].legend();fig.tight_layout();fig.savefig(out/f'pair_{ti}_{T.index(u)}_{i}_{j}.png',dpi=150);plt.close(fig)
                        # full joint search for both datasets and all requested bands and OP modes
                        if ds not in ['C','D'] or u not in T:continue
                        hits=np.zeros((len(MT),len(PT)),int)
                        mag_hits=np.zeros(len(MT),int)
                        for qq in np.array_split(q,max(1,int(np.ceil(len(q)/64)))):
                            D=cdist(m[np.ix_(qq,bi)],m[np.ix_(z,bi)],'euclidean')/norm;D[qq[:,None]==z[None,:]]=np.inf
                            for k,dm in enumerate(MT):mag_hits[k]+=(D<=dm).any(1).sum()
                            for row,ii in enumerate(qq):
                                jj=np.flatnonzero(D[row]<=max(MT));
                                if not len(jj):continue
                                delta=ph[ii,bi]-ph[np.ix_(z[jj],bi)];delta=(delta+np.pi)%(2*np.pi)-np.pi;pr=np.sqrt(np.mean(delta**2,axis=1))*180/np.pi
                                for k,dm in enumerate(MT):
                                    for l,dp in enumerate(PT):hits[k,l]+=np.any((D[row,jj]<=dm)&(pr<=dp))
                        for k,dm in enumerate(MT):
                            for l,dp in enumerate(PT):matches.append([ds,bn,t,u,mode,dm,dp,len(q),mag_hits[k],hits[k,l],mag_hits[k]/len(q),hits[k,l]/len(q)])
    pd.DataFrame(rows).to_csv(out/'nearest_summary.csv',index=False)
    mat=pd.DataFrame(matches,columns=['dataset','band','source','target','op_mode','mag_threshold','phase_threshold','n_source','mag_hits','joint_hits','mag_rate','joint_rate']);mat.to_csv(out/'substitution_matrices.csv',index=False)
    for (ds,bn,mode,dm,dp),a in mat.groupby(['dataset','band','op_mode','mag_threshold','phase_threshold']):
        if bn!='all' or mode!='all' or dp not in [5,10]:continue
        for field in ['mag_rate','joint_rate']:
            v=a.pivot(index='source',columns='target',values=field).reindex(index=T,columns=T).to_numpy();matrixplot(v,f'{ds} {field} {dm} dB / {dp} deg',out/f'matrix_{ds}_{field}_{dm}_{dp}.png')
    pd.DataFrame(examples).to_csv(out/'representative_pairs.csv',index=False)
    historical=np.flatnonzero(sets['B']);current=np.flatnonzero(sets['C']);allband=bands['all']
    for t in T:
        q=current[labels[current]==t]
        for tag,z in [('same_history',historical[labels[historical]==t]),('all_history',historical),('other_topologies_D',np.flatnonzero(sets['D']&(labels!=t)))]:
            val,ind=nearest(m,q,z,allband);novelty.extend(dict(uid=d.uid.iloc[i],reference=tag,nearest_uid=d.uid.iloc[j] if j>=0 else '',rmse=v) for i,j,v in zip(q,ind,val))
    n=pd.DataFrame(novelty);n.to_csv(out/'novelty_per_sample.csv',index=False);n=n.merge(d[['uid','topology','sampling_group','op']],on='uid');n.groupby(['topology','sampling_group','reference']).rmse.apply(lambda v:pd.Series({'n':len(v),'median':v.median(),**{f'gt_{x}':(v>x).mean() for x in MT}})).unstack().to_csv(out/'novelty_by_group.csv')

def feature(m,p,train=None,weight=1.):
    z=np.column_stack([np.cos(p),np.sin(p)]);i=slice(None) if train is None else train;w=np.sqrt(m[i].var(0).sum()/max(z[i].var(0).sum(),1e-30));return np.column_stack([m,w*weight*z]),float(w)

def embeds(d,m,ph,out,sets,skip_tsne):
    rng=np.random.default_rng(SEED);pca_rows=[]
    for ds in ['A','B','C','D']:
        idx=np.flatnonzero(sets[ds]);y=d.topology.to_numpy()[idx];X=m[idx];P=ph[idx];joint,w=feature(X,P)
        for rep,Z in [('mag',X),('joint',joint)]:
            print('Embedding',ds,rep,len(idx),flush=True)
            pca=PCA(n_components=min(50,len(idx),Z.shape[1]),random_state=SEED,svd_solver='randomized');pc=pca.fit_transform(Z);np.save(out/f'pca_variance_{ds}_{rep}.npy',pca.explained_variance_ratio_)
            coords={'pca':pc[:,:2]}
            if not skip_tsne:
                key='max_iter' if 'max_iter' in inspect.signature(TSNE).parameters else 'n_iter'
                coords['tsne']=TSNE(n_components=2,perplexity=30,random_state=SEED,init='pca',learning_rate='auto',**{key:1000}).fit_transform(Z)
            for method,xy in coords.items():
                tab=d.iloc[idx][['uid','topology','stage','sampling_group','peaking','peak_ghz','peak_gain','op']].copy();tab['x']=xy[:,0];tab['y']=xy[:,1];tab.to_csv(out/f'{method}_{ds}_{rep}_coordinates.csv',index=False)
                fig,ax=plt.subplots(figsize=(8,6));
                for t,c in zip(T,COLORS):a=y==t;ax.scatter(*xy[a].T,s=8,alpha=.6,label=f'{t} ({a.sum()})',c=c)
                ax.legend();ax.set_title(f'{ds} {rep} {method}, n={len(idx)}; phase weight={w:.4g}');fig.tight_layout();fig.savefig(out/f'{method}_{ds}_{rep}.png',dpi=200);plt.close(fig)
                if ds in ['C','D'] and method=='tsne':
                    for field in (['sampling_group','peaking','peak_ghz','peak_gain','op'] if ds=='C' else ['stage']):
                        fig,ax=plt.subplots(figsize=(8,6));a=tab[field]
                        if pd.api.types.is_numeric_dtype(a):im=ax.scatter(*xy.T,c=a,s=8);fig.colorbar(im,ax=ax)
                        else:
                            for k in a.unique():sel=(a==k).to_numpy();ax.scatter(*xy[sel].T,s=7,label=k)
                            ax.legend(fontsize=6)
                        ax.set_title(field);fig.tight_layout();fig.savefig(out/f'{method}_{ds}_{rep}_{field}.png',dpi=180);plt.close(fig)
            # Equal sample counts per topology, same feature scale for all; repeat 3 times.
            n=min((y==t).sum() for t in T)
            for repeat in range(3):
                for t in T:
                    z=Z[rng.choice(np.flatnonzero(y==t),n,replace=False)];sv=np.linalg.svd(z-z.mean(0),compute_uv=False);v=np.cumsum(sv**2)/np.sum(sv**2);pca_rows.append([ds,rep,t,n,repeat,*[np.searchsorted(v,q)+1 for q in [.9,.95,.99]]])
    pd.DataFrame(pca_rows,columns=['dataset','representation','topology','n','repeat','pc90','pc95','pc99']).to_csv(out/'effective_dimensions.csv',index=False)

def classification(d,m,p,out,mask):
    idx=np.flatnonzero(mask);y=d.topology.to_numpy()[idx];labels=np.array(T);X=m[idx];P=p[idx];
    # Only Stage4A; same test split for both representations. Keep exact duplicate groups out of different splits.
    keys=d.parameter_key.iloc[idx];
    if (keys=='').any() or keys.duplicated().any():raise ValueError('Stage4A duplicate/missing design keys: use grouped split before classification')
    train,test=train_test_split(np.arange(len(idx)),test_size=.2,random_state=SEED,stratify=y);tr,va=train_test_split(train,test_size=.25,random_state=SEED,stratify=y[train]);joint,w=feature(X,P,tr);rows=[]
    for rep,Z in [('mag',X),('joint',joint)]:
        pca=PCA(n_components=min(50,len(tr)-1),random_state=SEED,svd_solver='randomized').fit(Z[tr]);A=pca.transform(Z);scale=np.sqrt(np.mean(np.sum(A[tr]**2,axis=1)));A/=max(scale,1e-30)
        for model in ['logreg']:
            scores=[]
            for c in [.1,1,10,100]:
                clf=LogisticRegression(C=c,max_iter=2000).fit(A[tr],y[tr]);scores.append((accuracy_score(y[va],clf.predict(A[va])),c))
            c=max(scores)[1];clf=LogisticRegression(C=c,max_iter=2000).fit(A[tr],y[tr]);pred=clf.predict(A[test]);proba=clf.predict_proba(A[test]);top2=clf.classes_[np.argsort(proba,axis=1)[:,-2:]];ok=(top2==y[test,None]).any(1)
            for name,sel in [('all',np.ones(len(test),bool))]+[(k,d.iloc[idx[test]][k].to_numpy()) for k in TARGETS]:
                if sel.any():rows.append(dict(rep=rep,model=model,subset=name,n=sel.sum(),C=c,top1=accuracy_score(y[test][sel],pred[sel]),top2=ok[sel].mean(),macro_f1=f1_score(y[test][sel],pred[sel],labels=T,average='macro',zero_division=0)))
            cm=confusion_matrix(y[test],pred,labels=T);pd.DataFrame(cm,index=T,columns=T).to_csv(out/f'confusion_{rep}.csv');matrixplot(cm,f'{rep} confusion',out/f'confusion_{rep}.png',fmt='d')
            pd.DataFrame({'uid':d.uid.iloc[idx[test]].to_numpy(),'true':y[test],'pred':pred,'top2_hit':ok}).to_csv(out/f'class_test_{rep}.csv',index=False)
    pd.DataFrame(rows).to_csv(out/'classification.csv',index=False)

def convergence(f,d,m,out,sets,repeats):
    rng=np.random.default_rng(SEED);stage4=np.flatnonzero(sets['C']);hist=np.flatnonzero(sets['B']);labels=d.topology.to_numpy();band=np.ones(len(f),bool);rows=[]
    # Historical responses are a fixed independent reference to Stage4A candidates, not part of the candidate pool.
    for rep in range(repeats):
        perm=[rng.permutation(stage4[labels[stage4]==t]) for t in T]
        for n in [250,500,750,1000]:
            if any(len(a)<n for a in perm):continue
            q=np.concatenate([a[:n] for a in perm]);a=d.iloc[q];counts,g,o=grids(a);_,go,oo=grids(a[a.op==1]);vals,_=nearest(m,hist,q,band);selfvals,_=nearest(m,q,q,band)
            # Fixed historical reference for novelty; same historical candidates at each sample size.
            nv,_=nearest(m,q,hist,band)
            rows.append(dict(repeat=rep,n_per_topology=n,occupied=(o>0).sum(),op_occupied=(oo>0).sum(),main_rate=a.main.mean(),core_rate=a.core.mean(),main_gain_op=int((a.main&(a.peak_gain>=-5)&(a.op==1)).sum()),reference_rmse_median=np.median(vals),internal_nn_median=np.median(selfvals),**{f'novel_gt_{x}':(nv>x).mean() for x in MT},**{f'shapley_{t}':(g[i]/np.maximum(o,1)).sum() for i,t in enumerate(T)}))
    z=pd.DataFrame(rows);z.to_csv(out/'convergence_repeats.csv',index=False)
    if len(z):z.groupby('n_per_topology').agg(['mean',lambda x:x.quantile(.05),lambda x:x.quantile(.95)]).to_csv(out/'convergence_summary.csv')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=Path.cwd());ap.add_argument('--skip-tsne',action='store_true',help='Only skip t-SNE explicitly; all numeric analysis remains');ap.add_argument('--repeats',type=int,default=20);args=ap.parse_args();root=args.root.resolve();out=root/'dataset/analysis/stage4a_joint_analysis';out.mkdir(parents=True,exist_ok=True)
    f,d,m,p,a=load(root/'dataset/setup');a.to_csv(out/'source_audit.csv',index=False);d=metrics(f,d,m);d.to_csv(out/'sample_metrics.csv',index=False)
    counts=d.groupby(['stage','topology','op_source']).agg(ac_valid=('uid','size'),op_known=('op','count'),op_pass=('op','sum'));counts.to_csv(out/'counts.csv');print(counts)
    dup=d[(d.parameter_key!='')&d.parameter_key.duplicated(keep=False)];dup.to_csv(out/'duplicate_designs.csv',index=False)
    sets={'A':(d.stage=='3A').to_numpy(),'B':(d.stage!='4A').to_numpy(),'C':(d.stage=='4A').to_numpy(),'D':np.ones(len(d),bool),'E':((d.stage=='4A')&(d.sampling_group=='global_lhs')).to_numpy()}
    coverage(d,out,sets)
    g=d.loc[sets['C']].groupby(['topology','sampling_group']);g.agg(n=('uid','size'),op_pass=('op','sum'),peak_gain_median=('peak_gain','median'),**{k:(k,'sum') for k in TARGETS}).to_csv(out/'sampling_group_targets.csv')
    for name,mask in sets.items():
        z=d.loc[mask];z.groupby('topology')[[k for k in z if k.startswith('peaks_') or k.startswith('notches_')]].agg(lambda x:(x>=2).sum()).to_csv(out/f'multipeak_{name}.csv')
    (out/'run_settings.json').write_text(json.dumps(dict(version=VERSION,seed=SEED,root=str(root),targets={k:list(v) for k,v in TARGETS.items()},frequency_bins=FB.tolist(),peaking_bins=PB.tolist(),mag_thresholds=MT,phase_thresholds=PT,tsne_perplexity=30,tsne_iterations=1000,skip_tsne=args.skip_tsne,convergence_repeats=args.repeats,phase_weight='equal total between-sample variance, train-only for classification',historical_op='explicit numeric_op_pass or reconstructed recorded flags; historical threshold equivalence not established; unknown if required fields absent',numpy=np.__version__,pandas=pd.__version__),indent=2))
    pair_analysis(f,d,m,p,out,sets);embeds(d,m,p,out,sets,args.skip_tsne);classification(d,m,p,out,sets['C']);convergence(f,d,m,out,sets,args.repeats);print('Results:',out,flush=True)
if __name__=='__main__':main()
