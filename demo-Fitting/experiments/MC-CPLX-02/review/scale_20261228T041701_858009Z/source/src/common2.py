import os,sys,time,hashlib,subprocess,platform
from pathlib import Path
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
os.environ['OPENBLAS_NUM_THREADS']='1'
HOME=Path(__file__).resolve().parents[1]
PRE=HOME.parent/'MC-CPLX-01'
sys.path[:0]=[str(PRE/'src'),str(HOME/'tests')]
from lm import *
from api import load_model,decode
from score01 import polecheck,cutoff
from datetime import datetime,timezone
OLD='mc_20261227T160758_297245Z'
Q1=PRE/'review'/OLD
ABC=D.parent/'dataset_4abc'
PLAN=HOME/'configs/plan.json'
SEEDS=[42,43,44]
BANDS=['full','low','mid','core','high','link','near28','interp28']
TRACK='SD_4B_003580 SD_4A_000246 IND_4A_000207 IND_4B_000980 IND_4A_000243 IND_4A_000470 ARC_4B_001965 ARC_4B_001842 MP_4B_001097 MP_4A_000653 MP_4A_000300 MP_4B_003303 MP_4B_000626 MP_4B_003834 MP_4A_000119'.split()
def code():return {p.relative_to(HOME).as_posix():sha(p) for k in ('src/*.py','tests/*.py','configs/*','run.py') for p in HOME.glob(k)}
def uidsha(u):return hashlib.sha256('\n'.join(u).encode()).hexdigest()
def refs(t):
    f=read(Q1/'selected_models/registry.json')
    k=next(k for k in f if f[k]['topology']==t)
    e=f[k]
    assert e['loss_group']=='A4' and e['best_epoch']==dict(zip(REG,[7,3,5,5]))[t]
    p=decode(t,e,(Q1/'selected_models'/e['file']).read_bytes())
    assert T.equal(p,T.tensor(read(PRE/'runs'/OLD/t/'A4/seed42/best_validation.json')['theta'],dtype=T.float64))
    return k,p
def bounds(t,b):
    s=read(ABC/t/'design.json')
    box=np.empty((len(b),len(s['order']),2))
    for (st,k),a in b.groupby(['stage','sampling_group']):
        z=s['sampling'][st]['groups'][k]
        assert len(a)==z['count'],(t,st,k,len(a),z['count'])
        for j,m in enumerate(s['parameters']):
            vals=z['bounds_si'].get(m['field'],[m['min'],m['max']])
            if isinstance(vals,dict):
                assert vals['unit']==m['unit']
                vals=[vals['lower'],vals['upper']]
            box[a.index,j]=vals
    return box[:,:,0],box[:,:,1]
def raw(t):
    with np.load(ABC/t/'ac_response.npz',allow_pickle=False) as a:
        f=a['frequency'];r=a['H_real']+1j*a['H_imag'];ids=a['sample_ids']
    return f,r,ids
def dataset(R,t):
    b=csv(R/t/'designs.csv')
    f,r,ids=raw(t)
    assert np.array_equal(ids,b.uid)
    x=b[REG[t]['order']].to_numpy()
    return b,x,f,r
def paths(R):return HOME/'review'/R.name,HOME/'models/V3'/R.name
def group_list():
    return ['G2',*[f'G3_s{s}' for s in SEEDS],'G4',*[f'G5_{n}_s{s}' for s in SEEDS for n in [4000,5800]],'G5_7600']
def g5_prior(t,b,x,uid):
    # Reproduce original training-only OP initialization on the shared nested intersection.
    mos=csv(ABC/t/'mos_op.csv').set_index(['uid','device_name'],verify_integrity=True)
    vals=[];X=T.tensor(x[b.uid.isin(uid)])
    assert list(b.uid[b.uid.isin(uid)])==list(uid)
    for aux,names in enumerate([['M2','M3']]+([['M6','M7']] if t=='CTLE-Path' else [])):
        op=T.tensor(sum(mos.xs(k,level=1).loc[uid,'gm_s gds_s cgs_f cgd_f cdb_f'.split()].to_numpy() for k in names)/2)
        op[:,2:]*=-1
        assert (op>0).all()
        if t=='SD-CTLE':B,S=M.sd.basis(X,'C8'),M.sd.scales(X).T
        else:B,S=M.three.features(X,6,aux)
        for j,m in enumerate(B):
            y=(op[:,j]/S[j]).log()
            vals.append(T.linalg.solve(m.T@m+1e-4*T.eye(m.shape[1],dtype=X.dtype),m.T@y))
        tail=[1.,-.4,1.,-1.6,1.,.5] if t=='SD-CTLE' else ([-.4] if aux else [0.,-.4,0.,-1.6,1.,.5]+[0.]*5)
        vals.append(T.tensor(tail,dtype=X.dtype))
    return T.cat(vals)
def sample_indices(b,size,seed):
    groups=list(b.groupby(['stage','sampling_group'],sort=True))
    ideal=np.array([len(g)*size/len(b) for _,g in groups]);n=ideal.astype(int)
    n[np.argsort(n-ideal,kind='stable')[:size-n.sum()]]+=1
    rng=np.random.default_rng(seed)
    return np.sort(np.concatenate([rng.permutation(g.index)[:c] for (_,g),c in zip(groups,n)]))
def design_sets(t,b,x):
    train=b[b.split=='train'];ab=train[train.stage!='4C'];c=train[train.stage=='4C']
    assert (len(ab),len(c))==(4000,3600)
    sets={'G2':ab.index,'G4':train.index,'G5_7600':train.index}
    for seed in SEEDS:
        sets[f'G3_s{seed}']=np.sort(np.r_[ab.index,sample_indices(c,1800,seed)])
        a,d=[sample_indices(train,n,seed) for n in [4000,5800]]
        assert set(a)<set(d)<set(train.index)
        sets[f'G5_4000_s{seed}']=a
        sets[f'G5_5800_s{seed}']=d
    for k in ['G3','G5_4000','G5_5800']:assert len({tuple(sets[k+'_s'+str(s)]) for s in SEEDS})==3
    common=sorted(set.intersection(*[set(sets['G5_4000_s'+str(s)]) for s in SEEDS]))
    assert len(common)>500
    sets['shared_OP']=common
    for k,ix in sets.items():
        assert set(ix)<=set(train.index)
        b[k]=b.index.isin(ix)
    prior5=g5_prior(t,b,x,b.uid.iloc[common].tolist())
    assert T.isfinite(prior5).all() and len(prior5)==REG[t]['count']
    return sets,prior5
