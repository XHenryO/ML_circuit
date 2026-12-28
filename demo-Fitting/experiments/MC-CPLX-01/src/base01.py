from api import *
import os,time,platform,subprocess,shutil,math
E1=ROOT.parent/'E1-B-01'
sys.path.insert(0,str(E1/'src'))
from inputs import np,pd,REG,REPO,D,H,PROJECT,now,read,save,sha,load,csv,table,audit,yaml
import measure as e1
BID='run_20261227T142710_073828Z'
BQ=E1/'review'/BID
MAIN=['mag_rmse','phase_rmse','complex_pct','delay_rmse']
def atomic(path,obj):
    tmp=path.with_suffix('.pending')
    save(tmp,obj)
    os.replace(tmp,path)
def priorlog(t):return H/t/'logs'/('full_'+REG[t]['model']+'.json')
def v1(t):return M._load(t,T.device('cpu'))
def prior(t):return T.tensor(read(priorlog(t))['prior'],dtype=T.float64)
def sources():
    return {p.relative_to(ROOT).as_posix():sha(p) for p in [ROOT/'run.py',*ROOT.glob('src/*.py'),*ROOT.glob('tests/*.py'),*ROOT.glob('configs/*')] if p.exists()}
def verify(m):
    for k,h in m['files'].items():assert sha(REPO/k)==h,k
def baseline(R):
    assert not (R/'audit.json').exists()
    m=audit()
    assert BID in (E1/'INDEX.md').read_text('utf8')
    for line in (BQ/'checksums.sha256').read_text().splitlines():
        h,k=line.split('  ',1)
        assert sha(BQ/k)==h,k
    for p in [*E1.glob('src/*.py'),E1/'configs/experiment_config.yaml',BQ/'checksums.sha256',BQ/'per_sample_metrics.csv',BQ/'summary_by_band.csv',*PROJECT.glob('fitting/*/fit.py'),*H.glob('*/protocol.json')]:
        m['files'][p.relative_to(REPO).as_posix()]=sha(p)
    ref=csv(BQ/'per_sample_metrics.csv').set_index('uid',verify_integrity=True)
    b=csv(BQ/'summary_by_band.csv')
    saved=[];meta=[]
    for t in REG:
        p=v1(t)
        log=read(priorlog(t))
        assert len(prior(t))==len(p) and log['n']==4000 and T.equal(p,T.tensor(log['theta'],dtype=T.float64))
        m['files'][priorlog(t).relative_to(REPO).as_posix()]=sha(priorlog(t))
        info,x,f,r,a=load(t)
        old=ref.loc[info.uid].reset_index()
        for k in ['split','difficulty','numeric_op_pass','topology']:assert info[k].equals(old[k])
        db=abs(20*np.log10(abs(r))-a['magnitude_db']).max()
        ph=abs((np.angle(r,deg=True)-a['phase_deg']+180)%360-180).max()
        assert db<1e-9 and ph<1e-9 and abs(r).min()>0
        new=[];err=0
        for i in range(0,5000,250):
            sl=slice(i,i+250)
            h=evaluate(t,T.tensor(x[sl]),T.tensor(f),p)['H_complex'].numpy()
            oldh=e1.predict_complex(t,x[sl],f)['H_complex'].numpy()
            err=max(err,abs(h-oldh).max())
            z=e1.components(h,r[sl],f)
            row=e1.metrics(z,r[sl],h)
            row['link']=e1.metrics(z,r[sl],h,(f>=1e9)&(f<=60e9)).complex_pct
            new.append(row)
        assert err<1e-11
        g=pd.concat(new,ignore_index=True)
        for k in MAIN:
            np.testing.assert_allclose(g[k],old[k],rtol=1e-7,atol=1e-6 if k=='delay_rmse' else 1e-10)
        for scope,ind in [('All',info.index),*info.groupby('split').groups.items(),('test_Pass',info.index[(info.split=='test')&info.numeric_op_pass])]:
            for k in MAIN+['link']:
                prev=old.loc[ind,k].mean() if k!='link' else b.loc[(b.topology==t)&(b.scope==scope)&(b.metric=='complex_pct')&(b.band=='link'),'mean'].item()
                value=g.loc[ind,k].mean()
                assert abs(prev-value)<1e-6
                saved.append(dict(topology=t,scope=scope,metric=k,original=prev,value=value,delta=value-prev))
        meta.append(dict(topology=t,n=len(x),train=4000,val=500,test=500,pass_n=int(info.numeric_op_pass.sum()),db_error=db,deg_error=ph,reconstruction=err,theta=len(p),prior_source=priorlog(t).name,steps=len(log['history']),prior_distance=float((p-prior(t)).norm()),min_reference=abs(r).min()))
        print('V1 PASS',meta[-1],flush=True)
    table(R/'dataset_summary.csv',meta)
    table(R/'historical_regression.csv',saved)
    m.update(at=now(),base_id=BID,code=sources(),git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),gpu=T.cuda.get_device_name() if T.cuda.is_available() else None,python=sys.version,torch=T.__version__,numpy=np.__version__,pandas=pd.__version__,platform=platform.platform())
    atomic(R/'audit.json',m)
