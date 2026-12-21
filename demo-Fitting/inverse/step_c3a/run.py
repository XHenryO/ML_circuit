"""Projected Adam. Independent entries share only batched elementwise operations."""
from base import *
import torch as th, traceback,msvcrt
sys.path.insert(0,str(HOME))
import models
th.set_num_threads(1)
th.manual_seed(42)
targets=load('targets')
pack=read_npz(R/'targets.npz')
freq=load('frequency')
f=th.tensor(freq.hz.values)
w=th.tensor(freq.weight.values)
assert np.array_equal(pack['hz200'],f) and np.array_equal(pack['indices'],freq.index1201)
assert np.array_equal(pack['target_uid'],targets.target_uid)
assert np.array_equal(w,.5/200+freq.core.values*(.5/freq.core.sum()))
assert freq.core.sum()==20 and np.array_equal(freq.core,freq.hz.between(1e10,4e10))
def jobs():
    bounds=[load(b+'_bounds').groupby(['target_uid','method','start']) for b in B]
    for i,r in targets.iterrows():
        for m,method in enumerate(METHODS):
            for b,h in zip(B,bounds):
                rules=[h.get_group((r.target_uid,method,j)) for j in [1,2,3]]
                assert all(v.field.tolist()==REG[r.topology]['order'] for v in rules)
                yield r.topology,path_for(R,i,m,b),pd.concat(rules),i
class Batch:
    def __init__(self,rows,sl=slice(None)):
        self.top=rows[0][0]
        assert all(v[0]==self.top for v in rows)
        d=len(REG[self.top]['order'])
        self.rows=rows
        h=pd.concat([r[2] for r in rows])
        for key in ['z0','zmin','zmax','offset','span','log','step','xmin','xmax','initial']:
            setattr(self,key,th.tensor(h[key].to_numpy().reshape(-1,d)[sl]))
        self.y=th.tensor(pack['target_db'][[v[3] for v in rows]]).repeat_interleave(3,0)[sl]
        for z,x in [(self.z0,self.initial),(self.zmin,self.xmin),(self.zmax,self.xmax)]:
            th.testing.assert_close(self.decode(z),x,rtol=1e-11,atol=0)
    def decode(self,z):
        x=self.offset+z*self.span
        return th.where(self.log,x.exp(),x)
    def forward(self,z):
        db=models.evaluate(self.top,self.decode(z),f)
        return (db-self.y).square()@w,db
    def quant(self,x):
        lo,hi=[self.decode(z).numpy() for z in (self.zmin,self.zmax)]
        step=self.step.numpy()
        mask=step>0
        h=step[mask]
        out=x.copy()
        out[mask]=np.clip(np.rint(x[mask]/h)*h,np.ceil(lo[mask]/h-1e-8)*h,np.floor(hi[mask]/h+1e-8)*h)
        out[~mask]=[float(format(v,'.15g')) for v in x[~mask]]
        assert (out>=lo*(1-1e-11)).all() and (out<=hi*(1+1e-11)).all()
        np.testing.assert_allclose(out[mask]/h,np.rint(out[mask]/h),atol=1e-8,rtol=0)
        return out
    def execute(self,n):
        z=th.nn.Parameter(self.z0.clone())
        opt=th.optim.Adam([z],lr=.01)
        a={k:np.empty((n+1,*z.shape)) for k in ['si','z','grad']}
        a.update(raw=np.empty((n,*z.shape)),loss=np.empty((n+1,len(z))),db=np.empty((n+1,len(z),200)))
        timer=[]
        tick=time.perf_counter()
        for s in range(n+1):
            opt.zero_grad(set_to_none=True)
            loss,db=self.forward(z)
            loss.sum().backward()
            with th.no_grad():
                for k,v in [('z',z),('si',self.decode(z)),('grad',z.grad),('loss',loss),('db',db)]:a[k][s]=v.numpy()
                if s in CHECK:timer.append((time.perf_counter()-tick)/len(self.rows))
                if s<n:
                    opt.step()
                    a['raw'][s]=z.numpy()
                    z.clamp_(self.zmin,self.zmax)
        assert int(opt.state[z]['step'])==n
        a['seconds']=np.array(timer)
        return a
    def select(self,a,steps):
        values=[]
        for t in steps:
            best=a['loss'][:t+1].argmin(0)
            q=self.quant(a['si'][best,np.arange(len(best))])
            pred=models.predict_response(self.top,th.tensor(q),f).numpy()
            # Keep the historical three-start NumPy reduction for near ties.
            loss=np.concatenate([(pred[j:j+3]-self.y[j].numpy())**2@w.numpy() for j in range(0,len(q),3)])
            values.append([best,q,pred,loss])
        for key,v in zip(['best','quantized','pred','qloss'],zip(*values)):a[key]=np.stack(v)
        assert all(np.isfinite(v).all() for v in a.values())
    def log_events(self,a):
        invalid=~np.isfinite(a['loss'])
        for k in ['si','z','db','grad','raw']:
            invalid[:len(a[k])]|=~np.isfinite(a[k]).all(2)
        flag=invalid|(a['db'].min(2)<-40)|(abs(a['grad']).max(2)>1000)
        for j,(_,p,rules,i) in enumerate(self.rows):
            s,k=np.nonzero(flag[:,3*j:3*j+3])
            if len(s):
                with (R/'events.jsonl').open('a') as h:
                    for u,v in zip(s,k):
                        c=j*3+v
                        print(json.dumps(dict(target_uid=targets.target_uid[i],batch=p.stem,start=int(v+1),step=int(u),
                            si=a['si'][u,c].tolist(),min_db=float(a['db'][u,c].min()),max_grad=float(abs(a['grad'][u,c]).max()),invalid=bool(invalid[u,c]))),file=h)
        if invalid.any():
            archive(R/(self.top+'_failure.npz'),a)
            raise FloatingPointError('nonfinite')
def smoke(alljobs):
    out={}
    for t in REG:
        rows=[v for v in alljobs if v[0]==t]
        b=Batch(rows)
        p=models._load(t,f.device)
        frozen=p.clone()
        a=b.execute(10)
        b.select(a,[0,10])
        assert a['db'].shape==(11,120,200) and np.array_equal(a['z'][0],b.z0)
        assert np.array_equal(a['z'][1:],np.clip(a['raw'],b.zmin.numpy(),b.zmax.numpy()))
        da=a['grad'][0]
        np.testing.assert_allclose(a['raw'][0],a['z'][0]-.01*da/(abs(da)+1e-8),atol=1e-14,rtol=0)
        assert (abs(da).max(0)>0).all()
        diffs=[]
        for j in [0,1,2,119]:
            c=Batch(rows,slice(j,j+1))
            s=c.execute(10)
            c.select(s,[0,10])
            for k in ['grad','db','z','si','loss','raw','pred','qloss']:
                delta=abs(a[k][:,j]-s[k][:,0]).max()
                diffs.append(delta)
                assert delta<1e-7,(t,j,k,delta)
        fd=[]
        for h in th.eye(b.z0.shape[1],dtype=th.float64)*1e-6:
            fd.append(((b.forward(b.z0+h)[0]-b.forward(b.z0-h)[0])/2e-6).numpy())
        fd=np.stack(fd,1)
        err=abs(fd-da)/np.maximum(1,abs(da))
        assert err.max()<2e-4,(t,err.max())
        assert not p.requires_grad and p.grad is None and th.equal(p,frozen)
        out[t]=dict(fd_scaled_max=err.max(),fd_by_field=err.max(0).tolist(),grad_peak=abs(da).max(0).tolist(),batch_single_max=max(diffs),starts=len(da),frozen=True)
        print(t,out[t]['fd_scaled_max'],max(diffs),flush=True)
    return out
def signature():
    files=[R/s for s in ['model_registry.json','experiment_config.yaml','history.json','frequency.csv','initializations.csv','targets.csv','targets.npz','B1_bounds.csv','B2_bounds.csv']]
    files+=list((HOME/'models').glob('*.py'))+[HOME/'models'/t/'coefficients.json' for t in REG]+[Path(__file__),Path(__file__).with_name('base.py')]
    return {p.relative_to(HOME).as_posix():sha(p) for p in files}
def run(mode):
    meta=R/'run_metadata.json'
    sig=signature()
    if meta.exists():assert jread(meta)['inputs']==sig and jread(meta)['torch']==th.__version__
    else:
        assert mode in ('run','smoke')
        assert jread(R/'model_registry.json')==REG
        for file,h in jread(R/'history.json')['verified']['signatures'].items():
            if file in ('initializations.csv','B1_bounds.csv','B2_bounds.csv','targets.csv','targets.npz'):assert sha(R/file)==h
    alljobs=list(jobs())
    assert len(alljobs)==160
    if mode=='smoke' or not meta.exists():
        probe=smoke(alljobs)
        write(R/'smoke.json',probe)
        if mode=='smoke':return
        write(meta,dict(run_id=R.name,start=now(),inputs=sig,torch=th.__version__,python=sys.version,numpy=np.__version__,pandas=pd.__version__,smoke=probe))
    stamp=sha(meta)
    pending=[]
    total=0.
    for row in alljobs:
        p=row[1]
        mark=p.with_suffix('.json')
        if mark.exists():
            info=jread(mark)
            assert info['stamp']==stamp and info['sha256']==sha(p) and info['batch']==p.stem
            total+=info['seconds']
        else:pending.append(row)
    print('verified',160-len(pending),'remaining',len(pending),flush=True)
    if mode=='status' or (not pending and (R/'complete.json').exists()):return
    for t in REG:
        rows=[v for v in pending if v[0]==t]
        if not rows:continue
        start=time.perf_counter()
        b=Batch(rows)
        p0=models._load(t,f.device).clone()
        a=b.execute(2000)
        b.log_events(a)
        b.select(a,T)
        assert th.equal(p0,models._load(t,f.device))
        assert np.array_equal(np.clip(a['raw'],b.zmin.numpy(),b.zmax.numpy()),a['z'][1:])
        np.testing.assert_allclose((a['db']-b.y.numpy())**2@w.numpy(),a['loss'],rtol=1e-12,atol=1e-12)
        manifest=[]
        for j,(_,p,h,i) in enumerate(rows):
            data={k:v[:,3*j:3*j+3] for k,v in a.items() if k!='seconds'}
            data.update(seconds=a['seconds'],win=data['qloss'].argmin(1))
            archive(p,data)
            manifest.append((p,dict(batch=p.stem,stamp=stamp,sha256=sha(p),target_uid=targets.target_uid[i],topology=t,init_uid=h.init_uid.unique().tolist(),updates=6000,states=6003,grad_max=abs(data['grad']).max(),min_db=data['db'].min())))
        elapsed=time.perf_counter()-start
        total+=elapsed
        for p,v in manifest:write(p.with_suffix('.json'),dict(**v,seconds=elapsed/len(rows)))
        print(t,len(rows),'batches',elapsed,'s',flush=True)
        del a,data,b
    assert signature()==sig
    assert len(list((R/'batches').glob('*.json')))==160
    write(R/'complete.json',dict(finished=now(),batches=160,trajectories=480,updates=960000,states=960480,seconds=total,frozen=True))
if __name__=='__main__':
    mode=sys.argv[1]
    assert mode in ['status','run','resume','smoke']
    (R/'batches').mkdir(exist_ok=True)
    if mode=='status' and not (R/'run_metadata.json').exists():print('0/160')
    elif mode=='status':run(mode)
    else:
        with (R/'lock').open('a+b') as h:
            msvcrt.locking(h.fileno(),msvcrt.LK_NBLCK,1)
            try:run(mode)
            except Exception:
                with (R/'errors.log').open('a') as log:print(now(),traceback.format_exc(),file=log)
                raise

