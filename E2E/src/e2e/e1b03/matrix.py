"""M3 and independent Fourier synthesis, then the original frozen E1-B-02 receiver."""
from .v2 import *
from ..physical.reference import grid,symbols,response_grid,synth,calibrate,measures,NAMES,disagreement
from ..physical.base import periodic_state,rows,RS,channel
from concurrent.futures import ThreadPoolExecutor
from numba import njit
from scipy import fft
from functools import lru_cache
import gc

P=['V1','V2','F1','F2','AC']
PAIRS=[(0,4),(1,4),(2,4),(3,4),(0,2),(1,3),(0,1)]
RX=['fixed','shared','own']
MET=['mse','eh','ew','isi','ber']
@lru_cache(None)
def runtime():
    gpu_lib=ROOT.parent/'demo/.venv/Lib/site-packages'
    sys.path.insert(0,str(gpu_lib))
    import torch as T
    sys.path.pop(0)
    return T
def frequency(f,h,ref,pair):
    ratio=h/ref
    phase=np.angle(ratio,deg=True)
    j=np.argmin(abs(f-28e9))
    dk=np.gradient(np.unwrap(np.angle(ratio)),f)/(-2*np.pi)*1e12
    mask=(f>=20e9)&(f<=40e9)
    q=np.roots(pair[1])
    record=dict(mag=np.mean((20*np.log10(abs(ratio)))**2)**.5,phase=np.mean(phase**2)**.5,complex=err(h,ref),
        mag28=20*np.log10(abs(ratio[j])),phase28=phase[j],gd=np.mean(dk**2)**.5,gd28=dk[j],
        slope=np.polyfit(f[mask]/1e9,np.unwrap(np.angle(ratio[mask]))*180/np.pi,1)[0],
        damping=min(-q.real/abs(q)),slow_ui=-1/max(q.real),peak_ghz=f[abs(h).argmax()]/1e9)
    for lo,hi in [(1,60),(10,40),(40,100)]:
        m=(f>=lo*1e9)&(f<=hi*1e9)
        record[f'band{lo}']=err(h[m],ref[m])
    for fc in C['channels']:
        w=np.sinc(f/RS)**2*abs(ac(channel(fc),f))**2
        record['weighted'+str(fc)]=(np.trapezoid(w*abs(h-ref)**2,f)/np.trapezoid(w*abs(ref)**2,f))**.5
    return record

@lru_cache(None)
def inp(k):
    x=np.stack([symbols(seed,k)[0] for seed in C['seeds']])
    if k:x=np.vstack((x,np.r_[1.,np.zeros(x.shape[1]-1)]))
    return x,np.tile(fft.fft(x,axis=1),(1,2))
def prepare(pair,f,h):
    H=[ac(q,f) for q in pair]+[h]
    return [np.stack([response_grid(f,v,grid(n,10)[0]) for v in H]) for n in C['period']]
def generate(pair,resp,fc,s,gpu=True,buffers=None):
    # Index 3 of the test batch is the periodic impulse, with the same phase.
    T=runtime()
    systems=[system(q,fc) for q in pair]
    W=np.stack([rows(v,s) for v in systems])
    result=[]
    for k in (0,1):
        x,X=inp(k)
        n=x.shape[1]
        w=grid(n,fc)[1]
        y=np.stack([np.vstack([periodic_state(sys,u) for u in x]) for sys in systems])
        Z=(resp[k]*w)[:,None,:]*X[None,:,:len(w)]*s
        if gpu:
            a=T.bmm(T.from_numpy(y).cuda(),T.from_numpy(W).cuda().transpose(1,2)).reshape(2,len(x),-1)
            b=T.fft.irfft(T.from_numpy(Z).cuda(),n=n*s)
            out=T.cat((a,b),0).transpose(0,1).contiguous()
            if buffers is None: result.append(out.cpu().numpy())
            else:
                buffers[k].copy_(out)
                result.append(buffers[k].numpy())
        else:
            a=(y@W.transpose(0,2,1)).reshape(2,len(x),-1)
            b=fft.irfft(Z,n=n*s)
            result.append(np.concatenate((a,b)).transpose(1,0,2))
    return result
@njit(nogil=True,cache=True,fastmath={'contract','reassoc'})
def compare5(z,s):
    buf=np.zeros((5,2))
    a=np.zeros((7,3))
    for k in range(5):
        for i in range(80*s,16464*s):
            v=z[k,i]
            buf[k,0]+=v
            buf[k,1]+=v*v
    for j,(k,r) in enumerate(((0,4),(1,4),(2,4),(3,4),(0,2),(1,3),(0,1))):
        ss=mx=0.
        for i in range(80*s,16464*s):
            e=z[k,i]-z[r,i]
            ss+=e*e
            mx=max(mx,abs(e))
        m=16384*s
        var=buf[k,1]-buf[k,0]**2/m
        vr=buf[r,1]-buf[r,0]**2/m
        a[j,0]=np.sqrt(ss/buf[r,1])
        a[j,1]=mx
        a[j,2]=(0.5*(buf[k,1]+buf[r,1]-ss)-buf[k,0]*buf[r,0]/m)/np.sqrt(var*vr)
    return a
def measure(uid,fc,seed,s,c,y,p):
    st=time.perf_counter()
    cal=symbols(seed,0)[0][80:4176]
    test=symbols(seed,1)[0][80:16464]
    fits=[calibrate(v,cal,s) for v in c]
    row=dict(uid=uid,fc=fc,seed=seed,s=s)
    samples=[]
    for j,name in enumerate(P):
        fit=fits[j]
        v=measures(c[j],cal,p[j],s,(fit,))[0][0]
        for tag in MET:row[name+'_cal_'+tag]=v[NAMES.index(tag)]
        vals,sym=measures(y[j],test,p[j],s,((s//2,1.,0.),fits[4],fit))
        samples.append(sym)
        for mode,arr in zip(RX,vals):
            for k,q in zip(NAMES,arr):
                if mode=='own' or k in ('time','gain','bias','mse','isi','eh','ew','ber','ser','main','open'):
                    row[name+'_'+mode+'_'+k]=q
        ip=int(np.argmax(abs(p[j,:16*s])))
        row[name+'_peak']=p[j,ip]
        row[name+'_peak_ui']=ip/s
        row[name+'_drift']=np.std(y[j,80*s:16464*s:s].reshape(-1,256).mean(1))
    waves=compare5(y,s)
    for ix,(i,j) in enumerate(PAIRS):
        name=P[i]+'_'+P[j]+'_'
        row.update(zip([name+'wave',name+'max',name+'corr'],waves[ix]))
        for l,mode in enumerate(RX):
            x,a=samples[i][l],samples[j][l]
            row[name+mode+'_sample']=err(x,a)
            row[name+mode+'_disagree']=disagreement(x,a)
    row['rx_seconds']=time.perf_counter()-st
    return row

def task(uid,fc,k,c,y,s=64):
    seed=C['seeds'][k]
    results=[]
    for r in (K['sps'][str(seed)] if s==64 else [s]):
        vals=[np.ascontiguousarray(v[:,::s//r]) for v in (c[k],y[k],y[-1])]
        results.append(measure(uid,fc,seed,r,*vals))
    return results

def validate(pair,resp,fc,cc,yy):
    cs,us=generate(pair,resp,fc,8,False)
    return dict(downsample=max(err(us[j],yy[j,:,::8]) for j in range(4)),cal=max(err(cs[j],cc[j,:,::8]) for j in range(3)))
def historical(records):
    old=csv(B/'per_seed_s8_42.csv')
    diff=[]
    for r in records:
        g=old[(old.uid==r['uid'])&(old.fc==r['fc'])].iloc[0]
        e=[]
        for m,k in zip(['P1','P2','P3'],['V1','F1','AC']):
            for key0 in MET+['time','gain','main','raw_eh']:
                e.append(abs(r[k+'_own_'+key0]-g[m+'_own_'+key0]))
        diff.append(dict(uid=r['uid'],fc=r['fc'],receiver=max(e),wave=abs(g['13_nrmse']-r['V1_AC_wave'])))
    return diff

def execute(out,smoke):
    T=runtime()
    gpu=T.cuda.is_available()
    device=T.cuda.get_device_name(0) if gpu else 'cpu'
    print(device,T.__version__,flush=True)
    meta=dict(torch=T.__version__,device=device)
    dest=out/'chunks'
    dest.mkdir(exist_ok=True)
    count=0
    t0=time.perf_counter()
    hist=[];checkgrid=[];freq=[]
    # bounded queue: at most four UID/channel blocks resident
    slots=4
    buffers=[[T.empty((3+i,5,n*64),dtype=T.float64,pin_memory=gpu) for i,n in enumerate(C['period'])] for _ in range(slots)] if gpu else [None]*slots
    with ThreadPoolExecutor(max_workers=12) as pool:
        for t in K['expected']:
            a,z=load(t)
            f,h,ids=ac_data(t)
            ii=a.index[a.split=='test'].values
            if smoke:ii=ii[:2]
            params2=pairs(t,a,z,ii)
            for start in range(0,len(ii),20):
                filename=dest/f'{t}_{start:04}.csv'
                stamp=filename.with_suffix('.json')
                pending=[];data=[]
                if stamp.exists():
                    state=read(stamp)
                    check(filename,state['hash'])
                    assert state['signature']==sha(out/'signature.json')
                    count+=state['n'];freq.extend(state['freq']);hist.extend(state['hist']);checkgrid.extend(state['grid'])
                    continue
                tt=time.perf_counter()
                ff=[];gg=[];hh=[]
                for j,i in enumerate(ii[start:start+20],start):
                    uid=ids[i]
                    pair=params2[j]
                    resp=prepare(pair,f,h[i])
                    for name,q in zip(P[:2],pair):
                        ff.append(dict(uid=uid,version=name,**frequency(f,ac(q,f),h[i],q)))
                    for fc in C['channels']:
                        cc,yy=generate(pair,resp,fc,64,gpu,buffers[(j*3+C['channels'].index(fc))%slots])
                        if j==0:gg.append(dict(uid=uid,fc=fc,**validate(pair,resp,fc,cc,yy)))
                        if not count and not data and not pending:
                            # Compile once before concurrent evaluation.
                            task(uid,fc,0,cc,yy)
                        pending.extend(pool.submit(task,uid,fc,k,cc,yy) for k in range(3))
                        if len(pending)>=3*slots:
                            for _ in range(3):data.extend(pending.pop(0).result())
                        del cc,yy
                for job in pending:data.extend(job.result())
                if start==0:hh=historical([r for r in data[:24] if r['seed']==42 and r['s']==8])
                d=pd.DataFrame(data)
                assert np.isfinite(d.select_dtypes('number')).all().all() and not d.duplicated(['uid','fc','seed','s']).any()
                assert len(d)==len(ii[start:start+20])*24
                save(d,filename)
                stat=dict(n=len(d),hash=sha(filename),signature=sha(out/'signature.json'),freq=ff,hist=hh,grid=gg,
                    seconds=time.perf_counter()-tt,peak_mib=psutil.Process().memory_info().peak_wset/2**20)
                write(stamp,stat)
                freq.extend(ff);hist.extend(hh);checkgrid.extend(gg)
                count+=len(d)
                print(t,start,count,'chunk s',round(stat['seconds'],2),'total',round(time.perf_counter()-t0,1),flush=True)
            del h
    save(freq,out/'frequency.csv')
    save(hist,out/'historical_replay.csv')
    save(checkgrid,out/'extraction.csv')
    meta.update(rows=count,gpu_peak_mib=T.cuda.max_memory_allocated()/2**20 if gpu else 0)
    write(out/'device.json',meta)
    assert max(max(q['cal'],q['downsample']) for q in checkgrid)<1e-8
    assert max(max(q['receiver'],q['wave']) for q in hist)<1e-8

