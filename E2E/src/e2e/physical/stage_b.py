from .reference import *
from .audit import *
from .store import where
from .stage_a import select
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import time,psutil,os
from ..signals import digest


PATHS=['P1','P2','P3']
RX=['fixed','shared','own']
PAIRS=[(0,1),(1,2),(0,2)]
def case(pair,f,h,fc,seed,s,raw=False):
    x,V0=symbols(seed,0)
    u,U=symbols(seed,1)
    n,m=len(x),len(u)
    H=[ac(pair,f),h]
    a=system(pair,fc)
    W=rows(a,s)
    def m3(t):return (periodic_state(a,t)@W.T).ravel()
    def spec(N):
        g,w=grid(N,fc)
        return [response_grid(f,z,g)*w for z in H]
    pc=spec(n)
    pt=spec(m)
    yc=[m3(x)]+[synth(z,n,s,V0) for z in pc]
    y=[m3(u)]+[synth(z,m,s,U) for z in pt]
    p=[m3(np.r_[1.,np.zeros(m-1)])]+[synth(z,m,s) for z in pt]
    if raw:return u,y,p,[fits(v,seed,s) for v in yc]
    cal=x[80:4176]
    test=u[80:16464]
    results=[]
    for k in ([8,16,32,64] if s==64 else [8]):
        start=time.perf_counter()
        stride=s//k
        cs=[v[::stride] for v in yc]
        ys=[v[::stride] for v in y]
        ps=[v[::stride] for v in p]
        own=[calibrate(v,cal,k) for v in cs]
        fitfixed=(k//2,1.,0.)
        sets=[]
        record=dict(seed=seed,s=k,fc=fc)
        for i,name in enumerate(PATHS):
            q=capture(cs[i],ps[i],cal,k,own[i])
            for key in ['mse','eh','ew','isi','ber']:
                record[name+'_cal_'+key]=q[NAMES.index(key)]
            res,sym=measures(ys[i],test,ps[i],k,(fitfixed,own[2],own[i]))
            sets.append(sym)
            for mode,row in zip(RX,res):
                record.update(zip([name+'_'+mode+'_'+key for key in NAMES],row))
        for i,j in PAIRS:
            pair_id=str(i+1)+str(j+1)+'_'
            record.update(zip([pair_id+k0 for k0 in WAVE],compare(ys[i],ys[j],k,len(test))))
            for l,mode in enumerate(RX):
                v,w=sets[i][l],sets[j][l]
                record[pair_id+mode+'_sample']=err(v,w)
                record[pair_id+mode+'_disagree']=disagreement(v,w)
        record['rx_s']=time.perf_counter()-start
        results.append(record)
    return results

def freq_metrics(pair,f,h,fc):
    m=ac(pair,f)
    power=np.sinc(f/RS)**2*abs(ac(channel(fc),f))**2
    r=dict(weighted=np.sqrt(np.trapezoid(power*abs(m-h)**2,f)/np.trapezoid(power*abs(h)**2,f)))
    for name,lo,hi in [('core',10,40),('link',1,60),('high',40,100),('low',0,1)]:
        mask=(f>=lo*1e9)&(f<=hi*1e9)
        r[name]=err(m[mask],h[mask])
    r['dc_gain']=abs(m[0])
    r['slow_ui']=-1/np.roots(pair[1]).real.max()
    r['lf_gd_ps']=np.sqrt(np.mean((np.gradient(np.unwrap(np.angle(m/h)),f)[:600]/(2*np.pi)*1e12)**2))
    return r

def job(v):
    i,uid,pair,f,h,fc,smoke=v
    tm=time.perf_counter()
    rows=[]
    features=freq_metrics(pair,f,h,fc)
    for seed in [42] if smoke else C['seeds']:
        st=time.perf_counter()
        result=case(pair,f,h,fc,seed,64 if seed==42 else 8)
        elapsed=time.perf_counter()-st
        for row in result:
            row.update(uid=uid,**features,shared_forward_s=elapsed-sum(x['rx_s'] for x in result))
        rows.extend(result)
    return rows

def bench(out,smoke):
    cal=dict(calibration='seed,split+1,501 PCG64 uint8 [period,2], Gray [-3,-1,1,3], first 80 excluded',
        valid=[80,4176,16464],channels=C['channels'],sps={'42':[8,16,32,64],'43':[8],'44':[8]},
        period=C['period'],noise=False,state='periodic fixed point. P1 exact UI ZOH with fractional readouts',
        timing='affine MSE calibration 0..9 UI, thresholds -2 0 2. R1 midpoint unity, R2 P3 locked, R3 own',
        fft='Re/Im cubic Hz, real DC from 100k, 80..100 GHz cosine rolloff, normalized sinc and exp(-j pi f/Rs)',
        pool='OP pass, full diagnostic, test UID. average per seed. tie fractional, UID stable for display only',
        metrics='q01 q99 EH, grid EW, +/-24 cursor energy, Gray BER. see design.md',
        symbols={str(seed):[digest(sequence(seed,j)) for j in (0,1)] for seed in C['seeds']},profile='smoke' if smoke else 'formal')
    if smoke:cal['sps']={'42':[8,16,32,64]}
    cal['designs_sha']=sha(out/'designs.csv')
    cal['ac_sha']={k:h for k,h in read(DOC/'sources.json').items() if 'ac_response' in k}
    cal['rules_sha']=sha(DOC/'design.md')
    cal['benchmark_id']='PAM56-'+hashlib.sha256(json.dumps(cal,sort_keys=True).encode()).hexdigest()[:16]
    write(out/'benchmark_manifest.json',cal)
    return cal

def experiment(out,info,workers):
    smoke=info['profile']=='smoke'
    info['workers']=workers
    reg=read(DEP/'model_registry.json')
    inputs=[]
    jobs=[]
    checks=[]
    for t in reg:
        a,z=load(t)
        f,H,uid=ac_data(t)
        ids=a[a.split=='test'].index.to_list()
        if smoke:ids=ids[:2]
        assert np.array_equal(uid,a.uid)
        raw=pd.read_csv(DATA/t/'dataset.csv',usecols=['uid','power_w','data_quality','op_data_pass','saturation_pass','voltage_pass'])
        inputs.append(a.loc[ids].merge(raw,on='uid',validate='one_to_one'))
        for i in select(a,z):
            pair=tf(z['n'][i],z['full_d'][i])
            for fc in C['channels']:
                rec=diagnostics(f,H[i],pair,fc,42)
                checks.append(dict(uid=uid[i],fc=fc,**rec))
            if smoke:break
        HH=H[ids]
        for j,i in enumerate(ids):
            pair=tf(z['n'][i],z['full_d'][i])
            for fc in C['channels']:jobs.append((i,uid[i],pair,f,HH[j],fc,smoke))
        del H
    valid=pd.DataFrame(checks)
    valid.to_csv(out/'reference_validation.csv',index=False)
    assert valid[['direct_sum','periodic','grid','cal_check','rx_check','center']].max().max()<1e-8 and np.isfinite(valid.iloc[:,1:]).all().all()
    assert valid.cubic.median()<valid.linear.median()
    df=pd.concat(inputs)
    df.to_csv(out/'designs.csv',index=False)
    benchmark=bench(out,smoke)
    info['benchmark_id']=benchmark['benchmark_id']
    print('Reference checks',len(valid),benchmark['benchmark_id'],valid[['direct_sum','periodic','grid','cal_check','rx_check','center','cubic','exact_band']].max().to_dict(),flush=True)
    chunks=out/'batches'
    chunks.mkdir()
    start=time.perf_counter()
    prev=where(info['parent']) if info['parent'] else None
    if prev:
        old=read(prev/'run_manifest.json')
        if old['sources']!=info['sources'] or not (prev/'benchmark_manifest.json').exists() or read(prev/'benchmark_manifest.json')!=benchmark:prev=None
    n=0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for j in range(0,len(jobs),60):
            sub=jobs[j:j+60]
            dest=chunks/f'{j:05d}.csv'
            if prev and (prev/'batches'/dest.name).exists():
                src=prev/'batches'/dest.name
                check(src,src.with_suffix('.sha').read_text())
                dest.write_bytes(src.read_bytes())
                block=pd.read_csv(dest)
            else:
                block=pd.DataFrame([row for batch in pool.map(job,sub) for row in batch])
                block.to_csv(dest.with_suffix('.partial'),index=False,float_format='%.16g')
                dest.with_suffix('.partial').replace(dest)
            assert len(block)==len(sub)*(4 if smoke else 6)
            assert not block.duplicated(['uid','fc','seed','s']).any()
            assert np.isfinite(block[['13_nrmse','P1_own_mse','P3_own_mse','P2_own_mse']]).all().all()
            dest.with_suffix('.sha').write_text(sha(dest))
            n+=len(block)
            status=dict(rows=n,jobs=j+len(sub),elapsed=time.perf_counter()-start,rss_mib=psutil.Process().memory_info().rss/2**20)
            write(out/'progress.json',status)
            if j%300==0:print(status,flush=True)
    info.update(rows=n,base=len(jobs)*(1 if smoke else 3),designs=len(df),op=int(df.numeric_op_pass.sum()),matrix_s=time.perf_counter()-start)

