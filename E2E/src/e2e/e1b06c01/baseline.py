from .feedback import *
from ..e1b06b.receiver import search
from ..e1b05 import receiver
def run(r,d):
    sel=['05_%03d_%02d'%(s,j) for s,L in [(3,[0,5,50]),(4,[5,50]),(5,[15,50]),(6,[0,5,10,20,50])] for j in L]
    bank=grid();ref=reference();cal=get(B,'phase_calibration').set_index(['case','receiver'])
    data=noise06.signal_data()
    def one(k):
        row=core().loc[k];h=bank[row.job_id]
        g=noise06.waveform(data,h=h[1])(CAL);fit=choose(g)
        v,_=search(g,a.target(CAL),fit['time'],fit['gain'])
        act=trials(h,fit['gain'],v['R1-G'][1],conf['test'],8)
        rec=ref.loc[k,'R2','20']
        fac=noise06.factor(noise06.transfer('P3',h[1]),'P3')
        result=dict(case=k,job_id=row.job_id,ac_sha=digest(h[1]),gain=fit['gain'],gain_delta=fit['gain']-cal.loc[(k,'R0'),'gain'],
          input_var=PS/100,noise_gain=fac,noise_delta=fac-cal.loc[(k,'R0'),'noise_gain'],corrected_var=fac*fit['gain']**2*PS/100,
          bits_delta=act.bit_errors.sum()-rec.bit_errors,locks_delta=act.lock.sum()-rec.successes,attempts=len(act))
        for m in ['R0','R1','R1-G']:
            result[m]=v[m][1];result[m+'_delta']=v[m][1]-cal.loc[(k,m),'time']
        for col in ['mse','ber','time_unwrapped','lock']:
            result[col]=act[col].mean();result[col+'_delta']=result[col]-rec[col]
        assert not result['bits_delta'] and not result['locks_delta'] and abs(result['mse_delta'])<1e-8
        assert max(abs(result[j+'_delta']) for j in ['gain','noise','ber','time_unwrapped','R0'])<1e-10
        assert max(abs(result[j+'_delta']) for j in ['R1','R1-G'])<1e-7
        return result,act.assign(case=k)
    st=tick();trials(bank[core().iloc[0].job_id],cal.loc[(sel[0],'R0'),'gain'],1.2,[61001],1)
    write(d/'warmup.json',timers('06B first JIT/cache + 8 phases',st))
    z=[];old=[]
    with ThreadPoolExecutor(C['workers']) as pool:
        for result,act in pool.map(one,sel):z.append(result);old.append(act)
    dump(d,'baseline_regression',z);dump(d,'trials',pd.concat(old))
    print(pd.DataFrame(z).filter(regex='_delta$').abs().max())
    old=[]
    for k in ['05_003_00','05_006_10']:
        x=params(core().loc[k]);rec=receiver.evaluate(x);g,diag=receiver.derivative(x,rec)
        old.extend(dict(case=k,**diag,**q) for q in receiver.differences(x,g,rec['d']))
    dump(d,'legacy_gradient',old);assert pd.DataFrame(old).passed.all()

