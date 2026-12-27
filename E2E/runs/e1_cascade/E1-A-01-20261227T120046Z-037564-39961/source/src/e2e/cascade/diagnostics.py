"""Special cases kept apart from IID performance."""
from collections import defaultdict
import numpy as np
from scipy import signal, optimize,fft
from ..channel import lowpass
from ..store import table
from .physics import (RS,PathModel,analytic,exact_pulse,impulse_response,polynomials,product,
                      m4_kernel,discrete_ac,discretize,linear_fft,ac,relative,rms)
from .receive import estimate_delay,wave_errors


def check(checks,name,value,tol,evidence,condition='',expected=0,n=1):
    diff = float(value-expected)
    checks.append(dict(item=name,condition=condition,theory=expected,measured=value,difference=diff,
                       tolerance=tol,n=n,status='PASS' if abs(diff)<=tol else 'FAIL',evidence=evidence))


def replay(c,legacy,checks):
    splits,g,src,anchors = legacy
    cal,x = splits[1:]
    n = len(x)-2*g
    fine = c['fine'][-1]
    pulse = exact_pulse(20,'R',fine,c['kernel_ui'])
    truth,vc = analytic(x,pulse,fine),analytic(cal,pulse,fine)
    t5 = []
    ch,eq = polynomials(20,'R')
    f = np.geomspace(1e5,1e11,1201)
    chk = c['limits']['impl']
    path = 't5_replay.csv'
    check(checks,'analytic identity',np.max(abs(ac(ch,f)*ac(eq,f)-ac(polynomials(40,[])[0],f))),chk,path)
    for s in c['sps']:
        fs = s*RS
        a,r,h = lowpass(fs,20e9),lowpass(fs,40e9,20e9),lowpass(fs,40e9)
        tx = np.repeat(x,s)
        val = np.repeat(cal,s)
        chout = a.apply(tx)
        z = r.apply(chout)
        ref = h.apply(tx)
        idx = slice(g*s,(g+n)*s)
        mid = slice(g*s+s//2,(g+n)*s,s)
        old = relative(z[mid],ref[mid])
        anchor = anchors.get(s,{64:0.03426522,128:0.01710800}.get(s))
        tr = truth[::fine//s]
        tr20 = analytic(x,exact_pulse(20,[],s,c['kernel_ui']),s)
        impulse = np.zeros(128*s)
        impulse[0] = 1.
        hz = np.fft.rfftfreq(fft.next_fast_len(len(tx)+len(impulse)-1),1/fs)
        length = fft.next_fast_len(len(tx)+len(impulse)-1)
        spectral = fft.irfft(fft.rfft(tx,length)*a.response(hz)*r.response(hz),length)[:len(tx)]
        diagnostics = dict(low20=relative(chout[idx],tr20[idx]),direct40=relative(ref[idx],tr[idx]),
                           discrete_fft=relative(spectral[idx],z[idx]),
                           product_error=np.max(abs(a.response(f)*r.response(f)-
                                                signal.freqz(r.apply(a.apply(impulse)),worN=f,fs=fs)[1])),
                           direct_D=r.b[0])
        for key in ['low20','direct40','discrete_fft','product_error']:
            check(checks,key,diagnostics[key],chk,path,s,n=n*s)
        check(checks,'R feedthrough',r.b[0],chk,path,s,4.)
        check(checks,'archive' if s in anchors else 'supplement',old,c['limits']['anchor'],path,s,anchor,n)
        for name in c['methods']:
            model = PathModel(20,'R',s,name)
            y = model.apply(tx)
            if name=='M1':
                check(checks,'M1 legacy',relative(y[idx],z[idx]),chk,path,s)
                y = z
            v = model.apply(val)
            shift = estimate_delay(v,vc,s,fine,g,n,c['rx'])
            stats,_ = wave_errors(y,truth,s,fine,g,n,shift)
            t5.append(dict(sps=s,method=name,source='original' if s in anchors else 'supplement',
                           old_mid=anchor,replayed_mid=old,anchor_delta=old-anchor,**stats,**diagnostics))
            if name in ('M3','M4'):
                check(checks,'joint vs H40 '+name,stats['wave'],chk,path,s,n=n*s)
    return t5


def response_fields(f,h,floor):
    angle = np.angle(h)
    unwrapped = np.unwrap(angle)
    bad = np.abs(h)<floor
    jump = np.abs(np.diff(unwrapped))>.9*np.pi
    bad[1:] |= jump
    bad[:-1] |= jump
    gd = -np.gradient(unwrapped,2*np.pi*f)*1e12
    valid = ~bad
    valid[1:] &= ~bad[:-1]
    valid[:-1] &= ~bad[1:]
    return np.degrees(angle),np.degrees(unwrapped),gd,valid


def frequency(c,path,checks):
    report,models = [],[]
    freq = c['frequency']
    base = np.geomspace(freq['low'],freq['high'],freq['points'])
    f = np.unique(np.r_[base,freq['extra']])
    kinds = ['log' if x in base else 'special' for x in f]
    def export(fc,name,s,method,plane,h,baseline=None):
        arg,u,gd,ok = response_fields(f,h,c['limits']['phase_floor'])
        diff = h-baseline if baseline is not None else None
        vals = [dict(fc_ghz=fc,eq=name,sps=s,method=method,plane=plane,grid=kinds[j],frequency_hz=v,
                     H_real=h[j].real,H_imag=h[j].imag,magnitude_db=20*np.log10(abs(h[j])) if h[j]!=0 else '',
                     phase_deg=arg[j],unwrapped_deg=u[j],group_ps=gd[j] if ok[j] else '',reliable=int(ok[j]),
                     delta_m3_real=diff[j].real if diff is not None else '',
                     delta_m3_imag=diff[j].imag if diff is not None else '',
                     known_delay_ps=0,phase_minus_delay_deg=u[j]) for j,v in enumerate(f)]
        table(path/'response'/f'f{fc}_{name}'/f'{method}_{s}_{plane}.csv',vals)
        if (fc==20 and name in ('EQ_M','R') and s in (0,8)) or (method=='analog' and fc==20):
            report.extend(vals)
    for fc,name,eq in [(f0,k,v) for f0 in c['channels'] for k,v in c['eq'].items()]+[(20,'R','R')]:
        ch,tf = polynomials(fc,eq)
        h1,h2 = ac(ch,f),ac(tf,f)
        tail = exact_pulse(fc,eq,128,c['guard']*2)[(c['guard']-12)*128:]
        check(checks,'guard worst residual bound',3*np.max(np.sum(abs(tail.reshape(-1,128)),axis=0)),c['limits']['impl'],
              'checks.csv',f'{fc}/{name}')
        for s0 in c['sps']+[c['support']]:
            full = exact_pulse(fc,eq,s0,128)
            err = 3*np.max(np.sum(abs(full[64*s0:].reshape(-1,s0)),axis=0))
            check(checks,'64 UI pulse tail',err,c['limits']['impl'],'checks.csv',f'{fc}/{name}/{s0}')
        for plane,h in [('ch',h1),('eq',h2),('total',h1*h2)]:
            export(fc,name,0,'analog',plane,h)
        if fc==20 and name!='R':
            peak = optimize.minimize_scalar(lambda ghz:-abs(ac(tf,ghz*1e9)),bounds=(0,100),method='bounded')
            highest = peak.x if -peak.fun>1. else 0.
            def gain(ghz):
                return float(20*np.log10(abs(ac(tf,ghz*1e9))))
            models.append(dict(eq=name,peak_ghz=highest,peak_db=gain(highest),gain28_db=gain(28),
                               gain100_db=gain(100),rolloff_70_100_db_dec=(gain(100)-gain(70))/np.log10(100/70),
                               asymptote_db_dec=-20 if eq else 0))
        for s in c['sps']+[c['support']]:
            systems = {k:PathModel(fc,eq,s,k) for k in c['methods']}
            baseh = systems['M3'].frequency(f)
            export(fc,name,s,'ZOH','ch',discrete_ac(systems['M1'].first,f,s))
            for k,model in systems.items():
                if k in ('M1','M2'):
                    export(fc,name,s,k,'eq',discrete_ac(model.second,f,s))
                h = model.frequency(f)
                export(fc,name,s,k,'total',h,baseh)
                if k=='M4':
                    check(checks,'M4 vs M3 complex',np.max(abs(h-baseh)),c['limits']['impl'],
                          'checks.csv',f'{fc}/{name}/{s}',n=len(f))
    return report,models


def stress(c,checks):
    patterns = dict(isolated=np.r_[1.,np.zeros(255)],step=np.ones(256),
                    long_run=np.repeat([-3.,3.,1.,-1.],64),alternating=np.tile([-3.,3.],128),
                    final_impulse=np.r_[np.zeros(255),1.])
    result,naive = [],[]
    for fc,eq,name in [(20,'R','R'),(20,c['eq']['EQ_M'],'EQ_M'),(10,[6,36,70],'EQ_H')]:
        ch,et = polynomials(fc,eq)
        for s in c['sps']+[c['support']]:
            h = exact_pulse(fc,eq,s,2*c['kernel_ui'])
            paths = {k:PathModel(fc,eq,s,k) for k in c['methods']}
            maxerr = 0.
            for label,x in patterns.items():
                tx = np.repeat(x,s)
                reference = analytic(x,h,s)
                for k,model in paths.items():
                    y = model.apply(tx)
                    err = relative(y,reference)
                    result.append(dict(case=label,fc_ghz=fc,eq=name,sps=s,method=k,nrmse=err,
                                       max_abs=max(abs(y-reference)),first=y[0],end=y[-1]))
                    if k in ('M3','M4'):
                        maxerr = max(maxerr,err)
                if label=='long_run':
                    h2 = m4_kernel(product(ch,et),s,128)
                    y = paths['M4'].apply(tx)
                    z = linear_fft(tx,h2,2*len(tx))
                    check(checks,'tail and FFT size',relative(z,y),c['limits']['impl'],
                          'stress.csv',f'{fc}/{name}/{s}')
                    for pad in [0,128*s]:
                        n = len(tx)+pad
                        f = fft.rfftfreq(n,1/(s*RS))
                        g = ac(ch,f)*ac(et,f)
                        if n%2==0:
                            g[-1] = g[-1].real
                        v = fft.irfft(fft.rfft(tx,n)*g,n)[:len(tx)]
                        safe = slice(20*s,-20*s)
                        naive.append(dict(fc_ghz=fc,eq=name,sps=s,pad=pad,raw=relative(v,y),
                                          inner=relative(v[safe],y[safe]),max_abs=max(abs(v-y)),
                                          kernel_doubled=relative(y,z),first=v[0],last=v[-1]))
            check(checks,'stress M3/M4',maxerr,c['limits']['impl'],'stress.csv',f'{fc}/{name}/{s}')
    return result,naive
