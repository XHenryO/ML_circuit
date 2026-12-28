"""Engineering checks. Thresholds come from the frozen input config."""
import numpy as np
import torch
from scipy import signal
from scipy.special import ndtr
from .channel import lowpass, analog, simple, db, filter_fir
from .signals import Wave, sequence, EXAMPLES, pam, nrz
from .receiver import decode, errors, calibrate, predict
from .equalizers import fit, objective, geometry, windows
from .store import table


def record(checks, test, condition, theory, value, n, tol, evidence, status=None):
    delta = float(value-theory)
    checks.append(dict(test=test,condition=condition,theory=theory,simulation=value,difference=delta,
                       samples=n,threshold=tol,status=status or ('PASS' if abs(delta)<=tol else 'FAIL'),
                       evidence=evidence))


def basics(c, checks):
    o = c['checks']
    s = c['sps']
    rng = np.random.default_rng(o['seed'])
    bits = rng.integers(0,2,(4096,2),dtype=np.uint8)
    x = pam(bits)
    tx = nrz(x,s)
    idx = np.arange(len(x)-16)*s
    path = 'checks/checks.csv'
    def check(id, name, value, n, tol=0):
        record(checks,id,name,0,value,n,tol,path)
    pairs = np.array([[0,0],[0,1],[1,1],[1,0]],np.uint8)
    check('T0','mapping',int(np.sum(pam(pairs)!=[-3,-1,1,3]) + np.sum(decode(pam(pairs))!=pairs)),4)
    check('T0','identity bits',int(errors(bits,simple(1).apply(tx)[s//2::s]).sum()),bits.size)
    for name,expected in EXAMPLES.items():
        observed = ((pam(sequence(name,len(expected)))+3)/2).astype(int)
        check('T0',name+' IEEE prefix',int(np.sum(observed!=list(map(int,expected)))),len(expected))
    p = pam(sequence('prbs13q',8191*2))
    check('T0','8191 UI period',int(np.sum(p[:8191]!=p[8191:]) + (len(np.unique(p))!=4)),8191)
    for d in [2*s,2*s+s//2+1]:
        z = simple(1,d).apply(tx)
        check('T1',f'known delay {d} samples',int(errors(bits[:-16],z[idx+d]).sum()+np.count_nonzero(z[:d])),idx.size)
    train = Wave(bits[:-16],x[:-16],tx,tx,idx)
    other = rng.integers(0,2,bits.shape,dtype=np.uint8)
    for a,b in [(2.,0.),(-1.7,0.),(1.,1.3)]:
        cal = calibrate(train,a*tx+b,s,c['calibration']['max_ui'])
        z = a*nrz(pam(other),s)+b
        y = predict(z,idx,cal)
        check('T2',f'gain={a} bias={b}',int(errors(other[:-16],y).sum()),len(y))
    x0 = torch.tensor(rng.normal(size=(31,7)),dtype=torch.float64)
    y0 = torch.tensor(rng.normal(size=31),dtype=torch.float64)
    w = torch.tensor(rng.normal(size=7),requires_grad=True,dtype=torch.float64)
    objective(x0,y0,w).backward()
    with torch.no_grad():
        h = 1e-6
        approx = np.array([float(objective(x0,y0,w+h*u)-objective(x0,y0,w-h*u))/(2*h)
                          for u in torch.eye(7,dtype=w.dtype)])
    check('T7','central difference',float(np.max(abs(approx-w.grad.numpy()))),7,o['grad_tol'])


def gaussian(c, checks, folder):
    out = []
    o = c['checks']
    for i,(sigma,n) in enumerate(zip(o['sigmas'],o['awgn_counts'],strict=True)):
        rng = np.random.default_rng([o['seed'],i,3])
        counts = np.zeros(3,np.int64)
        for start in range(0,n,100000):
            k = min(n-start,100000)
            bits = rng.integers(0,2,(k,2),dtype=np.uint8)
            err = errors(bits,pam(bits)+rng.normal(0,sigma,k))
            counts += np.bincount(err,minlength=3)
        q1,q3,q5 = ndtr(-np.array([1.,3.,5.])/sigma)
        row = dict(sigma=sigma,n=n,n0=counts[0],n1=counts[1],n2=counts[2])
        for metric,truth,weights in [('ber',.75*q1+.5*q3-.25*q5,[0,.5,1]),('ser',1.5*q1,[0,1,1])]:
            mean = counts@weights/n
            se = np.sqrt((counts@np.square(weights)/n-mean**2)/(n-1))
            low = n*1.5*q1 < o['min_expected'] or counts[1:].sum()<o['min_expected']
            record(checks,'T3',f'{metric} sigma={sigma}',truth,mean,n,o['z']*se,'checks/awgn.csv',
                   'INCONCLUSIVE' if low else None)
            row.update({metric:mean,metric+'_se':se,metric+'_theory':truth})
        out.append(row)
    table(folder/'awgn.csv',out)


def transient(c, checks, folder):
    o = c['checks']
    fs = c['rs_hz']*c['sps']
    fc = 20e9
    a = lowpass(fs,fc)
    path = 'checks/channel.csv'
    f = np.geomspace(1e5,1e11,1201)
    h, z = analog(f,fc),a.response(f)
    table(folder/'channel.csv',[dict(hz=x,analog_db=db(y),zoh_db=db(v),analog_deg=np.angle(y,deg=True),
                                     zoh_deg=np.angle(v,deg=True)) for x,y,v in zip(f,h,z)])
    for hz,ref in [(0,0),(fc,-3.0103),(28e9,-6.85)]:
        truth = db(analog(hz,fc))
        record(checks,'T4',f'analog dB at {hz}',ref,truth,1,o['analog_db_tol'],path)
        record(checks,'T4',f'ZOH dB at {hz}',truth,db(a.response([hz])[0]),1,o['digital_db_tol'],path)
    gd = signal.group_delay((a.b,a.a),w=[0.])[1][0]
    record(checks,'T4','DC delay ps incl half grid',(np.sqrt(2)/(2*np.pi*fc)+.5/fs)*1e12,
           gd/fs*1e12,1,o['group_ps_tol'],path)
    t = np.arange(256)/fs
    u = t*2*np.pi*fc/np.sqrt(2)
    exact = 1-np.exp(-u)*(np.sin(u)+np.cos(u))
    step = a.apply(np.ones(len(t)))
    impulse = a.apply(np.eye(1,len(t))[0])
    diff = np.diff(exact,prepend=0.)
    table(folder/'transient.csv',[dict(time_ps=i*1e12,step=j,exact_step=k,impulse=l,exact_impulse=m)
                                  for i,j,k,l,m in zip(t,step,exact,impulse,diff)])
    for name,value in [('step',step-exact),('pulse',impulse-diff)]:
        record(checks,'T4',name,0.,np.max(abs(value)),len(t),o['atol'],'checks/transient.csv')
    rng = np.random.default_rng(o['seed'])
    x = rng.normal(size=2083)
    for name,b,y in [('IIR',diff,a.apply(x,127)),('FIR',np.array([.1,2.,0.,-.75]),
                                          filter_fir(x,np.array([.1,2.,0.,-.75]),127))]:
        ref = signal.fftconvolve(x,b,mode='full')[:len(x)]
        record(checks,'T4',name+' block vs padded FFT',0,np.max(abs(ref-y)),len(x),o['atol'],'checks/checks.csv')
    u = 1j*f/40e9
    href = (1+2*np.sqrt(2)*u+4*u**2)/(1+np.sqrt(2)*u+u**2)
    record(checks,'T5','continuous identity',0,np.max(abs(h*href-analog(f,40e9))),len(f),
           o['atol'],path)


def convergence(c, checks, folder):
    o, g = c['checks'], c['guard']
    rate, n = c['rs_hz'],o['sps_symbols']
    rng = np.random.default_rng([o['seed'],4])
    top = max(o['sps'])
    # Three independent splits. One physical band-limited noise realization per split.
    b = signal.firwin(257, rate, fs=top*rate)
    sd = np.sqrt(c['p_ref']*10**(-c['main'][1]/10))
    inputs = []
    for _ in range(3):
        x = pam(rng.integers(0,2,(n+2*g,2),dtype=np.uint8))
        noise = signal.fftconvolve(rng.normal(size=len(x)*top+len(b)-1),b,mode='valid')*sd/np.linalg.norm(b)
        inputs.append((x,noise))
    full = lowpass(rate*top,20e9).apply(nrz(inputs[-1][0],top))
    results = []
    def rmse(y):
        return np.sqrt(np.mean(y*y))
    for s in o['sps']:
        cfg = {**c,'sps':s}
        fs = s*rate
        m,d,i = geometry(cfg)
        a,h,r = lowpass(fs,20e9),lowpass(fs,40e9,20e9),lowpass(fs,40e9)
        idx = (g+np.arange(n))*s
        sets = []
        for x,noise in inputs:
            tx = nrz(x,s)
            clean = a.apply(tx)
            wave = Wave(None,x[g:-g],clean,clean+noise[::top//s],idx)
            sets.append((windows(wave,d,m),wave.target))
        valid = slice(g*s,-g*s)
        common = idx+s//2
        z = h.apply(clean)
        ref = r.apply(tx)
        t = np.zeros(128*s)
        t[0] = 1
        hz = np.geomspace(1e5,1e11,1201)
        product = a.response(hz)*h.response(hz)
        impulse_err = np.max(abs(fir_eval(h.apply(a.apply(t)),hz,fs)-product))
        freq_diff = rmse(abs(product-r.response(hz)))
        conv = signal.fftconvolve(tx,h.apply(a.apply(t)))[:len(tx)]
        first = rmse(clean[valid]-full[::top//s][valid])
        err = rmse(z[common]-ref[common])/rmse(ref[common])
        path = 'checks/sps.csv'
        for test,name,val in [('T4','clean ZOH vs 32',first),('T5','product',impulse_err),
                              ('T5','waveform FFT',np.max(abs(z[valid]-conv[valid])) )]:
            record(checks,test,f'{name} sps={s}',0,val,n,o['atol'],path)
        best,_,epoch,_ = fit(*sets[0],*sets[1],i,cfg)
        test_mse = np.mean((sets[-1][0]@best-sets[-1][1])**2)
        results.append(dict(sps=s,taps=m,n=n,clean_rmse=first,href_nrmse=err,frequency_rms=freq_diff,
                            noisy_fixed_mse=np.mean((h.apply(wave.rx)[common]-ref[common])**2),
                            trained_mse=test_mse,epoch=epoch))
    table(folder/'sps.csv',results)
    for name in ['href_nrmse','frequency_rms']:
        descending = all(l[name]>r[name] for l,r in zip(results,results[1:]))
        record(checks,'T5',name+' decreasing',1,int(descending),len(results),0,path)
    record(checks,'T5','finest relative waveform RMSE',0,results[-1]['href_nrmse'],n,o['cascade_rmse'],path)


def fir_eval(taps,hz,fs):
    return signal.freqz(taps,worN=hz,fs=fs)[1]


def run_checks(c, folder, checks):
    basics(c,checks)
    gaussian(c,checks,folder)
    transient(c,checks,folder)
    convergence(c,checks,folder)
    table(folder/'checks.csv',checks)
