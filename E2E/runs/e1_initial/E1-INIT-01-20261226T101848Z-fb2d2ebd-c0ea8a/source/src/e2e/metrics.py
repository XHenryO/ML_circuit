import json
import numpy as np
from .channel import lowpass, filter_fir, fir_response, db, analog
from .receiver import errors, eye, predict
from .store import table, atomic


def ratio_db(p,q):
    if p==0 or q==0:
        return None
    return float(10*np.log10(p/q))


def power(x):
    return float(np.mean(x**2))


def rate(bits,y):
    e = errors(bits,y)
    return dict(bit_errors=int(e.sum()),symbol_errors=int(np.count_nonzero(e)),
                ber=float(e.mean()/2),ser=float(np.mean(e>0)))


def responses(folder, lp, w, fc):
    f = np.geomspace(1e5,1e11,1201)
    ch, eq = lp.response(f),fir_response(w,f,lp.fs)
    for name,h in [('Channel',ch),('Equalizer',eq),('Overall',ch*eq),('Analog',analog(f,fc*1e9))]:
        with atomic(folder/(name+'.csv')) as tmp:
            np.savetxt(tmp,np.column_stack([f,h.real,h.imag,db(h),np.angle(h,deg=True)]),
                       header='frequency_hz,H_real,H_imag,magnitude_db,phase_deg',comments='',delimiter=',')


def extremes(opts, target, prediction, s, y, idx):
    err = (prediction-target)**2
    n = len(err)
    size = opts['block']
    start = np.arange(0,n,size)
    block_sse = np.add.reduceat(err,start)
    lengths = np.diff(np.r_[start,n])
    scaled = block_sse/lengths
    med = np.median(scaled)
    mad = np.median(abs(scaled-med))
    iq = np.percentile(scaled,75)-np.percentile(scaled,25)
    top = int(np.argmax(block_sse))
    k = int(np.argmax(err))
    share = float(err[k]/err.sum()) if err.sum() else 0.
    frac = float(block_sse[top]/err.sum()) if err.sum() else 0.
    z = float((scaled[top]-med)/(1.4826*mad)) if mad else 0.
    serious = (len(start)>=opts['min_blocks'] and
               (share>opts['sample_fraction'] or (z>opts['mad_z'] and frac>opts['block_factor']/len(start))))
    m = int(start[top]+np.argmax(err[start[top]:start[top]+size]))
    def segment(i):
        return json.dumps(y[idx[i]-s:idx[i]+s+1].tolist())
    return dict(sample=k,peak_sq=err[k],target=target[k],received=prediction[k],sample_fraction=share,
                block=top,blocks=len(start),block_fraction=frac,block_mad=mad,block_iqr=iq,robust_z=z,
                flag='severe' if serious else ('small_n' if len(start)<opts['min_blocks'] else 'ok'),
                mse=err.mean(),without_sample=(err.sum()-err[k])/(n-1),
                without_block=(err.sum()-block_sse[top])/(n-lengths[top]) if len(start)>1 else None,
                peak_trace=segment(k),block_peak=m,block_trace=segment(m))


def evaluate(c, fc, wave, w, cal, raw_delay, folder):
    s, opts = c['sps'],c['analysis']
    lp = lowpass(c['rs_hz']*s,fc*1e9)
    responses(folder,lp,w,fc)
    idx,x,bits = wave.idx,wave.target,wave.bits
    y = filter_fir(wave.rx,w)
    clean = filter_fir(wave.clean,w)
    dt = cal['delay']
    ix = idx+dt
    pred = predict(y,idx,cal)
    raw = y[idx+raw_delay]
    a = cal['scale']
    rad = opts['isi_radius']
    # NRZ symbol pulse in zero guards, sampled about the frozen decision instant.
    pulse = np.zeros((2*rad+16)*s)
    pulse[rad*s:(rad+1)*s] = 1.
    h = filter_fir(lp.apply(pulse),w)
    ks = np.arange(-rad,rad+1)
    taps = h[rad*s+dt+ks*s]
    c0 = taps[rad]
    pre = float(taps[:rad]@taps[:rad]/c0**2)
    post = float(taps[rad+1:]@taps[rad+1:]/c0**2)
    table(folder/'isi.csv',[dict(k=int(k),c=v) for k,v in zip(ks,taps)])
    interval = slice(idx[0],idx[-1]+s)
    pin = power(wave.rx[interval]-wave.clean[interval])
    pout = power(y[ix]-clean[ix])
    desired = x*c0
    resid = clean[ix]-desired
    metrics = dict(rs_hz=c['rs_hz'],bitrate_bps=2*c['rs_hz'],sps=s,fs_hz=s*c['rs_hz'],
                   ui_ps=1e12/c['rs_hz'],symbols=len(x),bits=bits.size,
                   offset_ui=0,raw_delay=raw_delay,raw_mse=power(raw-x),test_mse=power(pred-x),
                   **{'raw_'+k:v for k,v in rate(bits,raw).items()},**rate(bits,pred),
                   **cal, main_tap=c0,isi_pre=pre,isi_post=post,isi=pre+post,isi_radius=rad,
                   peak_sample=int(np.argmax(abs(h))-rad*s),phase_step_ui=1/s,
                   inj_snr_db=ratio_db(power(wave.clean[interval]),pin),
                   output_snr_db=ratio_db(power(clean[ix]),pout),
                   sinr_db=ratio_db(power(desired),power(resid)+pout),
                   noise_in=pin,noise_out=pout,enhancement_db=ratio_db(pout,pin),
                   normalized_noise_db=ratio_db(pout,pin*c0**2))
    # Positive affine transforms preserve quantile order and width; EH scales with gain.
    stats,traces = eye(y*a+cal['bias'],ix,x,s,cal['thresholds'],opts)
    for k,v in stats.items():
        metrics[k] = v
        if k.startswith('eh'):
            metrics['raw_'+k] = v/abs(a)
            metrics['norm_'+k] = v/abs(a*c0)
        if k.startswith('ew'):
            metrics['raw_'+k] = metrics['norm_'+k] = v
    before = wave.rx[idx[:len(traces),None]+np.arange(-s,s+1)+s//2]
    with atomic(folder/'eyes.csv') as tmp:
        np.savetxt(tmp,np.column_stack((before,(traces-cal['bias'])/a,traces,(traces-cal['bias'])/(a*c0))),
                   delimiter=',',fmt='%.10g')
    j = np.arange(idx[0],idx[min(32,len(idx)-1)])
    with atomic(folder/'wave.csv') as tmp:
        np.savetxt(tmp,np.column_stack(((j-idx[0])/s,x[(j-idx[0])//s],wave.clean[j],wave.rx[j],
                   y[j],y[j+dt-s//2]*a+cal['bias'])),delimiter=',',
                   header='ui,tx,clean,rx,raw,aligned',comments='')
    return metrics,extremes(opts,x,pred,s,y,ix)
