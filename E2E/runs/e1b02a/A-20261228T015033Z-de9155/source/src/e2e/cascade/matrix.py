"""Split-first experiment driver. freeze is produced exclusively by calibration."""
import numpy as np
from ..store import key
from .physics import PathModel,analytic,exact_pulse,impulse_response,propagate,relative
from .receive import (timing,settings,estimate_delay,wave_errors,Receiver,deltas)
from .inputs import harmonic
from .diagnostics import check


def design(c,noisy):
    pairs = c['noise']['pairs'] if noisy else [(f,k) for f in c['channels'] for k in c['eq']]
    for fc,name in pairs:
        for seed in c['seeds']:
            difficult = fc==10 or name=='EQ_H'
            tag = 'noise' if noisy else 'clean'
            yield dict(case_id=f'{tag[0]}{fc}_{name}_{seed}',fc=fc,eq=name,seed=seed,mode=tag,
                       group='Difficult' if difficult else 'Regular')


def outlier(meta,kind,sq,opts,floor,y,target,s,offset):
    n = len(sq)
    indices = np.arange(0,n,opts['block'])
    sizes = np.diff(np.r_[indices,n])
    totals = np.add.reduceat(sq,indices)
    means = totals/sizes
    med = np.median(means)
    mad = np.median(abs(means-med))
    i = int(np.argmax(sq))
    b = int(np.argmax(totals))
    total = float(sq.sum())
    tiny = np.sqrt(total/n)<=floor
    frac = 0. if tiny else sq[i]/total
    block = 0. if tiny else totals[b]/total
    z = 0. if tiny or not mad else (means[b]-med)/1.4826/mad
    severe = len(indices)>=opts['min_blocks'] and (frac>opts['sample_share'] or
             (block>opts['block_factor']/len(indices) and z>opts['mad_z']))
    start = offset+i*s
    return dict(**meta,kind=kind,n=n,rms=np.sqrt(total/n),max_ui=i,max_ui_rms=np.sqrt(sq[i]),
                sample_fraction=frac,block_id=b,block_fraction=block,block_count=len(indices),
                iqr=np.ptp(np.quantile(means,[.25,.75])),mad=mad,robust_z=z,
                without_ui=np.sqrt(max(0.,total-sq[i])/(n-1)),
                without_block=np.sqrt(max(0.,total-totals[b])/(n-sizes[b])) if len(indices)>1 else '',
                flag='tiny' if tiny else ('severe' if severe else ('few' if len(indices)<opts['min_blocks'] else 'ok')),
                raw_window=str(y[start-s:start+2*s].tolist()) if severe else '',
                ref_window=str(target[start-s:start+2*s].tolist()) if severe else '')


def ref_metrics(c,ref,t,pulse,g,fine,split,locks,base,tables):
    result = {}
    for s in c['fine'][::-1]+c['sps']+[c['support']]:
        rx = Receiver(ref[::fine//s],t,g,s,pulse[::fine//s],c['rx'])
        if split=='cal':
            locks['ref'+str(s)] = timing(rx.y,t,g,s,c['rx'])
        refcal = locks['ref'+str(fine)]
        cal = settings(s,fine,refcal,locks['ref'+str(s)])
        if s in c['fine']:
            cal['shared'] = cal['own']
        for mode,params in cal.items():
            row,z,_ = rx.measure(params)
            tables['reference'].append(dict(**base,sps=s,rx=mode,**row))
            result[s,mode] = (row,z)
    return result


def reference_limits(c,refs,mode):
    low,high = c['fine']
    a,x = refs[low,mode]
    b,y = refs[high,mode]
    lim = c['limits']
    threshold = lim['reference_fraction']
    dt = abs(a['time_ui']-b['time_ui'])
    d = {k:abs(a[k]-b[k]) for k in ['eh','ew','isi','margin','mse','ber']}
    sample = relative(x,y)
    timing_ok = dt<=lim['delay_ui']
    return dict(ref_dt=dt,ref_sample=sample,**{'ref_'+k:v for k,v in d.items()},
                stable_decision=int(timing_ok and sample<=lim['nrmse']*threshold and d['isi']<=lim['isi']*threshold),
                stable_eye=int(timing_ok and d['eh']<=lim['eh']*threshold and d['ew']<=lim['ew']*threshold))


def execute(c,case,split,x,recipe,tables,locks):
    seed,fc,name = case['seed'],case['fc'],case['eq']
    g,n = c['guard'],c['length'][split]
    t = x[g:-g]
    if fc==40:
        c = {**c,'fine':c['fine_40']}
    fine = c['fine'][-1]
    eq = c['eq'][name]
    opt,lim = c['rx'],c['limits']
    noise = case['mode']=='noise'
    base = dict(**case,split=split,ref_sps=fine,dataset_id=recipe['dataset_id'],symbol_sha=recipe['symbol_sha'])
    pulse = exact_pulse(fc,eq,fine,c['kernel_ui'])
    ref = analytic(x,pulse,fine)
    if noise:
        clean = analytic(x,exact_pulse(fc,[],fine,c['kernel_ui']),fine)
        raw,filtered,spec = harmonic(c,seed,split,fc,eq,clean,g,n,fine)
        del clean
        tables['noise'].append(dict(**base,**spec))
        check(tables['checks'],'continuous noise sum',spec['check'],lim['impl'],'noise.csv',case['case_id']+split)
        ref += filtered
    refs = ref_metrics(c,ref,t,pulse,g,fine,split,locks,base,tables)
    quality = {k:reference_limits(c,refs,k) for k in ('fixed','shared','own')}
    shared = locks['ref'+str(fine)]
    for s in c['sps']+[c['support']]:
        tx = np.repeat(x,s)
        refgrid = ref[::fine//s]
        valid = slice(g*s,(g+n)*s)
        for name_m in c['methods']:
            path = PathModel(fc,eq,s,name_m,c['kernel_ui'])
            y = path.apply(tx)
            noise_err = 0.
            if noise:
                zref = filtered[::fine//s]
                z = propagate(raw[::fine//s],path.second) if name_m in ('M1','M2') else zref
                y += z
                noise_err = relative(z[valid],zref[valid])
            tag = name_m+'_'+str(s)
            if split=='cal':
                own = timing(y,t,g,s,opt)
                delay = estimate_delay(y,ref,s,fine,g,n,opt)
                locks[tag] = dict(own=own,shift=delay)
            entry = locks[tag]
            params = settings(s,fine,shared,entry['own'])
            meta = dict(**base,method=name_m,sps=s,fs_hz=s*c['rs_hz'],support=int(s==c['support']))
            stats,err = wave_errors(y,ref,s,fine,g,n,entry['shift'])
            stats['noise_nrmse'] = noise_err
            stats['rms_ref'] = np.sqrt(np.mean(refgrid[valid]**2))
            stats['calibration_sha'] = key(entry)
            tables['waves'].append(dict(**meta,**stats))
            tables['outliers'].append(outlier(meta,'numeric',err,c['outliers'],lim['near_zero'],y,refgrid,s,g*s))
            if not noise and (name_m in ('M3','M4') or not eq):
                check(tables['checks'],'analytic match',stats['wave'],lim['impl'],'waves.csv',
                      case['case_id']+' '+split+' '+tag,n=n*s)
            cursor = impulse_response(path,c['kernel_ui'])
            rx = Receiver(y,t,g,s,cursor,opt)
            for mode,cal in params.items():
                value,pred,square = rx.measure(cal)
                high,hz = refs[fine,mode]
                grid,gz = refs[s,mode]
                diff = deltas(value,pred,high,hz)
                solver = deltas(value,pred,grid,gz)
                griderr = deltas(grid,gz,high,hz)
                row = dict(**meta,rx=mode,**value,**stats,**quality[mode],**diff,
                           count_status='limited' if value['bit_errors']<lim['ber_min'] else 'observed')
                for k in ['sample','d_time_ui','d_eh','d_ew','d_isi','d_mse','d_ber']:
                    row['solver_'+k],row['grid_'+k] = solver[k],griderr[k]
                tables['metrics'].append(row)
                if mode=='shared':
                    tables['outliers'].append(outlier(meta,'decision',square,c['outliers'],lim['near_zero'],
                                              y,np.repeat(x,s),s,g*s))
                    if (split=='test' and seed==c['seeds'][0] and fc==20 and case['eq']=='EQ_M'
                            and s in (8,32) and not noise):
                        for i in range(10*s):
                            u = g*s+i
                            tables['traces'].append(dict(**meta,ui=i/s,tx=tx[u],analog=refgrid[u],output=y[u],
                                                         residual=y[u]-refgrid[u]))
                        d,a,b = cal
                        for j in range(-s,s+1):
                            bounds = rx.bounds(d+j)*a+b
                            tables['boundaries'].append(dict(**meta,ui=j/s,
                                  **{f'level{i}_{k}':bounds[i,l] for i in range(4)
                                     for l,k in enumerate(('q01','q99'))}))
            if not np.isfinite(y).all():
                raise ArithmeticError(case['case_id']+tag)
    return locks
