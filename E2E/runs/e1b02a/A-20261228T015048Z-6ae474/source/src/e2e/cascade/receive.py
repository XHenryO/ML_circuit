"""Frozen timing, raw and affine eye openings. No access to test symbols during fitting."""
import numpy as np
from scipy.optimize import minimize_scalar
from numba import njit
from ..signals import LEVELS,GRAY
from ..receiver import errors
from .physics import relative, rms


@njit(cache=False)
def moments(y,t,g,s,count):
    sx = np.zeros(count)
    xx = np.zeros(count)
    xy = np.zeros(count)
    for i in range(len(t)):
        k = (g+i)*s
        for d in range(count):
            a = y[k+d]
            sx[d] += a
            xx[d] += a*a
            xy[d] += a*t[i]
    return sx,xx,xy


def timing(y,t,g,s,opt):
    sx,xx,xy = moments(y,t,g,s,opt['max_ui']*s+1)
    cov = xy-sx*t.mean()
    var = xx-sx**2/len(t)
    if np.any(var<=0):
        raise ValueError('degenerate calibration')
    d = int(np.argmax(cov**2/var))
    a = cov[d]/var[d]
    return d,float(a),float(t.mean()-a*sx[d]/len(t))


def settings(s,fine,shared,own):
    d,a,b = shared
    return {'fixed':(s//2,1.,0.),'shared':(int(np.floor(d*s/fine+.5)),a,b),'own':own}


def shifted(y,start,step,n,offset):
    # Four point Lagrange, phase is constant throughout the record.
    k = int(np.floor(offset))
    t = offset-k
    v = start+k
    if v<1 or v+(n-1)*step+2>=len(y):
        raise ValueError('shift exceeds guards')
    result = np.zeros(n)
    for j,w in enumerate([-t*(t-1)*(t-2)/6,(t+1)*(t-1)*(t-2)/2,
                            -(t+1)*t*(t-2)/2,(t+1)*t*(t-1)/6]):
        i = v+j-1
        result += w*y[i:i+step*n:step]
    return result


def estimate_delay(y,reference,s,fine,g,n,opt):
    step = max(1,int(np.ceil(n*s/opt['shift_cal_samples'])))
    raw = y[g*s:(g+n)*s:step]
    def score(tau):
        ref = shifted(reference,g*fine,step*fine//s,len(raw),-tau*fine)
        return np.mean((raw-ref)**2)
    if score(0.)<=1e-21:
        return 0.
    lim = opt['shift_max_ui']
    res = minimize_scalar(score,bounds=(-lim,lim),method='bounded',options={'xatol':1e-10})
    return float(res.x)


def wave_errors(y,ref,s,fine,g,n,delay):
    v = y[g*s:(g+n)*s]
    target = ref[g*fine:(g+n)*fine:fine//s]
    diff = (v-target).reshape(n,s)
    stats = dict(wave=relative(v,target),max_abs=float(np.max(abs(diff))),
                 common=relative(v[::s//4],target[::s//4]),
                 mid=relative(v[s//2::s],target[s//2::s]),
                 delay_ui=delay,delay_ps=delay*1e12/56e9,delay_samples=delay*s)
    if delay:
        other = shifted(ref,g*fine,fine//s,len(v),-delay*fine)
        stats['residual'] = relative(v,other)
        stats['residual_mid'] = relative(v[s//2::s],other[s//2::s])
        step = max(1,len(v)//4096)
        coarser = shifted(ref[::2],g*fine//2,step*fine//(2*s),len(v[::step]),-delay*fine/2)
        stats['interp_max'] = np.max(abs(other[::step]-coarser))
    else:
        stats.update(residual=stats['wave'],residual_mid=stats['mid'],interp_max=0.)
    return stats,np.mean(diff*diff,axis=1)


class Receiver:
    def __init__(self,y,t,g,s,pulse,opt):
        self.y,self.t,self.g,self.s,self.pulse,self.opt = y,t,g,s,pulse,opt
        self.idx = (g+np.arange(len(t)))*s
        self.bits = GRAY[((t+3)/2).astype(int)]
        self.groups = [self.idx[t==level] for level in LEVELS]
        if min(map(len,self.groups))<opt['min_level']:
            raise ValueError('insufficient per-level count')
        self.cache = {}
        self.positions = []
        for group in self.groups:
            r = np.array([opt['q'],1-opt['q']])*(len(group)-1)
            j = np.floor(r).astype(int)
            self.positions.append((j,r-j,np.unique(np.r_[j,j+1])))

    def bounds(self,i):
        if i not in self.cache:
            limits = np.empty((4,2))
            for k,(group,(j,alpha,ks)) in enumerate(zip(self.groups,self.positions)):
                samples = self.y[group+i]
                samples.partition(ks)
                limits[k] = samples[j]+alpha*(samples[j+1]-samples[j])
            self.cache[i] = limits
        return self.cache[i]

    def eye(self,cal):
        d,a,b = cal
        s = self.s
        def quant(i):
            q = self.bounds(i)
            return q if a>0 else q[:,::-1]
        q = quant(d)
        heights = (q[1:,0]-q[:-1,1])*a
        out = {}
        def edge(side,k,threshold,center):
            prev = center
            for step in range(1,s+1):
                lim = quant(d+step*side)
                v = min(threshold-(lim[k,1]*a+b),lim[k+1,0]*a+b-threshold)
                if v<=0:
                    return step-1,(step-1+prev/(prev-v))/s,False
                prev = v
            return s,1.,True
        for k,threshold in enumerate(self.opt['thresholds']):
            level = k+1
            gap = min(threshold-(q[k,1]*a+b),q[k+1,0]*a+b-threshold)
            if gap<=0:
                left = right = width = 0.
                state = 'closed'
            else:
                il,left,ol = edge(-1,k,threshold,gap)
                ir,right,orr = edge(1,k,threshold,gap)
                width = min(1.,(il+ir+1)/s)
                state = 'window' if ol or orr else 'open'
            for name,val in [('eh',heights[k]),('raw_eh',heights[k]/abs(a)),('ew',width),
                             ('left',left),('right',right),('margin',min(left,right)),
                             ('ew_interp',left+right),('state',state)]:
                out[name+str(level)] = val
        for name in ['eh','raw_eh','ew','left','right','margin','ew_interp']:
            out[name] = min(out[name+str(i)] for i in (1,2,3))
        return out

    def measure(self,cal):
        d,a,b = cal
        z = self.y[self.idx+d]*a+b
        e = errors(self.bits,z)
        sq = (z-self.t)**2
        out = dict(delay=d,time_ui=d/self.s,phase_ui=(d%self.s)/self.s,integer_ui=d//self.s,
                   gain=a,bias=b,polarity=int(np.sign(a)),mse=float(sq.mean()),
                   bit_errors=int(e.sum()),bits=2*len(e),symbol_errors=int(np.count_nonzero(e)),symbols=len(e),
                   ber=e.mean()/2,ser=np.mean(e>0),**self.eye(cal))
        rad = self.opt['isi_extended']
        indices = d+np.arange(-rad,rad+1)*self.s
        cursor = np.zeros(len(indices))
        valid = (indices>=0)&(indices<len(self.pulse))
        cursor[valid] = self.pulse[indices[valid]]
        main = cursor[rad]
        out['cursor_valid'] = int(abs(main)>=1e-11)
        if not out['cursor_valid']:
            out.update(main=main,pre=None,post=None,isi=None,tail_isi=None,
                       norm_eh=None,norm_eh1=None,norm_eh2=None,norm_eh3=None)
            return out,z,sq
        power = (cursor/main)**2
        span = self.opt['isi_radius']
        pre,post = power[rad-span:rad].sum(),power[rad+1:rad+span+1].sum()
        out.update(main=main,pre=pre,post=post,isi=pre+post,
                   tail_isi=power[:rad-span].sum()+power[rad+span+1:].sum())
        for i in ['','1','2','3']:
            out['norm_eh'+i] = out['raw_eh'+i]/abs(main)
        return out,z,sq


def deltas(value,z,ref,target):
    err = dict(sample=relative(z,target))
    for name in ['time_ui','eh','ew','left','right','margin','ew_interp','isi','mse','ber','ser']:
        err['d_'+name] = value[name]-ref[name] if value[name]!=None and ref[name]!=None else None
    for name in ['eh','ew','left','right']:
        err['worst_'+name] = max(abs(value[name+str(i)]-ref[name+str(i)]) for i in (1,2,3))
    return err
