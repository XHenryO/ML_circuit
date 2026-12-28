"""Dimensionless Laplace variable (time measured in UI), SISO, zero state."""
import math
import numpy as np
from scipy import fft, signal, linalg
from numba import njit

RS = 56e9
RAD = 2*np.pi*1e9/RS


def polynomials(fc, eq):
    w = fc*RAD
    ch = ([w*w], [1., np.sqrt(2)*w, w*w])
    if eq == 'R':
        v = 40*RAD
        return ch, (np.array(ch[1])*(v/w)**2, [1., np.sqrt(2)*v, v*v])
    if not eq:
        return ch, ([1.],[1.])
    z,p,q = np.array(eq)*RAD
    return ch, ([p*q/z,p*q],[1.,p+q,p*q])


def product(ch, eq):
    return tuple(np.polymul(x,y) for x,y in zip(ch,eq))


def ac(tf,f):
    z = 2j*np.pi*np.asarray(f)/RS
    return np.polyval(tf[0],z)/np.polyval(tf[1],z)


def stack(ch, eq):
    a,b,c,d = signal.tf2ss(*ch)
    if len(eq[1])==1:
        return a,b,c*eq[0][0],d*eq[0][0]
    u,v,w,h = signal.tf2ss(*eq)
    return (np.block([[a,np.zeros((len(a),len(u)))],[v@c,u]]),
            np.vstack([b,v@d]),np.hstack([h@c,w]),h@d)


def discretize(ss,s,linear=False):
    a,b,c,d = ss
    n = len(a)
    if not np.any(c):
        return np.zeros((4,7)),float(d[0,0])
    if linear:
        # u(t)=u0 + (u1-u0)*t/dt, read y_k BEFORE integrating the interval.
        aug = np.zeros((n+2,n+2))
        aug[:n,:n] = a/s
        aug[:n,n] = b[:,0]/s
        aug[n,-1] = 1.
        e = linalg.expm(aug)
        a = e[:n,:n]
        right = e[:n,-1]
        left = e[:n,n]-right
    else:
        a,b,c,d,_ = signal.cont2discrete(ss,1/s,method='zoh')
        left,right = b[:,0],np.zeros(n)
    # Pad only for the compiled four-state arithmetic loop.
    p = np.zeros((4,7))
    p[:n,:n],p[:n,4],p[:n,5],p[:n,6] = a,left,right,c[0]
    return p,float(d[0,0])


@njit(cache=False)
def advance(x,p,d,initial):
    a,b,c,e = initial
    y = np.empty(len(x))
    for i in range(len(x)):
        u = x[i]
        v = x[i+1] if i+1<len(x) else 0.
        y[i] = a*p[0,6]+b*p[1,6]+c*p[2,6]+e*p[3,6]+d*u
        t0 = a*p[0,0]+b*p[0,1]+c*p[0,2]+e*p[0,3]+u*p[0,4]+v*p[0,5]
        t1 = a*p[1,0]+b*p[1,1]+c*p[1,2]+e*p[1,3]+u*p[1,4]+v*p[1,5]
        t2 = a*p[2,0]+b*p[2,1]+c*p[2,2]+e*p[2,3]+u*p[2,4]+v*p[2,5]
        t3 = a*p[3,0]+b*p[3,1]+c*p[3,2]+e*p[3,3]+u*p[3,4]+v*p[3,5]
        a,b,c,e = t0,t1,t2,t3
    return y,np.array([a,b,c,e])


def propagate(x,system,block=None):
    p,d = system
    state = np.zeros(4)
    if not block:
        return advance(x,p,d,state)[0]
    # The look-ahead term is injected once at the boundary for FOH.
    y = np.empty(len(x))
    for i in range(0,len(x),block):
        y[i:i+block],state = advance(x[i:i+block],p,d,state)
        if i+block<len(x):
            state += p[:,5]*x[i+block]
    return y


def discrete_ac(system,f,s):
    p,d = system
    z = np.exp(2j*np.pi*f/(s*RS))
    mat = z[:,None,None]*np.eye(4)-p[:,:4]
    rhs = p[:,4]+z[:,None]*p[:,5]
    return np.linalg.solve(mat,rhs[:,:,None])[:,:,0]@p[:,6]+d


def m4_kernel(tf,s,span):
    # Bilateral complex frequency model as a rational function, inverted by residues.
    r,p,k = signal.residue(tf[0],np.polymul(tf[1],[1.,0.]),tol=1e-6)
    if len(k):
        raise ValueError('improper system')
    t = np.arange(span*s+1)/s
    response = np.zeros_like(t,dtype=complex)
    order = 0
    for i,pole in enumerate(p):
        order = order+1 if i and pole==p[i-1] else 0
        response += r[i]*np.exp(t*pole)*t**order/math.factorial(order)
    response[0] = tf[0][0]/tf[1][0] if len(tf[0])==len(tf[1]) else 0.
    return np.diff(response.real,prepend=0.)


def linear_fft(x,h,pad=0):
    length = fft.next_fast_len(len(x)+len(h)-1+pad,real=True)
    xf = fft.rfft(x,length)
    xf *= fft.rfft(h,length)
    return fft.irfft(xf,length,overwrite_x=True)[:len(x)].copy()


class PathModel:
    def __init__(self,fc,eq,s,method,span=64):
        self.ch,self.eq = polynomials(fc,eq)
        self.method,self.s = method,s
        if method in ('M1','M2'):
            self.first = discretize(signal.tf2ss(*self.ch),s)
            self.second = discretize(signal.tf2ss(*self.eq),s,method=='M2')
        elif method=='M3':
            self.joint = discretize(stack(self.ch,self.eq),s)
        elif method=='M4':
            self.kernel = m4_kernel(product(self.ch,self.eq),s,span)
        else:
            raise ValueError(method)

    def apply(self,x):
        if self.method=='M4':
            return linear_fft(x,self.kernel)
        if self.method=='M3':
            return propagate(x,self.joint)
        return propagate(propagate(x,self.first),self.second)

    def frequency(self,f):
        if np.max(f)>self.s*RS/2:
            raise ValueError('out of band')
        if self.method=='M4':
            return signal.freqz(self.kernel,worN=f,fs=self.s*RS)[1]
        if self.method=='M3':
            return discrete_ac(self.joint,f,self.s)
        return discrete_ac(self.first,f,self.s)*discrete_ac(self.second,f,self.s)


def butter_step(fc,t):
    u = fc*RAD*np.maximum(t,0)/np.sqrt(2)
    return 1-np.exp(-u)*(np.cos(u)+np.sin(u))


def exact_step(fc,eq,t):
    """Independent step, hand-constructed simple poles and residues at the poles of H/s."""
    if eq=='R' or not eq:
        return butter_step(40 if eq=='R' else fc,t)
    w = fc*RAD
    z,p,q = np.array(eq)*RAD
    if abs(p-q)<1e-7:
        # A repeated pole needs a polynomial times an exponential.
        a,b,c,d = stack(*polynomials(fc,eq))
        steady = linalg.solve(-a,b)
        vals = [float((c@(steady-linalg.expm(a*max(0.,v))@steady)+d).item()) for v in t]
        return np.array(vals)
    roots = [w*(-1+1j)/np.sqrt(2),w*(-1-1j)/np.sqrt(2),-p,-q]
    v = np.maximum(t,0.)
    out = np.ones(len(v),dtype=np.complex128)
    for i,r in enumerate(roots):
        residue = w*w*p*q*(1+r/z)/(r*np.prod([r-x for j,x in enumerate(roots) if j!=i]))
        out += residue*np.exp(r*v)
    out[t<=0.] = 0.
    return out.real


def exact_pulse(fc,eq,s,span):
    t = np.arange(span*s)/s
    return exact_step(fc,eq,t)-exact_step(fc,eq,t-1)


def analytic(symbols,pulse,s):
    """Direct UI convolution, using no FFT or sampled state recursion."""
    span = len(pulse)//s
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(symbols,(span-1,0)),span)
    matrix = np.ascontiguousarray(windows[:,::-1])
    return (matrix @ pulse.reshape(span,s)).ravel()


def impulse_response(path,span=64):
    v = np.zeros(span*path.s)
    v[:path.s] = 1.
    return path.apply(v)


def rms(x):
    return float(np.sqrt(np.mean(np.abs(x)**2)))


def relative(x,y):
    denom = rms(y)
    if denom<1e-11:
        raise ValueError('reference RMS too small')
    return rms(x-y)/denom
