"""Independent float64 SD-CTLE forward model. Inputs in SI."""
import torch as T
import json
from pathlib import Path
ORDER=('w_finger_m','l_m','rl_ohm','rs_ohm','cs_f','ibias_a')
def basis(x,kind):
    w,l,r,rs,cs,i=x.unbind(-1)
    j=(i/.0005/(w/1e-6)).log()
    t=(l/80e-9).log()
    h=i*r/.3
    u=T.ones_like(j)
    gm=[u,j,t,j*t,j*j,t*t,h,h*t]
    gd=[u,j,t,t*t,h,h*t]
    gs=[u,t,j]
    gb=[u,t,h]
    db=[u,t,j]
    if kind in ['C2','C3','C4','C5','C6','C7','C8']:
        # Smooth loss of headroom, onset shifts with current density and L.
        k=T.nn.functional.softplus((i*r-.66-.042*j+.045*t)/.052)
        gm += [j**3,t**3,j*j*t,j*t*t,h*j,h*h,k,k*t,k*j]
        gd += [j*t,j*j,t**3,h*j,h*h,k,k*t,k*j]
        gs += [j*t,t*t]
        gb += [k,j]
        db += [j*t]
    if kind=='C7':
        # sharper transition near loss of drain voltage, higher-order gm/Id curvature
        b=T.nn.functional.softplus((i*r-.74-.06*j+.04*t)/.027)
        gm += [j**4,t**4,j*j*t*t,k*t*t,b,b*j,b*t]
        gd += [k*t*t,b,b*j,b*t]
        gs += [j*j,h]
        gb += [j*t,t*t]
    if kind=='C8':
        # Width-edge term, smooth short-channel turnover, no second headroom hinge
        edge=1e-6/w
        short=T.sigmoid((47e-9-l)/5e-9)
        gm += [j**4,t**4,j*j*t*t,edge,edge*j,short,short*j,t**5]
        gd += [short,short*j,edge]
        gs += [j*j,h,edge]
        gb += [j*t,t*t,edge]
    return [T.stack(v,-1) for v in ([gm] if kind=='C0' else [gm,gd,gs,gb,db])]
def scales(x):
    w=x[:,0]*1e6*1e-15
    return T.stack([x[:,5],x[:,5],w,w,w],1)
def devices(x,p,kind):
    b=basis(x,kind)
    sizes=[a.shape[1] for a in b]
    n=sum(sizes)
    parts=p[...,:n].split(sizes,-1)
    v=[(a*q).sum(-1).exp() for a,q in zip(b,parts)]
    z=T.zeros_like(x[:,0])
    g,d,a,b,c=(scales(x)*T.stack(v+[z]*(5-len(v)),1)).unbind(-1)
    delta=extra=z
    if kind in ['C3']:
        delta=a*p[...,n]
        extra=x[:,0]*1e-9*p[...,n+1].exp()
    ground=transfer=z
    if kind in ['C4','C5','C6','C7','C8']:
        ground=x[:,0]*1e-9*p[...,n].exp()
    if kind in ['C5','C6','C7','C8']:
        transfer=a*T.sigmoid(p[...,n+1])
        extra=x[:,0]*1e-9*p[...,n+2].exp()
    return g,d,a,b,c,delta,extra,ground,transfer
def poly(x,g,d,a,b,c,delta=0.,extra=0.,ground=0.,transfer=0.):
    # N and D in ascending powers of s
    G=1/x[:,2]
    U=2/x[:,3]
    V=2*x[:,4]+ground
    L=40e-15+b+extra
    P=U+d+g
    Q=V+c+a-transfer
    return T.stack([-g*U,-g*V+a*d+b*P+(delta+transfer)*U,a*c+b*Q+delta*a+transfer*V,
                 G*P+d*U,G*Q+L*P+d*(V+a)+c*U,L*Q+c*(V+a)],1)
def response(z,f):
    w=f*(2*T.pi)
    n,m,p,d,e,q=z.split(1,1)
    return 10*T.log10(((n-p*w*w)**2+(m*w)**2)/((d-q*w*w)**2+(e*w)**2))
def evaluate(x,f,p,kind):
    y=response(poly(x,*devices(x,p,kind)),f)
    if kind in ['C6','C7','C8']: y=y-10*T.log10(1+(2*T.pi*f*tau(x,p)[:,None])**2)
    return y
def tau(x,p):
    return 1e-12*(p[...,-3]+p[...,-2]*(x[:,0]/1e-6).log()+p[...,-1]*(x[:,1]/80e-9).log()).exp()
def forward(x,f_Hz,model=None):
    cfg=json.loads(Path(__file__).with_name('coefficients.json').read_text('utf8'))
    kind=model or cfg['selected']
    x=T.as_tensor(x,dtype=T.float64)
    if x.ndim==1:x=x[None,:]
    f=T.as_tensor(f_Hz,dtype=T.float64,device=x.device).reshape(-1)
    if x.ndim!=2 or x.shape[1]!=6 or not T.isfinite(x).all() or (x<=0).any():raise ValueError('expected positive SI [B,6]')
    if not T.isfinite(f).all() or (f<1e5).any() or (f>1e11).any():raise ValueError('100 kHz to 100 GHz')
    p=T.tensor(cfg['theta'][kind],device=x.device,dtype=x.dtype)
    return evaluate(x,f,p,kind)
if __name__=='__main__':
    print(forward([1.5e-6,60e-9,180,800,70e-15,.0008],[1e5,10e9,40e9,100e9]))




