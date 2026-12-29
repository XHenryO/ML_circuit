from .common import *
from ..e1b04a.model import coefficients,powers,torch_state,RS,FC,tx,torch
a_model=a
def branch(z,d,seed,s=8):
    # Exact ZOH for a whole UI and a fraction, neither step is quantified in samples.
    x=torch.as_tensor(LO)*torch.exp(z*torch.as_tensor(SPAN))
    n,b,_=coefficients(T,x[None])
    def scale(v):return v*v.new_tensor([RS**j for j in range(v.shape[1])])
    a,b,c,_=torch_state(scale(n),scale(b))
    w=2*np.pi*FC/56
    top=a.new_tensor([[-w*np.sqrt(2),-w*w],[1.,0.]])
    A=torch.cat([torch.cat([top,a.new_zeros(2,4)],1),torch.cat([b[0]@a.new_tensor([[0.,w*w]]),a[0]],1)])
    B=a.new_zeros(6,1)
    B[0,0]=1.
    M=torch.cat([torch.cat([A,B],1),a.new_zeros(1,7)])
    j,k=divmod(int(d),s)
    R=torch.cat([a.new_zeros(1,2),c[0],a.new_zeros(1,1)],1)@torch.matrix_exp(M*(k/s))
    e=torch.matrix_exp(M)
    F=e[:6,:6]
    u=torch.as_tensor(tx(seed))
    N=len(u)
    v=torch.linalg.solve(torch.eye(6,dtype=z.dtype)-torch.linalg.matrix_power(F,N),e[:6,6:])
    for p in powers(F,N):
        v=torch.cat([v,p@v],1)
    impulse=torch.cat([v[:,N-1:N],v[:,:N-1]],1)
    states=torch.fft.irfft(torch.fft.rfft(impulse)*torch.fft.rfft(u),n=N)
    return (R@torch.cat([states,u[None]]))[0,80+j:80+len(a_model.target(seed))+j]

def windows(raw):
    assert raw.shape==(5120*8,)
    return np.lib.stride_tricks.sliding_window_view(raw[640:],73)[::8][:4096].T.copy()

def choose(raw,seed=CAL):
    must(seed==CAL,'40401 only')
    x=a.target(CAL)
    Y=windows(raw)
    energy=np.einsum('ij,ij->i',Y,Y)
    safe=np.isfinite(energy)&(energy>H['numeric_floor'])
    g=np.divide(Y@x,energy,out=np.full(73,np.nan),where=safe)
    cost=np.mean((Y*g[:,None]-x)**2,axis=1)
    valid=(g<0)&np.isfinite(cost)&safe
    order=np.argsort(np.where(valid,cost,np.inf),kind='stable')
    must(valid.sum()>=2,'invalid calibration')
    d,e=map(int,order[:2])
    return dict(d=d,time=d/8,integer=d//8,phase=d%8/8,gain=g[d],bias=0.,gain_abs=-g[d],
        gain_db=20*np.log10(-g[d]),large_gain=-g[d]>=H['risk_gain'],cal_mse=cost[d],
        runner_up=e,second_time=e/8,second_gain=g[e],second_mse=cost[e],gap=cost[e]-cost[d],
        wrong_sign=int((g>=0).sum()),bad_energy=int((energy<=H['numeric_floor']).sum()),
        invalid=int(73-valid.sum()),nonfinite=int((~np.isfinite(energy)|(safe&~np.isfinite(cost))).sum()))

def verify_ls(raw,rec):
    rows=[]
    x=a.target(CAL)
    for d in range(73):
        y=raw[640+d:33408+d:8]
        g=np.linalg.lstsq(y[:,None],x,rcond=None)[0][0]
        if g<0 and y@y>H['numeric_floor']:rows.append((np.mean((g*y-x)**2),d,g))
    (loss,d,g),(_,second,sg)=sorted(rows)[:2]
    assert (d,second,73-len(rows))==(rec['d'],rec['runner_up'],rec['invalid'])
    diff=max(abs(g-rec['gain']),abs(loss-rec['cal_mse']),abs(sg-rec['second_gain']))
    assert diff<1e-9 and rec['bias']==0 and g<0
    return diff

def evaluate(x):
    cal=a.trace(x,CAL)
    rec=choose(cal)
    y=a.sampled(a.trace(x,GRAD),(rec['d'],))
    v=rec['gain']*y
    return dict(rec,train_mse=np.mean((v-a.target(GRAD))**2),sample_rms=np.mean(y*y)**.5,
                corrected_rms=np.mean(v*v)**.5,sample_ptp=np.ptp(y))

def derivative(x,rec):
    z=torch.tensor(norm(x),requires_grad=True)
    d=rec['d']
    u=branch(z,d,CAL)
    y=branch(z,d,GRAD)
    gain=(u@torch.as_tensor(a.target(CAL)))/(u@u)
    loss=((gain*y-torch.as_tensor(a.target(GRAD)))**2).mean()
    part=torch.autograd.grad(loss,gain,retain_graph=True)[0]
    indirect=torch.autograd.grad(gain,z,grad_outputs=part,retain_graph=True)[0].numpy()
    g=torch.autograd.grad(loss,z)[0].numpy()
    errors=dict(cal_forward=max(abs(u.detach().numpy()-a.trace(x,CAL)[640+d:33408+d:8])),
                opt_forward=max(abs(y.detach().numpy()-a.sampled(a.trace(x,GRAD),(d,)))),
                gain_forward=abs(gain.item()-rec['gain']),loss_forward=abs(loss.item()-rec['train_mse']))
    assert max(errors.values())<H['forward'] and np.isfinite(g).all() and np.linalg.norm(g)<1e6
    return g,dict(errors,forward_diff=max(errors.values()),gain_path_norm=np.linalg.norm(indirect))

def differences(x,g,d):
    z=norm(x)
    def value(u):
        p=inverse(u)
        assert legal(p,False) or np.all((u>=-1e-13)&(u<=1+1e-13))
        y=a.trace(p,CAL)
        v=y[640+d:33408+d:8]
        gain=(v@a.target(CAL))/(v@v)
        return a.objective(p,(d,gain,0.)),choose(y)['d']
    base,_=value(z)
    for k,unit,ad,t in zip(ORDER,np.eye(7),g,z):
        rows=[]
        for h in H['fd']:
            side=1 if t<h else -1 if t>1-h else 0
            u,i=value(z+(side or 1)*h*unit)
            v,j=value(z+(2*side or -1)*h*unit)
            fd=side*(-3*base+4*u-v)/(2*h) if side else (u-v)/(2*h)
            rows.append(dict(parameter=k,h=h,side=side,ad=ad,fd=fd,absolute=abs(ad-fd),
                relative=abs(ad-fd)/max(1e-12,abs(fd),abs(ad)),branch_change=i!=d or j!=d,
                active=d,first=i,second=j,quantized=False))
        ext=(100*rows[-1]['fd']-rows[-2]['fd'])/99
        err=abs(ext-ad)
        rel=err/max(abs(ext),abs(ad),1e-12)
        for row in rows:
            yield dict(row,richardson=ext,rich_abs=err,rich_rel=rel,passed=err<=H['abs_grad'] or rel<=H['rel_grad'])

