"""M3 continuous plant. Generic biquads, no circuit coefficients in this branch."""
from .common import *
from ..e1b06c01.plant import Plant,periodic_state,system,rows,X,Y
from ..e1b06c01.autodiff import Graph,var,grad,real,npv,implicit,torch_state
from ..physical.base import state,response,periodic
from numpy.polynomial import Polynomial as Poly

K=Q['free']
KEYS=['b1','b2','b3','f1_GHz','f2_GHz','zeta1','zeta2']
def initial():
    q=K['initial']
    return np.r_[q[0]/2,q[1]/2,q[2],np.log(q[3:])]
def phi(z):return np.r_[2*z[:2],z[2],np.exp(z[3:])]
def plant_tf(z):
    b,c,d,f,g,v,w=phi(z)
    def pair(x,y):
        a=56/(2*np.pi*x)
        return [1,2*y*a,a*a]
    return -np.array([d/np.pi**3,c/np.pi**2,b/np.pi,1.]),np.convolve(pair(f,v),pair(g,w))[::-1]

def peak_check(tf):
    def mag(v):
        # |p(j sqrt(x))|^2, variable x=(2π f/Rs)^2
        k=np.arange(len(v))
        even=Poly((v[::-1]*1j**k).real[::2]);odd=Poly((v[::-1]*1j**k).imag[1::2])
        return even*even+Poly([0,1])*odd*odd
    n,d=map(mag,tf)
    roots=(n.deriv()*d-d.deriv()*n).roots()
    valid=roots.real[(abs(roots.imag)<1e-7)&(roots.real>0)&(roots.real<(8*np.pi)**2)]
    points=np.r_[0,np.sqrt(valid)*56e9/(2*np.pi),224e9]
    f=np.linspace(0,224e9,K['peak_points'])
    gain=lambda x:20*np.log10(abs(a.ac(tf,x)))
    db=gain(points);i=np.argmax(db)
    dense=gain(f)
    assert db[i]>=dense.max()-1e-8
    return dict(peak_db=db[i],peak_hz=points[i],dense_db=dense.max(),above100_db=dense[f>=100e9].max(),
        gain28_db=gain(np.array([28e9]))[0],gain100_db=gain(np.array([100e9]))[0],gain224_db=dense[-1])
class Free(Plant):
    def __init__(self,z,branch=None):
        self.x=z;self.T=K['temperature'];self.amp=sigmas('20')
        self.tf=plant_tf(z)
        if not np.isfinite(z).all() or abs(phi(z)[:3]).max()>K['max_coefficient']:raise ValueError('coefficient anomaly')
        self.pole=max(np.roots(self.tf[1]).real)*56e9
        if not self.pole<0:raise ValueError('unstable')
        self.ss=system(self.tf,20)
        self.M=np.zeros((7,7));self.M[:6]=np.hstack(self.ss[:2])
        self.R=np.hstack(self.ss[2:])[0]
        self.state=periodic_state(self.ss,a.tx(CAL))
        self.rec=choose((self.state@rows(self.ss,8).T).ravel())
        self.d=self.rec['d'] if branch is None else branch
        q=self.data(self.d/8);self.g=(q@X)/(q@q)
        if not -H['risk_gain']<self.g<0:raise ValueError('gain')
        self.times={}

class FreeGraph(Graph):
    def __init__(self,p):
        self.p=p;self.z=z=var(p.x)
        b,c,d=z[0]*2,z[1]*2,z[2]
        f,g,v,w=z[3:].exp().unbind()
        x=56/(2*np.pi*f);y=56/(2*np.pi*g)
        self.n=-torch.stack([z.new_tensor(1.),b/np.pi,c/np.pi**2,d/np.pi**3])[None]
        self.d=torch.stack([z.new_tensor(1.),2*(v*x+w*y),x*x+y*y+4*v*w*x*y,
                            2*x*y*(v*y+w*x),x*x*y*y])[None]
        A,b,c,_=torch_state(self.n,self.d)
        w=2*np.pi*20/56
        M=A.new_zeros(7,7)
        M[:2,:2]=A.new_tensor([[-np.sqrt(2)*w,-w*w],[1.,0.]])
        M[2:6,:2]=b[0]@A.new_tensor([[0.,w*w]])
        M[2:6,2:6]=A[0];M[0,6]=1.
        self.M=M;self.R=torch.cat([z.new_zeros(2),c.flatten(),z.new_zeros(1)])
        self.E=torch.matrix_exp(M);self.states={}
        self.g=self.gain(self.read(p.d/8))
        self.power=(self.h(noise06.F).abs().square()*torch.as_tensor(noise06.band('P1')[2])).sum()*p.amp**2
        assert abs(real(self.g)-p.g)<1e-9 and abs(real(self.power)-p.power)<1e-10

def gradient(p):
    t=var(p.tau);g=FreeGraph(p)
    f=g.vote(t);loss=g.loss(t,g.g)
    assert abs(real(f))<1e-8 and abs(real(loss)-p.L(p.tau))<TH['forward']
    dt,sl=implicit(f,t,g.z)
    partial,lt=torch.autograd.grad(loss,[g.z,t],retain_graph=True)
    v=npv(partial)+real(lt)*dt
    np.testing.assert_allclose(v,npv(grad(loss-(f-f.detach())*real(lt)/sl,g.z)),rtol=1e-10,atol=1e-10)
    if not np.isfinite(v).all() or np.linalg.norm(v)>C['norm_limit']:raise ValueError('gradient anomaly')
    return np.array([v,dt,npv(grad(g.g,g.z))]),dict(root_slope=sl,loss_tau=real(lt),
        **vrow('partial_',npv(partial),KEYS),**vrow('timing_',real(lt)*dt,KEYS))

def snapshot(p):
    pk=peak_check(p.tf)
    t=p.tau
    if not np.isfinite(t):raise ValueError('no stable root')
    if p.sel['risk']:raise ValueError(p.sel['risk'])
    n=p.g**2*p.power
    nd=abs(noise06.transfer('P1',p.tf))**2*noise06.band('P1')[2]*PN*p.g**2
    return dict(**vrow('',phi(p.x),KEYS),**vrow('z_',p.x,KEYS),**pk,**poles(p.tf),loss=p.L(t),
        noise=n,raw_noise=p.power,clean=p.L(t)-n,noise_above100=nd[noise06.F>=100e9].sum(),
        gain=p.g,d=p.d,gap=p.rec['gap'],ag=p.ag[0],**p.sel)

def check_free(p,it):
    tf=p.tf;u=1j*FREQ/20e9
    graph=FreeGraph(p)
    h=a.ac(tf,FREQ)
    D=lambda x:1+np.sqrt(2)*x+x*x
    err0=max(abs(h+D(u)/(D(u/2)*D(u/4)))) if not it else None
    if not it:assert err0<1e-12
    err1=max(abs(h-response(state(tf),FREQ)))
    err2=max(abs(h/D(u)-response(p.ss,FREQ)))
    wave=p.data(p.tau,True)
    err3=max(abs(npv(graph.read(p.tau,GRAD))-wave))
    err4=abs(np.sum(abs(a.ac(tf,noise06.F))**2*np.load(SHARED/'p1_noise_weights.npy'))*PN-p.power)
    assert max(err1,err2,err3,err4)<TH['forward']
    mc=[]
    for w in shared().stream(GRAD)[2]:
        nf=noise06.shape(w,'P1')*noise06.transfer('P1',tf)
        mc.append(np.mean(noise06.propagate(nf,np.ones_like(nf))**2)*PN)
    out=[];deltas=[]
    dg,_=gradient(p)
    for h0 in C['fd']:
        values=[];change=[]
        for k,e in enumerate(np.eye(7)):
            v=[];flag=False
            for sign in [1,-1]:
                b=Free(p.x+e*h0*sign,p.d)
                t=b.root(p.tau)
                flag|=b.rec['d']!=p.d
                assert abs(t-p.tau)<C['branch_ui'] and np.isfinite(t)
                v.append(np.array([b.L(t),t,b.g]))
            values.append((v[0]-v[1])/(2*h0));change.append(flag)
        deltas.append((h0,np.array(values).T,change))
    h1,a1,_=deltas[-2];h2,a2,_=deltas[-1]
    deltas.append((0,(a2*h1*h1-a1*h2*h2)/(h1*h1-h2*h2),change))
    for h0,fd,change in deltas:
        for name,ad,diff in zip(['loss','tau','gain'],dg,fd):
            err,rel,co,passed=errors(ad,diff)
            for j,k in enumerate(KEYS):
                out.append(dict(iteration=it,quantity=name,h=h0,parameter=k,analytic=ad[j],fd=diff[j],absolute=err[j],
                    relative=rel[j],cosine=co,passed=passed[j],r0_switch=change[j],fixed_d=p.d))
    return out,dict(iteration=it,init_error=err0,state_error=err1,cascade_error=err2,wave_error=err3,
        noise_error=err4,noise_mc=np.mean(mc),noise_expected=p.power)


def run(r,d,k):
    p=Free(initial())
    curr=snapshot(p)
    checks=[];forward=[];trials=[];states=[]
    def gate(it):
        rows,item=check_free(p,it);checks.extend(rows);forward.append(item)
        dump(d,'free_equalizer_gradient_check',checks)
        dump(d,'forward_validation',forward)
        final=pd.DataFrame(rows).query('h==0')
        print('FD',it,final.absolute.max(),final.cosine.min(),flush=True)
        assert final.passed.all()
    gate(0)
    assert curr['peak_db']<=20
    states.append(dict(iteration=0,**curr,accepted=False,reason='initial',attempts=0,step=0))
    start=tick();training=0.;validated=False
    for it in range(1,21):
        t=tick();prev=p;before=curr
        g,diag=gradient(p);v=g[0];gn=np.linalg.norm(v)
        accepted=False;count=0;step=0.;reason='small_gradient'
        if gn>=C['small']:
            for j in range(K['halvings']+1):
                count+=1;alpha=K['alpha']/(2**j)
                z=p.x-alpha*v/gn
                z[3:]=np.clip(z[3:],np.log([5,5,.4,.4]),np.log([100,100,2,2]))
                info=dict(iteration=it,trial=j+1,step=alpha,dot=(z-p.x)@v,**vrow('z_',z,KEYS))
                try:
                    q=Free(z);rec=snapshot(q)
                    info.update(rec)
                    info.update(branch_switch=q.d!=p.d,jump=abs(q.tau-p.tau)>C['branch_ui'])
                    reason=('peak' if rec['peak_db']>20 else 'non_descent' if info['dot']>=0 else
                        'nonfinite' if not np.isfinite(rec['loss']) else 'no_decrease' if before['loss']-rec['loss']<=max(1e-12,1e-10*before['loss']) else 'accepted')
                except (ValueError,FloatingPointError) as exc:reason=str(exc)
                trials.append(dict(**info,reason=reason))
                if reason=='accepted':
                    p=q;curr=rec;accepted=True;step=alpha;break
        elapsed=tick()-t;training+=elapsed
        states.append(dict(iteration=it,**curr,**diag,accepted=accepted,step=step,reason=reason,
                 attempts=count,branch_switch=p.d!=prev.d,jump=abs(p.tau-prev.tau)>C['branch_ui'],elapsed_s=elapsed,
                 incoming_norm=gn,**vrow('grad_',v,KEYS)))
        dump(d,'free_equalizer_trajectory',states);dump(d,'free_trials',trials)
        if not validated and accepted:
            gate(it);validated=True
        if it%5==0:print('Free',it,curr['loss'],curr['tau'],reason,flush=True)
    assert validated
    write(d/'runtime.json',dict(stage='free',slot=0,steps=20,accepted=sum(x['accepted'] for x in states),trials=len(trials),
          forward=1+20+len(trials),backward=20,root_searches=1+len(trials),alignments=0,optimization_s=training))

