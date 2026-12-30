"""Second stage reads only a fixed target, fixed input powers and initial SI."""
from .common import *
class Objective:
    def __init__(self,f,w,target):
        assert np.all(w>=0) and abs(w.sum()-1)<1e-12
        self.f=f;self.w=w;self.target=target
        self.energy=w@abs(target)**2
        self.a=2j*np.pi*f/56e9
        self.grid=np.linspace(-.5,.5,Q['fit']['delay_grid'])
        self.basis=np.exp(self.grid[:,None]*self.a)
        self.count=0
    def align(self,h):
        self.count+=1
        denom=self.w@abs(h)**2
        if not np.isfinite(denom) or denom<=1e-24:raise ValueError('energy')
        cross=self.w*h*self.target.conj()
        y=(self.basis@cross).real
        ids=np.flatnonzero((y[1:-1]>=y[:-2])&(y[1:-1]>y[2:]))+1
        def slope(t):return ((self.a*cross)@np.exp(t*self.a)).real
        cand=[-.5,.5]
        for i in np.unique(np.r_[0,ids,len(y)-1]):
            lo=self.grid[max(0,i-1)];hi=self.grid[min(i+1,len(y)-1)]
            if slope(lo)>0>slope(hi):
                cand.append(optimize.brentq(slope,lo,hi,xtol=1e-14))
        results=[]
        for dt in sorted(set(cand)):
            hv=h*np.exp(self.a*dt)
            g=(self.w@(hv.conj()*self.target)).real/denom
            if g>0:results.append((self.w@abs(g*hv-self.target)**2/self.energy,dt,g))
        if not results:raise ValueError('no positive alpha')
        loss,t,g=min(results)
        peaks=[a for a in results if abs(a[1])<.5 or (a[1]==-.5 and slope(-.5)<=0) or (a[1]==.5 and slope(.5)>=0)]
        tied=sum(abs(l-loss)<1e-12 and abs(dt-t)>1e-8 for l,dt,_ in peaks)
        return dict(fit_loss=loss,weighted_nrmse=np.sqrt(loss),delta_ui=t,delta_ps=t*UI,alpha_fit=g,
               delay_boundary=abs(t)==.5,local_maxima=len(peaks),multiple=len(peaks)>1,ambiguous=tied>0,nonpositive_grid=int((y<=0).sum()))
    def score(self,x):
        h=a.ac(a.pair(x),self.f)
        return self.align(h)
    def derivative(self,x,fit):
        if fit['ambiguous']:raise ValueError('nonunique alignment')
        z=torch.tensor(norm(x),requires_grad=True)
        h=physical(z)
        loss=(torch.as_tensor(self.w)*(fit['alpha_fit']*h*torch.exp(torch.as_tensor(self.a)*fit['delta_ui'])-torch.as_tensor(self.target)).abs().square()).sum()/self.energy
        assert abs(loss.item()-fit['fit_loss'])<1e-12
        return torch.autograd.grad(loss,z)[0].numpy()
    def detail(self,h,fit):
        aligned=h*fit['alpha_fit']*np.exp(self.a*fit['delta_ui'])
        t=self.target
        out={}
        for label,z in [('raw',h),('aligned',aligned)]:
            err=np.angle(z/t)
            gd=-np.gradient(np.unwrap(err),self.f)*1e12/(2*np.pi)
            out.update({label+'_nrmse':np.linalg.norm(z-t)/np.linalg.norm(t),
                label+'_mag_rmse_db':np.mean((20*np.log10(abs(z/t)))**2)**.5,
                label+'_phase_rmse_deg':np.mean(np.degrees(err)**2)**.5,label+'_gd_rmse_ps':np.mean(gd**2)**.5})
        for l,lo,hi in [('low',0,20),('mid',20,40),('high',40,80),('tail',80,101)]:
            idx=(self.f>=lo*1e9)&(self.f<hi*1e9)
            out[l+'_share']=self.w[idx]@abs(aligned[idx]-t[idx])**2/self.energy
        return dict(**out,**spectrum_stats(h),gain100_db=20*np.log10(abs(h[-1])),
          rolloff_db=20*np.log10(abs(h[-1])/max(abs(h))),response_hash=digest(h)),aligned

def load_target(r):
    d=r/'02_target';verify(d)
    t=get(d,'target_frequency_response');w=get(d,'frequency_weights')
    assert np.array_equal(t.frequency_hz,FREQ) and np.array_equal(w.frequency_hz,FREQ)
    target=t.H_real.values+1j*t.H_imag.values
    assert digest(target)==read(d/'free_equalizer_final.json')['H_sha256']
    return Objective(FREQ,w.weight.values,target)

def gate(o,x,slot,it):
    fit=o.score(x);ad=o.derivative(x,fit);z=norm(x)
    diff=[];rows=[]
    for h in C['fd']:
        fd=[];changes=[]
        for j,e in enumerate(np.eye(7)):
            side=1 if z[j]<h else -1 if z[j]>1-h else 0
            u,v=[o.score(inverse(z+h*m*e)) for m in (side or 1,2*side or -1)]
            a1,b1=u['fit_loss'],v['fit_loss']
            fd.append((side*(-3*fit['fit_loss']+4*a1-b1) if side else a1-b1)/(2*h))
            changes.append(max(abs(y['delta_ui']-fit['delta_ui']) for y in (u,v)))
        diff.append((h,np.array(fd),changes))
    h1,u,_=diff[-2];h2,v,shift=diff[-1]
    diff.append((0,(v*h1**2-u*h2**2)/(h1*h1-h2*h2),shift))
    for h,fd,shift in diff:
        err,rel,co,passed=errors(ad,fd)
        for j,k in enumerate(ORDER):
            rows.append(dict(slot=slot,iteration=it,h=h,parameter=k,analytic=ad[j],fd=fd[j],absolute=err[j],relative=rel[j],
                  cosine=co,passed=passed[j],max_shift=shift[j],boundary=fit['delay_boundary'],ambiguous=fit['ambiguous']))
    return rows

def train(o,d,slot):
    x=params(startpoints().loc[slot])
    rows=[];trials=[];responses=[]
    t=tick();prev=x.copy();back=0;stuck=0
    for it in range(51):
        start=tick();moves=[];g=np.zeros(7);old=x.copy()
        if it:
            g=o.derivative(x,fit);back+=1
            extra=[]
            def obj(q):
                pole=max(np.roots(a.pair(q)[1]).real)*56e9
                try:
                    p=o.score(q);extra.append(p)
                    return p['fit_loss'] if not p['ambiguous'] else np.nan,pole
                except ValueError as err:
                    extra.append(dict(error=str(err)));return np.nan,pole
            x,moves=search(x,g,fit['fit_loss'],it,obj)
            for move,ev in zip(moves,extra,strict=True):trials.append(dict(iteration=it,**move,**ev))
        fit=o.score(x)
        tf=a.pair(x);h=a.ac(tf,FREQ)
        detail,aligned=o.detail(h,fit)
        assert legal(x) and poles(tf)['max_pole_rad_s']<0
        ok=bool(moves and moves[-1]['accepted'])
        assert ok==(not np.array_equal(old,x))
        if it:assert (fit['fit_loss']<rows[-1]['fit_loss'])==ok
        stuck=0 if ok or not it else stuck+1
        hit=boundary(x)
        state=dict(slot=slot,iteration=it,parameter_hash=param_hash(x),target_hash=digest(o.target),**vec(x),
            **vrow('z_',norm(x)),**vrow('incoming_grad_',g),**vrow('move_',x-old),grad_norm=np.linalg.norm(g),
            **poles(tf),**fit,**detail,accepted=ok,attempts=len(moves),backtracks=max(0,len(moves)-1),
            reason=moves[-1]['reason'] if moves else 'initial' if not it else 'small_gradient',consecutive_rejections=stuck,
            step=moves[-1]['alpha'] if ok else 0.,step_norm=np.linalg.norm(norm(x)-norm(old)),
            edges='|'.join(k+'='+v for k,v in zip(ORDER,hit) if v!='inside'),boundary=any(hit!='inside'),
            projected=any(bool(x0['projection']) for x0 in moves),wl_static=it>0 and np.array_equal(x[:2],old[:2]),
            forwards=o.count+back,backwards=back,alignments=o.count,seconds=tick()-start)
        rows.append(state)
        if it in [0,1,5,10,20,45,50]:
            responses.append(acdata(FREQ,h).assign(slot=slot,iteration=it,aligned_real=aligned.real,aligned_imag=aligned.imag))
        if it%10==0:dump(d,'trajectory',rows)
    elapsed=tick()-t
    dump(d,'trials',trials);dump(d,'frequency',pd.concat(responses))
    write(d/'runtime.json',dict(stage='fit',slot=slot,steps=50,accepted=sum(q['accepted'] for q in rows),
        trials=len(trials),forward=o.count+back,backward=back,root_searches=0,alignments=o.count,optimization_s=elapsed))
    print(slot,rows[0]['fit_loss'],rows[-1]['fit_loss'],sum(q['accepted'] for q in rows))
    return gate(o,x,slot,50)

def run(r,d,k):
    o=load_target(r)
    if k=='03_gradient':
        rows=[q for i,x in startpoints().iterrows() for q in gate(o,params(x),i,0)]
    elif k.isdigit():rows=train(o,d,int(k))
    else:
        t=pd.concat([get(location(r,f'{i:03}'),'trajectory') for i in SLOTS])
        assert len(t)==204 and t.target_hash.nunique()==1 and not t.ambiguous.any()
        sel=t[t.iteration.isin([*CP,45])].copy()
        sel['stage']=np.select([sel.iteration==0,sel.iteration==50,sel.iteration==45,sel.slot==6],
            ['00_baseline','04_endpoints','budget_only','04_006'],default='04_others')
        sel['route']=np.where(sel.iteration==0,'base','fit')
        final=dict(slot=0,iteration=20,route='free',stage='04_endpoints',parameter_hash=digest(o.target))
        dump(d,'matrix',pd.concat([sel,pd.DataFrame([final])],ignore_index=True))
        dump(d,'inverse_fit_metrics',t)
        dump(d,'inverse_fit_checkpoints',sel)
        dump(d,'selected_frequency_responses',pd.concat([get(location(r,f'{i:03}'),'frequency') for i in SLOTS]))
        dump(d,'inverse_fit_gradient_check',pd.concat([get(location(r,k),'fd') for k in ['03_gradient',*[f'{i:03}' for i in SLOTS]]]))
        return
    dump(d,'fd',rows)
    s=pd.DataFrame(rows).query('h==0')
    print('fit FD',s.absolute.max(),s.cosine.min())
    assert s.passed.all() and s.max_shift.max()<.05

