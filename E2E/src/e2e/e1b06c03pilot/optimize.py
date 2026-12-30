"""One chronological chain per initial circuit. No receiver metrics enter this module."""
from .common import *
from ..e1b06c01.plant import Plant
from ..e1b06c01.autodiff import evaluate
from ..e1b04b.optimizer import search,boundary

def plant(x):
    p=Plant(x,P['temperature'])
    value=p.loss('C')
    if not np.isfinite(value):raise ValueError('loss or stable root invalid')
    return p

def snapshot(p):
    return dict(loss=p.loss('C'),tau=p.tau,gain=p.g,d=p.d,gap=p.rec['gap'],ag=p.ag[0],slope_grid=p.sel['slope'],
        roots=p.sel['stable_count'],activity=p.sel['activity'],risk=p.sel['risk'],noise=p.power*p.g**2,pole=p.pole)
def edges(x):return '|'.join(k+'='+str(y) for k,y in zip(ORDER,boundary(x)) if y!='inside')
def state(s,it,p,prev,reason='initial',attempts=(),alarm=''):
    x=p.x
    keep=param_hash(x)
    ok=reason=='accepted'
    return dict(slot=s,iteration=it,method='C',incoming_hash=param_hash(prev.x),parameter_hash=keep,**vec(x),
        **snapshot(p),previous_loss=prev.loss('C'),accepted=ok,reason=reason,attempts=len(attempts),
        backtracks=max(0,len(attempts)-1),alpha=attempts[-1]['alpha'] if ok else 0.,
        hit=edges(x),branch_switch=p.d!=prev.d,root_delta=p.tau-prev.tau,jump=abs(p.tau-prev.tau)>C['branch_ui'],
        alarm=alarm,retained=not ok and it>0)

class Chain:
    def __init__(self,row):
        self.s=row['slot'];self.x=params(row)
        p=plant(self.x)
        self.states=[state(self.s,0,p,p)]
        self.grad=[];self.probes=[]
    def step(self,it):
        s=self.s;x=self.x
        need(it==len(self.states) and param_hash(x)==self.states[-1]['parameter_hash'],'continuity')
        p=plant(x)
        common=dict(slot=s,iteration=it,at_hash=param_hash(x))
        alarm='';trials=[];new=x;after=p
        try:
            result=evaluate(p,'C')
            g=result['gradient']
            np.testing.assert_allclose(g,result['direct']+result['dt']*result['derivative'],rtol=0,atol=1e-13)
            gr=dict(common,loss=p.loss('C'),tau=p.tau,norm=np.linalg.norm(g),dL_dtau=result['dt'],
                    F_tau=result['slope'],noise=result['noise'],waveform_sha=result['waveform'])
            for field in ('direct','gradient','derivative','timing'):
                gr.update({field+'_'+k:v for k,v in vec(result[field]).items()})
        except (ValueError,FloatingPointError) as e:
            alarm=str(e);gr=dict(common,loss=p.loss('C'),tau=p.tau)
        self.grad.append(dict(gr,alarm=alarm))
        reason='gradient_error' if alarm else 'small_gradient'
        if not alarm:
            evaluated=[]
            def objective(q):
                nonlocal after
                pole=max(np.roots(a.pair(q)[1]).real)*56e9
                info=dict(candidate=param_hash(q),hit=edges(q),error='',risk='')
                value=np.nan
                try:
                    candidate=plant(q)
                    value=candidate.loss('C')
                    info.update(snapshot(candidate),branch_switch=candidate.d!=p.d,root_delta=candidate.tau-p.tau,
                                jump=abs(candidate.tau-p.tau)>C['branch_ui'])
                    after=candidate
                except (ValueError,FloatingPointError) as err:info['error']=str(err)
                evaluated.append(info)
                return value,pole
            new,trials=search(x,g,p.loss('C'),it,objective)
            for z,extra in zip(trials,evaluated,strict=True):
                need(z['loss']==extra.get('loss') or not np.isfinite(z['loss']),'trial')
                self.probes.append(dict(common,**{**z,**extra}))
            if trials:reason=trials[-1]['reason']
            if reason!='accepted':after=p
        need(legal(new) and np.array_equal(after.x,new),'selected state')
        need((reason=='accepted')==(param_hash(new)!=param_hash(x)),'update')
        self.x=new
        self.states.append(state(s,it,after,p,reason,trials,alarm))
    def complete(self,d):
        for it in range(2,P['iterations']+1):
            self.step(it)
            if it%10==0:
                print(f"{self.s:03} step {it} accepted {sum(z['accepted'] for z in self.states)} P1 {self.states[-1]['loss']:.9g}",flush=True)
                dump(d,f'progress_{self.s:03}',self.states)
        return self

def gate(chains,d):
    reg=get(CV,'one_step_candidates').query("method=='C' and iteration==0").set_index('slot')
    cmp=get(CV,'one_step_comparison').query("method=='C' and mode=='history' and iteration==0")
    grad=get(CV,'gradient_components').query("method=='C' and snr=='20' and iteration==0")
    logs=[]
    for chain in chains:
        s=chain.s;ref=reg.loc[s];row=chain.states[1]
        q=cmp[cmp.slot==s]
        need(sorted(q.cohort)==['confirm','test'] and q.candidate.eq(row['parameter_hash']).all() and
             q.parameter_hash.eq(row['incoming_hash']).all() and q.reason.eq(row['reason']).all(),s)
        need(ref.candidate==row['parameter_hash'] and ref.accepted==row['accepted'] and ref.reason==row['reason']
             and ref.alpha==row['alpha'] and row['attempts']==1,s)
        np.testing.assert_array_equal(params(ref),chain.x)
        h=grad[grad.slot==s].set_index('parameter').loc[ORDER,'gradient'].values
        delta=max(abs(np.array([chain.grad[0]['gradient_'+k] for k in ORDER])-h))
        need(delta<=P['gradient_atol'] and abs(ref.proxy_improvement-(row['previous_loss']-row['loss']))<1e-10,s)
        logs.append(dict(slot=s,parameter_hash=ref.candidate,accepted=ref.accepted,reason=ref.reason,max_grad_diff=delta,
                         parameter_match=True,history_match=True,loss_diff=ref.proxy_improvement-(row['previous_loss']-row['loss'])))
    dump(d,'first_step_regression',logs)
    print('History regression passed',[(z['slot'],z['reason']) for z in logs],flush=True)

def train(r,d):
    # Recheck the exact cached calibration and objective vectors supplied to the legacy Plant.
    for seed in [CAL,GRAD]:
        _,x,w=shared().stream(seed)
        need(digest(x)==digest(a.tx(seed)),seed)
        if seed==CAL:need(digest(w)==digest(source()[1]),'soft noise')
    chains=[Chain(row) for row in read(r/'prepare/inputs.json')['samples']]
    for chain in chains:chain.step(1)
    gate(chains,d)
    with ThreadPoolExecutor(4) as pool:
        complete=list(pool.map(lambda q:q.complete(d),chains))
    for field,name in [('states','trajectory'),('grad','gradient_history'),('probes','attempts')]:
        dump(d,name,[z for q in complete for z in getattr(q,field)])
    t=get(d,'trajectory')
    for slot,z in t.groupby('slot'):
        need(list(z.iteration)==list(range(51)) and (np.diff(z.loss)<=0).all(),slot)
        need(list(z.incoming_hash[1:])==list(z.parameter_hash[:-1]),slot)
        need(all(legal(params(x)) and param_hash(params(x))==x.parameter_hash for x in z.itertuples()),slot)
    need(len(get(d,'gradient_history'))==200,'steps')
    dump(d,'checkpoints',t[t.iteration.isin(CP)])
    dump(d,'final_candidates',t[t.iteration==50])
    print('P1 frozen',len(t),'states',int(t.accepted.sum()),'accepted')

