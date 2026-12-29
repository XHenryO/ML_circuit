"""Unit descent, independent symmetric probes, and one historical search only."""
from .plant import *
from .soft import temp
from ..e1b04b.optimizer import move,search,boundary
def vecstr(x):return json.dumps(list(map(float,x)),separators=(',',':'))
def vectors(tbl):
    return {m:v.set_index('parameter').loc[ORDER,'gradient'].values for m,v in tbl.groupby('method')}
def generate(q,rows,T):
    x=params(q);z=norm(x);g=vectors(rows);base=Plant(x,T)
    results=[];history=[];catalog={q.parameter_hash:dict(**vec(x),origin=q.case,base=True,parameter_hash=q.parameter_hash,stable=True)}
    plants={}
    def proposal(m,grad,alpha,mode,sign,trial=0):
        v=sign*unit(grad)*(-1.)
        raw=z+alpha*v;u,y,mask=move(x,sign*grad,alpha)
        dz=norm(y)-z;h=param_hash(y);dist=np.linalg.norm(dz)
        rec=dict(**meta(q),method=m,mode=mode,sign=sign,trial=trial,alpha=alpha,candidate=h,duplicate=h in catalog,
            norm=np.linalg.norm(grad),direction=vecstr(v),raw_z=vecstr(raw),raw_si=vecstr(inverse(raw)),clipped=vecstr(u),after_si=vecstr(y),
            delta_z=vecstr(dz),length=dist,cos_move=cosine(dz,v),angle=np.degrees(np.arccos(cosine(dz,v))),
            hit='|'.join(np.array(ORDER)[boundary(y)!='inside']),clamped='|'.join(np.array(ORDER)[mask]),
            zero_grid='|'.join(np.array(ORDER)[(u!=x)&(y==x)]),no_move=dist<1e-14,**vec(y))
        pole=max(np.roots(a.pair(y)[1]).real)*56e9;rec['pole']=pole
        catalog[h]=dict(**vec(y),origin=q.case,base=h==q.parameter_hash,parameter_hash=h,stable=pole<0)
        rec['predicted']=-g[m]@dz if m in METH else np.nan
        if pole<0 and m in METH:
            try:
                if h not in plants:plants[h]=Plant(y,T)
                p=plants[h]
                rec.update(d=p.d,switched=p.d!=base.d,loss=p.loss(m),loss0=base.loss(m),gain=p.g)
                rec['proxy_improvement']=rec['loss0']-rec['loss']
                if m in ['B','C']:
                    rec.update(tau=p.tau,root_step=p.tau-base.tau,risk=p.sel['risk'],slope=p.sel['slope'])
                    if abs(p.tau-base.tau)>C['branch_ui']:rec['risk']+='|jump'
                else:rec.update(tau=(p.ag if m=='AG' else p.native)[0])
            except (ValueError,FloatingPointError) as err:rec['risk']=str(err)
        results.append(rec)
        return rec
    for m in METH:
        if m not in g or np.linalg.norm(g[m])<C['small']:
            history.append(dict(**meta(q),method=m,accepted=False,reason='missing_or_small_gradient',candidate=q.parameter_hash));continue
        for step in C['alpha']:proposal(m,g[m],step,'unit',1)
        start=tick();used=[]
        def value(y):
            dist=len(used)
            rec=proposal(m,g[m],H['inherited_04b']['alpha'][dist],'search',1,dist+1)
            np.testing.assert_array_equal(y,params(rec));used.append(rec)
            return rec.get('loss',np.nan),rec['pole']
        new,attempts=search(x,g[m],base.loss(m),q.iteration+1,value)
        elapsed=tick()-start
        for rec,t in zip(used,attempts,strict=True):rec.update(reason=t['reason'],accepted=t['accepted'])
        history.append(dict(**meta(q),method=m,candidate=param_hash(new),accepted=attempts[-1]['accepted'],reason=attempts[-1]['reason'],
             count=len(attempts),alpha=attempts[-1]['alpha'] if attempts[-1]['accepted'] else 0,
             predicted=used[-1]['predicted'] if attempts[-1]['accepted'] else 0,proxy_improvement=used[-1]['proxy_improvement'] if attempts[-1]['accepted'] else 0,
             search_cached_ms=elapsed*1000,**vec(new)))
    if q.case in keys('focus'):
        for j in range(2):
            grad=np.random.default_rng([C['random'],j]).normal(size=7)
            for step in C['alpha']:
                for sign in (1,-1):proposal('random'+str(j+1),grad,step,'probe',sign)
        for m in METH:
            if m in g and np.linalg.norm(g[m])>=C['small']:
                for step in C['alpha']:proposal(m,g[m],step,'probe',-1)
    return results,history,list(catalog.values())
def run(r,d):
    tab=get(r/'gradients','gradient_components').query("snr=='20'");T=temp(r)
    tasks=list(core().itertuples());out=[];h=[];u=[]
    def one(q):return generate(q,tab[tab.case==q.case],T)
    def add(t):
        a,b,c=t;out.extend(a);h.extend(b);u.extend(c)
    add(one(tasks[0]));print('smoke',len(out),flush=True)
    with ThreadPoolExecutor(5) as pool:
        for i,t in enumerate(pool.map(one,tasks[1:])):
            add(t)
            if i%4==1:print('complete',i+2,flush=True)
    candidates=pd.DataFrame(u).sort_values('base',ascending=False,kind='stable').drop_duplicates('parameter_hash')
    tab=pd.DataFrame(out);seen=set(core().parameter_hash);dup=[]
    for x in tab.candidate:dup.append(x in seen);seen.add(x)
    tab['duplicate']=dup
    for row in candidates.itertuples():assert legal(params(row)) and param_hash(params(row))==row.parameter_hash
    dump(d,'parameter_perturbations',tab);dump(d,'candidate_registry',candidates);dump(d,'one_step_candidates',h)
    print(len(out),len(candidates),pd.DataFrame(h).reason.value_counts())
    if not candidates.stable.all() or tab.risk.fillna('').ne('').any():return 'REVIEW'

