"""Only fixed-step identities from the signed parent. No search or grid transform."""
from .common import *

def render(values):
    s=(INV/read(RELEASE)['source']['templates/input.scs']).read_text('utf8').rstrip('\n')+'\n'
    for p in SPEC:
        pat=r'(?m)(^parameters [^\n]*?\b'+p['netlist']+r'=)[^\s]+'
        s,n=re.subn(pat,lambda m:m[1]+format(values[p['field']],'.17g'),s)
        need(n==1,p)
    v=dict(item.split('=') for item in re.search(r'(?m)^parameters (.*)$',s)[1].split())
    expected=dict(Vdd=.9,Vin=.5,Vdc=.5,CL=4e-14,**{p['netlist']:values[p['field']] for p in SPEC})
    need({k:float(x) for k,x in v.items()}==expected,'SI readback')
    for line in ['nmos_rf_ulvt_nw','section=top_tt','dcOp dc','dcOpInfo info','acResp ac start=100k stop=100G dec=200',
                 'dc=Vin mag=Vdc type=dc phase=0','dc=Vin mag=Vdc phase=180 type=dc','temp=27','tnom=27']:
        need(line in s,line)
    h=hashlib.sha256(s.encode()).hexdigest()
    need(h==deck(values),'legacy deck mismatch')
    return s,h

def selection():
    index=get(OLD,'circuit_index').set_index('case')
    reg=get(OLD,'candidate_registry').set_index('parameter_hash',verify_integrity=True)
    aa=get(OLD,'one_step_comparison').query("mode=='unit' and scale==0.01 and alpha==0.01")
    pp=get(OLD,'parameter_perturbations')
    pp=pp[(pp['mode']=='unit') & (pp['sign']==1) & (pp.alpha==.01)]
    rejected=get(OLD,'one_step_candidates')
    jobs0={x['job_id']:x for x in read(HV/'checkpoint_manifest.json')['jobs']}
    mapping=get(HV,'spectre_job_manifest').query("design=='05'").set_index('job_id',verify_integrity=True)
    rows=[]
    for k in CASES:
        q=index.loc[k]
        j=jobs0[q.job_id].copy()
        old=q.parameter_hash
        m=mapping.loc[q.job_id]
        need(old==j['parameter_hash']==m.parameter_hash==param_hash(params(q))==core().loc[k].parameter_hash,k)
        need(j['parameters']==vec(params(q))==vec(params(m)) and j['candidate_id']==q.candidate_uid,k)
        j.update({f:m[f] for f in ['folder','receipt_hash','worker_version','code_sha256','worker_run_id']})
        for i,method in enumerate(METHODS):
            base=i==0
            key=old
            if not base:
                g=aa.query('case==@k and method==@method')
                need(sorted(g.cohort)==sorted(COHORTS) and g.parameter_hash.eq(old).all() and g.candidate.nunique()==1,k)
                key=g.candidate.iloc[0]
                need(key.startswith(F['prefixes'][k][i-1]) and key!=old,k)
                p=pp.query('case==@k and method==@method')
                need(len(p)==1 and p.iloc[0].candidate==key and p.iloc[0].parameter_hash==old and p.iloc[0].job_id==j['job_id'],k)
                if k=='05_003_00':
                    x=rejected.query('case==@k and method==@method')
                    need(len(x)==1 and not x.accepted.iloc[0] and x.candidate.iloc[0]==old,'003')
            row=reg.loc[key]
            x=params(row)
            need(row.base==base and row.stable and row.origin==k and legal(x) and param_hash(x)==key,key)
            if not base:
                np.testing.assert_array_equal(x,params(p.iloc[0]))
                np.testing.assert_array_equal(x,json.loads(p.after_si.iloc[0]))
            pole=max(np.roots(a.pair(x)[1]).real)*56e9
            need(pole<0 and len(key)==64,key)
            _,d=render(vec(x))
            item=dict(case=k,method=method,slot=int(q.slot),iteration=int(q.iteration),base=base,stable=True,
                      parameter_hash=old,parent_parameter_hash=old,candidate=key,candidate_parameter_hash=key,
                      parent_job_id=q.job_id,candidate_uid=j['candidate_uid'] if base else k+'_'+method,
                      pole_rad_s=pole,deck_sha256=d,**vec(x))
            if base:
                need(d==j['deck_sha256']==m.deck_sha256,k)
                item.update(history=j,job_id=j['job_id'])
            rows.append(item)
    need(len(rows)==len({j['candidate'] for j in rows})==len({j['deck_sha256'] for j in rows})==24,'duplicate')
    need(len({j['parent_job_id'] for j in rows})==8 and F['limit']==16,'limit')
    return rows

def audit(r,d):
    checks={}
    def add(p,src,h=None):
        key=p.relative_to(ROOT.parent).as_posix()
        actual=sha(p) if p.is_file() else ''
        ok=bool(actual) and (not h or actual==h)
        checks[key]=dict(path=key,source=src,sha256=actual,expected=h,status='OK' if ok else 'BLOCKED')
        if not ok:
            dump(d,'input_audit',list(checks.values()))
            raise ValueError(f'{p} {src} 缺失或身份错误，需从对应只读封存恢复，阻止计划和验收')
    add(OLD/'checksums.sha256','06C01',F['review_sha'])
    add(ORUN/'report/receipt.json','06C01 receipt',F['receipt_sha'])
    for name,h in read(ORUN/'report/receipt.json')['files'].items():add(OLD/name,'06C01',h)
    for z in get(OLD,'input_audit').itertuples():add(ROOT.parent/z.path,z.source,z.sha256)
    for z in get(OLD,'source_manifest').itertuples():add(ROOT/z.path,'06C01 code',z.sha256)
    need(F['sources']==[H['parent'],HV.name,A.name,B.name,OLD.name] and C['parents']==F['sources'][:-1],'parents')
    need(F['test']==C['test'] and F['confirm']==C['confirm'] and CAL==40401,'streams')
    need([conf[k] for k in ('kp','ki','code_count','block','sps')]==[1/32,.000012,64,16,8] and conf['short']==[8192,16384],'R2')
    model=H['model']
    need(model['version']=='V2' and model['order']==ORDER and model['si_units']==[p['unit'] for p in SPEC],'model')
    add(D2/T/'coefficients.json','V2',model['sha256'])
    add(RELEASE,'08',F['release'])
    rel=read(RELEASE)
    for n,path in rel['source'].items():add(INV/path,'08',rel['sha256'][n])
    for p in [CLI,*sorted((LIVE/'client').glob('*.py')),INV/'infra/E1-INFRA-03/configs/share.id']:add(p,'client')
    items=selection()
    from .ingest import paths,load
    acs=get(HV,'spectre_frequency').query("design=='05'")
    verify_ac=get(B,'verification_ac')
    add(ORUN/'closed/checksums.sha256','06C01 closed','515ac4bc266c295969b5d47c457cf7d1a7602e6826ec380f8a6fc7dfc887b55c')
    verify(ORUN/'closed')
    add(ORUN/'closed/parts.csv','06C01 pieces')
    marks=get(ORUN/'closed','parts').set_index(['candidate','path'])
    for j in items:
        for path in (['P2','P3'] if j['base'] else ['P2']):
            sub=ORUN/'pieces'/(path+'_'+j['candidate'][:24])
            add(sub/'checksums.sha256','06C01 trials',marks.loc[(j['candidate'],path),'receipt'])
            verify(sub)
            for p in files(sub):add(p,'06C01 trials')
        if j['base']:
            folder,raw=paths(r,j)
            for p in files(folder)+files(raw):add(p,'historic export')
            add(receipt_path(folder),'05 receipt',j['history']['receipt_hash'])
            receipt,res,dev,checks_op=load(r,j)
            need(checks_op['physical_valid'] and read(HV/'spectre_receipts/05'/(j['candidate_uid']+'.json'))==receipt,j['case'])
            for t,x,y in [(acs,'H_real','H_imag'),(verify_ac,'re','im')]:
                g=t[t.job_id==j['job_id']]
                np.testing.assert_array_equal(g.frequency_hz,FREQ)
                np.testing.assert_array_equal(g[x]+1j*g[y],res.H_complex)
    dump(d,'input_audit',list(checks.values()))
    manifests(d,items)
    write(d/'selected.json',items)
    write(d/'resolved_config.json',dict(**F,model=model,cdr=conf,controller_source=B.name,parameters=SPEC,frame=N,Ps=PS))
    write(d/'experiment_manifest.json',dict(**read(r/'run.json'),inputs=len(checks),source_batches=F['sources'],
        coefficient_sha256=model['sha256'],worker_release=F['release'],candidates=[j['candidate'] for j in items if not j['base']]))
    print('Verified inputs',len(checks),'historical 8 new 16')

def manifests(d,items):
    new=[];base=[];checks=[]
    for j in items:
        q={k:v for k,v in j.items() if k!='history'}
        if j['base']:
            base.append(dict(q,**{k:j['history'][k] for k in ['folder','source','experiment_id','worker_run_id','receipt_hash']}))
        else:new.append(q)
        for p in SPEC:
            x=j[p['field']]
            checks.append(dict(**ident(j),field=p['field'],unit=p['unit'],netlist=p['netlist'],value=x,hex_value=x.hex(),
                lower=p['min'],upper=p['max'],step=p.get('step'),bounds_pass=True,grid_pass=True,registry_match=True,
                perturbation_match=True if not j['base'] else None,hash_match=True,stable=True,deck_readback=True,
                boundary_fraction=min(x-p['min'],p['max']-x)/(p['max']-p['min'])))
    dump(d,'baseline_manifest',base);dump(d,'candidate_manifest',new);dump(d,'parameter_validation',checks)

