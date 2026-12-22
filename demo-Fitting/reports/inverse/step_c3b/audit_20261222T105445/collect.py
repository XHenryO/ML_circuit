"""Read only input validation. This run has all publications and no simulation retries."""
from official import *
from generate import *
import inverse_step4a3 as hist
import hashlib
R=home.parent
dest=out/'official/evaluation'
doc=load(MANIFEST)
gm=S/'inverse_step4a3_candidates.json'
old=load(gm)
assert gen.build()==doc and ev.inspect()[0]['status']=='READY'
audit=[];phys={}; H={};meta={};links=[];curves=[];data=[];diffs=[];cross=[];bounds=[]
def log(f,expected=None,why='source fingerprint',uid='',top='',**kw):
    h=sha(f)
    assert not expected or h==expected,(f,h,expected)
    audit.append(dict(path=f.relative_to(R).as_posix(),bytes=f.stat().st_size,sha256=h,expected=expected,
          check=why,simulation_uid=uid,topology=top,status='PASS',missing_or_conflict='',impact='',alternative='',remedy='',**kw))
for base,d in [(home,doc),(GNN,old)]:
    for n,h in d['files'].items():log(base/n,h,'frozen input')
for f in [gm,MANIFEST,Path(ev.__file__),Path(gen.__file__),home/'inverse/step_c3b/validate.py',R/'demo/budget42/run.py',R/'demo/boundary41/run.py',home/'inverse/step_c3a/analysis.py',home/'version_manifest.csv',OUT/'candidate_to_simulation.csv',OUT/'logical_candidates.csv',OUT/'unique_simulations.csv',OUT/'duplicates.csv']:
    log(f)
ck=R/'demo/results/gnn/GNN-ABC-01/run_20261219T044024Z_abb38f93'
log(ck/'best.pt',old['checkpoint_sha256'],'GNN checkpoint bytes only')
assert load(ck/'summary.json')['training_count']==30400 and load(SRC/'history.json')['checkpoint']==old['checkpoint_sha256']
log(ck/'summary.json')
pins={a['path']:a['sha256'] for a in table(home/'version_manifest.csv')}
for n in ['combined.npz','cross_gnn.npz','combined_results.csv']:
    f=SRC/n;log(f,pins[f.relative_to(home).as_posix()],'version_manifest')
assert {a['candidate_uid']:a['simulation_uid'] for a in table(OUT/'candidate_to_simulation.csv')}==doc['candidate_to_simulation']
tar=gen.grids();hz=tar['frequency_hz'];ix=tar['indices'];f=hz[ix]
assert np.isfinite(tar['response']).all() and (abs(tar['response'])>0).all()
assert len(set(tar['target_uid']))==40
targets={x['target_uid']:x for x in table(SRC/'targets.csv')}
gate='parameter_valid dc_success op_data_pass saturation_pass voltage_pass bias_pass node_pass symmetry_pass power_pass body_junction_pass'.split()
def by(file,key='sample_id'):
    rows=table(file); d={a[key]:a for a in rows};assert len(d)==len(rows);return d
for model,mod,root,mf in [('C',ev.sim,LIVE,MANIFEST),('GNN',hist,OLD,gm)]:
 for top,stem in STEMS.items():
    d,plan=mod.prepare(stem,mf,True,status_only=True)
    folder=root/top; pub=folder/'data'; ident=load(folder/'identity.json')
    expect=dict(manifest_sha256=mod.DIGEST,scripts=d.code_hashes(),driver=sha(Path(mod.__file__)),reference=d.spec['reference_sha256'],schema=d.schema)
    if model=='C':expect.update(run_id=RUN)
    assert expect==ident
    log(Path(mod.__file__),ident['driver'],'driver',top=top)
    for group,base in [('scripts',S),('reference',d.reference)]:
        for file,h in ident[group].items():log(base/file,h,group,top=top)
    cfg=load(d.reference/'config.json');pdk=cfg['provenance']['resolved_model_files'][0]
    assert cfg['corner']=='TT' and cfg['temperature_c']==cfg['tnom_c']==27 and pdk['section']=='top_tt'
    assert 'ctlePorts=list("net3" "net4" "Vout+" "Vout-")' in (d.reference/'mapping.il').read_text(encoding='utf8')
    ss=mod.verify_data(d,plan,pub)
    assert ss==load(folder/'summary.json') and ss['technical_failed']==ss['retries']==0
    log(folder/'identity.json',None,'verified identity and PDK reference',top=top,pdk_reference_sha256=pdk['sha256'])
    log(folder/'summary.json',sha(pub/'summary.json'),'summary counts',top=top);log(pub/'summary.json',why='manifest and data signatures',top=top)
    if model=='C':log(pub/'candidate_mapping.json',ss['mapping_sha256'],'logical mapping',top=top)
    for n,h in ss['data_sha256'].items():log(pub/n,h,'UID + SI + table coverage' if n.endswith('csv') else '1201 Hz grid / float64 complex components',top=top)
    states=ev.read_physical(folder,plan,mod.DIGEST,top,model=='GNN')
    vv=by(pub/'validation.csv');ops=by(pub/'circuit_op.csv');man=by(pub/'sampling_manifest.csv')
    records=list((folder/'_work_tmp').rglob('record.json'))
    assert len(records)==len(states) and not list((folder/'_work_tmp/retry').rglob('*'))
    assert len(list((folder/'_work_tmp').rglob('input.scs')))==len(states)
    with np.load(pub/'ac_response.npz') as z:
        raw=dict(zip(z['sample_ids'],z['H_real']+1j*z['H_imag']))
    grid=np.load(pub/'frequency.npy')
    assert np.allclose(grid,hz,rtol=1e-12,atol=0)
    print(model,top,len(states),max(abs(grid-hz)))
    for c in plan:
        uid=c['simulation_uid'] if model=='C' else c['candidate_uid']
        assert uid not in phys
        path=d.raw('fixed',uid)
        rec=mod.checked_record(path,uid)
        point=dict(c['parameters_si'],sample_id=uid)
        assert load(path/'parameters.json')==point and rec['execution']['returncode']==0 and not rec['technical_reason']
        deck=(path/'input.scs').read_text()
        assert 'include "%s" section=top_tt'%pdk['path'] in deck
        d.names={x['netlist']:x['field'] for x in d.topology['parameters']}
        mod.verify_deck(d,deck,point)
        assert sha(path/'input.scs')==man[uid]['deck_sha256']
        ocn=(path/'fixed.ocn').read_text(encoding='utf8').split('\nprocedure(step4aExtract()')[0]
        assert hashlib.sha256(ocn.encode()).hexdigest()==mod.EXTRACTORS[top]
        h=raw[uid];s=states[uid];v=vv[uid];op=ops[uid]
        assert np.array_equal(h,np.load(path/'response.npy')) and np.array_equal(h,s.pop('response')) and s['ac_available'] and np.isfinite(h).all() and (np.abs(h)>0).all()
        H[uid]=h
        ok=v['run_status']=='completed' and all(v[k]=='pass' for k in gate) and v['region_pass'] in ('pass','unknown') and 'MODEL_RANGE' not in v['failure_reason']
        assert s['numeric_op']==('PASS' if ok else 'FAIL') and v['numeric_op_pass']==str(rec['validation']['numeric_op_pass']).lower()
        power=1e3*float(op['p_vdd_w'])
        assert np.isclose(power,1e3*float(op['vdd_v'])*float(op['i_vdd_a']),rtol=1e-10)
        nodes=[float(x) for k,x in op.items() if k.startswith('vsource') and x]
        reason='|'.join(x for x in v['failure_reason'].split(';') if x in ['NODE_RANGE','BIAS_HEADROOM','VOLTAGE_PROVISIONAL','MODEL_RANGE'])
        assert ('NODE_RANGE' in reason)==(min(nodes)<-.001 or max(nodes)>.901)
        if top!='CTLE-Path':assert ('BIAS_HEADROOM' in reason)==(min(nodes)<0)
        assert ok==(not reason)
        sig=hashlib.sha256(json.dumps([top,[(k,float(point[k]).hex()) for k in c['parameter_order']]]).encode()).hexdigest()
        phys[uid]=dict(model=model,topology=top,simulation_uid=uid,parameter_sha256=sig,publication='PUBLISHED',checkpoint='VERIFIED',power_mW=power,numeric_op_pass=ok,op_failure=reason,min_source_V=min(nodes),**s)
        meta[uid]={**{k:v[k] for k in gate+['region_pass','run_status','failure_reason','final_valid']},**{k:x for k,x in op.items() if k.startswith('vsource') or k in ('vdd_v','i_vdd_a','i_ibiass1_a')}}
        for n in ['input.scs','parameters.json','execution.json','fixed.ocn','response.npy','record.json']+(['ocean_done.json'] if model=='C' else []):
            log(path/n,{'input.scs':rec['deck_sha256'],'response.npy':rec['response_sha256'],'parameters.json':rec.get('parameters_sha256'),'fixed.ocn':rec.get('ocn_sha256')}.get(n),'published + checkpoint verified',uid,top,op=s['numeric_op'],reason=reason,sample_id=uid,signature=sig)
assert len(H)==337
write(out/'integrity.csv',audit);write(out/'physical.csv',list(phys.values()))

for b in ['B1','B2']:
    a=table(SRC/(b+'_bounds.csv')); g=table(GNN/(b+'_bounds.csv'))
    assert a==g and len(a)==1920
    for r in a:
        lo,hi=[float(r[k]) for k in ('xmin','xmax')]
        if b=='B1':
            assert lo==max(float(r[k]) for k in ('config_min','train_min')) and hi==min(float(r[k]) for k in ('config_max','train_max'))
        else:assert (lo,hi)==(float(r['global_min']),float(r['global_max']))
        bounds.append(dict(r,gnn_xmin=lo,gnn_xmax=hi,match=True))
write(out/'bounds.csv',bounds)
rules=index(bounds,'target_uid','method','start','boundary','field')
extras=by(SRC/'combined_results.csv','candidate_uid')
z=dict(np.load(SRC/'combined.npz'));m={uid:i for i,uid in enumerate(z['uid'])}
assert len(m)==len(extras)==1280
zg=dict(np.load(SRC/'cross_gnn.npz'));xp=dict(zip(zg['uid_modelc'],zg['modelc']))
ref=index(table(dest/'logical_metrics.csv')+table(dest/'gnn_control.csv'),'candidate_uid','grid','kind')
pred=ev.forward(doc,tar)
def metric(delta,F):
    core=(F>=1e10)&(F<=4e10)
    a=np.linalg.norm(delta)/np.sqrt(len(delta));b=np.linalg.norm(delta[core])/np.sqrt(core.sum())
    j=np.argmax(abs(delta))
    return dict(full=a,core=b,weighted=np.hypot(a,b)/np.sqrt(2),max_abs=abs(delta[j]),max_hz=F[j],endpoint_db=delta[-1])
def db(h):return 20*np.log10(np.abs(h))
def js(v):return json.dumps(v,separators=(',',':'))
bp=by(GNN/'candidate_results.csv','candidate_uid')
un=by(OUT/'unique_simulations.csv','simulation_uid')
for model,items,src in [('C',doc['logical_candidates'],SRC),('GNN',old['candidates'],GNN)]:
 archive=dict(np.load(src/'predictions.npz'))
 assert np.array_equal(archive['hz200'],f)
 for c in items:
    cid=c['candidate_uid'];uid=c['simulation_uid'] if model=='C' else cid
    target=c['target_uid'];t=targets[target];a=extras[cid];top=c['topology'];x=c['parameters_si']
    i=c['prediction_row'];j=c['target_row'];k=m[cid]
    assert archive['candidate_uid'][i]==cid and tar['target_uid'][j]==target and top==t['topology']==phys[uid]['topology'] and c['category']==t['category']
    assert list(x)==c['parameter_order']==doc['production'][top]['order'] and json.loads(a['quantized_si'])==x
    if model=='GNN': assert json.loads(bp[cid]['quantized_si'])==x and bp[cid]['selected']=='True'
    else:assert all(float(un[uid][nm])==v for nm,v in x.items()) and doc['candidate_to_simulation'][cid]==uid
    for nm,v in x.items():
        rule=rules[target,c['method'].replace('_C','_GNN'),str(c['start']),c['boundary'],nm]
        lo,hi=float(rule['xmin']),float(rule['xmax'])
        assert rule['init_uid']==c['init_uid'] and lo*(1-1e-12)<=v<=hi*(1+1e-12) and math.isclose(lo,c['min_si'][nm],rel_tol=1e-12) and math.isclose(hi,c['max_si'][nm],rel_tol=1e-12)
    key=dict(model=model,group=c['experiment_id'],topology=top,target_uid=target,candidate_uid=cid,simulation_uid=uid)
    links.append(dict(key,prediction_row=i,target_row=j,sample_id=uid,H_row=list(H).index(uid)))
    row=dict(key,source=src.name,run=RUN if model=='C' else GNN.name,short=c['short'],category=t['category'],stage=t['stage'],sampling_group=t['sampling_group'],**{u:c[u] for u in 'method boundary budget start init_uid best_iteration prediction_row risk'.split()},
        parameters_si=js(x),min_si=js(c['min_si']),max_si=js(c['max_si']),missing_reason='' if model=='C' else 'No frozen 1201-point GNN prediction: predicted/proxy unavailable',
        **{u:a[u] for u in 'init_stage init_group quant_hit quant_count quantization_db beyond_group beyond_default beyond_train outside_ab_train outside_ab_box ab_sparse cancel_ratio aux_hit rlf_extension clf_extension'.split()})
    row.update(phys[uid]);row.update(meta[uid]);row.update(x)
    y=db(tar['response'][j]);s=db(H[uid]);p=archive['quantized_db'][i]
    assert np.array_equal(p,z['mc' if model=='C' else 'gnn'][k])
    if model=='C':
        assert np.array_equal(xp[cid],z['gnn'][k])
        row['forward_max_delta']=max(abs(p-pred[cid][1201][ix]))
    for name,q in [('target',y[ix]),('prediction',p),('Spectre',s[ix])]:
        assert np.isfinite(q).all()
        curves.append(dict(key,curve=name,missing_reason='',**dict(zip(map(str,map(float,f)),q))))
    for n,F,Y,P,V in [(200,f,y[ix],p,s[ix]),(1201,hz,y,pred[cid][1201] if model=='C' else None,s)]:
        for kind,l,r in [('true',V,Y),('predicted',P,Y),('proxy',P,V)]:
            if l is None:continue
            vals=metric(l-r,F);orig=ref[cid,str(n),kind]
            assert orig['numeric_op']==row['numeric_op']
            dif={q:val-float(orig[q]) for q,val in vals.items()}
            assert max(map(abs,dif.values()))<1e-10
            diffs.append(dict(candidate_uid=cid,grid=n,kind=kind,**dif))
            row.update({f'{kind}_{n}_{q}':val for q,val in vals.items()})
    cr=dict(key,stage=t['stage'],numeric_op=row['numeric_op'])
    for which,q in [('C',z['mc'][k]),('GNN',z['gnn'][k])]:
        vals=metric(q-s[ix],f);cr.update({which+'_'+u:v for u,v in vals.items()})
        row[which+'_same_design_proxy']=vals['weighted']
        row[which+'_lf_db']=q[0]
    for band,mask in [('low',f<1e8),('mid',(f>=1e8)&(f<1e10)),('high',f>4e10)]:
        for label,q in [('true',s[ix]-y[ix]),('proxy',p-s[ix])]:row[label+'_'+band]=np.sqrt(np.mean(q[mask]**2))
    row.update(target_lf_db=y[0],spectre_lf_db=s[0],spectre_100G_db=s[-1])
    cross.append(cr);data.append(row)
assert len(ref)==len(diffs)==1840 and len(curves)==1080 and len(set(r['candidate_uid'] for r in data))==360
for file,rows in [('reconcile',diffs),('cross',cross),('candidate_mapping',links),('curves_200',curves),('observations',data)]:
    write(out/(file+'.csv'),rows)
for name,array in [('frequency_hz',hz),('indices_200',ix),('H',np.stack(list(H.values()))),('target',tar['response'])]:
    np.save(out/(name+'.npy'),array,allow_pickle=False)
print('forward',max(r.get('forward_max_delta',0) for r in data))

