"""Read-only import of the historical STEP4A_2 setup, isolated from Model C."""
from base import *
sys.path.insert(0,str(DEMO))
from budget42.run import setup,predict,array,HASH
import torch
def main():
    assert (G/'run_metadata.json').exists()
    ver=jread(G/'verification.json')
    for f,h in ver['signatures'].items():ensure(sha(G/f)==h,f)
    inp,jobs=setup(G)
    assert len(jobs)==160
    print('authenticated',len(jobs),flush=True)
    if sys.argv[1]=='cross':
        check=read_npz(G/'predictions.npz')
        out={}
        for folder in [G,R]:
            c=load('candidate_results',folder)
            assert len(c)==640
            result=np.zeros((640,200))
            with torch.no_grad():
                for i,m,b,q,rows in jobs:
                    h=c[c.batch==path_for(R,i,m,b).stem]
                    assert len(h)==4
                    for row in h.itertuples():
                        assert list(json.loads(row.quantized_si))==q.top.names
                    # replicate historical 3-start tensor shape
                    x=np.stack(h.quantized_si.map(vec))
                    result[h.index[:3]]=array(predict(q.top,q.target.new_tensor(x[:3])))
                    result[h.index[-1]]=array(predict(q.top,q.target.new_tensor(x[[3,3,3]])))[0]
            assert np.isfinite(result).all()
            if folder==G:
                delta=float(abs(result-check['quantized_db'][c.prediction_row]).max())
                print('GNN self replay max',delta)
                assert delta<1e-4
            out['gnn' if folder==G else 'modelc']=result
            out['uid_'+('gnn' if folder==G else 'modelc')]=c.candidate_uid.to_numpy(str)
        inp.unchanged()
        archive(R/'cross_gnn.npz',out)
        write(R/'cross_check.json',dict(sha256=HASH,max_db=delta,frozen=True))
        return
    assert (HOME/'archive/migration/after.json').exists() and not (R/'run_metadata.json').exists()
    R.mkdir(exist_ok=True,parents=True)
    for f in ['initializations.csv','targets.csv','targets.npz','B1_bounds.csv','B2_bounds.csv','support_reference.csv']:
        shutil.copy2(G/f,R/f)
    shutil.copy2(HOME/'models/model_registry.json',R)
    shutil.copy2(DEMO/'reports/inverse_step4a_2_budget_analysis/tables/membership.csv',R/'historical_membership.csv')
    cfg=yaml.safe_load((G/'experiment_config.yaml').read_bytes())
    assert tuple(cfg['budgets'])==T and tuple(cfg['checkpoints'])==CHECK
    cfg.update(experiment=R.name,device='cpu',dtype='float64',batch='per topology, independent Adam entries',selection=cfg['selection'].replace('GNN','Model C'),diagnostic_abs_grad_z=1000,diagnostic_db_below=-40)
    for k in ['checkpoint','tolerances','local_radius']:del cfg[k]
    (R/'experiment_config.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False),'utf8')
    save('frequency',dict(hz=inp.hz,index1201=inp.indices,core=inp.core,weight=inp.weights))
    bounds={b:load(b+'_bounds').groupby(['target_uid','method','start']) for b in B}
    found={}
    for i,m,b,q,rows in jobs:
        t=q.top
        found[t.name]=t
        assert t.names==REG[t.name]['order']
        for j,r in enumerate(rows.itertuples()):
            h=bounds[b].get_group((r.target_uid,r.method,r.start))
            assert np.array_equal(h.log,t.logs) and np.array_equal(h.step,t.steps)
            assert not h.extra_scale.any() and np.array_equal(h.zero_span,h.span==0)
            assert list(json.loads(r.init_si))==t.names and np.array_equal(h.initial,vec(r.init_si))
    overlap=[]
    for top,t in found.items():
        a=HOME/'results/forward'/top
        train=csv(a/'identity.csv').query('split=="train"')
        data=np.load(a/'curves_train.npz')
        assert set(train.uid)==set(data['uid'])
        x=data['x']
        design=pd.read_csv(inp.root/top/'dataset.csv',usecols=['uid',*t.names],float_precision='round_trip').set_index('uid')
        for r in load('targets').query('topology==@top').itertuples():
            val=t.val[t.val.uid==r.target_uid].iloc[0]
            group=val.duplicate_group
            assert val.stage==r.stage and val.sampling_group==r.sampling_group and val.position==r.validation_position
            v=design.loc[r.target_uid,t.names].to_numpy(float)
            overlap.append(dict(target_uid=r.target_uid,topology=top,stage=r.stage,duplicate_group=group,
                uid_match=r.target_uid in set(train.uid),group_match=group in set(train.duplicate_group),
                exact_design=bool((x==v).all(1).any()),near_equal=bool(np.isclose(x,v,atol=0,rtol=1e-12).all(1).any())))
    save('overlap',overlap)
    hist=load('candidate_results',G)
    reg=hist[hist.category!='difficult'].groupby(['method','boundary','budget']).rmse.mean().unstack().loc[[('Random_GNN','B1'),('Random_GNN','B2'),('NN_GNN','B1'),('NN_GNN','B2')]]
    print(reg, pd.DataFrame(overlap).iloc[:,4:].sum())
    np.testing.assert_allclose(reg,[[.26841,.17547,.15251,.13855],[.24403,.15929,.14089,.12848],[.12820,.12538,.12435,.12411],[.12838,.12476,.12339,.12323]],rtol=0,atol=5.1e-6)
    inp.unchanged()
    write(R/'history.json',dict(gnn_run=G.name,verified=ver,checkpoint=HASH,epoch=51,targets=40,slots=240,batches=160,core_points=int(inp.core.sum()),source_sha256={str(f.relative_to(DEMO)):sha(f) for d in ['budget42','boundary41','inverse'] for f in (DEMO/d).glob('*.py')}))
if __name__=='__main__':main()
