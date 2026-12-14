import tempfile, pathlib, json, collections, ast, errno, shutil
import numpy as np
import sd_ctle_stage4b as m
P=pathlib.Path
s=m.spec(); top=s['topology']; history={'sources':[],'keys':[],'canonicalization':'offline synthetic empty history'}
plan=m.make_plan(top,history); assert len(plan['samples'])==4000
assert len({m.design_key(r['parameters']) for r in plan['samples']})==4000
for b, groupcounts in zip(m.BATCH_IDS,zip(*m.QUOTAS)):
    rows=m.rows_for(plan,b); assert len(rows)==500
    assert collections.Counter(r['sampling_group'] for r in rows)==dict(zip(m.GROUPS,groupcounts))
for g in plan['groups']:
    rows=[r for r in plan['samples'] if r['sampling_group']==g['name']]
    assert len(rows)==g['count']; u=np.array([r['normalized'] for r in rows]); assert all(len(set(np.floor(u[:,j]*len(rows)).astype(int)))==len(rows) for j in range(6))
    for r in rows:
        for k,(lo,hi) in g['bounds'].items(): assert lo-abs(lo)*1e-12<=r['parameters'][k]<=hi+abs(hi)*1e-12
h2=dict(history,keys=[list(m.design_key(plan['samples'][0]['parameters']))]); p2=m.make_plan(top,h2)
assert tuple(h2['keys'][0]) not in {m.design_key(r['parameters']) for r in p2['samples']}; assert any(len(g['attempts'])>1 for g in p2['groups'])
print('PASS LHS, bounds, 8 quotas, injected history duplicate rejection/regeneration',flush=True)
ast.parse(P(m.__file__).read_text(),feature_version=(3,6)); print('PASS Python 3.6 grammar',flush=True)
with tempfile.TemporaryDirectory(prefix='sd4b_mock_') as temp:
    root=P(temp)/'stage4b'; root.mkdir(); (root/'_work_tmp').mkdir(); (root/'_checkpoints').mkdir()
    (root/'template.scs').write_text('mock template\n'); (root/'mapping.il').write_text('mock mapping\n'); m.atomic_json(root/'config.json',s['config']); top['template_sha256']=m.core.digest(root/'template.scs'); top['config_sha256']=m.core.digest(root/'config.json'); m.atomic_json(root/'topology.json',top)
    plan['mapping_sha256']=m.core.digest(root/'mapping.il'); plan['topology_sha256']=m.core.digest(root/'topology.json'); plan['code_sha256']=m.code_hashes(); plan['input_sha256']={m.sid(i):'mock' for i in range(1,4001)}; m.atomic_json(root/'sampling_plan.json',plan)
    m.verify_plan(root)
    for b in m.BATCH_IDS:
        rows=m.rows_for(plan,b); tables={k:[] for k in m.schemas()}; ids=[]; arr=[]
        for r in rows:
            p=r['parameters']; sid=p['sample_id']; idx=int(sid[-6:]); invalid=idx in (11,500,501,4000); opfail=idx%19==0; extractfail=idx in (45,3001)
            v=dict.fromkeys(m.schemas()['validation'],''); v.update(sample_id=sid,run_status='partial' if invalid or extractfail else 'completed',parameter_valid='pass',region_pass='unknown',ac_data_pass='fail' if invalid else 'pass',ac_success='fail' if invalid else 'pass',frequency_grid_pass='fail' if invalid else 'pass',reliability_status='unknown',body_layout_status='unverified',reliability_verified='false',release_verified='false',final_valid='false',failure_reason='',reasons_json='[]',simulation_time_s='1.0',warning_count='0')
            for k in m.OP_CHECKS:v[k]='pass'
            if opfail:v['saturation_pass']='fail'
            if extractfail:v['op_data_pass']='fail'
            v['dc_operating_valid']=m.dc_status(v);v['numeric_op_pass']=m.boolean(m.numeric_op_ok(v)); preserve=m.run_failed(v)
            circuit=dict.fromkeys(m.schemas()['circuit_op'],''); circuit['sample_id']=sid
            mos=[]
            for dev in top['devices']:
                q=dict.fromkeys(m.schemas()['mos_op'],'');q.update(sample_id=sid,device_name=dev['name']);mos.append(q)
            h=None if invalid else (1+idx/4000)/(1+1j*m.core.GRID/(10e9+idx*1e6))
            if h is not None: ids.append(sid);arr.append(h)
            manifest=dict(p,topology='SD-CTLE',stage=m.STAGE,batch_id=b,sampling_group=r['sampling_group'],random_seed=m.SEED,group_seed=r['group_seed'],sampling_method='lhs',sampling_config_version='v01',include_in_formal_stage4='true',run_status=v['run_status'],spectre_status='completed',ac_data_pass=v['ac_data_pass'],op_data_pass=v['op_data_pass'],numeric_op_pass=v['numeric_op_pass'],diagnostics_retained=m.boolean(preserve),diagnostics_path='diagnostics/'+sid if preserve else '',sampling_origin=r['origin'],group_row=r['group_row'],batch_shuffle_seed=r['batch_shuffle_seed'],batch_assignment_seed=r['batch_shuffle_seed'],exploratory_group=m.boolean(r['sampling_group']=='high_frequency_long_channel'))
            for k,rs in [('parameters',[p]),('mos_op',mos),('circuit_op',[circuit]),('validation',[v]),('sampling_manifest',[manifest]),('response_metrics',[m.response_metrics(sid,h)])]:tables[k].extend(rs)
            if preserve:
                d=root/'_work_tmp'/sid;d.mkdir();(d/'console.log').write_text('synthetic failure')
        cp=m.checkpoint(root,b); staging=root/'_checkpoints'/('.test_'+b);staging.mkdir(); a=m.write_data(staging/'data',tables,ids,arr);m.verify_data(staging/'data',rows,top,tables,a); summary=m.make_summary(root,staging/'data',rows,tables);summary['batch_id']=b;m.atomic_json(staging/'summary.json',summary);m.commit_directory(staging,cp);m.verify_publication(root,cp,rows,top)
        print('PASS checkpoint '+b,flush=True)
    real=m.atomic_json
    def interrupted(path,obj):
        if path==root/'summary.json': raise RuntimeError('injected post-data publish interruption')
        return real(path,obj)
    m.atomic_json=interrupted
    try:m.merge(root);raise AssertionError('expected interruption')
    except RuntimeError as e:assert 'injected' in str(e)
    finally:m.atomic_json=real
    assert (root/'data').is_dir() and not (root/'summary.json').exists() and m.all_committed(root)
    print('PASS injected final publication interruption; all checkpoints retained',flush=True)
    final=m.merge(root); assert final['planned_count']==4000 and final['ac_valid_count']==3996 and len(final['batch_summaries'])==8 and final['cleanup_status']=='pending'
    assert m.all_committed(root); hashes=final['data_sha256']; assert m.merge(root)['data_sha256']==hashes
    print('PASS recovery after interruption, final 4000 records, 3996 responses, idempotent merge',flush=True)
    real_rm=m.remove_tree_retry
    def failed_rm(path):
        if path==root/'_checkpoints':
            shutil.rmtree(str(m.checkpoint(root,'001')));raise OSError(errno.ENOTEMPTY,'injected checkpoint deletion interruption')
        return real_rm(path)
    m.remove_tree_retry=failed_rm
    try:m.cleanup_final(root);raise AssertionError('expected cleanup failure')
    except OSError as e:assert e.errno==errno.ENOTEMPTY
    finally:m.remove_tree_retry=real_rm
    assert m.verify_final(root)['data_sha256']==hashes and m.verify_final(root)['cleanup_status']=='pending'
    f=m.cleanup_final(root);assert f['cleanup_status']=='complete' and f['data_sha256']==hashes and not (root/'_checkpoints').exists();assert all(x['cleanup_status']=='complete' for x in f['batch_summaries'])
    assert m.verify_final(root)['integrity_verified'] and m.cleanup_final(root)['data_sha256']==hashes
    print('PASS cleanup interruption and retry, data hashes preserved; no checkpoints/work left; diagnostic records retained',flush=True)
    with np.load(str(root/'data'/'ac_response.npz'),allow_pickle=False) as z: print('NPZ',z['sample_ids'].dtype,z['H_real'].shape,z['H_imag'].shape,z['sample_ids'][0],z['sample_ids'][-1],flush=True)
    print('SUMMARY',json.dumps({k:f[k] for k in ('planned_count','attempted_count','ac_valid_count','numeric_op_pass_count','failed_count','cleanup_status','integrity_verified')}),flush=True)
    assert all(b'\r\n' not in (root/'data'/k).read_bytes() for k in m.DATA_FILES if k.endswith('.csv'))
    with (root/'data'/'validation.csv').open('a') as fh: fh.write('corruption\n')
    try:m.verify_final(root);raise AssertionError('expected corruption error')
    except ValueError:pass
    print('PASS LF CSV and corruption detection',flush=True)
