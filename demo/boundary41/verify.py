"""Independent file-level audit with NumPy, without loading a model."""
import sys,hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
D=Path(__file__).resolve().parents[1]
R=D/'results/inverse/STEP4A_1'/sys.argv[1]
O=D/'results/inverse/STEP4A/run_20261219T145748Z'
A=D/'reports/inverse_step4a_1_boundary_analysis'
T=A/'tables'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def load(path):return json.loads(path.read_bytes())
def csv(path):return pd.read_csv(path,float_precision='round_trip')
def rms(v):return np.sqrt(np.mean(v*v,axis=-1))
s=load(R/'run_metadata.json')
assert sha(D/s['checkpoint'])==s['checkpoint_sha256']
assert sha(O/'spectre_candidate_manifest.json')==s['signature']['baseline']
assert sha(R/'targets.npz')==sha(O/'targets.npz') and sha(R/'targets.csv')==sha(O/'targets.csv')
assert all(sha(O/k)==h for k,h in load(O/'spectre_candidate_manifest.json')['files'].items())
assert all(sha(D/'inverse'/k)==h for k,h in load(O/'run_metadata.json')['inverse_sources'].items())
for k,h in s['identity']['data']['files'].items():
    if k!='gnn_test_data.pt':assert sha(D/'dataset_4abc'/k)==h
assert sha(D/'configs/inverse_step4a.yaml')==sha(O/'optimization_config.yaml')
idx=['target_uid','topology','method','start','init_uid']
base=csv(O/'all_starts.csv').set_index(idx).sort_index()
data=np.load(O/'targets.npz')
core=(data['hz200']>=1e10)&(data['hz200']<=4e10)
assert len(data['hz200'])==200 and core.sum()==20
assert (csv(O/'targets.csv').groupby(['topology','category']).size().unstack()[['core','ordinary','difficult']].values==[6,2,2]).all()
result={};uids=set(); oldids=set(csv(O/'candidate_results.csv').candidate_uid)
for path in sorted(R.glob('B?_*/')):
    b=path.name[:2]
    c=load(path/'candidate_manifest.json')
    assert all(sha(path/k)==v for k,v in c['files'].items())
    x=csv(path/'all_starts.csv')
    z=x.set_index(idx).sort_index()
    assert z.init_si.equals(base.init_si)
    if b=='B0':
        for k in ['selected','rmse','best_iteration','loss_db2','quantized_si']:
            assert z[k].equals(base['full_rmse_db' if k=='rmse' else k]),k
    u=csv(path/'candidate_results.csv')
    pr=np.load(path/'predictions.npz')
    assert np.array_equal(pr['candidate_uid'],u.candidate_uid)
    assert np.array_equal(u.candidate_uid,[v['candidate_uid'] for v in c['candidates']])
    assert len(u)==80 and u.candidate_uid.nunique()==80 and not uids.intersection(u.candidate_uid)
    if b!='B0':assert not oldids.intersection(u.candidate_uid)
    uids.update(u.candidate_uid)
    limits=csv(path/'parameter_bounds.csv')
    if b=='B2':assert limits.groupby(['topology','field'])[['xmin','xmax']].nunique().eq(1).all().all()
    for item,q in zip(c['candidates'],u.itertuples()):
        assert item['parameters_si']==json.loads(q.quantized_si)
        assert item['design_sha256']==sha(D/'dataset_4abc'/q.topology/'design.json')
    for r in x.itertuples():
        design=load(D/'dataset_4abc'/r.topology/'design.json')
        q=json.loads(r.quantized_si)
        assert list(q)==design['order']
        for p in design['parameters']:
            k=p['field'];v=q[k]
            assert 0<json.loads(r.min_si)[k]*(1-1e-11)<=v<=json.loads(r.max_si)[k]*(1+1e-11)
            if p.get('step'):assert abs(v/p['step']-round(v/p['step']))<1e-8
    err=pr['quantized_db']-data['target_db'][[list(data['target_uid']).index(t) for t in u.target_uid]]
    np.testing.assert_allclose(rms(err),u.rmse,rtol=0,atol=1e-10)
    np.testing.assert_allclose(rms(err[:,core]),u.core,rtol=0,atol=1e-10)
    np.testing.assert_allclose((rms(err)**2+rms(err[:,core])**2)/2,u.loss_db2,rtol=0,atol=1e-10)
    assert set(x.groupby(['target_uid','method']).loss_db2.idxmin())==set(x[x.selected].index)
    h=csv(path/'optimization_history.csv')
    assert len(h)==48240 and np.array_equal(h.iteration,np.tile(np.arange(201),240))
    assert np.array_equal(h.loss_db2.to_numpy().reshape(240,-1).argmin(1),x.best_iteration)
    p=csv(path/'projection_history.csv')
    assert len(p)==384000
    v=p.merge(limits[['target_uid','method','start','field','zmin','zmax']],on=['target_uid','method','start','field'],validate='many_to_one')
    assert np.allclose(v.proposed.clip(v.zmin,v.zmax),v.after,atol=1e-12,rtol=0)
    assert v.projected.sum()==x.projection_count.sum()
    f=csv(T/'regular_method_comparison.csv')
    for m,g in u[u.category!='difficult'].groupby('method'):
        assert abs(g.rmse.mean()-f[(f.method==m)&(f.boundary==b)]['mean'].item())<1e-10
    result[b]=dict(starts=len(x),candidates=len(u),states=len(h),projection_dimensions=len(p),manifest_sha256=sha(path/'candidate_manifest.json'))
assert len(uids)==240
figs=list((A/'figures').glob('*.png'))
assert len(figs)==13
for p in figs:
    assert p.with_suffix('.pdf').read_bytes().startswith(b'%PDF')
    with Image.open(p) as im:
        assert im.info['dpi'][0]>=299
        im.verify()
result.update(status='PASS',model_and_sources_unchanged=True,new_states=96480,new_updates=96000,
    new_candidates=160,figures=len(figs),spectre_runs=0,analysis_sources={f.name:sha(f) for f in Path(__file__).parent.glob('*.py')})
for root in [R,A]:(root/'verification.json').write_text(json.dumps(result,indent=2))
print(result)
