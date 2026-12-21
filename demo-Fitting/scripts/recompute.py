"""Offline replay using only this directory. Python 3.11+, NumPy, optionally torch."""
from pathlib import Path
import sys,csv,hashlib,json,collections
import numpy as np
root=Path(__file__).resolve().parents[1]
base=root/'results/inverse/STEP_C3A/FITTING-C3A-01'
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rows(p):
    with open(p,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def data(k):return rows(base/(k+'.csv'))
def read(k):
    a={}
    for path in sorted((base/'curves').glob(k+'-*.csv')):
        with path.open(encoding='utf8',newline='') as f:
            src=csv.reader(f)
            assert next(src)==['candidate_uid','target_uid']+[f'db_{j:03d}' for j in range(200)]
            for uid,t,*y in src:
                assert uid not in a and len(y)==200
                a[uid]=(t,np.array(y,float))
    return a
manifest=root/'FILES.csv'
if manifest.exists():
    files=rows(manifest)
    for r in files:
        p=root/r['path']
        assert sha(p)==r['sha256'] and p.stat().st_size==int(r['bytes']),p
    print('file hashes',len(files))
reg=json.loads((root/'models/model_registry.json').read_text())
assert len(reg)==4
for t,c in reg.items():
    file=root/'models'/t/'coefficients.json'
    assert sha(file)==c['sha256']
    params=json.loads(file.read_text())['theta']
    assert len(params['C8'] if c['model']=='C8' else params)==c['count']
freq=data('frequency')
hz=np.array([float(r['hz']) for r in freq])
core=(hz>=1e10)&(hz<=4e10)
w=np.array([float(r['weight']) for r in freq])
assert np.array_equal(core,[r['core']=='True' for r in freq]) and core.sum()==20
assert np.array_equal(w,.5/200+core*(.5/core.sum()))
truth=read('targets')
assert set(truth)=={r['target_uid'] for r in data('targets')} and len(truth)==40
assert len(data('initializations'))==240
assert len(data('B1_bounds'))==len(data('B2_bounds'))==1920
assert len(data('snapshots'))==7680
assert len(data('parameter_diagnostics'))==15360
groups=collections.defaultdict(list)
everything={};delta=[];gaps=[];cross={r['candidate_uid']:r for r in data('cross_evaluation')}
assert len(cross)==1280
forward=collections.defaultdict(list)
for tag,d in [('C',base),('GNN',root/'historical' if (root/'historical').is_dir() else root.parent/'demo/results/inverse/STEP4A_2/run_20261220T160139Z')]:
    results=rows(d/'candidate_results.csv')
    starts=rows(d/'all_starts.csv')
    assert len(starts)==1920 and len(results)==640
    batches=collections.defaultdict(list)
    for a in starts:batches[a['batch'],a['budget']].append(a)
    assert len(batches)==640
    official={v['candidate_uid'] for v in results}
    for batch in batches.values():
        assert len(batch)==3
        win=min(batch,key=lambda r:(float(r['loss_db2']),int(r['start'])))
        assert win['candidate_uid'] in official and win['selected']=='True'
    own=read(tag+'_self');other=read(tag+'_cross')
    assert set(own)==set(other)==official
    for r in results:
        cid=r['candidate_uid'];t,y=own[cid]
        assert t==r['target_uid']==other[cid][0]==cross[cid]['target_uid']
        assert all(r[k]=='PENDING_SPECTRE' for k in ['actual_rmse','surrogate_rmse','numeric_op','power'])
        target=truth[t][1]
        e=(y-target)**2;g=(other[cid][1]-target)**2
        observed=np.sqrt([e.mean(),e[core].mean(),e@w,e[hz<=1e8].mean(),e[hz>4e10].mean()])
        delta.extend(abs(observed[:4]-np.array([r[col] for col in ['rmse','core','weighted','lf']],float)))
        gaps.extend(abs(np.sqrt([g.mean(),g[core].mean(),g@w,((y-other[cid][1])**2).mean()])-np.array([cross[cid][col] for col in ['cross_full','cross_core','cross_weighted','gap_full']],float)))
        ids=(r['method'],r['boundary'],r['budget'])
        groups[ids].append((t,observed,r['topology']))
        everything[cid]=observed
        params=json.loads(r['quantized_si'])
        assert list(params)==reg[r['topology']]['order']
        forward[r['topology']].append((list(params.values()),y if tag=='C' else other[cid][1]))
        if tag=='C':
            for key in ['initial_rmse','continuous_rmse','instant_rmse','best_iteration','quantization_db2']:assert r[key]!=''
            delta.append(abs(observed[4]-float(r['high'])))
assert len(groups)==32 and max(delta)<1e-10 and max(gaps)<1e-10
members=collections.defaultdict(set)
for r in data('membership'):
    if r['included']=='True':members[r['scope']].add(r['target_uid'])
def sub(r):
    return np.stack([v for t,v,top in groups[r['method'],r['boundary'],r['budget']] if t in members[r['scope']] and r['topology'] in ['All',top]])
for r in data('summary'):
    a=sub(r)
    assert len(a)==int(r['n'])
    np.testing.assert_allclose(a.mean(0),[float(r[k]) for k in ['rmse','core','weighted','lf','high']],atol=1e-11,rtol=0)
rates=0
for r in data('thresholds'):
    if r['band']=='consensus':continue
    a=sub(r)
    v={'full':a[:,0],'core':a[:,1],'both':a[:,:2].max(1)}[r['band']]
    ok=v<=float(r['threshold'])
    assert ok.sum()==int(r['count']) and abs(ok.mean()*100-float(r['percent']))<1e-10
    rates+=1
print('PASS: 40 targets, 1280 candidates, 2560 response curves, 32 conditions,',len(data('summary')),'summary rows,',rates,'rate rows, max error',max(delta),max(gaps))
if '--forward' in sys.argv:
    sys.path.insert(0,str(root))
    import torch
    from models import predict_response
    torch.set_num_threads(1)
    err=0
    for top,v in forward.items():
        x,y=map(np.stack,zip(*v))
        err=max(err,abs(predict_response(top,x,hz).numpy()-y).max())
    assert err<1e-10
    print('PASS: 1280 Model C forward curves, max dB difference',err)
