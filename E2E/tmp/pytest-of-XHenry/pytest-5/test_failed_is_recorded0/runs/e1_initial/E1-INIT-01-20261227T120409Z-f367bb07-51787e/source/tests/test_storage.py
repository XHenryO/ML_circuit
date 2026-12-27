import pytest
from e2e.store import (ROOT,read,write,rows,target,reindex,dataset,get_run)
from e2e.signals import generate
from e2e.experiment import load_model
from e2e.cli import run,verify,reevaluate

C = read(ROOT/'configs/e1_initial/smoke.json')


def test_dataset_guard(tmp_path):
    _,r = generate(C,20,20,42,'iid')
    did = dataset(tmp_path,r)
    with pytest.raises(ValueError):
        dataset(tmp_path,r,'unrelated')
    f = target(tmp_path,'data',did)/'manifest.json'
    d = read(f)
    d['partitions']['test']['noise_sha']='bad'
    write(f,d)
    with pytest.raises(ValueError):
        dataset(tmp_path,r)
    f.unlink()
    with pytest.raises(FileNotFoundError):
        dataset(tmp_path,r)


def test_repeat_replay_and_corruption(tmp_path):
    c = dict(C,patterns={})
    first = run(tmp_path,c,'test 1')
    rid = first['run_id']
    second = run(tmp_path,c,'test 2',parent=rid)
    assert rid!=second['run_id'] and first['datasets']==second['datasets']
    assert second['parent_run_id']==rid
    def data(r):
        return rows(target(tmp_path,'runs',r)/'summary/metrics.csv')
    for a,b in zip(data(rid),data(second['run_id']),strict=True):
        assert a['raw_mse']==b['raw_mse'] and a['test_mse']==b['test_mse']
    model = first['models'][-1]
    did = model['training_dataset_id']
    cid = model['case_id']
    with pytest.raises(ValueError):
        load_model(tmp_path,model,rid,did,cid+'bad',42,'trainable_fir')
    with pytest.raises(ValueError):
        load_model(tmp_path,model,rid,'wrong',cid,42,'trainable_fir')
    replay = reevaluate(tmp_path,rid,cid,42,'trainable_fir',None,'test replay')
    assert data(replay['run_id'])[0]['test_mse']==data(rid)[-1]['test_mse']
    assert not verify(tmp_path,rid,True)
    (tmp_path/'index/models.csv').unlink()
    runs,models,ds = reindex(tmp_path)
    assert (len(runs),len(models),len(ds))==(3,8,1)
    checkpoint = tmp_path/model['weights']
    checkpoint.write_bytes(b'broken')
    assert any('damaged' in r for r in verify(tmp_path,rid))
    checkpoint.unlink()
    assert any('missing' in r for r in verify(tmp_path,rid))
    assert not verify(tmp_path,second['run_id'])
    out = target(tmp_path,'review',second['run_id'])
    (out/'metrics.csv').unlink()
    assert 'missing metrics.csv' in verify(tmp_path,second['run_id'])


def test_failed_is_recorded(tmp_path):
    with pytest.raises(ValueError):
        run(tmp_path,dict(C,guard=0),'invalid')
    m = reindex(tmp_path)[0][0]
    assert m['status']=='failed'
    assert (target(tmp_path,'runs',m['run_id'])/'logs/error.txt').exists()
