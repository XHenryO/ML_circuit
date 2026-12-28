"""Offline A1 checker. Python 3.11+, NumPy and pandas. Does not import the project."""
from pathlib import Path
import json, hashlib
import pandas as pd
import numpy as np
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def verify(p):
    lines=(p/'checksums.sha256').read_text().splitlines()
    got=set()
    for line in lines:
        h,k=line.split('  ',1)
        assert (p/k).resolve().is_relative_to(p.resolve()) and digest(p/k)==h and k not in got,k
        got.add(k)
    files=pd.read_csv(p/'FILES.csv')
    assert files.path.is_unique and set(files.path)|{'FILES.csv'}==got
    for a in files.itertuples():assert digest(p/a.path)==a.sha256 and (p/a.path).stat().st_size==a.size
def run(p):
    if not __debug__:raise RuntimeError('Use normal Python with assertions')
    verify(p)
    def read(n):return json.loads((p/n).read_text(encoding='utf8'))
    def tab(n):return pd.read_csv(p/(n+'.csv'),float_precision='round_trip')
    m=read('candidate_manifest.json')
    assert digest(p/'candidate_manifest.json')==read('deployment_sha256.json')['inverse_e1b04a_candidates.json']
    assert len(set(m['streams'].values()))==5 and m['config']['fc']==20 and m['config']['sps']==8
    a=tab('candidate_parameters')
    names=m['production']['order']
    assert len(a)==a.simulation_uid.nunique()==a.candidate_uid.nunique()==len(a[names].drop_duplicates())==24
    assert len(tab('initial_candidates'))==a.anchor_uid.nunique()==6
    assert set(tab('deck_audit').simulation_uid)==set(a.simulation_uid)
    for g in m['candidates']:
        v=a[a.candidate_uid==g['candidate_uid']].iloc[0]
        np.testing.assert_array_equal(v[names].values.astype(float),[g['parameters_si'][k] for k in names])
        assert v.simulation_uid==m['candidate_to_simulation'][g['candidate_uid']]
        assert g['coefficient_sha256']==read('model_registry.json')['CTLE-IND']['sha256']
    grad=tab('gradient_validation')
    assert len(grad)==126 and ((grad.absolute<=1e-8)|(grad.scaled<=1e-4)).equals(grad.passed)
    assert grad[grad.step==1e-5].passed.all()
    z=tab('perturbation_details')
    assert len(z)==126 and not z.boundary_hit.any()
    for u,q in z.groupby('candidate_uid'):
        np.testing.assert_allclose(np.linalg.norm(q.dz),q.realized_step,atol=1e-12)
        grad=tab('gradient_values').set_index(['anchor_uid','parameter'])
        np.testing.assert_allclose(sum(x.dz*grad.loc[x.anchor_uid,x.parameter].grad_z for x in q.itertuples()),q.actual_gradient_dot_delta,atol=1e-12)
    raw=tab('prediction_metrics')
    assert len(raw)==144 and set(raw.seed)==set(m['config']['seeds']['test'])
    assert raw.groupby(['candidate_uid','mode']).seed.nunique().eq(3).all()
    assert raw[raw['mode']=='F'].groupby('anchor_uid')[['time','gain','bias']].nunique().eq(1).all().all()
    for a in tab('direction_comparison').itertuples():
        v=raw[(raw.anchor_uid==a.anchor_uid)&(raw['mode']==a.mode)].groupby('version').mse.mean()
        for k,x in v.items():assert abs(getattr(a,k)-x)<1e-11
    freq=tab('prediction_frequency')
    assert len(freq)==24*1201 and freq.groupby('candidate_uid').frequency_hz.nunique().eq(1201).all()
    print('A1 PASS: 6 anchors / 24 decks / 126 FD / 144 receiver rows / 28824 frequency samples')
    if (p/'A3').exists():
        verify(p/'A3')
        x=tab('A3/communication_metrics').groupby(['anchor_uid','mode','version']).mse.mean()
        for a in tab('A3/gradient_transfer').itertuples():
            np.testing.assert_allclose(a.delta,x[a.anchor_uid,a.mode,a.version]-x[a.anchor_uid,a.mode,'BASE'],atol=1e-10,equal_nan=True)
        print('A3 signatures and paired deltas OK')
if __name__=='__main__':run(Path(__file__).resolve().parent)

