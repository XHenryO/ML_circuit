"""Synthetic numerical checks only; does not require or simulate circuit data."""
import numpy as np
from types import SimpleNamespace
from stage4ab_joint_analysis import pair, fixed_dist, circ, MT, PT, strat_order
rng=np.random.default_rng(42);n=16;nf=1201
r=rng.normal(size=(n,nf)); i=rng.normal(size=(n,nf));r[1]=r[0];i[1]=i[0];r[2]=-r[0];i[2]=-i[0]
f=np.logspace(5,11,nf);m=20*np.log10(np.hypot(r,i));p=np.arctan2(i,r)
D=SimpleNamespace(r=r,i=i,m=m,p=p,args=SimpleNamespace(chunk_size=3),band=lambda b:np.arange(nf))
q=np.arange(8);z=np.arange(16)
for mode in ('raw','offset'):
    a=pair(D,q,z,mode=mode)
    mp=p if mode=='raw' else circ(p-p[:,:1])
    dm=np.sqrt(np.mean((m[q,None,:]-m[None,z,:])**2,axis=2));dp=np.rad2deg(np.sqrt(np.mean(circ(mp[q,None,:]-mp[None,z,:])**2,axis=2)))
    selfmask=q[:,None]==z[None,:];dm[selfmask]=np.inf;dp[selfmask]=np.inf
    np.testing.assert_allclose(a['mag'],dm.min(1),atol=1e-10)
    np.testing.assert_allclose(a['phase'],dp.min(1),atol=1e-10)
    for h,th in enumerate(MT):np.testing.assert_allclose(a['joint_phase'][:,h],np.where(dm<=th,dp,np.inf).min(1),atol=1e-10)
    np.testing.assert_array_equal(a['candidate_count_1_10'],((dm<=1)&(dp<=10)).sum(1))
    assert (a['joint_phase'][0,3]<1e-10)
q=np.array([0,2,4]);z=np.array([1,3,5,6,7]);a,j=fixed_dist(D,q,z,'all');dm=np.sqrt(np.mean((m[q,None,:]-m[None,z,:])**2,axis=2));dp=np.rad2deg(np.sqrt(np.mean(circ(p[q,None,:]-p[None,z,:])**2,axis=2)));np.testing.assert_allclose(a,dm,atol=1e-10);np.testing.assert_array_equal(j,(dm<=1)&(dp<=10))
assert len(np.unique(strat_order(np.array(['x','y','x','x']),rng)))==4
print('PASS: exact magnitude, circular phase, constant-offset ablation, joint thresholds, self exclusion, candidate counts, fixed reference matrices')
