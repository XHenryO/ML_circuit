"""Read-only contract for a separately versioned replacement. No V2 prediction in this release."""
from .audit import *
from .store import verify
from .base import sequence
from ..signals import digest

def locked_inputs(folder,benchmark_id):
    folder=Path(folder)
    verify(folder)
    cfg=read(folder/'benchmark_manifest.json')
    check(folder/'designs.csv',cfg['designs_sha'])
    assert cfg['benchmark_id']==benchmark_id
    for seed,hs in cfg['symbols'].items():
        assert hs==[digest(sequence(int(seed),j)) for j in [0,1]]
    for p,h in cfg['ac_sha'].items():check(ROOT.parent/p,h)
    return pd.read_csv(folder/'designs.csv',float_precision='round_trip'),cfg

def replacement_inputs(folder,benchmark_id,registry,version,registry_sha256):
    """Yield the exact paired SI inputs. A separate new stage must provide the actual model evaluator."""
    if version==V or not version.strip():raise ValueError('unique replacement version required')
    check(Path(registry),registry_sha256)
    designs,cfg=locked_inputs(folder,benchmark_id)
    spec=read(Path(registry))
    for t,group in designs.groupby('topology',sort=False):
        g=spec[t]
        check(Path(registry).parent/t/'coefficients.json',g['sha256'])
        assert len(group)==500 and group.uid.is_unique
        yield t,group.uid.to_numpy(),group[g['order']].to_numpy(),cfg


def paired_cases(folder,benchmark_id,registry,version,registry_sha256,provider):
    """Stream future results into a separate caller-owned run. Never edit the V1 export.

    provider(topology, version, SI_batch, frequency_hz) returns two float64
    arrays, ascending numerator and complete denominator, one row per UID.
    provider must explicitly bind its own signed registry and parameters.
    """
    from .stage_b import case
    from .base import tf
    for t,ids,inputs,cfg in replacement_inputs(folder,benchmark_id,registry,version,registry_sha256):
        f,H,all_ids=ac_data(t)
        loc=pd.Index(all_ids).get_indexer(ids)
        if min(loc)<0:raise ValueError('unpaired UID')
        n,full=provider(t,version,inputs,f)
        if len(n)!=len(ids) or len(full)!=len(ids):raise ValueError('unpaired model output')
        for i,(uid,index) in enumerate(zip(ids,loc)):
            h=tf(np.asarray(n[i]),np.asarray(full[i]))
            if not np.isfinite(np.r_[h[0],h[1]]).all() or np.roots(h[1]).real.max()>=0:raise ValueError(uid)
            for fc in cfg['channels']:
                for seed,sps in cfg['sps'].items():
                    for record in case(h,f,H[index],fc,int(seed),max(sps)):
                        yield dict(**record,uid=uid,benchmark_id=benchmark_id,version=version)

