"""Paired stationary lines and immutable NRZ recipes."""
from pathlib import Path
import numpy as np
from scipy import fft
from ..signals import pam,digest
from ..store import ROOT,read,write,sha,key,rows
from .physics import RS,ac,polynomials


def legacy(c):
    rid = c['legacy']
    old = ROOT/'runs/e1_initial'/rid
    rev = ROOT/'review/e1_initial'/rid
    m = read(old/'manifest.json')
    q = read(rev/'manifest.json')
    failures = []
    for folder,files in [(old,m['files']),(rev,rows(rev/'FILES.csv'))]:
        for item in files:
            f = folder/item['path']
            if not f.is_file() or f.stat().st_size!=int(item['bytes']) or sha(f)!=item['sha256']:
                failures.append(f.relative_to(ROOT).as_posix())
    if sha(old/'checks/sps.csv')!=sha(rev/'sps.csv'):
        failures.append('sps.csv')
    # Exported evidence uses portable paths while the original refers to run artifacts.
    def comparable(folder,file):
        records = rows(file)
        for item in records:
            if not (folder/item.pop('evidence')).is_file():
                failures.append('broken evidence '+str(file))
        return records
    if comparable(old,old/'checks/checks.csv')!=comparable(rev,rev/'checks.csv'):
        failures.append('checks.csv')
    if (m['run_id']!=rid or m['status']!='completed' or q['run_manifest_sha']!=sha(old/'manifest.json')
            or sha(old/'resolved_config.json')!=sha(rev/'resolved_config.json')):
        failures.append('reference provenance')
    if failures:
        raise ValueError(failures)
    cfg = read(rev/'resolved_config.json')
    n,g,top = cfg['checks']['sps_symbols'],cfg['guard'],max(cfg['checks']['sps'])
    rng = np.random.default_rng([cfg['checks']['seed'],4])
    splits = []
    for _ in range(3):
        x = pam(rng.integers(0,2,(n+2*g,2),dtype=np.uint8))
        rng.normal(size=len(x)*top+256)
        splits.append(x)
    source = dict(id=rid,manifest_sha=sha(old/'manifest.json'),files_sha=sha(rev/'FILES.csv'),
                  source_sha=sha(old/'source/src/e2e/checks.py'),artifacts=len(m['files']),
                  review_items=len(rows(rev/'FILES.csv')),n=n,guard=g,top=top,seed=cfg['checks']['seed'],
                  stream=[digest(x) for x in splits],valid=[g,g+n],split='third',sps_sha=sha(rev/'sps.csv'))
    return splits,g,source,{int(v['sps']):float(v['href_nrmse']) for v in rows(rev/'sps.csv')}


def data(c,seed,split,root=ROOT,expected=None):
    n,g = c['length'][split],c['guard']
    stream = [seed,1 if split=='cal' else 2,501]
    bits = np.random.default_rng(stream).integers(0,2,(n+2*g,2),dtype=np.uint8)
    x = pam(bits)
    rec = dict(generator=c['generator'],experiment_id=c['experiment_id'],seed=seed,split=split,stream=stream,
               shape=list(x.shape),units='UI / normalized amplitude',source_hz=c['rs_hz'],
               target_hz=[s*c['rs_hz'] for s in c['sps']+[c['support']]+c['fine']+c['fine_40']],
               valid=[g,g+n],symbol_sha=digest(x),bits_sha=digest(bits),dtype='float64',sample=x[g:g+8].tolist(),
               time_zero='x[0] left edge',rng='PCG64',guard=g)
    did = 'd'+key(rec)[:16]
    rec['dataset_id'] = did
    p = root/'data'/c['stage']/did/'manifest.json'
    if expected and expected!=did:
        raise ValueError('wrong dataset ID')
    if expected or p.parent.exists():
        if read(p)!=rec:
            raise ValueError('data recipe mismatch '+did)
    else:
        p.parent.mkdir(parents=True,exist_ok=False)
        write(p,rec)
    return x,rec


def harmonic(c,seed,split,fc,eq,clean,g,n,s):
    spec = c['noise']
    period = spec['period_ui']
    bins = np.arange(1,int(period*spec['band_hz']/RS))
    if period<=n+2*g or bins[-1]>=period*min(c['sps'])//2:
        raise ValueError('noise period or bandwidth')
    stream = [seed,1 if split=='cal' else 2,502]
    rng = np.random.default_rng(stream)
    var = spec['power']*10**(-spec['snr_db']/10)
    a,b = rng.normal(size=(2,len(bins)))*np.sqrt(var/len(bins))
    coeff = a-1j*b
    f = bins*(RS/period)
    h = ac(polynomials(fc,eq)[1],f)
    def make(v):
        # Only positive bins, with the negative side supplied by irfft.
        return fft.irfft(np.r_[0j,v]*(period*s/2),n=period*s)[:(n+2*g)*s].copy()
    raw,ref = make(coeff),make(coeff*h)
    # Check the continuous sum at distinct physical times.
    ii = np.array([0,13*s+1,g*s+11,(g+n-1)*s])
    basis = np.exp(2j*np.pi*np.outer(ii/(s*RS),f))
    err = max(np.max(abs((basis@coeff).real-raw[ii])),np.max(abs((basis@(coeff*h)).real-ref[ii])))
    sample = raw[g*s:(g+n)*s:s//4]
    clean = clean[g*s:(g+n)*s:s//4]
    def corr(lag):
        return float(sample[lag:]@sample[:-lag]/(sample@sample))
    record = dict(stream=str(stream),period_ui=period,lines=len(f),first_hz=f[0],last_hz=f[-1],
                  one_sided_psd=var/len(bins)/(RS/period),expected_variance=var,
                  coefficient_sha=digest(coeff),phase_rad_first4=str(np.angle(coeff[:4]).tolist()),
                  measured_variance=np.var(sample),injection_snr_db=10*np.log10((clean@clean)/(sample@sample)),
                  rho_quarter=corr(1),rho_half=corr(2),rho_ui=corr(4),rho_64ui=corr(256),check=err,
                  common_sha=digest(sample))
    return raw,ref,record
