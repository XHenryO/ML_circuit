from .model import *

def measure(a,signal):
    cf=tuple(a['fixed'])
    cr=tuple(calibrate(signal(CAL),target(CAL),S))
    pulse=signal(None)
    fits={'F':cf,'R':cr}
    receivers=[dict(**info(a),mode=mode,d=d,delay_ui=d//S,phase=d%S,time_ui=d/S,gain=g,bias=b,
        threshold1=-2,threshold2=0,threshold3=2) for mode,(d,g,b) in fits.items()]
    results=[];waves=[]
    for seed in TEST:
        y=signal(seed)
        waves.append(y)
        for mode,fit in fits.items():
            m=rx(y,pulse,seed,fit)
            must(np.isfinite([m[k] for k in ['mse','time','gain','eh','ew','ber']]).all(),'invalid receiver')
            results.append(dict(**info(a),seed=seed,mode=mode,**m))
    return results,receivers,np.array(waves)
def describe(f,h):
    db=20*np.log10(abs(h))
    angle=np.angle(h,deg=True)
    idx=db.argmax()
    j=np.argmin(abs(f-28e9))
    return dict(low_db=db[0],peak_db=db[idx],peak_hz=f[idx],near28_hz=f[j],near28_db=db[j],near28_deg=angle[j])
def predict(r):
    rows=read(r/'candidates/plan.json')
    out=r/'predictions'
    with np.load(DB/'ac_response.npz',allow_pickle=False) as source:f=source['frequency']
    rec=[];met=[];freq=[];desc=[];waves=[];eyes=[]
    for a in rows:
        x=np.array([a['parameters_si'][k] for k in ORDER])
        must(legal(x),'illegal forward')
        h,poles=frequency(x,f)
        freq.append(h)
        q=describe(f,h)
        exact=ac(pair(x),np.array([28e9]))[0]
        desc.append(dict(**info(a),**q,exact28_db=20*np.log10(abs(exact)),exact28_deg=np.angle(exact,deg=True),stable=True,
            poles_rad_s=json.dumps([[v.real,v.imag] for v in poles]),gradient_stream_loss=objective(x,a['fixed'])))
        m,b,w=measure(a,lambda seed:trace(x,seed))
        met+=m;rec+=b;waves.append(w)
        eyes.append(pd.DataFrame(dict(candidate_uid=a['candidate_uid'],time_ui=np.arange(128*S)/S,raw=w[0,80*S:208*S])))
    save(met,out/'prediction_metrics.csv')
    save(rec,out/'receiver_settings.csv')
    save(desc,out/'prediction_summary.csv')
    save(pd.concat(eyes),out/'eye_samples.csv')
    ids=[a['candidate_uid'] for a in rows]
    h=np.asarray(freq)
    np.savez_compressed(out/'prediction_frequency.npz',sample_ids=ids,frequency=f,H_real=h.real,H_imag=h.imag,
        magnitude_db=20*np.log10(abs(h)),phase_deg=np.angle(h,deg=True))
    np.savez_compressed(out/'test_waveforms.npz',sample_ids=ids,seeds=TEST,raw=waves)
    save(pd.concat([pd.DataFrame(dict(candidate_uid=uid,frequency_hz=f,H_real=v.real,H_imag=v.imag,
        magnitude_db=20*np.log10(abs(v)),phase_deg=np.angle(v,deg=True))) for uid,v in zip(ids,h)]),out/'prediction_frequency.csv')
    manifest=production()
    for a in rows:
        a['candidate_ids']=a['candidate_uid']
        a['context_sha256']=key(manifest)
        a['coefficient_sha256']=C['coef']
    frozen=dict(experiment=C['experiment'],run_id=r.name,topology=T,config=C,production=manifest,streams=streams(),candidates=rows,
        candidate_to_simulation={a['candidate_uid']:a['simulation_uid'] for a in rows},
        hashes={p.relative_to(r).as_posix():sha(p) for sub in ['selection','gradients','candidates','predictions'] for p in sorted((r/sub).glob('*')) if p.is_file()})
    write(out/'candidate_manifest.json',frozen)
    write(out/'candidate_mapping.json',frozen['candidate_to_simulation'])
    save(status_rows(rows),out/'planned_status.csv')
