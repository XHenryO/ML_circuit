from .noise import *
from .recompute import run
from scipy.stats import t as student

def collect(r,v):
    for name in ['manifest','baseline','analytic','mc','analysis']:
        for p in (r/name).iterdir():
            if p.name in ['checksums.sha256','mc_inventory.csv','analytic_metrics.csv','analytical_seed.csv'] or p.name.startswith('random_'):continue
            assert not (v/p.name).exists()
            shutil.copyfile(p,v/p.name)
    shutil.copyfile(SRC/'recompute.py',v/'recompute.py')
    z=get(r/'analytic','analytic_metrics')
    # The complete historical P1 series is local plotting data.
    dump(v,'trajectory_p1',z.query("path=='P1'")[IX+['candidate_uid','cohort','rx','snr','expected','clean_mse','ber_theory','noise_mse','gain','time']])

def focus(r,d):
    ps=read(r/'manifest/experiment_manifest.json')['Ps']
    data=signal_data();refs=freqs()
    t=get(r/'analysis','communication_metrics').query("iteration==50 and path=='P3' and cohort=='test' and rx=='RX0' and snr=='clean'")
    sidx=t.set_index(['design','slot'])
    samples={}; coefficients={}; eyes=[]; pdf=[];aux=[]
    for row in t.itertuples():
        k=(row.design,row.slot)
        h=refs[row.design,row.candidate_uid]
        wave=waveform(data,h=h)
        y={seed:wave(seed) for seed in TEST}
        eps={seed:a.sampled(y[seed],(row.d,))*row.gain-data[seed][80:16464] for seed in TEST}
        samples[k]=(transfer('P3',h),row.d,row.gain,eps)
        u=propagate(shape(white(TEST[0],0),'P3'),samples[k][0])*ps**.5
        for s in ['clean','30','20','15']:
            z=row.gain*(y[TEST[0]]+u*ratio(s)**.5)
            start=640+row.d
            eyes.append(pd.DataFrame(dict(design=row.design,slot=row.slot,snr=s,ui=np.arange(1024)/8,corrected=z[start:start+1024])))
            target=data[TEST[0]][80:16464]
            for val in LEVEL:
                vals=z[start:start+16384*8:8][target==val]
                counts,edges=np.histogram(vals,bins=200,range=(-6,6))
                pdf.append(pd.DataFrame(dict(design=row.design,slot=row.slot,snr=s,level=val,
                   center=(edges[:-1]+edges[1:])/2,count=counts,population=len(vals))))
    dump(d,'eye_source',pd.concat(eyes));dump(d,'level_distributions',pd.concat(pdf))
    # Additional paired check initiated after observing endpoint rank reversals.
    # Use the 32 existing draws plus 96 new draws, never pool old draws twice.
    def component(item):
        seed,rep=item
        x=white(seed,rep)
        W=shape(x,'P3')*ps**.5
        vals=[]
        for (arm,i),(h,delay,gain,eps) in samples.items():
            y=a.sampled(propagate(W,h),(delay,))*gain
            e=eps[seed]
            z=e+.01**.5*y
            q=conditional(z+data[seed][80:16464],data[seed][80:16464],0.)[0]
            z2=e+ratio('25')**.5*y
            q2=conditional(z2+data[seed][80:16464],data[seed][80:16464],0.)[0]
            vals.append(dict(design=arm,slot=i,seed=seed,repeat=rep,clean=e@e/len(e),
                linear=2*(e@y)/len(e),quadratic=y@y/len(e),bit20=int(round(q*32768)),bit25=int(round(q2*32768))))
        return vals,dict(seed=seed,repeat=rep,white_hash=hash_stream(x))
    with ThreadPoolExecutor(N['workers']) as workers:
        for vals,hashes in workers.map(component,[(x,j) for x in TEST for j in range(128)]):
            aux.extend(vals);coefficients[hashes['seed'],hashes['repeat']]=hashes
    dump(d,'focus_seeds',list(coefficients.values()))
    trials=pd.DataFrame(aux)
    dump(d,'focus_moments',trials)
    for s in ['20','25']:
        actual=get(r/'analysis','communication_metrics')
        sel=actual[(actual.iteration==50)&(actual.snr==s)&(actual.path=='P3')&(actual.rx=='RX0')&(actual.cohort=='test')].set_index(['design','slot'])
        orig=trials[trials['repeat']<32].groupby(['design','slot']).agg(n=('bit'+s,'sum'),A=('clean','mean'),B=('linear','mean'),C=('quadratic','mean'))
        np.testing.assert_array_equal(orig.n,sel.loc[orig.index,'bit_errors'])
        np.testing.assert_allclose(orig.A+orig.B*ratio(s)**.5+orig.C*ratio(s),sel.loc[orig.index,'mc_mse'],atol=1e-12,rtol=0)
    draws=trials.groupby(['design','slot','repeat'])[['clean','linear','quadratic']].mean().sort_index()
    checks=[]
    cx=get(r/'analysis','crossing_snr').query("cohort=='test' and in_scan and t1==50 and t2==50")
    for row in cx.itertuples():
        z=draws.loc[(row.arm1,row.slot1)]-draws.loc[(row.arm2,row.slot2)]
        for shift in [-.5,0.,.5]:
            db=row.snr_db+shift
            losses=z.clean+z.linear*ratio(db)**.5+z.quadratic*ratio(db)
            h=student.ppf(.975,len(z)-1)*losses.std()/np.sqrt(len(z))
            expected=row.clean_delta+row.slope_delta*ratio(db)
            checks.append(dict(scope=row.scope,arm1=row.arm1,slot1=row.slot1,arm2=row.arm2,slot2=row.slot2,root=row.snr_db,
                offset_db=shift,snr_db=db,expected_gap=expected,mc_gap=losses.mean(),half95=h,
                resolves_sign=abs(losses.mean())>h,residual=losses.mean()-expected))
    dump(d,'crossing_mc',checks)
    counts=trials.groupby(['design','slot'],as_index=False)[['bit20','bit25']].sum()
    counts['bits']=128*3*32768
    dump(d,'focus_counts',counts)

def validation(r):
    with stage(r,'validation') as d:
        focus(r,d)
        cmd=[sys.executable,'-B','-m','pytest','-q','-p','e2e.e1b05.historical_tests']
        env=dict(os.environ,PYTHONPATH=str(ROOT/'src'),PYTEST_DISABLE_PLUGIN_AUTOLOAD='1',E1B04A_RUN=B['prior'],
                 E1B04B_RUN=PARENT,E1B04C_RUN=CR.name,E1B05_RUN=HR.name,CHECK_C_OUTPUT='yes',CHECK_05_OUTPUT='yes',E1B06A_RUN=r.name)
        proc=subprocess.run(cmd,cwd=ROOT,env=env,capture_output=True,text=True)
        txt(d,'pytest.log',' '.join(cmd)+'\n'+proc.stdout+proc.stderr)
        print(proc.stdout[-1100:],proc.stderr[-200:],flush=True)
        proc.check_returncode()
        v=r/('verify_'+uuid.uuid4().hex[:6]);v.mkdir()
        collect(r,v)
        errors=run(v)
        dump(d,'independent_recheck',errors)
        write(d/'recheck.json',dict(script=sha(SRC/'recompute.py'),rows=len(errors),maxima=errors.filter(regex='_abs$').max().to_dict()))

