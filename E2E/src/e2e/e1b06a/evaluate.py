from .noise import *
def analytic(r):
    with stage(r,'analytic') as d:
        ps=read(r/'manifest/experiment_manifest.json')['Ps']
        data=signal_data()
        refs=freqs()
        states=both().sort_values(IX)
        recs=[];out=[];powers=[];reg=[];psd=[];adj=[]
        old=pd.concat([get(HV,x) for x in ['trajectory_prediction_metrics','checkpoint_prediction_metrics','per_seed_metrics']])
        old=old[old['mode']=='C_TG'].drop_duplicates(IP+['seed']).set_index(IP+['seed'],verify_integrity=True)
        assert len(old)==(612+184)*9
        def evaluate(row):
            vals=[];cal=[];nlog=[];examples=[];near=[]
            arm=row['design'];c=row['candidate_uid']
            hit=c in MATRIX
            for path in (('P1','P2','P3') if hit else ('P1',)):
                key=meta(row,path)
                w,model=source_waves(row,path,data,refs)
                h=transfer(path,model)
                bw=band(path)[1]
                b2=factor(h,path)
                noise=ps*b2
                fits=list(calibration(w(CAL),noise))
                d0=fits[0][2]
                imp=w(None)
                for rx,s,i,g,loss in fits:
                    v=noise*ratio(s)
                    isi=sum((imp[i+8*j]/imp[i])**2 for j in range(-24,25) if j)
                    cal.append(dict(**key,rx=rx,snr=s,d=i,time=i/8,integer=i//8,phase=i%8/8,gain=g,gain_abs=abs(g),
                        gain_db=20*np.log10(-g),bias=0.,cal_mse=loss,main=imp[i],isi=isi,output_var=v,
                        output_noise_rms=np.sqrt(v),calibrated_noise_rms=-g*np.sqrt(v),noise_mse=g*g*v,
                        noise_factor=b2,enhancement=g*g*b2,noise_slope=g*g*noise,noise_bw_hz=bw,ctle_enbw_hz=bw*b2/abs(h[0])**2))
                nlog.append(dict(**key,bw_hz=bw,noise_factor=b2,noise_gain_db=10*np.log10(b2),
                                 ctle_enbw_hz=bw*b2/abs(h[0])**2,dc=abs(h[0]),passed=True))
                if path=='P3' and row['iteration']==50:
                    idx=np.arange(0,len(F),64)
                    a0=abs(band(path)[0][idx])**2*ps*.01/bw
                    examples.append(pd.DataFrame(dict(**key,f_GHz=F[idx]/1e9,input_psd=a0,output_psd=a0*abs(h[idx])**2)))
                if path=='P3' and row['slot']==3:
                    Y=windows(w(CAL));t=a.target(CAL)
                    for i in range(d0-1,d0+2):
                        ui=Y[i];ag=ui@t/(ui@ui)
                        assert ag<0
                        for s in SNR:
                            near.append(dict(**key,snr=s,time=i/8,gain=ag,cal_expected=np.mean((ag*ui-t)**2)+ag*ag*noise*ratio(s)))
                for seed in SEEDS:
                    y=w(seed)
                    target=data[seed][80:16464]
                    signal_power=np.var(y[VALID])
                    rms=np.mean(y[VALID]**2)**.5
                    sampled={i:a.sampled(y,(i,)).copy() for i in {f[2] for f in fits}}
                    for rx,s,i,g,loss in fits:
                        u=sampled[i]*g
                        mse=np.mean((u-target)**2)
                        v=noise*ratio(s)
                        ber,ser=conditional(u,target,-g*np.sqrt(v))
                        vals.append(dict(**{k:key[k] for k in IP},rx=rx,snr=s,cohort=LABEL[seed],seed=seed,
                            clean_mse=mse,expected=mse+v*g*g,ber_theory=ber,ser_theory=ser,
                            output_signal_rms=rms,output_signal_power=signal_power))
            return vals,cal,nlog,examples,near
        with ThreadPoolExecutor(N['workers']) as pool:
            for i,(vals,cal,nlog,examples,near) in enumerate(pool.map(evaluate,states.to_dict('records')),1):
                out.extend(vals);recs.extend(cal);powers.extend(nlog);psd.extend(examples);adj.extend(near)
                if i%51==0:print('states',i,flush=True)
        t=pd.DataFrame(out);cal=pd.DataFrame(recs)
        assert len(t)==796*14*9 and not t.duplicated(KEY+['seed']).any()
        assert np.isfinite(t.select_dtypes('number')).all().all() and (t.ber_theory>=0).all()
        clean=t[(t.rx=='RX0')&(t.snr=='clean')].merge(cal[KEY+['d','gain','bias','isi']],on=KEY).set_index(IP+['seed'])
        base=old.loc[clean.index]
        reg=clean.copy()
        reg['mse_delta']=reg.expected-base.mse
        reg['bit_delta']=reg.ber_theory*32768-base.bit_errors
        reg['symbol_delta']=reg.ser_theory*16384-base.symbol_errors
        reg['d_delta']=reg.d-8*base.time;reg['gain_delta']=reg.gain-base.gain;reg['isi_delta']=reg.isi-base.isi
        assert reg.filter(regex='delta').abs().max().max()<1e-8 and not reg.bit_delta.any()
        assert (cal.bias==0).all() and (cal.gain<0).all()
        for arm in ARMS:
            base=t[(t.design==arm)&(t.iteration==0)].sort_values(['slot','path','seed','snr','rx'])
            cur=base[['expected','ber_theory','ser_theory']].values
            if arm=='05':np.testing.assert_array_equal(previous,cur)
            previous=cur
        means=t.groupby(KEY+['cohort'],as_index=False).mean(numeric_only=True).drop(columns='seed').merge(cal,on=KEY,validate='m:1')
        means['output_snr_db']=10*np.log10(means.output_signal_power/means.output_var.where(means.output_var>0))
        means['decision_sinr_db']=10*np.log10(5/means.expected)
        dump(d,'analytical_seed',t)
        dump(d,'analytic_metrics',means)
        dump(d,'clean_regression',reg.reset_index())
        dump(d,'receiver_calibration',cal)
        dump(d,'noise_power_metrics',powers)
        dump(d,'output_psd',pd.concat(psd))
        dump(d,'timing_sensitivity',adj)
        print('clean replay',len(reg),reg.filter(regex='delta').abs().max().to_dict())

