from .noise import *
from scipy.integrate import quad
from scipy.stats import norm
import torch

def baseline(r):
    with stage(r,'baseline') as d:
        ps=read(r/'manifest/experiment_manifest.json')['Ps']
        rows=[];sn=[];spectrum=[];acf=[];stats=[];stamps=[];sweep=[]
        def gate(k,val,tol):
            rows.append(dict(test=k,absolute_error=abs(val),limit=tol,passed=abs(val)<=tol))
            assert abs(val)<=tol,(k,val)
        for k in ['P1','P3']:
            match=k=='P3'
            b,bw,w=band(k)
            fmax=5 if match else 11.2
            func=lambda z:(np.cos(np.pi/2*max(0,z-4))**4 if match else 1)/(1+z**4)
            num,err=quad(func,0,fmax,points=[4],epsabs=1e-13,epsrel=1e-13)
            full=quad(lambda z:1/(1+z**4),0,np.inf)[0]*FC
            gate(k+'_infinite',full/BINF-1,1e-10)
            gate(k+'_grid',bw/(FC*num)-1,1e-8)
            corr=fft.irfft(abs(b)**2)[:81]*FS/(2*bw)
            spec=np.zeros_like(F);ws=spec.copy();cov=np.zeros(81)
            pre=[];post=[];mom=[];hist=np.zeros(100)
            for seed in SEEDS:
                for rep in range(N['focus_reps']):
                    x=white(seed,rep)
                    g=shape(x,k)
                    u=fft.irfft(g)
                    if k=='P3':stamps.append(dict(data_seed=seed,repeat=rep,white_hash=hash_stream(x),matched_hash=hash_stream(u)))
                    if seed==SEEDS[0] and rep==0:
                        gate(k+'_unity',max(abs(propagate(g,1.)-u)),1e-12)
                        gate(k+'_gain',np.mean(propagate(g,-2.5)**2)/np.mean(u*u)-6.25,1e-12)
                        if match:dump(d,'noise_example',dict(sample=np.arange(2048),ps=np.arange(2048)*1e12/FS,white=x[:2048],filtered=u[:2048]))
                    y=u[VALID]
                    pre.append(y.mean());post.append(np.mean(y*y))
                    mom.append([np.mean(y**3),np.mean(y**4)])
                    spec+=abs(g)**2
                    ws+=abs(fft.rfft(x))**2
                    hist+=np.histogram(y,bins=100,range=(-5,5))[0]
                    for s in SNR[1:]:
                        pn=ps*ratio(s)
                        sn.append(dict(band=k,seed=seed,repeat=rep,snr=s,target_power=pn,measured_power=pn*post[-1],
                              measured_snr=float(s)-10*np.log10(post[-1]),input_signal_rms=ps**.5,noise_mean=pre[-1]*pn**.5))
            count=len(pre)
            cov=fft.irfft(spec/count)[:81]/L
            measured=spec*(2/(L*FS*count))
            emp=measured[1:].sum()*DF+measured[0]*DF/2
            normbw=emp*bw
            for lag,th in enumerate(corr):acf.append(dict(band=k,lag=lag,ps=lag/FS*1e12,theory=th,empirical=cov[lag]))
            for i in range(0,len(F)-1,128):
                sl=slice(i,i+128)
                spectrum.append(dict(band=k,f_GHz=F[sl].mean()/1e9,white_psd=ws[sl].mean()*2/(FS*L*count),
                   shaped_psd=measured[sl].mean(),theory_psd=(abs(b[sl])**2/bw).mean()))
            for i,p in enumerate(hist):stats.append(dict(band=k,z=-4.95+i/10,density=p/count/len(y)*10,normal=norm.pdf(-4.95+i/10)))
            m3,m4=np.mean(mom,0)
            gate(k+'_zero_mean',np.mean(pre),.004);gate(k+'_moment3',m3,.015);gate(k+'_moment4',m4-3,.04)
            gate(k+'_acf',max(abs(cov-corr)),.008)
            gate(k+'_PSD',emp-1,.007)
            gate(k+'_SNR',10*np.log10(np.mean(post)),.03)
            sweep.append(dict(band=k,ideal_hz=BINF,integral_hz=num*FC,quadrature_error_hz=err*FC,fft_hz=bw,
                grid_error_hz=bw-num*FC,cut_pct=100*(1-bw/BINF),periodogram_hz=normbw,noise_mean=np.mean(pre),
                mean_square=np.mean(post),power_sd=np.std(post,ddof=1),moment3=m3,moment4=m4,acf_diff=max(abs(cov-corr)),realizations=count))
        dump(d,'snr_validation',sn);dump(d,'noise_bandwidth',sweep);dump(d,'noise_psd_validation',spectrum)
        dump(d,'noise_autocorrelation',acf);dump(d,'noise_histogram',stats);dump(d,'noise_seeds',stamps)
        rng=np.random.default_rng(N['awgn_seed'])
        x=LEVEL[rng.integers(0,4,N['awgn_symbols'])]
        e=rng.standard_normal(len(x)); test=[]
        for db in [0,5,10,15,20,25,30,35]:
            sd=np.sqrt(5*10**(-db/10))
            y=x+sd*e
            p1,p3,p5=[Q(q/sd) for q in (1,3,5)]
            be=.75*p1+.5*p3-.25*p5;se=1.5*p1
            bm,sm=conditional(y,x,0.)
            b0,s0=conditional(LEVEL,LEVEL,sd)
            gate('PAM4_formula_'+str(db),max(abs(b0-be),abs(s0-se)),1e-13)
            for j,actual,expected in [('BER',bm,be),('SER',sm,se)]:
                gate(f'AWGN_{j}_{db}',actual-expected,6*np.sqrt(expected/len(x))+5/len(x))
            test.append(dict(snr=db,sigma=sd,exact_ber=be,approx_ber=.75*p1,mc_ber=bm,exact_ser=se,mc_ser=sm,
                 bit_errors=round(bm*len(x)*2),bits=len(x)*2,symbol_errors=round(sm*len(x)),symbols=len(x)))
        dump(d,'ideal_awgn',test)
        jobs=get(r/'manifest','circuit_index')
        refs=freqs();data=signal_data();scale=[]
        for q in jobs.query("iteration==50 and design=='05'").to_dict('records'):
            h=refs['05',q['candidate_uid']]
            wave=waveform(data,h=h)
            base=choose(wave(CAL));signal=wave(SEEDS[0])
            w=shape(white(SEEDS[0],0),'P3')*np.sqrt(ps*.01)
            noise=propagate(w,transfer('P3',h))
            t=data[SEEDS[0]][80:16464]
            for k in [.1,.5,1.,2.,10.]:
                ww=waveform(data,h=k*h)
                rec=choose(ww(CAL))
                z=ww(SEEDS[0]);u=propagate(w,transfer('P3',k*h))
                val=a.sampled(z+u,(rec['d'],))*rec['gain']
                ref=a.sampled(signal+noise,(base['d'],))*base['gain']
                gate('invariance_'+str(q['slot'])+'_'+str(k),max(abs(val-ref)),1e-10)
                assert conditional(val,t,0)==conditional(ref,t,0)
                scale.append(dict(slot=q['slot'],scale=k,time=rec['time'],gain=rec['gain'],
                     rms=np.mean(z[VALID]**2)**.5,noise_rms=np.mean(u[VALID]**2)**.5,
                     output_snr=10*np.log10(np.var(z[VALID])/np.mean(u[VALID]**2)),mse=np.mean((val-t)**2),
                     ber=conditional(val,t,0)[0],bits=32768,bit_errors=round(32768*conditional(val,t,0)[0])))
            # frequency-domain distributivity against an actual held signal and the noise branch
            raw=a.response_grid(FREQ,h,F[F<=100e9])
            f,sig=a.grid(N['period'],20)
            spec=np.tile(fft.fft(data[SEEDS[0]]),2)[:len(f)]*8*sig
            gate('superposition_'+str(q['slot']),max(abs(fft.irfft((spec+w[:len(f)])*raw,n=L)-signal-noise)),1e-10)
        dump(d,'scale_invariance',scale)
        from ..e1b04a.model import coefficients
        x=torch.tensor(sample(q),requires_grad=True)
        num,den,_=coefficients(T,x[None])
        z=torch.as_tensor(F*2j*np.pi)
        def poly(v):return sum(c*z**j for j,c in enumerate(v[0]))
        h=poly(num)/poly(den)
        gl=loss_torch(torch.tensor(0.),torch.tensor(-1.),h,ps*.01,torch.as_tensor(band('P1')[2]))
        grad=torch.autograd.grad(gl,x)[0]*x
        assert torch.isfinite(grad).all() and (grad.abs()>1e-15).all()
        dump(d,'gradient_probe',dict(parameter=ORDER,noise_gradient_log=grad.detach().numpy()))
        dump(d,'noise_validation',rows)
        print('Baseline checks',len(rows),sweep,flush=True)

