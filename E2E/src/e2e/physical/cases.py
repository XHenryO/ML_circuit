"""Recompute selected raw overlays with frozen inputs, plus independent Path stress patterns."""
from .stage_b import *
from .plots import canvas,finish,COL
from .study import save
HIST=['MP_4A_000653','MP_4B_001097','MP_4B_003834']
def export_cases(out,df):
    d=df[df.series=='pooled'].copy()
    rows=[]
    waves=[]
    spectra=[]
    patterns=[]
    eFolder=out/'representative_cases'
    for t,a in d.groupby('topology'):
        f,H,ids=ac_data(t)
        designs,z=load(t)
        picked={}
        def choose(g,why):
            picked.setdefault((g.uid,g.fc),[]).append(why)
        for fc,g in a.groupby('fc'):
            for k in ['wave','eh','ew','isi','mse','ber','time','sample']:
                choose(g.loc[g[k].idxmax()],'worst_'+k)
            g1=g[g.numeric_op_pass]
            choose(g1.loc[g1.P3_own_mse.idxmin()],'best_reference')
            choose(g.loc[(g.P1_own_mse.rank()-g.P3_own_mse.rank()).abs().idxmax()],'rank_jump')
            if fc==20:
                for q in [.5,.95]:choose(g.loc[(g.wave-g.wave.quantile(q)).abs().idxmin()],str(q))
        for _,row in a[a.sample_id.isin(HIST)].iterrows():choose(row,'historical')
        for (uid,fc),tags in picked.items():
            i=np.nonzero(ids==uid)[0][0]
            pair=tf(z['n'][i],z['full_d'][i])
            tag=dict(uid=uid,fc=fc,seed=42,s=32)
            x,y,p,cal=case(pair,f,H[i],fc,42,32,raw=True)
            key=uid.split('|')[-1]
            rows.append(dict(**tag,reason='|'.join(tags),sample_id=key,**{f'P{j+1}_{name}':v for j,fit in enumerate(cal) for name,v in zip(['sample','gain','bias'],fit)}))
            y1,y2,y3=(v[80*32:208*32] for v in y)
            u=np.arange(len(y1))/32
            waves.append(pd.DataFrame(dict(id=key,fc=fc,ui=u,tx=np.repeat(x[80:208],32),P1=y1,P2=y2,P3=y3,residual=y1-y3)))
            if not any(frame.id.iat[0]==key for frame in spectra):
                m=ac(pair,f)
                spectra.append(pd.DataFrame(dict(id=key,hz=f,p1_re=m.real,p1_im=m.imag,p3_re=H[i].real,p3_im=H[i].imag,p3_abs=abs(H[i]))))
            if key in HIST:
                # Periodic transfer of 50%-duty alternating long runs. Compare equal end symbols.
                for length in [16,64,256,1024,4096,8192]:
                    tx=np.repeat([-3.,3.],length)
                    g,w=grid(len(tx),fc)
                    rr=periodic(system(pair,fc),tx,8)
                    zz=synth(w*response_grid(f,H[i],g),len(tx),8,fft.fft(tx))
                    patterns.append(dict(uid=uid,fc=fc,run_ui=length,raw_p1=rr[-4],raw_p3=zz[-4],
                        nrmse=err(rr,zz),p1_drift=rr[-4]-rr[length*8+60],p3_drift=zz[-4]-zz[length*8+60],
                        absolute_end=abs(rr[-4]-zz[-4]),rms_ref=(zz@zz/len(zz))**.5))
            if 'worst_wave' not in tags:continue
            fig,ax=canvas(f'{key}    /    {t}    /    {fc} GHz', 'Largest pooled waveform error in group   /   seed 42   /   32 SPS replay   /   raw amplitudes   /   no shift',3,2,12,10)
            for j,(title,hh,yy,color) in enumerate([('M3',ac(pair,f),y1,COL[0]),('AC reference',H[i],y3,COL[1])]):
                ax[0].semilogx(f/1e9,20*np.log10(abs(hh)),label=title,color=color)
                ax[1].semilogx(f/1e9,np.unwrap(np.angle(hh))*180/np.pi,color=color)
                ax[2].plot(u[:512],yy[:512],color=color)
                eye=yy.reshape(-1,64)
                ax[4+j].plot(np.arange(64)/32,eye.T,color=color,alpha=.2,lw=.85)
                ax[4+j].set_ylim(1.07*min(y1.min(),y3.min()),1.07*max(y1.max(),y3.max()))
            ax[3].plot(u[:512],(y1-y3)[:512],color=COL[2])
            ax[0].legend()
            for j,k in enumerate(['CTLE magnitude (dB)','Phase (deg)','Output','P1 minus P3','M3 eye   /   fixed clock','AC eye   /   fixed clock']):
                ax[j].set(title=k,xlabel='Frequency (GHz)' if j<2 else 'Time (UI)')
            finish(fig,out,key+'_'+str(fc))
        del H
    save(rows,eFolder,'index')
    save(pd.concat(waves),eFolder,'waveforms')
    save(pd.concat(spectra),eFolder,'frequency')
    save(patterns,out,'path_patterns')

