from .common import *
from .free import plant_tf,KEYS
from scipy.integrate import quad
def weights(f):
    df0=np.diff(f)
    delta=.5*(np.r_[df0[0],df0]+np.r_[df0,df0[-1]])
    delta[[0,-1]]*=.5
    W=.5+.5*np.cos(np.pi*np.clip((f-80e9)/20e9,0,1))
    b=noise06.band('P2')[1]
    mag=1/(1+(f/20e9)**4)
    sig=10/56e9*np.sinc(f/56e9)**2*mag
    noise=PN/b*mag
    w=delta*(sig+noise)*W**2
    assert min(w)>=0 and w[-1]==0
    def integ(fun):
        return quad(lambda x:fun(x)*(.5+.5*np.cos(np.pi*np.clip((x-80)/20,0,1)))**2/(1+(x/20)**4),0,100,points=[80],epsabs=1e-12)[0]
    b2=integ(lambda x:1)*1e9
    ps=integ(lambda x:10/56*np.sinc(x/56)**2)
    ps0=delta@(W**2*sig);pn0=delta@(W**2*noise)
    assert max(abs(ps0/ps-1),abs(pn0/PN-1),abs(b2/b-1))<TH['psd_relative']
    return pd.DataFrame(dict(frequency_hz=f,df_hz=delta,window=W,signal_psd=sig,noise_psd=noise,weight_raw=w,weight=w/w.sum())),dict(
        B06_Hz=b,B_quad_Hz=b2,signal_1201=ps0,signal_quad=ps,noise_1201=pn0,noise_expected=PN,
        signal_rel=ps0/ps-1,noise_rel=pn0/PN-1,B_rel=b2/b-1)
def run(r,d,k):
    s=get(r/'01_free_equalizer','free_equalizer_trajectory')
    assert list(s.iteration)==list(range(21))
    bank=[];poles0=[];extra=[]
    for row in s.to_dict('records'):
        it=row['iteration']
        z=np.array([row['z_'+n] for n in KEYS])
        tf=plant_tf(z)
        for kind,poly in zip(['zero','pole'],tf):
            for q in np.roots(poly):
                poles0.append(dict(iteration=it,kind=kind,real_rad_s=q.real*56e9,imag_rad_s=q.imag*56e9,
                     real_GHz=q.real*56/(2*np.pi),imag_GHz=q.imag*56/(2*np.pi)))
        if it not in (0,20):continue
        h=a.ac(tf,FREQ)
        resp=acdata(FREQ,h)
        if it==20:dump(d,'target_frequency_response',resp)
        bank.append(resp.assign(iteration=it,response='free'))
        f=np.linspace(100e9,224e9,1241)
        extra.append(acdata(f,a.ac(tf,f)).assign(iteration=it))
        factor=noise06.factor(noise06.transfer('P2',h),'P2')
        write(d/('free_equalizer_'+('initial' if it==0 else 'final')+'.json'),dict(
          iteration=it,phi={name:row[name] for name in KEYS},coordinate=z.tolist(),num_q_desc=tf[0].tolist(),den_q_desc=tf[1].tolist(),
          dc=-1,**poles(tf),H_sha256=digest(h),raw_noise_P2=PN*factor,
          **{k:row[k] for k in ['peak_db','peak_hz','gain28_db','above100_db','gain100_db','gain224_db','noise_above100','raw_noise','noise','loss','gain','tau','slope','stable_count']}))
    u=1j*FREQ/20e9
    ch=1/(1+np.sqrt(2)*u+u*u)
    for label,x in [('channel',ch),('cascade',ch*h)]:bank.append(acdata(FREQ,x).assign(iteration=20,response=label))
    dump(d,'free_equalizer_frequency',pd.concat(bank))
    dump(d,'free_equalizer_poles_zeros',poles0)
    dump(d,'high_frequency',pd.concat(extra))
    w,res=weights(FREQ)
    dump(d,'frequency_weights',w);write(d/'integration.json',res)
    print('Frozen target',digest(h),res)

