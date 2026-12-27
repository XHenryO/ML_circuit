from inputs import *
def kcl(t,x,f):
    # Solve original odd-mode nodal equations directly. No polynomial coefficients.
    X=T.tensor(x)
    p=models._load(t,X.device)
    if t=='SD-CTLE':
        g,d,a,b,c,_,o,h,tr=models.sd.devices(X,p,'C8')
        tau=models.sd.tau(X,p)
    else:
        main,aux=models.three.parts(X,p,6)
        g,d,a,b,c,h,tr,o,tau=main
    path=t=='CTLE-Path'
    rr=4 if path else 2
    s=2j*np.pi*f
    out=[]
    for i,v in enumerate(x):
        rl,rs,cs=v[rr:rr+3]
        G,D,A,B,C,H,Q,O,U=[float(z[i]) for z in (g,d,a,b,c,h,tr,o,tau)]
        y=1/rs+s*cs
        if t=='CTLE-RC':y+=s*v[7]/(1+s*v[6]*v[7])
        yl=1/(rl+(s*v[6] if t=='CTLE-IND' else 0))+s*(4e-14+B+O)
        yd=D+s*C
        gm=G-s*Q
        n=3 if path else 2
        mat=np.zeros((len(f),n,n),complex)
        rhs=np.zeros((len(f),n,1),complex)
        mat[:,0,0]=yl+yd
        mat[:,0,1]=-yd-gm
        mat[:,1,0]=-yd
        mat[:,1,1]=2*y+s*(H+A)+yd+gm
        rhs[:,0,0]=s*B-gm
        rhs[:,1,0]=gm+s*A
        if path:
            ga,da,aa,ba,ca,_,ta,_,_=[float(z[i]) for z in aux]
            rhs*=-1
            mat[:,0,0]+=da+s*(ca+ba)
            mat[:,0,2]=ga-s*(ta+ba)
            mat[:,2,0]=-s*ba
            mat[:,2,2]=1/v[8]+s*(2*v[9]+aa+ba)
            rhs[:,2,0]=1/v[8]
        out.append(np.linalg.solve(mat,rhs)[:,0,0]/(1+s*U))
    return np.array(out)
def check(t):
    b,x,f,ref,_=load(t)
    i=np.linspace(0,len(x)-1,8,dtype=int)
    xx=x[i]
    def pred(z,w=f):return predict_complex(t,z,w)['H_complex']
    y=pred(xx)
    assert y.shape==(8,1201) and y.dtype==T.complex128
    errors={}
    for name,val in [('single',T.cat([pred(v) for v in xx])),('batch3',T.cat([pred(v) for v in np.array_split(xx,3)])),('conjugate',pred(xx,-f).conj()),('polar',T.polar(y.abs(),y.angle())),('kcl',T.tensor(kcl(t,xx,f)))]:
        errors[name]=float(abs(val-y).max())
    if T.cuda.is_available():errors['cuda']=float(abs(pred(T.tensor(xx,device='cuda')).cpu()-y).max())
    ids=[1200,1,744,303,1100,1]
    errors['order']=float(abs(pred(xx,f[ids])-y[:,ids]).max())
    errors['db']=float(abs(20*T.log10(y.abs())-models.predict_response(t,xx,f)).max())
    assert max(errors.values())<1e-8,errors
    grad=[]
    for dev in ['cpu']+(['cuda'] if T.cuda.is_available() else []):
        v=T.tensor(xx[:3],device=dev,requires_grad=True)
        for name in ['H_real','H_imag','magnitude_db']:
            def real(z):return predict_complex(t,z,f[ids])[name].mean(1)
            g=T.autograd.grad(real(v).sum(),v)[0]
            assert T.isfinite(g).all() and (g.abs().amax(0)>0).all()
            for j,field in enumerate(REG[t]['order']):
                step=T.zeros_like(v)
                with T.no_grad():
                    step[:,j]=v[:,j]*1e-5
                    fd=(real(v+step)-real(v-step))/(2e-5)
                    auto=g[:,j]*v[:,j]
                    scaled=(fd-auto).abs()/T.maximum(T.ones_like(auto),auto.abs())
                    assert float(scaled.max())<2e-6
                    for l in range(3):grad.append(dict(topology=t,device=dev,uid=b.uid.iloc[i[l]],output=name,field=field,d_dx=g[l,j].item(),d_dlogx=auto[l].item(),finite_difference=fd[l].item(),scaled_error=scaled[l].item()))
    # Only compare to Spectre after structural tests.
    ratio=y.numpy()*ref[i].conj()
    ph=np.angle(ratio,deg=True)
    smoke=dict(topology=t,**errors,pilot_n=len(i),pilot_phase_rmse_deg=np.sqrt((ph**2).mean()),pilot_polarity_mismatches=int((ratio[:,0].real<0).sum()))
    print(smoke,flush=True)
    return smoke,grad
