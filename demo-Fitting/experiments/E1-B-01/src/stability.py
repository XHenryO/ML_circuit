from inputs import *
from scipy.optimize import linear_sum_assignment
def roots(c,w):
    # q = s/w. Companion roots with polynomial coefficients normalized to unit max.
    a=c*w**np.arange(len(c))
    a/=abs(a).max()
    v=np.roots(a[::-1])
    r=abs(np.polynomial.polynomial.polyval(v,a))/np.polynomial.polynomial.polyval(abs(v),abs(a))
    return v*w,r.max(),abs(a).max()/abs(a[a!=0]).min()
def match(a,b):
    m=abs(a[:,None]-b[None,:])/np.maximum(abs(a[:,None]),abs(b[None,:]))
    return m[linear_sum_assignment(m)].max()
def stability(t,info,n,d,done,tau):
    assert np.isfinite(tau).all() and (tau>0).all()
    records=[];poles=[];zeros=[]
    w=2*np.pi*cfg['basis_hz']
    for j,u in enumerate(info.uid):
        p,res,cd=roots(done[j],w)
        z,zres,cn=roots(n[j],w)
        pb,r,_=roots(d[j],w/10)
        zz,rz,_=roots(n[j],w/10)
        diff=max(match(p,np.r_[pb,-1/tau[j]]),match(z,zz))
        assert np.isfinite(p).all() and np.isfinite(z).all()
        gap=(abs(p[:,None]-z[None,:])/np.maximum(abs(p[:,None]),abs(z[None,:]))).min()
        damp=-p.real/abs(p)
        resid=max(res,zres,r,rz)
        suspect=resid>cfg['residual_tol'] or diff>1e-5
        records.append(dict(topology=t,uid=u,split=info.split.iloc[j],tau_s=tau[j],pole_real_max=p.real.max(),min_damping=damp.min(),
            rhp_poles=(p.real>0).sum(),rhp_zeros=(z.real>0).sum(),near_axis=(abs(damp)<cfg['near_axis_damping']).sum(),
            high_poles=(abs(p)>cfg['high_pole_hz']*2*np.pi).sum(),highest_pole_hz=abs(p).max()/(2*np.pi),
            nearest_pz_rel=gap,near_pair=gap<cfg['near_pair_rel'],proper=len(p)>=len(z),strictly_proper=len(p)>len(z),
            stable=p.real.max()<0,normalized_residual=resid,root_crosscheck_rel=diff,scaled_coeff_span=max(cd,cn),suspect=suspect,
            poles_rad_s=json.dumps(np.c_[p.real,p.imag].tolist()),zeros_rad_s=json.dumps(np.c_[z.real,z.imag].tolist())))
        poles.append(p);zeros.append(z)
    return pd.DataFrame(records),np.stack(poles),np.stack(zeros)
