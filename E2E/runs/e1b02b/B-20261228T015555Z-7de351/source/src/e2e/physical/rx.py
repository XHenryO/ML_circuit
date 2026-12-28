"""E1-A-01 affine receiver. Cache order statistics over all three eyes and timing modes."""
import numpy as np
from numba import njit

@njit(nogil=True,cache=True)
def calibrate(y,t,s):
    best=-1.
    fit=(0,1.,0.)
    n=len(t)
    m=t.mean()
    for d in range(9*s+1):
        xx=xt=x=0.
        for i in range(n):
            u=y[(80+i)*s+d]
            x+=u
            xx+=u*u
            xt+=t[i]*u
        cov=xt-x*m
        var=xx-x*x/n
        if var<=0:raise ValueError('zero variance')
        score=cov*cov/var
        if score>best:
            best=score
            fit=(d,cov/var,m-(cov/var)*x/n)
    return fit

@njit(cache=True)
def kth(v,n,k):
    lo=0
    hi=n-1
    while lo<hi:
        a,b=lo,hi
        pivot=v[(a+b)//2]
        while a<=b:
            while v[a]<pivot:a+=1
            while v[b]>pivot:b-=1
            if a<=b:
                v[a],v[b]=v[b],v[a]
                a+=1
                b-=1
        if k<=b:hi=b
        elif k>=a:lo=a
        else:break
    return v[k]

@njit(cache=True)
def fill(y,t,s,d,cache,buf):
    j=d+s
    if not np.isnan(cache[j,0]):return
    count=np.zeros(4,np.int64)
    for i in range(len(t)):
        k=int((t[i]+3)*0.5)
        buf[k,count[k]]=y[(80+i)*s+d]
        count[k]+=1
    for k in range(4):
        for h in range(2):
            r=(.01 if h==0 else .99)*(count[k]-1)
            a=int(r)
            x=kth(buf[k],count[k],a)
            z=kth(buf[k],count[k],a+1)
            cache[j,2*k+h]=x+(z-x)*(r-a)

@njit(cache=True)
def distance(v,i,a,b):
    lo=2*i+int(a>0)
    hi=2*i+2+int(a<0)
    th=2*i-2
    return min(th-v[lo]*a-b,v[hi]*a+b-th)

NAMES='time integer phase gain bias mse ser ber bit_errors symbol_errors bits eh ew raw_eh main pre post isi tail48 tail256 tail4096 open eh1 eh2 eh3 ew1 ew2 ew3 left1 left2 left3 right1 right2 right3 raw1 raw2 raw3 norm_eh polarity rms ptp'.split()
@njit(nogil=True,cache=True)
def measures(y,t,p,s,fits):
    n=len(t)
    cache=np.full((11*s+1,8),np.nan)
    buf=np.empty((4,n))
    result=np.zeros((len(fits),41))
    symbols=np.empty((len(fits),n))
    vals=y[80*s:(80+n)*s]
    rms=np.sqrt((vals*vals).mean())
    ptp=vals.max()-vals.min()
    for l,(d,a,b) in enumerate(fits):
        out=result[l]
        out[0]=d/s
        out[1]=d//s
        out[2]=(d%s)/s
        out[3]=a
        out[4]=b
        se=be=0
        mse=0.
        for i in range(n):
            z=y[(80+i)*s+d]*a+b
            symbols[l,i]=z
            mse+=(z-t[i])**2
            diff=int((t[i]+3)/2)^(int(z>=-2)+int(z>=0)+int(z>=2))
            se+=int(diff!=0)
            be+=int(diff!=0)+int(diff==2)
        out[5]=mse/n
        out[6]=se/n
        out[7]=be/(2*n)
        out[8]=be
        out[9]=se
        out[10]=2*n
        fill(y,t,s,d,cache,buf)
        q=cache[d+s]
        for i in range(3):
            h=(q[2*i+2+int(a<0)]-q[2*i+int(a>0)])*a
            out[22+i]=h
            out[34+i]=h/abs(a)
            center=distance(q,i,a,b)
            if center<=0:continue
            width=1
            for side in (-1,1):
                prev=center
                margin=1.
                for j in range(1,s+1):
                    v=d+j*side
                    fill(y,t,s,v,cache,buf)
                    gap=distance(cache[v+s],i,a,b)
                    if gap<=0:
                        margin=(j-1+prev/(prev-gap))/s
                        break
                    width+=1
                    prev=gap
                out[(28 if side<0 else 31)+i]=margin
            out[25+i]=min(1.,width/s)
        out[11]=min(out[22:25])
        out[12]=min(out[25:28])
        out[13]=min(out[34:37])
        main=p[d]
        out[14]=main
        if abs(main)<1e-11:
            out[15:21]=np.nan
            out[37]=np.nan
        else:
            for j in range(1,4097):
                pre=(p[d-j*s]/main)**2
                post=(p[d+j*s]/main)**2
                if j<=24:
                    out[15]+=pre
                    out[16]+=post
                else:
                    if j<=48:out[18]+=pre+post
                    if j<=256:out[19]+=pre+post
                    out[20]+=pre+post
            out[17]=out[15]+out[16]
            out[37]=out[13]/abs(main)
        out[21]=int(out[12]>0)
        out[38]=np.sign(a)
        out[39]=rms
        out[40]=ptp
    return result,symbols

WAVE='rmse nrmse max_abs diag_shift_ui diag_nrmse'.split()
@njit(nogil=True,cache=True)
def compare(y,z,s,n):
    # first-order projection onto the derivative for diagnosis only
    energy=ss=mx=xy=xx=0.
    for j in range(80*s,(80+n)*s):
        e=y[j]-z[j]
        diff=.5*s*(z[j-1]-z[j+1])
        xy+=e*diff
        xx+=diff*diff
        ss+=e*e
        energy+=z[j]*z[j]
        mx=max(mx,abs(e))
    return np.sqrt(ss/(s*n)),np.sqrt(ss/energy),mx,xy/xx,np.sqrt(max(0.,ss-xy*xy/xx)/energy)

@njit(nogil=True,cache=True)
def disagreement(x,y):
    cnt=0
    for a,b in zip(x,y):
        cnt+=int((int(a>=-2)+int(a>=0)+int(a>=2))!=(int(b>=-2)+int(b>=0)+int(b>=2)))
    return cnt/len(x)

