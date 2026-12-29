import numpy as np
from numba import njit
from .interpolation import W,at,gather
from .metrics import synchronize,SYNC
from .cdr import track
FIELDS='mse bit_errors symbol_errors total_bits eh1 eh2 eh3 eye_height eye_width max_burst'.split()
PERIODS=['acq_','','full_']
STATS=[prefix+name for prefix in PERIODS for name in FIELDS]
@njit(cache=True,nogil=True)
def count(y,x,left,right):
    sq=0.;be=se=run=burst=0
    for i in range(left,right):
        a=y[i];b=x[80+i]
        sq+=(a-b)**2
        e=(int(a>=-2)+int(a>=0)+int(a>=2))^int((b+3)*.5)
        be+=int(e!=0)+int(e==2);se+=int(e!=0)
        run=run+1 if e else 0;burst=max(run,burst)
    return sq/(right-left),be,se,2*(right-left),burst
@njit(cache=True,nogil=True)
def eye(y,x,u,cap,n,left,right,w):
    # Identical deterministic sample of both intervals for all modes, relative to the recovered time.
    step=cap//1024
    if left==cap:step=(n-cap)//1024
    buf=np.empty((4,2048))
    counters=np.zeros(4,np.int64)
    errors=np.zeros((3,17,2),np.int64)
    i=left
    while i<right:
        if i==cap:step=(n-cap)//1024
        k=int((x[i+80]+3)*.5)
        t=i+80+u[i]
        for l in range(17):
            a=at(y,t+(l-8)/8,w)
            if l==8:buf[k,counters[k]]=a
            if k<3 and a>=2*k-2:errors[k,l,0]+=1
            if k>0 and a<=2*k-4:errors[k-1,l,1]+=1
        counters[k]+=1;i+=step
    q=np.empty((4,2))
    for k in range(4):
        arr=np.sort(buf[k,:counters[k]])
        for j in range(2):
            t=(counters[k]-1)*(.01 if j==0 else .99)
            a=int(t);q[k,j]=arr[a]+(t-a)*(arr[a+1]-arr[a])
    h=q[1:,0]-q[:-1,1]
    ew=1.
    for k in range(3):
        width=0
        for inc in (-1,1):
            for j in range(9):
                l=8+inc*j
                if errors[k,l,0]>.01*counters[k] or errors[k,l,1]>.01*counters[k+1]:break
                if j or inc==1:width+=1
        ew=min(ew,width/8)
    return h[0],h[1],h[2],min(h),ew
@njit(cache=True,nogil=True)
def score(y,x,u,values,cap,steady,w,eyes):
    n=cap+steady
    out=np.empty(30)
    for j in range(3):
        left=cap if j==1 else 0
        right=cap if j==0 else n
        a,b,c,l,z=count(values,x,left,right)
        v=out[j*10:(j+1)*10];v[0]=a;v[1]=b;v[2]=c;v[3]=l;v[9]=z
        if eyes:
            e=eye(y,x,u,cap,n,left,right,w)
            for k in range(5):v[k+4]=e[k]
        else:v[4:9]=np.nan
    return out
@njit(cache=True,nogil=True)
def fixed(y,x,delay,cap,steady,w,eyes):
    u=np.full(cap+steady,delay,np.float64)
    t=np.arange(cap+steady)+80.+delay
    v=gather(y,t,w)
    return score(y,x,u,v,cap,steady,w,eyes)
@njit(cache=True,nogil=True)
def replay(clean,noisy,x,u,v,cap,steady,delay,w):
    mean=u[cap:].mean()
    pc=pn=rc=rn=dc=dn=cross=0.
    for i in range(cap,cap+steady):
        k=i+80
        a=at(clean,k+delay,w)-x[k]
        b=at(noisy,k+delay,w)-x[k]
        c=at(clean,k+mean,w)-x[k]
        d=at(noisy,k+mean,w)-x[k]
        e=at(clean,k+u[i],w)-x[k]
        f=v[i]-x[k]
        pc+=a*a;pn+=b*b;rc+=c*c;rn+=d*d;dc+=e*e;dn+=(f-e)**2;cross+=2*e*(f-e)
    return np.array([pc,pn,rc,rn,dc,dn,cross])/steady
REPLAY='fixed_clean fixed_noisy mean_clean mean_noisy dynamic_clean dynamic_noise cross'.split()

