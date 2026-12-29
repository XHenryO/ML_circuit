from .common import *
from .controller import decide,vote,update,monitor
from .cdr import track,ideal
from .signals import symbols
from .interpolation import W,at
def basic():
    rows=[]
    def test(name,ok,value):
        rows.append(dict(test=name,passed=bool(ok),value=float(value)))
        assert ok,(name,value)
    levels=(-3,-1,1,3)
    for a in levels:
        for b in levels:
            for edge in (-.5,0,.5):
                expected=(1 if a*edge>0 else -1) if a==-b and edge!=0 else 0
                test(f'vote_{a}_{b}_{edge}',vote(a,b,edge)==expected,vote(a,b,edge))
    test('equal threshold',[decide(z) for z in [-2.,0.,2.]]==[-1,1,3],1)
    p,f,_=update(0.,0.,1.,.02,5e-6)
    test('advance late clock',update(0.,0.,-1.,.02,5e-6)[0]<0,p)
    test('delay early clock',p>0,p)
    p,f,c=update(0.,.00045,1.,.02,5e-6)
    test('clamp',c and f==.00045,f)
    test('unwind',update(p,f,-1.,.02,5e-6)[1]<f,f)
    test('hold',update(p,f,0.,.02,5e-6)[1]==f,f)
    n=98304;x=symbols(61001,n+2048);y=ideal(x)
    for initial in [.25,.75]:
        t=track(y,n,initial,0,.0234375,7e-6)
        test(f'polarity_{initial}',(t[:8,27].sum()*(.5-initial)>0),t[:8,27].sum())
        test('control delay',t[1,17]==0. and t[2,28]==t[1,27]/16,t[1,17])
        test('limit cycle',max(abs(initial+t[-256:,19]/64-.5))<.12,np.std(t[-256:,19]/64))
    for ppm in [-100,-50,50,100]:
        t=track(y,n,.25,ppm,.0234375,7e-6)
        b=np.arange(len(t))*16
        phase=t[:,16]-64-b
        slope=np.polyfit(b[-4096:],phase[-4096:],1)[0]*1e6
        test(f'track_{ppm}',abs(slope)<4 and np.ptp(phase[-4096:])<.25,slope)
        wraps=np.sum(abs(np.diff(t[:,19]%64))>32)
        test(f'wrap_{ppm}',wraps>=4,wraps)
        op=track(y,n,.25,ppm,.0234375,7e-6,False)
        drift=np.polyfit(b,op[:,16]-64-b,1)[0]*1e6
        test(f'open_{ppm}',abs(drift+ppm/(1+ppm*1e-6))<1e-6,drift)
    u=x.copy();u[:8192]=1.
    z=track(ideal(u),n,.125,0,.0234375,7e-6)
    test('quiet',np.all(z[:500,26]==0) and np.all(z[:500,18]==0),z[499,23])
    test('perfect_tie_no_false_lock',z[-1,26]==0 and z[-256:,20:22].sum()==0 and .125+z[-1,19]/64==.5,z[-1,23])
    z=track(ideal(u),n,.125+1/128,0,.0234375,7e-6)
    test('recovery',z[-1,26]==1 and abs(z[-1,19]/64+.125-.5)<.05,z[-1,19])
    votes=[vote(x[i-1],x[i],y[8*i]) for i in range(1,10000)]
    test('ideal_zero',abs(np.mean(votes))<.01,np.mean(votes))
    return rows
def build(r,d):dump(d,'controller_tests',basic())

