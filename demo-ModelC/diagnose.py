from forward import *
from data import *
T.set_num_threads(5)
tr=dict(np.load('train.npz'))
x,y,f,op=[T.from_numpy(tr[c]) for c in ['x','y','f','op']]
op[:,2:]*=-1
def summary(r):
    e=r.square().mean(1).sqrt()
    return dict(mean=e.mean().item(),median=e.median().item(),p95=e.quantile(.95).item(),worst=e.max().item(),pooled=r.square().mean().sqrt().item(),core=r[:,1000:1121].square().mean(1).sqrt().mean().item(),low=r[:,0].mean().item(),hi=r[:,-1].mean().item())
if __name__=='__main__':
    g,d,a,b,c=op.T
    zero=g*0
    tests=dict(ideal=[g,zero,zero,zero,zero],gds=[g,d,zero,zero,zero],gs=[g,d,a,zero,zero],gd=[g,d,a,b,zero],all_op=[g,d,a,b,c])
    records={}
    for key,dev in tests.items():
        r=response(poly(x,*dev),f)-y
        records[key]=summary(r)
        print(key,np.round(list(records[key].values()),5))
    print('residual at 100k,1,10,25,40,100G')
    for mask in [x[:,1]<60e-9,x[:,1]>150e-9,x[:,2]*x[:,5]>.5,x[:,4]<30e-15]:
        print(mask.sum().item(),r[mask][:,[0,800,1000,1080,1120,1200]].quantile(T.tensor([.1,.5,.9],dtype=x.dtype),dim=0).numpy().round(3))
    save('op_diagnostic.json',records)

