from grad01 import *
def gradients(R,Q):
    m=read(R/'frozen.json')
    allg=[]
    for t in REG:
        b,x,f,r,_=load(t)
        for g in ['V1',*C['groups'],*(['W1'] if m['w1'][t] else [])]:
            folder=R/t/g/'seed42'
            p=v1(t) if g=='V1' else T.tensor(read(folder/'best_validation.json')['theta'],dtype=T.float64)
            ab=C['groups']['A5'] if g=='V1' else read(folder/'resolved_config.json')['weights']
            d=check_grad(t,b,x,f,r,p,ab,g=='W1')
            print(t,g,d.scaled_error.max(),flush=True)
            allg.append(d.assign(topology=t,group=g))
    table(Q/'gradient_validation.csv',pd.concat(allg))

