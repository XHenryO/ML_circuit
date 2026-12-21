from fit import *
def full():
    assert not Path('freeze.json').exists()
    cfg=read('protocol.json')
    fold=folds()
    oof=np.empty(len(x))
    for i in range(5):
        p=train('C0',fold!=i,'fold'+str(i))
        m=fold==i
        oof[m]=(evaluate(x[m],f,p,'C0')-y[m]).square().mean(1).sqrt().numpy()
    th=float(np.quantile(oof,.9))
    pd.DataFrame(dict(uid=tr['uid'],fold=fold,e=oof,difficult=oof>th)).to_csv('oof.csv',index=False)
    pars={}
    for k in cfg['models']:
        pars[k]=train(k,fold>=0,'full').tolist()
    save('candidates.json',dict(theta=pars,threshold=th,time=stamp(),device=dev,hashes={q:sha(q) for q in ['data.py','forward.py','fit.py','diagnose.py','protocol.json','refit.py','identity.csv','source_sha.json','oof.csv']}))
if __name__=='__main__':full()

