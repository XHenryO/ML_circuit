from fit import *
def fit_all():
    assert not Path('freeze.json').exists()
    t,fold=get()
    oof=np.empty(4000)
    for j in range(5):
        m=fold==j
        p=train(t,~m,0,'fold'+str(j))
        z=evaluate(T.from_numpy(t['x'][m]),T.from_numpy(t['f']),p,0)
        oof[m]=(z-T.from_numpy(t['y'][m])).square().mean(1).sqrt().numpy()
    cut=np.quantile(oof,.9)
    pd.DataFrame(dict(uid=t['uid'],fold=fold,rmse=oof,difficult=oof>cut)).to_csv('oof.csv',index=False)
    theta={}
    for k in [0,1,3,4,5,6]+([7] if top=='Path' else []):
        p=train(t,fold>=0,k,'full')
        theta[str(k)]=p.tolist()
    save('candidates.json',dict(top=top,device=dev,theta=theta,cut=cut,time=stamp(),code={q:sha(root/q) for q in ['forward.py','fit.py','data.py','refit.py','protocol.json']}))
if __name__=='__main__':fit_all()

