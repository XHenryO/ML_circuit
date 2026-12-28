from common2 import *
def regress(R):
    Q,_=paths(R)
    assert (R/'audit.json').is_file() and not (R/'lock.json').exists()
    rows=[]
    for t in REG:
        b=csv(R/t/'designs.csv')
        a,x,f,r,_=load(t)
        assert list(a.uid)==list(b[b.domain=='AB'].uid)
        for g,k in [('G0','V1'),('G1','A4')]:
            pred=load_model(t,'V1','original') if g=='G0' else load_model(t,'V2',refs(t)[0],Q1/'selected_models/registry.json')
            old=csv(Q1/'per_sample_metrics'/t/(k+'.csv')).set_index('uid').loc[a.uid].reset_index()
            h=pred(x,f)['H_complex'].numpy()
            e=e1.components(h,r,f)
            new=e1.metrics(e,r,h)
            new['link_complex_pct']=e1.metrics(e,r,h,(f>=1e9)&(f<=60e9)).complex_pct
            for key in MAIN+['link_complex_pct']:
                y=old[key];z=new[key]
                np.testing.assert_allclose(y,z,atol=1e-7 if key=='delay_rmse' else 1e-10,rtol=1e-8)
                for scope,mask in [('AB-Test',a.split=='test'),('AB-Test-Pass',(a.split=='test')&a.numeric_op_pass),('all',a.index>=0)]:
                    rows.append(dict(topology=t,model=g,scope=scope,metric=key,n=mask.sum(),old=y[mask].mean(),new=z[mask].mean(),max_uid_delta=abs(y[mask]-z[mask]).max()))
            print(t,g,'regression PASS',flush=True)
            del h,e
    table(Q/'historical_regression.csv',rows)
