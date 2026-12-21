from pathlib import Path
import numpy as np,pandas as pd,json,os
root=Path(__file__).resolve().parent
summary=root/'summary'
summary.mkdir(exist_ok=True)
def export():
    used=set()
    for t in ['CTLE-IND','CTLE-RC','CTLE-Path','SD-CTLE']:
        sd=t=='SD-CTLE'
        src=root.parent/'demo-ModelC' if sd else root/t
        dst=summary/'SD-CTLE' if sd else src
        output=dst/'review'
        output.mkdir(exist_ok=True,parents=True)
        a=dict(np.load(src/'curves_test.npz'))
        model='C8' if sd else 'C6'
        df=pd.read_csv(src/'per_uid.csv',float_precision='round_trip')
        uid=set(df.uid)
        assert len(uid)==5000 and not used.intersection(uid)
        used.update(uid)
        test=df.loc[df.split=='test'].set_index('uid').loc[a['uid']]
        cols=json.loads((src/'coefficients.json').read_text())['order' if sd else 'inputs']
        indices=a['idx']
        pd.DataFrame(dict(index=indices,Hz=a['f'][indices])).to_csv(output/'grid200.csv',index=False)
        pd.DataFrame(dict(index=np.arange(1201),Hz=a['f'])).to_csv(output/'grid1201.csv',index=False)
        metadata=pd.DataFrame(a['x'],columns=cols)
        metadata.insert(0,'uid',a['uid'])
        metadata['numeric_op_pass']=a['passed']
        metadata['difficult']=a['difficult']
        metadata['full']=test[model+'_full'].values
        metadata['core']=test[model+'_core'].values
        metadata['p200']=test[model+('_project200' if sd else '_p200')].values
        metadata.to_csv(output/'inputs.csv',index=False)
        for lab,b in [('truth200',a['y'][:,indices]),('pred200',a[model][:,indices]),('truth1201',a['y'])]:
            for i in range(0,500,25):
                c=pd.DataFrame(b[i:i+25],columns=['db_'+str(j) for j in range(b.shape[1])])
                c.insert(0,'uid',a['uid'][i:i+25])
                c.to_csv(output/f'{lab}_{i:03}.csv',index=False)
        if not sd:
            for i in range(0,len(df),250):df.iloc[i:i+250].to_csv(output/f'uid_{i:04}.csv',index=False)
        else:
            pd.read_csv(src/'metrics.csv').to_csv(dst/'history.csv',index=False)
            pd.read_csv(src/'rates.csv').to_csv(dst/'rates.csv',index=False)
            for n in ['train','val','test']:
                z=df[df.split==n]
                z[['uid','C8_full','C8_core','C8_low','C8_high','C8_project200']].to_csv(dst/(n+'.csv'),index=False)
    print('UID sets disjoint',len(used))
if __name__=='__main__':export()

