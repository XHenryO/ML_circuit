from score import *
T.set_num_threads(4)
def check(files):
    for q,h in files.items():assert sha(root/q)==h,q
def predict(x,f,params):
    return {'C'+k:evaluate(T.from_numpy(x),T.from_numpy(f),T.tensor(p,dtype=T.float64),int(k)).numpy() for k,p in params.items()}
def select():
    assert not Path('freeze.json').exists()
    c=read('candidates.json')
    assert c['top']==top
    check(c['code'])
    for v,h in read('audit.json')['hashes'].items():assert sha(D/v)==h
    u,x=inputs('val')
    f=np.load('train.npz')['f']
    p=predict(x,f,c['theta'])
    np.savez('pred_val.npz',**p)
    a=labels(u,x)
    assert np.array_equal(f,a['f'])
    res=[]
    for k,v in p.items():
        e=errors(v,a['y'])
        res.append(dict(model=k,count=len(c['theta'][k[1:]]),core=e['core'].mean(),**stat(e['full'])))
    df=pd.DataFrame(res)
    best=df[df['mean']<=df['mean'].min()+.001].sort_values(['count','core','p95']).iloc[0].model[1:]
    print(top,best,df.round(6).to_string(index=False))
    df.to_csv('selection.csv',index=False)
    save('coefficients.json',dict(top=top,selected=int(best),theta=c['theta'][best],inputs=order,cut=c['cut']))
    np.savez('val.npz',**a)
    files=['audit.json','coefficients.json','selection.csv','candidates.json','identity.csv','oof.csv','val.npz','train.npz','pred_val.npz']
    save('freeze.json',dict(top=top,selected=best,time=stamp(),hashes={**c['code'],**{p:sha(root/p) for p in ['evaluate.py','score.py']},**{name+'/'+p:sha(p) for p in files}}))
def test():
    cfg=read('coefficients.json')
    check(read('freeze.json')['hashes'])
    keys=['0','1',str(cfg['selected'])]
    params={k:read('candidates.json')['theta'][k] for k in keys}
    arr={}
    f=np.load('train.npz')['f']
    for k in ['train','val','test']:
        if k=='test':
            if not Path('test_event.json').exists():
                u,x=inputs(k)
                p=predict(x,f,params)
                np.savez('pred_test.npz',**p)
                a=labels(u,x)
                np.savez('test.npz',**a)
                save('test_event.json',dict(time=stamp(),hashes={name+'/'+q:sha(q) for q in ['test.npz','pred_test.npz','freeze.json']}))
            check(read('test_event.json')['hashes'])
        z=np.load(k+'.npz')
        a={v:z[v] for v in ['x','uid','group','passed','y','f','lo','hi']}
        assert np.array_equal(f,a['f'])
        if k=='train':
            p=predict(a['x'],f,params)
            oof=pd.read_csv('oof.csv')
            assert np.array_equal(oof.uid,a['uid'])
            a['difficult']=oof.difficult.values
        else:
            p=np.load('pred_'+k+'.npz')
            a['difficult']=errors(p['C0'],a['y'])['full']>cfg['cut']
        for m in params:a['C'+m]=p['C'+m]
        arr[k]=a
        np.savez_compressed('curves_'+k+'.npz',**a,idx=idx)
        np.savez_compressed('project200_'+k+'.npz',uid=a['uid'],f=f[idx],idx=idx,**{m:a[m][:,idx] for m in ['y']+['C'+j for j in params]})
    assert len(np.unique(np.vstack([z['x'] for z in arr.values()]),axis=0))==5000
    assert len(set(hashlib.sha256(v).digest() for a in arr.values() for v in a['y']))==5000
    b=identity()
    assert np.array_equal(np.sort(np.hstack([v['uid'] for v in arr.values()])),np.sort(b.uid))
    for g,grp in rows('dataset.csv',b).groupby('stage'):
        assert grp.sampling_group.value_counts().to_dict()=={a:b['count'] for a,b in design()['sampling'][g]['groups'].items()}
    process(arr,cfg)
if __name__=='__main__':
    if sys.argv[2]=='select':select()
    elif sys.argv[2]=='test':test()

