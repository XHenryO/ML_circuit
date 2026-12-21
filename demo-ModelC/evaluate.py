from score import *
from forward import *
T.set_num_threads(4)
def check(files):
    for q,h in files.items():assert sha(q)==h,q
def predict(x,theta,f):
    return {k:evaluate(T.from_numpy(x),T.from_numpy(f),T.tensor(p,dtype=T.float64),k).numpy() for k,p in theta.items()}
def select():
    assert not Path('freeze.json').exists()
    c=read('candidates.json')
    check(c['hashes'])
    check(read('source_sha.json'))
    u,x=inputs('val')
    f=np.load('train.npz')['f']
    pred=predict(x,c['theta'],f)
    np.savez('pred_val.npz',**pred)
    a=labels(u,x)
    assert np.array_equal(a['f'],f)
    ranking=[]
    for k,p in pred.items():
        e=errors(p,a['y'])
        ranking.append(dict(name=k,ncoef=len(c['theta'][k]),core=e['core'].mean(),**stats(e['full'])))
    r=pd.DataFrame(ranking)
    print(r.round(6).to_string(index=False))
    r.to_csv('selection.csv',index=False)
    best=r[r['mean']<=r['mean'].min()+.001].sort_values(['ncoef','core','p95','name']).iloc[0]['name']
    theta={k:c['theta'][k] for k in ['C0','C1',best]}
    save('coefficients.json',dict(selected=best,theta=theta,order=ORDER,threshold=c['threshold']))
    np.savez('val.npz',**a)
    files=['coefficients.json','evaluate.py','score.py','selection.csv','candidates.json','pred_val.npz','val.npz','train.npz']
    save('freeze.json',dict(time=stamp(),selected=best,hashes={**c['hashes'],**{p:sha(p) for p in files}}))
def test():
    frozen=read('freeze.json')
    check(frozen['hashes'])
    check(read('source_sha.json'))
    cfg=read('coefficients.json')
    theta=cfg['theta']
    arr={}
    for k in ['train','val','test']:
        if k=='test':
            if not Path('test.npz').exists():
                u,x=inputs(k)
                pred=predict(x,theta,arr['train']['f'])
                np.savez('pred_test.npz',**pred)
                a=labels(u,x)
                np.savez('test.npz',**a)
                save('test_event.json',dict(time=stamp(),freeze_sha=sha('freeze.json'),hashes={q:sha(q) for q in ['test.npz','pred_test.npz']}))
            check(read('test_event.json')['hashes'])
        z=np.load(k+'.npz')
        a={i:z[i] for i in ['x','uid','group','passed','y','f']}
        if k=='train':
            pred=predict(a['x'],theta,a['f'])
            oof=pd.read_csv('oof.csv')
            assert np.array_equal(oof.uid,a['uid'])
            a['difficult']=oof.difficult.values
        else:
            assert np.array_equal(a['f'],arr['train']['f'])
            pred=np.load('pred_'+k+'.npz')
            a['difficult']=errors(pred['C0'],a['y'])['full']>cfg['threshold']
        a.update({m:pred[m] for m in theta})
        arr[k]=a
        np.savez_compressed('curves_'+k+'.npz',**a,idx=idx)
        np.savez_compressed('project200_'+k+'.npz',uid=a['uid'],f=a['f'][idx],idx=idx,**{m:a[m][:,idx] for m in ['y',*theta]})
    assert len(np.unique(np.vstack([z['x'] for z in arr.values()]),axis=0))==5000
    assert len(set(hashlib.sha256(r).digest() for a in arr.values() for r in a['y']))==5000
    tables(arr)
if __name__=='__main__':
    if sys.argv[1]=='select':select()
    elif sys.argv[1]=='test':test()
    else:raise ValueError('select or test')

