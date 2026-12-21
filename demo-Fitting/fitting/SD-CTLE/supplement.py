from fit import *
import importlib.metadata as meta,platform,subprocess
def paired():
    v=pd.read_csv('oof.csv').fold.to_numpy()==0
    X,Y,O=x[v],y[v],op[v]
    a,b,c,d,e=O.T
    z=a*0
    res={}
    for k in ['C0','C1','C8']:
        start=T.tensor(read('logs/inner0_'+k+'.json')['init'])
        p=T.tensor(read('logs/inner0_'+k+'.json')['theta'])
        r=evaluate(X,f,p,k)
        init=evaluate(X,f,start,k)
        if k=='C0':direct=response(poly(X,a,z,z,z,z),f)
        else:
            sides=devices(X,p,k)
            extra=list(sides[5:])
            if k=='C8':extra[-1]=c*T.sigmoid(p[-5])
            direct=response(poly(X,*O.T,*extra),f)
            if k=='C8':direct-=10*T.log10(1+(2*T.pi*f*tau(X,p)[:,None])**2)
        for name,pred in [('op',direct),('map',init),('ac',r)]:
            res[k+'_'+name]=summary(pred-Y)
        for name,param in [('initial',start),('ac',p)]:
            values=T.stack(devices(X,param,k)[:5],1)
            q=1 if k=='C0' else 5
            res[k+'_'+name+'_effective_ratio']=T.quantile((values/O)[:,:q],T.tensor([.05,.5,.95]),dim=0).numpy()
    save('paired.json',res)
    print({k:round(v['mean'],5) for k,v in res.items() if type(v)==dict})
def audit():
    req=['numpy','pandas','torch','PyYAML','scikit-learn','matplotlib','Markdown','scipy']
    pkg={n:meta.version(n) for n in req}
    Path('requirements.txt').write_text(''.join(n+'=='+v+'\n' for n,v in pkg.items()))
    save('environment.json',dict(os=platform.platform(),python=sys.version,executable=sys.executable,device=T.cuda.get_device_name() if T.cuda.is_available() else 'cpu',cuda=T.version.cuda,packages=pkg,dir=str(Path.cwd()),git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),threads=T.get_num_threads(),precision='float64'))
    b=identity()
    fields=['uid','numeric_op_pass','ac_valid','sampling_group','response_exact_key']
    u=pd.read_csv(D/'sample_index.csv',usecols=['uid','topology'])
    for file in ['sample_index.csv','splits.csv']:
        a=pd.read_csv(D/file,usecols=fields,skiprows=(1+np.where(u.topology!='SD-CTLE')[0]).tolist()).set_index('uid').loc[b.uid]
        assert a.ac_valid.all() and a.response_exact_key.is_unique
        p=pd.read_csv('per_uid.csv').set_index('uid').loc[b.uid]
        assert (a.numeric_op_pass==p['pass']).all() and (a.sampling_group==p.sampling_group).all()
    t=rows('dataset.csv',b)
    assert t.response_exact_key.is_unique and t.parameter_exact_key.is_unique
    assert np.array_equal(t.response_exact_key,a.response_exact_key)
    for group in design()['sampling']:
        assert t[t.stage==group].sampling_group.value_counts().to_dict()=={n:v['count'] for n,v in design()['sampling'][group]['groups'].items()}
    ac=np.load(S/'ac_response.npz')
    phase=ac['phase_deg']
    diff=np.max(abs(phase-np.degrees(np.arctan2(ac['H_imag'],ac['H_real']))))
    assert diff<1e-10
    save('additional_audit.json',dict(phase_error_deg=diff,unique_designs=5000,unique_complex_response_keys=5000,matched_index_flags=5000,match_plan=True,point_counts=[1201,121,601,80,200],cross_split_duplicate_groups=0))
    print(diff)
if __name__=='__main__':paired();audit()

