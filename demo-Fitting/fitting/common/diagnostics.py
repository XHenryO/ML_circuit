from fit import *
from scipy.stats import spearmanr
import importlib.metadata as md,platform,subprocess
t,fold=get()
cfg=read('coefficients.json')
x,y,f,op=[T.from_numpy(t[n]) for n in ['x','y','f','op']]
k=cfg['selected']
p=T.tensor(cfg['theta'])
assert k==6
m,a=parts(x,p,k)
logs=[]
for q in sorted(Path('logs').glob('*.json')):
    d=read(q)
    if d['label'].startswith('fold'):continue
    row=dict(model='C'+str(d['k']),label=d['label'],params=len(d['theta']),n=d['n'],seconds=d['seconds'],iterations=len(d['history']),status='/'.join(d['stops']),train=d['train']['mean'],train_core=d['train']['core'],worst_uid=d.get('worst_uid',''),**d.get('hold',{}),initial=d.get('init_stats',{}).get('mean'))
    if d['label']=='inner0':
        b=q.name.replace('inner0','inner71')
        v=read(q.with_name(b))
        dif=np.array(d['theta'])-np.array(v['theta'])
        delta=np.load(q.with_suffix('.npz'))['err']-np.load(q.with_name(b).with_suffix('.npz'))['err']
        row.update(max_param=abs(dif).max(),pred_rms=np.mean(delta**2)**.5,pred_max=abs(delta).max())
    logs.append(row)
pd.DataFrame(logs).to_csv('progress.csv',index=False)
ab=[]
variants=['','gds','gs','gd','db','ground','transfer','out','pole','headroom','edge','dispersion']
if a is not None:variants+=['aux_gds','aux_gs','aux_gd','aux_db','aux_transfer','feedback']
v=fold==0
ip=T.tensor(read('logs/inner0_C6.json')['theta'])
for off in variants:
    r=evaluate(x[v],f,ip,k,off)-y[v]
    ab.append(dict(removed=off or 'none',**stats(r)))
pd.DataFrame(ab).to_csv('ablation.csv',index=False)
vals=[]
diagnosis=[]
for j in [0,1,2,3,4,5]:
    def actual(n):
        z=[x[:,0]*0]*9
        z[:j or 1]=op[:,n:n+(j or 1)].T
        return z
    if j==0:continue
    est=response(poly(x,actual(0),actual(5) if a is not None else None),2*T.pi*f)
    diagnosis.append(dict(branches=j,**stats(est-y)))
pd.DataFrame(diagnosis).to_csv('op_diagnosis.csv',index=False)
rms=np.sqrt(np.mean((evaluate(x,f,p,k)-y).numpy()**2,1))
mapped=[]
for j,z in enumerate([m,a]):
    if z is None:continue
    role=['main','aux'][j]
    h=pd.read_csv('op_'+role+'.csv')
    assert np.array_equal(t['uid'],h.uid)
    for c in ['Vd','Vgs','Vds','margin','gm_Id','density','I','Id','drop']+cols:
        vals.append(dict(role=role,field=c,low=h[c].min(),median=h[c].median(),high=h[c].max(),rho=spearmanr(h[c],rms).statistic))
    for l,c in enumerate(cols):
        target=op[:,5*j+l].numpy()
        fitted=z[l].numpy()
        ratio=fitted/target
        hold=[]
        for lab in ['inner0','inner71']:
            q=T.tensor(read('logs/'+lab+'_C6.json')['theta'])
            hold.append(parts(x[v],q,k)[j][l].numpy())
        mapped.append(dict(role=role,field=c,min_fit=fitted.min(),max_fit=fitted.max(),p05=np.quantile(ratio,.05),median=np.median(ratio),p95=np.quantile(ratio,.95),min_ratio=ratio.min(),max_ratio=ratio.max(),rho=spearmanr(fitted,target).statistic,init_delta_p95=np.quantile(abs(hold[1]/hold[0]-1),.95)))
pd.DataFrame(vals).to_csv('op_correlations.csv',index=False)
pd.DataFrame(mapped).to_csv('physical.csv',index=False)
b=pd.read_csv('per_uid.csv')
corr=[]
for split,g in b.groupby('split'):
    for col in order+['true_fp','true_boost','true_lf','drop_V']+({'IND':['zeta','fLC_GHz'],'RC':['ratio','gap_dec','fc_GHz'],'Path':['cancel_ratio','HFminusLF','filter_MHz']}[top]):
        for band in ['full','core','low','high']:
            for key in ['C0','C1','C6']:
                corr.append(dict(split=split,field=col,band=band,model=key,rho=spearmanr(g[col],g[key+'_'+band]).statistic))
pd.DataFrame(corr).to_csv('correlations.csv',index=False)
u=identity()
details=rows('dataset.csv',u)
assert np.array_equal(details.uid,u.uid)
assert details.response_exact_key.is_unique and details.parameter_exact_key.is_unique
for file in ['splits.csv','sample_index.csv']:
    q=pd.read_csv(D/file,usecols=['topology','uid'])
    d=pd.read_csv(D/file,skiprows=(1+np.where(q.topology!=name)[0]).tolist(),usecols=['uid','ac_valid','numeric_op_pass','response_exact_key','sampling_group']).set_index('uid').loc[u.uid]
    for col in d:assert np.array_equal(d[col],details[col])
case=pd.read_csv('cases.csv')
flags=[n for n in details.columns if n.endswith('_pass') or n=='reasons_json']
case.merge(details[['uid']+flags],on='uid',validate='many_to_one').to_csv('case_status.csv',index=False)
save('audit_complete.json',dict(topology=name,n=5000,actual_train=read('logs/full_C6.json')['n'],op_matches=5000*len(devices_list),uid_unique=True,split_matches=True,index_flags='matched',unique_ac_keys=True,unique_designs=True,missing_required=0,foreign=0,groups_checked=True,env=dict(python=sys.version,os=platform.platform(),gpu=T.cuda.get_device_name() if T.cuda.is_available() else None,versions={q:md.version(q) for q in ['numpy','torch','scipy','scikit-learn','pandas','matplotlib','markdown','pyyaml']},git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())))
print(top,[(r['removed'],round(r['mean'],4)) for r in ab])

