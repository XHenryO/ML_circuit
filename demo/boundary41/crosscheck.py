"""Separate numerical drift from projection effects at identical proposed updates."""
from boundary41.stats import *
def main(run):
    bounds=read(run,'parameter_bounds').groupby(['boundary','target_uid','method','start'])
    targets=csv(run/'targets.csv')
    rows=[]
    for i,r in targets.iterrows():
        for m,method in enumerate(METHODS):
            trials={}
            for v,name in DIR.items():
                with np.load(run/name/'batches'/f'{i:02}_{m}.npz') as a:trials[v]=dict(a)
            for j in range(3):
                key=(r.target_uid,method,j+1)
                t={v:bounds.get_group((v,*key)) for v in DIR}
                for x,y in combinations(DIR,2):
                    a,b=trials[x],trials[y]
                    def apply(v,raw):
                        return np.clip(raw,t[v].zmin.values,t[v].zmax.values)
                    # Look for first unequal projection under either realized chain.
                    different=np.zeros(200,dtype=bool)
                    for raw in [a['raw'][:,j],b['raw'][:,j]]:
                        different|=(abs(apply(x,raw)-apply(y,raw))>1e-12).any(1)
                    steps=int(np.argmax(different))+1 if different.any() else 201
                    prev=slice(0,steps)
                    u,w=a['log'][prev,j],b['log'][prev,j]
                    rows.append(dict(zip(['target_uid','method','start'],key),comparison=y+'-'+x,
                        init_uid=t[x].init_uid.iloc[0],states=steps,first_projection=steps if steps<=200 else np.nan,
                        initial_prediction=maxerr(a['responses'][0,j],b['responses'][0,j]),
                        initial_grad=maxerr(a['grad'][0,j],b['grad'][0,j]),initial_loss=abs(u[0,0]-w[0,0]),
                        z_max=maxerr(u[:,1:],w[:,1:]),loss_max=maxerr(u[:,0],w[:,0]),
                        raw_max=maxerr(a['raw'][:steps,j],b['raw'][:steps,j]),
                        grad_max=maxerr(a['grad'][prev,j],b['grad'][prev,j])))
    table('prefix_validation',rows)
    h=read(run,'optimization_history')
    y=read(run,'all_starts')
    p=read(run,'gradient_summary')
    path=p[p.short.isin(SPECIAL)]
    baseline=path[(path.boundary=='B0')&path.selected][['target_uid','method','start']].drop_duplicates()
    table('path_matched_original_winner',path.merge(baseline,on=['target_uid','method','start']))
    # Fresh anomalies for the full trajectory population within method/boundary.
    def mark(g):
        z=np.log10(g.rmse)
        return ((g.rmse>g.rmse.quantile(.75)+1.5*(g.rmse.quantile(.75)-g.rmse.quantile(.25)))|
                (z>z.quantile(.75)+1.5*(z.quantile(.75)-z.quantile(.25))))
    y['flag']=pd.concat([mark(g) for _,g in y.groupby(GROUP)])
    flags=y.pivot(index=['target_uid','method','start'],columns='boundary',values='flag')
    out=csv(TAB/'released_parameters.csv').join(flags,on=['target_uid','method','start'])
    out['new_iqr']=~out.B0&np.where(out.boundary=='B1',out.B1,out.B2)
    table('release_diagnostics',out)
    # Account for all dimensions of both approved RC extensions.
    x=read(run,'parameter_bounds')
    x=x[x.topology=='CTLE-RC']
    table('rc_extensions',x[x.field.isin(['rlf_ohm','clf_f'])])
    for name in ['B1','B2']:
        u=read(run,'all_starts')
        chosen=u[u.selected].pivot(index='target_uid',columns=GROUP,values='rmse')
        a=chosen['Random_GNN',name]; b=chosen['NN_GNN',name]
        print(name,'within .05',sum(abs(a-b)<=.05),'Random better',sum(a<b))
    print(pd.DataFrame(rows).groupby('comparison').max(numeric_only=True))
if __name__=='__main__':main(ROOT/sys.argv[1])
