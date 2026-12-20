"""Export measured trajectories, fixed candidates and parameter diagnostics."""
from boundary41.run import *
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist
from itertools import groupby

TH=[.1,.25,.5,1,2]
GROUP=['method','boundary']
SPECIAL=['MP_4A_000767','PATH_4C_D_001218']
def rms(x,axis=-1):
    return np.sqrt(np.mean(x*x,axis=axis))
def longest(v):
    return max((sum(1 for _ in x) for k,x in groupby(v) if k),default=0)
def close(x,y):
    return np.isclose(x,y,rtol=1e-9,atol=0)
def first(v):
    return int(np.argmax(v)) if np.any(v) else np.nan
def scale(x,b):
    return np.where(b.log.values,np.log(x),x)
def norm(x,b,lo='min',hi='max'):
    a=scale(b[lo].values,b)
    return (scale(x,b)-a)/(scale(b[hi].values,b)-a)

def training():
    defs=csv(TAB/'boundary_definition.csv')
    root=DEMO/'dataset_4abc'
    pool=csv(root/'splits.csv').query('split=="train" and numeric_op_pass and ac_valid')
    out={}; rows=[]
    for name,d in defs.groupby('topology'):
        d=d.copy()
        d['log']=d.sampling_scale.eq('log')
        idx=pool[pool.topology==name]
        keep=set(idx.merged_row)
        x=pd.read_csv(root/name/'dataset.csv',usecols=['uid',*d.field],float_precision='round_trip',
                      skiprows=lambda i: i>0 and i-1 not in keep).set_index('uid').loc[idx.uid,d.field]
        tree=cKDTree(norm(x.values,d))
        dist=tree.query(tree.data,21)[0][:,[1,5,20]]/np.sqrt(len(d))
        p95=np.quantile(dist,.95,axis=0)
        out[name]=(d,tree,x.index.to_numpy(),p95)
        rows.append(dict(topology=name,n=len(idx),loo_p95_nearest=p95[0],loo_p95_k5=p95[1],loo_p95_k20=p95[2]))
    table('support_reference',rows)
    return out

def export(run,b,pools):
    folder=run/DIR[b]
    bounds=csv(folder/'parameter_bounds.csv')
    sets=bounds.groupby(['target_uid','method','start'],sort=False)
    targets=csv(run/'targets.csv')
    pack=np.load(run/'targets.npz')
    hz=pack['hz200']
    core=(hz>=1e10)&(hz<=4e10)
    old=csv(OLD/'all_starts.csv').set_index(['target_uid','method','start'])
    winners=csv(OLD/'candidate_results.csv').set_index(['target_uid','method'])
    archive=np.load(OLD/'predictions.npz')
    rows=[]; params=[]; multi=[]; history=[]; proj=[]; manifest=[]; predictions=[]; checks=[]
    config=sha(folder/'config.yaml')
    for i,r in targets.iterrows():
        uid=r.target_uid
        target=pack['target_db'][i]
        d,tree,uids,p95=pools[r.topology]
        n=len(d)
        for m,method in enumerate(METHODS):
            path=folder/'batches'/f'{i:02}_{m}.npz'
            assert sha(path)==jread(path.with_suffix('.json'))['hash']
            with np.load(path) as data: a=dict(data)
            base=dict(target_uid=uid,short=uid.split('|')[-1],topology=r.topology,category=r.category,
                      method=method,boundary=b)
            assert all(np.isfinite(v).all() for v in a.values())
            win=int(a['loss'].argmin())
            if b=='B0':
                w=winners.loc[uid,method]
                assert win+1==w.start
                a['pred'][win]=archive['quantized_db'][w.prediction_row]
                checks.append(dict(**base,adam=float(a['adam_error']),forward=float(a['forward_error'])))
            for j in range(3):
                k=(uid,method,j+1)
                t=sets.get_group(k).reset_index(drop=True)
                orig=old.loc[k]
                assert list(t.field)==list(d.field) and orig.init_uid==t.init_uid[0]
                key=dict(**base,start=j+1,init_uid=orig.init_uid,selected=j==win)
                L=a['log'][:,j,0]; z=a['log'][:,j,1:]; grad=a['grad'][:,j]
                raw=a['raw'][:,j]
                best=int(a['best'][j]); assert L.argmin()==best
                si=t.offset.values+z*t.span.values
                si=np.where(t.log.values,np.exp(si),si)
                q=a['quantized'][j]
                np.testing.assert_allclose(si[best],a['continuous'][j],rtol=1e-11,atol=0)
                assert inside(q,[t.xmin.values,t.xmax.values]).all() and np.array_equal(z[0],t.z0)
                init=t.initial.values
                global_q=norm(q,d); delta=global_q-norm(init,d)
                ds,ids=tree.query(global_q,20)
                ds/=np.sqrt(n)
                hist_err=a['responses'][:,j]-target
                full=rms(hist_err); mid=rms(hist_err[:,core])
                errors=a['pred'][j]-target
                bands={}
                for label,bot,top in [('lf',1e5,1e8),('100M_5G',1e8,5e9),('5_10G',5e9,1e10),
                                      ('core',1e10,4e10),('40_60G',4e10,6e10),('60_100G',6e10,1e11)]:
                    bands[label]=rms(errors[(hz>=bot)&(hz<=top)])
                rmse=rms(errors)
                if b=='B0':
                    assert abs(rmse-orig.full_rmse_db)<1e-4
                    rmse=orig.full_rmse_db
                    bands.update(core=orig.core_rmse_db,lf=orig.lf_rmse_db)
                histbest=np.minimum.accumulate(L)
                lo=z<=t.zmin.values+1e-9; hi=z>=t.zmax.values-1e-9
                hit=lo|hi
                qhit=close(q,t.xmin.values)|close(q,t.xmax.values)
                blocked=raw-z[1:]
                trunc=abs(blocked)>1e-12
                proposal=abs(raw-z[:-1])
                outward=(lo&(grad>0))|(hi&(grad<0))
                pos=outward&(abs(grad)>1e-6)
                flags={}
                for eps in [1e-6,1e-4,1e-3,1e-2]:
                    for tail in [10,20,50]:
                        flags[f'out_{tail}_{eps:g}']=(outward&(abs(grad)>eps))[-tail:].all(0)
                # A source counts only when the active wall coincides with that source.
                for source in ['config','train','global']:
                    flags[source+'_hit']=((lo.any(0)&close(t.xmin,t[source+'_min']))|
                                         (hi.any(0)&close(t.xmax,t[source+'_max'])))
                flags['radius_hit']=((lo.any(0)&(abs(t.zmin-t.z0+.12)<1e-9))|
                                     (hi.any(0)&(abs(t.zmax-t.z0-.12)<1e-9))).to_numpy()&(b=='B0')
                flags.update(initial_hit=hit[0],ever=hit.any(0),final_hit=hit[-1],best_hit=hit[best],
                             quant_hit=qhit,persistent=pos[-20:].all(0),best_out=pos[best])
                history.append(pd.DataFrame(dict(**key,iteration=np.arange(201),loss_db2=L,full=full,core=mid,
                    best_loss=histbest,**{prefix+f:v[:,h] for prefix,v in [('z_',z),('grad_',grad),('si_',si)]
                                         for h,f in enumerate(t.field)})))
                proj.append(pd.DataFrame(dict(target_uid=uid,method=method,start=j+1,iteration=np.repeat(np.arange(1,201),n),
                    field=np.tile(t.field,200),before=z[:-1].ravel(),proposed=raw.ravel(),after=z[1:].ravel(),
                    blocked_signed=blocked.ravel(),blocked_magnitude=abs(blocked).ravel(),
                    si_update=np.diff(si,axis=0).ravel(),projected=trunc.ravel())))
                for h,f in enumerate(t.field):
                    params.append(dict(**key,field=f,unit=d.unit.iloc[h],log=t.log[h],initial=init[h],final=q[h],
                        xmin=t.xmin[h],xmax=t.xmax[h],coverage=t.coverage[h],si_coverage=(t.xmax[h]-t.xmin[h])/(t.global_max[h]-t.global_min[h]),
                        low_rate=lo[:,h].mean(),high_rate=hi[:,h].mean(),ever_low=lo[:,h].any(),ever_high=hi[:,h].any(),
                        outward_count=pos[:,h].sum(),longest_out=longest(pos[:,h]),longest_hit=longest(hit[:,h]),
                        grad_best=grad[best,h],grad_final=grad[-1,h],grad_median=np.median(abs(grad[:,h])),
                        grad_max=abs(grad[:,h]).max(),projection_count=trunc[:,h].sum(),
                        projection_rate=trunc[:,h].mean(),blocked=abs(blocked[:,h]).sum(),proposal=proposal[:,h].sum(),
                        first_si_step=si[1,h]-si[0,h],mean_abs_si_step=np.mean(abs(np.diff(si[:,h]))),
                        abs_move=abs(q[h]-init[h]),relative=q[h]/init[h]-1,global_move=delta[h],
                        **{k:v[h] for k,v in flags.items()}))
                def fmt(v):
                    return json.dumps(dict(zip(t.field,v.tolist())),separators=(',',':'))
                def outside(low,high):
                    return int((~inside(q,[low.values,high.values])).sum())
                cid=(w.candidate_uid if b=='B0' else f'S4A1_{run.name[4:]}_{b}_{2*i+m+1:03}') if j==win else ''
                row=dict(**key,candidate_uid=cid,init_stage=t.stage[0],init_group=t.group[0],init_si=orig.init_si,
                    continuous_si=fmt(a['continuous'][j]),quantized_si=fmt(q),min_si=fmt(t.xmin),max_si=fmt(t.xmax),
                    initial_rmse=full[0],initial_loss=L[0],best_iteration=best,best_loss=L[best],loss_db2=a['loss'][j],
                    weighted=np.sqrt(a['loss'][j]),rmse=rmse,mae=abs(errors).mean(),max_abs=abs(errors).max(),**bands,
                    improvement=full[0]-rmse,relative_gain=1-rmse/full[0],displacement=rms(delta),
                    nearest=ds[0],nearest_uid=uids[ids[0]],k5=ds[4],k20=ds[19],radius01=(np.sum(rms(tree.data-global_q)<=.1)),
                    existing=ds[0]<=1e-12,sparse=ds[19]>p95[2],beyond_group=outside(t.config_min,t.config_max),
                    beyond_group_train=outside(t.train_min,t.train_max),beyond_train=outside(d.train_min,d.train_max),
                    beyond_default=outside(d['min'],d['max']),last20=histbest[180]-L[best],last50=histbest[150]-L[best],
                    end_gap=L[-1]-L[best],step200_rmse=full[-1],**{f'first_{v}':first(np.maximum(full,mid)<=v) for v in TH},
                    **{k:v.any() for k,v in flags.items()},projection_rate=trunc.mean(),projected_steps=trunc.any(1).mean(),
                    projection_count=trunc.sum(),blocked=abs(blocked).sum(),proposal=proposal.sum(),
                    blocked_ratio=abs(blocked).sum()/proposal.sum(),actual_rmse='NOT_AVAILABLE' if b=='B0' else 'PENDING_SPECTRE',
                    surrogate_rmse='NOT_AVAILABLE' if b=='B0' else 'PENDING_SPECTRE',numeric_op='NOT_EVALUATED')
                row['risk']=bool(row['sparse'] or row['beyond_train'])
                rows.append(row)
                if j==win:
                    row['prediction_row']=len(predictions)
                    pred=[a['responses'][0,j],a['responses'][best,j],a['pred'][j]]
                    if b=='B0': pred=[archive[k][w.prediction_row] for k in ['initial_db','continuous_db','quantized_db']]
                    predictions.append(pred)
                    manifest.append(dict(**key,candidate_uid=cid,parameters_si=json.loads(row['quantized_si']),
                        stage=t.stage[0],sampling_group=t.group[0],min_si=json.loads(row['min_si']),max_si=json.loads(row['max_si']),
                        design_sha256=d.design_sha256.iloc[0],config_sha256=config,prediction_row=len(predictions)-1,
                        loss_db2=row['loss_db2'],full_rmse_db=rmse,core_rmse_db=bands['core'],best_iteration=best,
                        nearest=ds[0],k20=ds[19],risk=row['risk']))
            multi.append(dict(**base,best_start=win+1,rmse_std=np.std([v['rmse'] for v in rows[-3:]]),
                rmse_range=np.ptp([v['rmse'] for v in rows[-3:]]),pair_param=pdist(norm(a['quantized'],d)).mean()/np.sqrt(n),
                pair_response=pdist(a['pred']).mean()/np.sqrt(200)))
    def write(name,x):
        pd.DataFrame(x).to_csv(folder/(name+'.csv'),index=False)
    frame=pd.DataFrame(rows)
    chosen=frame[frame.selected]
    write('all_starts',frame);write('candidate_results',chosen)
    write('candidate_parameters',[dict(candidate_uid=x['candidate_uid'],target_uid=x['target_uid'],
          method=x['method'],topology=x['topology'],**x['parameters_si']) for x in manifest])
    write('optimization_history',pd.concat(history));write('projection_history',pd.concat(proj))
    write('gradient_summary',params);write('multistart',multi)
    if checks: table('B0_reconstruction',checks)
    a,c,q=np.array(predictions).transpose(1,0,2)
    np.savez(folder/'predictions.npz',candidate_uid=chosen.candidate_uid.to_numpy(str),hz200=hz,
             initial_db=a,continuous_db=c,quantized_db=q)
    save(folder/'candidate_manifest.json',dict(run_id=run.name,boundary=b,checkpoint_sha256=HASH,
         files={p.name:sha(p) for p in folder.glob('*') if p.is_file() and p.name!='candidate_manifest.json'},
         candidates=manifest))
    print(b,chosen.groupby('method').rmse.mean(),flush=True)
if __name__=='__main__':
    pools=training()
    for b in sys.argv[2:] or DIR: export(ROOT/sys.argv[1],b,pools)
