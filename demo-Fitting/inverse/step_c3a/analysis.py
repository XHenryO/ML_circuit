from base import *
from metrics import rms,TH,norm
from scipy.spatial import cKDTree
ORDER=["Regular","Difficult","Full"]
KEY=["method","boundary","budget"]
INTERVALS=[(200,500),(500,1000),(1000,2000),(200,2000)]
FOCUS=["MP_4A_000767","PATH_4C_D_001218","RC_4C_D_001651","IND_4C_D_001279","IND_4C_D_001463","MP_4B_001379"]
EPS=.001


def table(name,rows):
    pd.DataFrame(rows).to_csv(R/(name+".csv"),index=False)


def sets_for(df):
    return {"Regular":set(df.loc[df.category!="difficult","target_uid"]),
            "Difficult":set(df.loc[df.category=="difficult","target_uid"]),"Full":set(df.target_uid)}


def screen(frame):
    scopes=sets_for(frame)
    flags=[]
    ranks=[]
    for label,uids in scopes.items():
        p=frame[frame.target_uid.isin(uids)]
        for metric in ["rmse","core","weighted"]:
            z=p.pivot(index="target_uid",columns=KEY,values=metric)
            n=len(z)
            loo=(z.sum()-z)/(n-1)
            before=z.mean().rank(method="min")
            after=loo.rank(axis=1,method="min")
            for key,s in z.items():
                base=dict(scope=label,metric=metric,method=key[0],boundary=key[1],budget=key[2])
                share=s**2/(s**2).sum()
                diag={}
                for prefix,x in [("raw",s),("log",np.log10(s))]:
                    q1,med,q3=np.quantile(x,[.25,.5,.75])
                    mad=np.median(abs(x-med))
                    cutoff=q3+1.5*(q3-q1)
                    diag.update({prefix+"_value":x,prefix+"_q1":q1,prefix+"_q3":q3,prefix+"_median":med,
                       prefix+"_iqr_cutoff":cutoff,prefix+"_mad":mad,prefix+"_iqr_flag":x>cutoff,
                       prefix+"_mad_flag":(.67448975*(x-med)>3.5*mad)&(mad>0)})
                flags.append(pd.DataFrame(dict(**base,target_uid=s.index,share_pct=100*share,attention=share>=.1,
                          severe=share>=.25,dominant=share>=.5,mean=s.mean(),loo=loo[key],
                          influence=s.mean()-loo[key],pooled=np.sqrt((s*s).mean()),
                          loo_pooled=np.sqrt(((s*s).sum()-s*s)/(n-1)),rank=before[key],
                          loo_rank=after[key],**diag)))
            for uid in z.index:
                ranks.append(dict(scope=label,metric=metric,target_uid=uid,any_change=(before!=after.loc[uid]).any(),
                          best=str(z.mean().idxmin()),best_without=str(loo.loc[uid].idxmin()),
                          top_changed=z.mean().idxmin()!=loo.loc[uid].idxmin()))
    flags=pd.concat(flags,ignore_index=True)
    table("outliers",flags)
    table("rank_sensitivity",ranks)
    severe=flags[(flags.metric=="rmse")&flags.severe]
    prior=[next(u for u in scopes["Full"] if u.endswith("|"+s)) for s in FOCUS[:3]]
    excluded=set(severe[severe.scope=="Full"].target_uid)
    scopes.update(B38=scopes["Full"]-set(prior[:2]),C37=scopes["Full"]-set(prior),
           JointClean=scopes["Full"]-excluded,AllClean=scopes["Full"]-set(severe.target_uid),
           RegularClean=scopes["Regular"]-set(severe.target_uid))
    ensure([len(scopes[v]) for v in ORDER+["B38","C37"]]==[32,8,40,38,37],"fixed membership")
    all_metrics=set(flags[flags.severe].target_uid)
    scopes["AnyMetricClean"]=scopes["Full"]-all_metrics
    scopes["RegularAnyClean"]=scopes["Regular"]-all_metrics
    prev=load('historical_membership')
    for key,g in prev.groupby('scope'):
        if key in ['Regular','Difficult','Full','B38','C37']:assert set(g[g.included].target_uid)==scopes[key]
        scopes['History_'+key]=set(g[g.included].target_uid)
    assert scopes['History_D_clean']==scopes['Full']-set(severe[(severe.scope=='Full')&severe.method.str.endswith('_GNN')].target_uid)
    scopes['C_only_clean']=scopes['Full']-set(severe[(severe.scope=='Full')&severe.method.str.endswith('_C')].target_uid)
    scopes['AB']=set(frame[frame.stage!='4C'].target_uid)
    scopes['4C']=set(frame[frame.stage=='4C'].target_uid)
    table("membership",[dict(scope=k,target_uid=u,short=u.split("|")[-1],included=u in v,n=len(v)) for k,v in scopes.items()
             for u in sorted(scopes["Full"])])
    return scopes,sorted(set(FOCUS)|{u.split("|")[-1] for u in flags[flags.severe].target_uid})


def combine():
    sys.path.insert(0,str(HOME))
    from models import predict_response,three,_load
    import torch
    torch.set_num_threads(1)
    f=load('frequency')
    pack=read_npz(R/'targets.npz')
    gn=read_npz(R/'cross_gnn.npz')
    tables=[];arrays=[]
    for folder,key in [(R,'modelc'),(G,'gnn')]:
        frame=load('candidate_results',folder)
        if folder==G:frame=frame.merge(load('gnn_extra'),on='candidate_uid',validate='one_to_one')
        assert np.array_equal(gn['uid_'+key],frame.candidate_uid)
        a=read_npz(folder/'predictions.npz')
        self_db=a['quantized_db'][frame.prediction_row]
        gnn=gn[key] if folder==R else self_db
        mc=np.empty_like(gnn)
        for t,h in frame.groupby('topology'):
            mc[h.index]=predict_response(t,np.stack(h.quantized_si.map(vec)),f.hz.values).numpy()
        if folder==R:
            np.testing.assert_allclose(mc,self_db,atol=1e-10,rtol=0)
            mc=self_db
        ref=pack['target_db'][[int(s[:2]) for s in frame.batch]]
        for tag,pred in [('gnn',gnn),('mc',mc),('gap',gnn-mc+ref),('cross',gnn if folder==R else mc)]:
            err=pred-ref
            frame[tag+'_full']=rms(err)
            frame[tag+'_core']=rms(err[:,f.core.values])
            frame[tag+'_weighted']=np.sqrt(err**2@f.weight.values)
        frame['gap_peak']=abs(gnn-mc).max(1)
        frame['gap_hz']=f.hz.values[abs(gnn-mc).argmax(1)]
        frame['cross_delta']=frame.cross_full-frame.rmse
        frame['both_good']=(frame[['rmse','core','cross_full','cross_core']].max(axis=1)<=.1)
        frame['disputed']=(frame[['rmse','core']].max(axis=1)<=.1)&(frame[['cross_full','cross_core']].max(axis=1)>.25)
        frame['dual_max']=frame[['rmse','core','cross_full','cross_core']].max(axis=1)
        arrays.append(np.stack([mc,gnn],1));tables.append(frame)
    x=pd.concat(tables,ignore_index=True).merge(load('targets')[['target_uid','stage','sampling_group']],on='target_uid',validate='many_to_one')
    curves=np.concatenate(arrays)
    archive(R/'combined.npz',dict(uid=x.candidate_uid.to_numpy(str),mc=curves[:,0],gnn=curves[:,1]))
    dev=pd.concat([load('parameter_diagnostics'),load('gnn_diagnostics')],ignore_index=True)
    aux=dev[dev.selected&dev.field.isin(['ws_finger_m','ls_m','rmul_ohm','cmul_f','ibiass_a'])].groupby(KEY+['target_uid']).quant_hit.any()
    defs=csv(PREV/'tables/boundary_definition.csv')
    support=[];refs=[]
    for t,h in x.groupby('topology'):
        cfg=jread(DEMO/'dataset_4abc'/t/'design.json')
        d=defs[defs.topology==t].copy()
        d['log']=d.sampling_scale=='log'
        train=np.load(HOME/'results/forward'/t/'curves_train.npz')
        xx=train['x']
        assert len(xx)==4000
        tree=cKDTree(norm(xx,d))
        scale=np.sqrt(len(d))
        p95=np.quantile(tree.query(tree.data,21)[0][:,[1,5,20]]/scale,.95,axis=0)
        q=np.stack(h.quantized_si.map(vec))
        ds,near=tree.query(norm(q,d),20)
        ds/=scale
        boxes=[]
        for st in ['4A','4B']:
            for conf in cfg['sampling'][st]['groups'].values():
                boxes.append(np.array([conf['bounds_si'].get(r.field,[r.min,r.max]) for r in d.itertuples()]).T)
        def outside(v):
            return ~np.any([((v>=lo*(1-1e-10))&(v<=hi*(1+1e-10))).all(1) for lo,hi in boxes],axis=0)
        assert not outside(xx).any()
        data=pd.DataFrame(dict(candidate_uid=h.candidate_uid,ab_nearest=ds[:,0],ab_uid=train['uid'][near[:,0]],ab_k5=ds[:,4],ab_k20=ds[:,19],ab_sparse=ds[:,19]>p95[2],outside_ab_box=outside(q),outside_ab_train=((q<xx.min(0)*(1-1e-10))|(q>xx.max(0)*(1+1e-10))).any(1)))
        def proxies(z,db):
            a=pd.DataFrame(z,columns=REG[t]['order'])
            drop=a.rl_ohm*(a.ibias_a+(a.ibiass_a/2 if t=='CTLE-Path' else 0))
            v=dict(drop=drop,headroom=cfg['fixed']['Vdd']-drop,peak_db=db.max(1)-db[:,0],lf_db=db[:,0])
            if t=='CTLE-IND':v.update(damping=a.rl_ohm*np.sqrt(cfg['fixed']['CL']/a.ind_h)/2,ind_ps=1e12*a.ind_h/a.rl_ohm)
            if t=='CTLE-RC':v.update(rc_ps=1e12*a.rlf_ohm*a.clf_f,rlf_extension=a.rlf_ohm<250*(1-1e-10),clf_extension=a.clf_f>8e-14*(1+1e-10))
            if t=='CTLE-Path':
                xt=torch.tensor(z)
                m,s=three.parts(xt,_load(t,xt.device),6)
                u=2/xt[:,5]
                b=m[0]*u;c=s[0]*(u+m[0]+m[1])
                v['cancel_ratio']=(abs(b-c)/(b+c)).numpy()
            return pd.DataFrame(v)
        tr=proxies(xx,train[REG[t]['model']][:,train['idx']])
        pv=proxies(q,curves[h.index,0])
        for k in pv:
            data[k]=pv[k].values
            if pv[k].dtype==bool:continue
            low,high=tr[k].quantile([.05,.95])
            refs.append(dict(topology=t,metric=k,p05=low,p95=high))
            data[k+'_tail']=(pv[k]<low if k in ['damping','headroom','cancel_ratio'] else ((pv[k]<low)|(pv[k]>high)) if k in ['lf_db','rc_ps','ind_ps'] else pv[k]>high).values
        refs.extend([dict(topology=t,metric=k,p95=v) for k,v in zip(['ab_nearest','ab_k5','ab_k20'],p95)])
        support.append(data)
    x=x.merge(pd.concat(support),on='candidate_uid',validate='one_to_one')
    x=x.merge(aux.rename('aux_hit').reset_index(),on=KEY+['target_uid'],how='left',validate='one_to_one')
    x['physical_tail']=x[['drop_tail','damping_tail','rc_ps_tail','peak_db_tail','lf_db_tail','cancel_ratio_tail']].eq(True).any(axis=1)
    x['both025']=x[['rmse','core']].max(axis=1)<=.25
    x['both01']=x[['rmse','core']].max(axis=1)<=.1
    assert np.array_equal(x.candidate_uid,np.load(R/'combined.npz')['uid'])
    save('ab_reference',refs)
    ids=['candidate_uid','target_uid','short','topology','category','stage',*KEY,'start','rmse','core','weighted']
    save('support_distance',x[ids+['nearest','k5','k20','sparse','beyond_train','nearest_uid','quant_hit','grad_peak']+x.columns[x.columns.get_loc('ab_nearest'):].tolist()])
    save('cross_evaluation',x[ids+x.columns[x.columns.get_loc('gnn_full'):x.columns.get_loc('stage')].tolist()+['ab_sparse','sparse','physical_tail','quant_hit']])
    save('combined_results',x)
    save('recommended_review',x.assign(screen=x.both_good&~x.ab_sparse&~x['sparse']&~x.quant_hit&~x.physical_tail&~x.outside_ab_box).sort_values(['screen','dual_max','budget'],ascending=[False,True,True]).drop_duplicates(['target_uid','method']).loc[:,ids+['screen','dual_max','gap_full','cross_full','cross_core','quant_hit','physical_tail','ab_sparse','sparse','quantized_si']])
    return x,dev

def subsets(x,scopes):
    for name in ORDER+['AB','4C','JointClean','History_D_clean','History_AnyMetricClean','C_only_clean','B38','C37']:
        p=x[x.target_uid.isin(scopes[name])]
        yield name,'All',p
        if name in ORDER+['AB','4C','JointClean']:
            for t,h in p.groupby('topology'):yield name,t,h
def summarize(x,dev,scopes):
    stats=[];rates=[];bounds=[];sens=[];devices=[];relation=[]
    means='rmse core weighted lf high initial_rmse initial_core initial_weighted improvement improvement_pct best_iteration quantization_db quantization_db2 rmse_std rmse_range pair_response pair_param seconds continuous_rmse continuous_core instant_rmse initial_hit ever persistent instant_hit best_hit quant_hit projected_steps blocked_ratio projection_rate blocked proposal_count max_simultaneous quant_count grad_peak nearest k20 sparse ab_nearest ab_k20 ab_sparse outside_ab_box outside_ab_train beyond_train cross_full cross_core gap_full gap_core gap_peak both_good disputed both025 both01 physical_tail drop_tail last200_std last200_up end_gap'.split()
    starts=pd.concat([load('all_starts'),load('all_starts',G).merge(load('gnn_extra'),on='candidate_uid')])
    for scope,top,p in subsets(x,scopes):
        for keys,h in p.groupby(KEY):
            info=dict(scope=scope,topology=top,**dict(zip(KEY,keys)),n=len(h))
            r=dict(**info,**h[means].mean().to_dict(),pooled=rms(h.rmse.values),core_pooled=rms(h.core.values),peak_abs=h.max_abs.max(),seconds_n=h.seconds.count(),at_end=h.best_at_end.sum(),q_worse=(h.quantization_db2>0).sum(),grad_max=h.grad_peak.max())
            for k in ['rmse','core','weighted','lf','high','best_iteration','seconds']:
                for suf,v in zip(['median','p90','p95','max'],h[k].dropna().quantile([.5,.9,.95,1])):r[k+'_'+suf]=v
            stats.append(r)
            for th in TH:
                for name,k in [('full',h.rmse),('core',h.core),('both',np.maximum(h.rmse,h.core)),('consensus',h.dual_max)]:
                    rates.append(dict(**info,threshold=th,band=name,count=(k<=th).sum(),percent=100*(k<=th).mean()))
            if top=='All':
                drop=h.loc[h.rmse.idxmax()]
                rem=h.drop(drop.name)
                sens.append(dict(**info,removed=drop.target_uid,original=h.rmse.mean(),remaining=rem.rmse.mean(),core=rem.core.mean(),weighted=rem.weighted.mean()))
    for scope in ORDER:
        for level,p in [('winner',x),('start',starts)]:
            a=p[p.target_uid.isin(scopes[scope])].copy()
            a['any_projection']=a.proposal_count>0
            for cols in [KEY,KEY+['topology']]:
                g=a.groupby(cols)
                h=g['initial_hit ever any_projection proposal_count projected_steps blocked blocked_ratio projection_rate instant_hit best_hit quant_hit persistent max_simultaneous quant_count grad_peak rmse'.split()].mean()
                h['n']=g.size()
                h['peak_abs_grad']=g.grad_peak.max()
                h['median_first_hit']=g.first_hit.median()
                h['quant_hit_n']=g.quant_hit.sum()
                bounds.append(h.reset_index().assign(level=level,scope=scope))
                for hit in ['ever','quant_hit','any_projection']:
                    tab=a.groupby(cols+[hit]).rmse.agg(['mean','median','size']).reset_index().rename(columns={hit:'hit'})
                    relation.append(tab.assign(level=level,scope=scope,event=hit))
            v=dev[dev.target_uid.isin(scopes[scope])&~dev.zero_span]
            if level=='winner':v=v[v.selected]
            g=v.groupby(KEY+['topology','field'])
            h=g['ever_low ever_high ever_hit low_rate high_rate longest_hit endpoint_low endpoint_high best_low best_high quant_low quant_high quant_hit best_hit persistent low_proposals high_proposals low_block high_block blocked blocked_ratio projection_rate grad_max'.split()].mean()
            h['n']=g.size()
            h['max_run']=g.longest_hit.max()
            h['first_median']=g.first_hit.median()
            h['grad_peak']=g.grad_max.max()
            h['proposals_total']=g.low_proposals.sum()+g.high_proposals.sum()
            devices.append(h.reset_index().assign(scope=scope,level=level))
    for k,arr in [('boundary_analysis',bounds),('device_stats',devices),('boundary_error',relation)]:
        s=pd.concat(arr,ignore_index=True)
        s['topology']=s.topology.fillna('All')
        save(k,s)
    save('summary',stats);save('thresholds',rates);save('sensitivity',sens)
    save('physical_summary',x.groupby(['topology',*KEY])['drop headroom peak_db lf_db damping rc_ps cancel_ratio drop_tail damping_tail peak_db_tail rc_ps_tail rlf_extension clf_extension cancel_ratio_tail aux_hit lf_db_tail ab_sparse outside_ab_box outside_ab_train'.split()].mean().reset_index())
    save('ablation_starts',starts.groupby(KEY+['start'])[['rmse','initial_rmse','quant_hit','selected','grad_peak']].mean().reset_index())
    snap=pd.concat([load('snapshots'),load('snapshots',G)])
    save('checkpoints',snap.groupby(['method','boundary','step','best_start'])[['instant_loss','instant_rmse','best_loss','best_weighted','best_rmse','best_core','seconds']].mean().reset_index())
def pairs(x,scopes):
    rng=np.random.default_rng(42)
    out=[];detail=[]
    for scope,top,p in subsets(x,scopes):
        n=p.target_uid.nunique()
        if n<2:continue
        idx=rng.integers(n,size=(10000,n))
        weights=np.zeros((10000,n))
        np.add.at(weights,(np.arange(10000)[:,None],idx),1/n)
        groups={k:v.sort_values('target_uid').reset_index(drop=True) for k,v in p.groupby(KEY)}
        tests=[]
        for m,b,t in groups:
            if t==200:
                for l,r in INTERVALS:tests.append(('budget',(m,b,l),(m,b,r)))
            if b=='B1':tests.append(('boundary',(m,b,t),(m,'B2',t)))
            if m.startswith('Random'):
                tests.append(('init',(m,b,t),(m.replace('Random','NN'),b,t)))
                if t==2000:tests.append(('catchup',(m,b,t),(m.replace('Random','NN'),b,200)))
            if m.endswith('_GNN'):tests.append(('model',(m,b,t),(m.replace('_GNN','_C'),b,t)))
        for kind,l,r in tests:
            a,c=groups[l],groups[r]
            assert a.target_uid.equals(c.target_uid) and len(a)==n
            base=dict(kind=kind,scope=scope,topology=top,n=n,left=l[0],boundary=l[1],budget=l[2],right=r[0],right_boundary=r[1],right_budget=r[2])
            cols='rmse core weighted continuous_rmse quant_hit ever sparse ab_sparse gap_full both01 both025 rmse_std grad_peak projection_rate'.split()
            da=a[cols].to_numpy(float)-c[cols].to_numpy(float)
            ci=np.quantile(weights@da[:,:3],[.025,.975],axis=0)
            v=da[:,0]
            gain={k+'_delta':s for k,s in zip(cols,da.mean(0))}
            out.append(dict(**base,**gain,ci_low=ci[0,0],ci_high=ci[1,0],core_low=ci[0,1],core_high=ci[1,1],weighted_low=ci[0,2],weighted_high=ci[1,2],left_mean=a.rmse.mean(),right_mean=c.rmse.mean(),improved=(v>.001).sum(),worse=(v<-.001).sum(),flat=(abs(v)<=.001).sum(),strict_improved=(v>0).sum(),relative_pct=100*v.mean()/a.rmse.mean(),seconds_change=c.seconds.mean()-a.seconds.mean(),switches=(a.start!=c.start).sum() if kind=='budget' else None,loss_up=(c.loss_db2>a.loss_db2).sum(),best_cont_up=(c.best_loss>a.best_loss).sum(),quant_reversal=((c.best_loss<a.best_loss)&(c.loss_db2>a.loss_db2)&(c.start==a.start)).sum()))
            if scope=='Full' and top=='All':
                detail.append(pd.DataFrame(dict(**base,target_uid=a.target_uid,from_uid=a.candidate_uid,to_uid=c.candidate_uid,from_start=a.start,to_start=c.start,gain=v,core_gain=da[:,1],weighted_gain=da[:,2],before=a.best_loss,after=c.best_loss,q_before=a.loss_db2,q_after=c.loss_db2)))
    p=pd.DataFrame(out)
    save('paired',p);save('paired_targets',pd.concat(detail))
    save('model_comparison',p[p.kind=='model']);save('convergence_analysis',p[p.kind=='budget'])
def main():
    assert jread(R/'verification.json')['status']=='PASS'
    x,dev=combine()
    scopes,focus=screen(x)
    print(focus,flush=True)
    summarize(x,dev,scopes)
    pairs(x,scopes)
    write(R/'analysis.json',dict(focus=focus,counts={k:len(v) for k,v in scopes.items()}))
if __name__=='__main__':main()
