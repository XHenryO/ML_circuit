"""Selection based on E1-B-03 calibration only. No test sequence is needed here."""
from .model import *

def pool():
    cols=['uid','fc','topology','difficulty','numeric_op_pass','V2_cal_mse','V2_cal_eh','V2_cal_isi']
    old=csv(OLD/'per_design_metrics/g8.csv',usecols=cols).query("topology==@T and fc==@FC")
    db=csv(DB/'dataset.csv')
    a=old.merge(db[['uid','sample_id','stage','sampling_group','power_w','merged_row']+ORDER],validate='one_to_one')
    x=a[ORDER].values
    z=norm(x)
    a['margin']=np.minimum(z,1-z).min(1)
    a['legal']=[legal(v) for v in x]
    a['eligible']=a.numeric_op_pass & a.legal & (a.margin>=.01)
    valid=a[a.numeric_op_pass]
    a['calibration_percentile']=valid.V2_cal_mse.rank(pct=True)
    for k in ('margin','power_w','V2_cal_mse'):
        q=valid[k]
        m=q.median()
        l,h=q.quantile([.25,.75])
        a[k+'_iqr']=(a[k]<l-1.5*(h-l))|(a[k]>h+1.5*(h-l))
        a[k+'_mad']=(a[k]-m).abs()>3.5*(q-m).abs().median()/.67448975
    a['reason']=np.select([~a.numeric_op_pass,~a.legal,a.margin<.01],['OP_FAIL','illegal','margin<0.01'],default='outside strata')
    a['initial_category']=''
    return a

def distort(x,d):
    c=inverse(norm(x)+C['alpha']*d)
    q=quant(c)
    dz=norm(q)-norm(x)
    n=np.linalg.norm(dz)
    cos=d@dz/max(n,1e-30)
    rel=q/x-1
    good=legal(c,False) and legal(q) and C['norm_limits'][0]*C['alpha']<=n<=C['norm_limits'][1]*C['alpha'] and cos>=C['min_cosine'] and abs(rel).max()<=C['max_relative']
    return dict(requested_step=C['alpha'],realized_step=n,continuous=c,quantized=q,delta=q-x,
        relative=rel,dz=dz,quantization_error=q-c,boundary_hit=bool(np.any(np.minimum(abs(q/LO-1),abs(q/HI-1))<1e-13)),
        direction_cosine=cos,valid=bool(good),unit=d)

def select(r):
    out=r/'selection'
    a=pool()
    pool0=a[a.eligible].copy()
    seen=set()
    selected=[];checks=[];grad=[];changes=[];candidates=[];history=[];reserves=[]
    taken=set()
    for slot,category in enumerate(['Ordinary']*2+['Excellent']*2+['Difficult_or_Boundary']*2,1):
        w=pool0[~pool0.uid.isin(seen)].copy()
        if slot<3:
            w=w[(w.difficulty=='Regular')&(w.margin>=.03)&w.calibration_percentile.between(.35,.65)].copy()
            w['priority']=(w.calibration_percentile-(.45 if slot==1 else .55)).abs()
            why='Regular 45th percentile' if slot==1 else 'Regular 55th percentile'
        elif slot<5:
            w=w[w.calibration_percentile<=.1].copy()
            w['priority']=w.sample_id.map({k:j for j,k in enumerate(C['preferred'])}).fillna(2)
            why='prior nominee or next best in top decile'
        else:
            w=w[(w.difficulty=='Difficult')|(w.margin<.03)].copy()
            w['priority']=w.difficulty.ne('Difficult')*10+w.margin*(1 if slot==5 else -1)
            why='Difficult nearest legal edge' if slot==5 else 'Difficult largest legal margin'
        w=w.sort_values(['priority','V2_cal_mse','uid'])
        reserves.extend(dict(slot=slot,rank=k,uid=uid,category=category) for k,uid in enumerate(w.uid,1))
        a.loc[w.index,'reason']='reserve'
        rnd=np.random.default_rng([C['seeds']['random'],slot]).standard_normal(7)
        rnd/=np.linalg.norm(rnd)
        for idx,v in w.iterrows():
            uid=v.uid
            x=v[ORDER].values.astype(float)
            fit=fit_base(x)
            g,loss,diff,fd=derivative(x,fit)
            m=np.linalg.norm(g)
            checks.extend(dict(anchor_uid=uid,**c) for c in fd)
            must(all(c['passed'] for c in fd if c['step']==C['fd_main']),'FD '+uid)
            moves=[distort(x,d) for d in [-g/m,g/m,rnd]]
            lengths=[b['realized_step'] for b in moves]
            points=[x]+[b['quantized'] for b in moves]
            distinct=set(tuple(p) for p in points)
            ok=all(b['valid'] for b in moves) and max(lengths)<=C['max_ratio']*min(lengths) and len(distinct)==4 and not distinct&taken
            seen.add(uid)
            history.append(dict(slot=slot,uid=uid,accepted=ok,steps=lengths,cosines=[b['direction_cosine'] for b in moves],
                failed_versions=[k for k,b in zip(VERS[1:],moves) if not b['valid']],ratio=max(lengths)/max(1e-30,min(lengths))))
            if not ok:
                a.loc[idx,'reason']='geometry rejection'
                continue
            taken|=distinct
            a.loc[idx,['reason','initial_category']]=[why,category]
            selected.append(dict(**a.loc[idx].to_dict(),slot=slot,d=fit[0],time_ui=fit[0]/S,gain=fit[1],bias=fit[2],loss=loss,norm_g=m,forward_error=diff))
            if slot==1:
                grid0=verify_grid(x,fit)
                must(max(grid0.values())<1e-8,'common clock')
                write(r/'gradients/grid_check.json',grid0)
            for k,name in enumerate(ORDER):
                grad.append(dict(anchor_uid=uid,parameter=name,si=x[k],log_si=np.log(x[k]),z=norm(x)[k],grad_z=g[k],grad_log=g[k]/SPAN[k],
                    grad_si=g[k]/(x[k]*SPAN[k]),norm_g=m,relative_sensitivity=abs(g[k])/m))
            for j,(version,p) in enumerate(zip(VERS,points)):
                cid=f'E1B04A_{slot:03d}_{version}'
                sid=r.name+'_'+cid
                first=g@(norm(p)-norm(x))
                rec=dict(run_id=r.name,anchor_uid=uid,candidate_uid=cid,simulation_uid=sid,version=version,initial_category=category,
                    difficulty=v.difficulty,topology=T,parameters_si=vec(p),parameter_order=ORDER,units=[a0['unit'] for a0 in SPEC],
                    min_si=vec(LO),max_si=vec(HI),first_order=first,fixed=list(fit),gradient=g,slot=slot,base_sample=v.sample_id,
                    spectre_directory=f'dataset/setup/inverse/e1b04a/{r.name}/{T}/_work_tmp/fixed/{sid}')
                candidates.append(rec)
                if j:
                    b=moves[j-1]
                    for k,name in enumerate(ORDER):
                        changes.append(dict(**info(rec),parameter=name,original=x[k],actual_gradient_dot_delta=first,predicted_first_order_delta_loss=first,
                            **{f:(val[k] if isinstance(val,np.ndarray) else val) for f,val in b.items()}))
            break
        else:raise ValueError('No geometrically feasible candidate at '+str(slot))
    save(a,out/'selection_pool.csv')
    save(selected,out/'initial_candidates.csv')
    save(reserves,out/'reserves.csv')
    write(out/'geometry.json',history)
    save(checks,r/'gradients/gradient_validation.csv')
    save(grad,r/'gradients/gradient_values.csv')
    save(changes,r/'candidates/perturbation_details.csv')
    save([dict(**info(k),run_id=r.name,topology=T,**k['parameters_si']) for k in candidates],r/'candidates/candidate_parameters.csv')
    write(r/'candidates/plan.json',candidates)
    summary=a[a.numeric_op_pass][['V2_cal_mse','margin','power_w']].describe(percentiles=[.1,.25,.5,.75,.9,.95,.99])
    save(summary.rename_axis('statistic').reset_index(),out/'distribution.csv')
    (out/'selection_report.md').write_text('# E1-B-04A 选样记录\n\n500 个开发测试设计中 340 个通过 OP，46 个通过且为历史 Difficult。满足完整余量条件 '+str(int(a.eligible.sum()))+' 个。筛选只读取历史 8 SPS、20 GHz V2 校准分数。候补顺序见 reserves.csv，几何检查见 geometry.json。\n\n'+
        '\n'.join('- '+s['sample_id']+' · '+s['initial_category']+' · '+s['reason'] for s in selected),'utf8')
    return candidates
