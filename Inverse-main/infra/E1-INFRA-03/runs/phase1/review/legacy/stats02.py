"""Anomaly diagnostics precede acceptance summaries. No filtering for formal metrics."""
from core02 import *

def screen(x,floor):
    x=np.abs(x)
    q1,med,q3=np.percentile(x,[25,50,75])
    iqr=q3-q1
    mad=np.median(abs(x-med))
    mad_hi=med+(3.5*mad/.6744897501960817 if mad else floor)
    iqr_hi=q3+1.5*iqr
    flags=(x>floor)&((x>iqr_hi)|(x>mad_hi))
    info=dict(n=x.size,median=med,iqr=iqr,mad=mad,iqr_upper=iqr_hi,mad_upper=mad_hi,
              numerical_floor=floor,flagged=int(flags.sum()),max_abs=x.max(),max_ties=int(np.sum(x==x.max())))
    return flags,info

def anomalies(out,ids,f,errs,old):
    summary=[]; top=[]; contributions=[]; global_flags=set()
    eps=64*np.finfo(float).eps
    for key,err,scale in zip(["gain_db","phase_deg","complex"],errs,
                              [max(1.,np.max(abs(20*np.log10(abs(old))))),180.,max(1.,np.max(abs(old)))]):
        floor=scale*eps
        values=abs(err)
        sample=np.sqrt(np.mean(values**2,axis=1))
        for scope,arr in [("sample",sample),("point",values.ravel())]:
            flags,info=screen(arr,floor)
            ss=arr**2
            total=ss.sum()
            weights=ss/total if total else [None]*len(arr)
            loo=np.sqrt(np.maximum(0,total-ss)/(len(arr)-1))
            full=np.sqrt(total/len(arr))
            rank=np.argsort(-arr,kind="stable")
            mx=rank[0]
            decode=lambda i: (int(i),None) if scope=="sample" else divmod(int(i),len(f))
            i,j=decode(mx)
            for k in np.flatnonzero(flags):
                global_flags.add(decode(k)[0])
            summary.append(dict(scope=scope,metric=key,**info,sse=total*(len(f) if scope=="sample" else 1),
                         peak_id=ids[i],peak_hz=f[j] if j is not None else None,
                         max_sse_fraction=weights[mx],full_rmse=full,rmse_drop_first_max=loo[mx],
                         max_abs_loo_impact=np.max(abs(loo-full))))
            for pos,k in enumerate(rank[:24 if scope=="sample" else 10],1):
                i,j=decode(k)
                item=dict(scope=scope,metric=key,rank=pos,candidate_uid=ids[i],frequency_hz=f[j] if j is not None else None,
                          error_or_rmse=arr[k],sse_fraction=weights[k],rmse_without=loo[k],
                          change_if_removed=loo[k]-full,flagged=flags[k])
                if pos<=10:
                    top.append(item)
                if scope=="sample":
                    contributions.append(item)
    table(out/"anomaly_analysis.csv",summary)
    table(out/"top10_errors.csv",top)
    table(out/"sample_influence.csv",contributions)
    return summary,global_flags

def describe(g,p,d,old):
    def detail(x):
        return [rms(x),np.mean(abs(x)),*np.percentile(abs(x),[95,99]),np.max(abs(x))]
    row={}
    for key,x,unit in [("gain",g,"db"),("phase",p,"deg")]:
        for field,value in zip(["rmse","mae","p95_abs","p99_abs","max_abs"],detail(x)):
            row[f"{key}_{field}_{unit}"]=value
    row.update(real_rmse=rms(d.real),imag_rmse=rms(d.imag),complex_rmse=rms(d),
               normalized_complex_rmse=rms(d)/rms(old),complex_max_abs=np.max(abs(d)),
               real_exact=int(np.sum(d.real==0)),imag_exact=int(np.sum(d.imag==0)),complex_exact=int(np.sum(d==0)),
               real_exact_fraction=np.mean(d.real==0),imag_exact_fraction=np.mean(d.imag==0),complex_exact_fraction=np.mean(d==0))
    return row

def frequency(out,entries,f,old,new):
    labels=[e["candidate_uid"] for e in entries]
    ge,pe,delta=errors(new,old)
    anom,bad=anomalies(out,labels,f,(ge,pe,delta),old)
    per=[]
    for i,e in enumerate(entries):
        g0,g1=20*np.log10(abs(old[i])),20*np.log10(abs(new[i]))
        a,b=np.argmax(g0),np.argmax(g1)
        row=describe(ge[i],pe[i],delta[i],old[i])
        per.append(dict(candidate_uid=labels[i],simulation_uid=e["simulation_uid"],difficulty=e["difficulty"],
             version=e["version"],**row,points=len(f),gain_max_first_hz=f[np.argmax(abs(ge[i]))],
             gain_max_ties=int(np.sum(abs(ge[i])==row["gain_max_abs_db"])),phase_max_first_hz=f[np.argmax(abs(pe[i]))],
             low_delta_db=ge[i,0],peak_delta_db=g1[b]-g0[a],peak_history_hz=f[a],peak_new_hz=f[b],
             peak_delta_hz=f[b]-f[a],pass_all=all(row[k]<=v for k,v in LIMITS.items())))
    table(out/"frequency_error_per_sample.csv",per)
    groups=[]
    for label in ["Full","Regular","Difficult","BASE","NEG","POS","RAND"]+(["excluded_diagnostic"] if bad and len(bad)<24 else []):
        sel=[i for i,e in enumerate(entries) if label in ("Full",e["difficulty"],e["version"]) or
             (label=="excluded_diagnostic" and i not in bad)]
        groups.append(dict(group=label,n=len(sel),points=len(f)*len(sel),
             **describe(ge[sel],pe[sel],delta[sel],old[sel]),passing=sum(per[i]["pass_all"] for i in sel),
             **{"worst_"+k:max(per[i][k] for i in sel) for k in LIMITS}))
    table(out/"frequency_error_summary.csv",groups)
    table(out/"summary_regular_difficult_full.csv",groups[:3])
    table(out/"summary_by_version.csv",groups[3:7])
    return per,groups,anom

def cross(out,ids,old,new):
    ga=20*np.log10(abs(new))
    gb=20*np.log10(abs(old))
    mag=np.sqrt(np.mean((ga[:,None,:]-gb[None,:,:])**2,axis=2))
    cx=np.sqrt(np.mean(abs(new[:,None,:]-old[None,:,:])**2,axis=2)/np.mean(abs(old)**2,axis=1)[None,:])
    match=[]
    for matrix,name in [(mag,"rmse"),(cx,"complex")]:
        table(out/f"cross_{name}_matrix.csv",[dict(new_candidate=uid,**dict(zip(ids,row))) for uid,row in zip(ids,matrix)])
        for i,row in enumerate(matrix):
            order=np.argsort(row)
            match.append(dict(matrix=("gain" if name=="rmse" else "complex"),candidate_uid=ids[i],nearest=ids[order[0]],nearest_error=row[order[0]],
                 runner_up=ids[order[1]],runner_up_error=row[order[1]],diagonal=row[i],
                 unique_diagonal_minimum=bool(i==order[0] and row[i]<row[order[1]])))
    table(out/"cross_matches.csv",match)
    for key in ("gain","complex"):
        need(sum(x["matrix"]==key for x in match)==len(ids),key+" match rows")
    return mag,cx,{key:dict(unique=sum(x["unique_diagonal_minimum"] for x in match if x["matrix"]==key),
                 min_off_diagonal=float(np.min(matrix[~np.eye(len(ids),dtype=bool)])),max_diagonal=float(np.max(np.diag(matrix))))
                 for key,matrix in [("gain",mag),("complex",cx)]}

def timings(out,states,previous):
    T=[]
    parse=dt.datetime.fromisoformat
    for st in sorted(states,key=lambda v:v["seq"]):
        times={n:v["elapsed_s"] for n,v in st["events"].items()}
        a,b,c=times["request.json"],times["running.json"],times["result.json"]
        need(a<=b<min(times["response.csv"],times["dc.tsv"])<=max(times["response.csv"],times["dc.tsv"])<=c,"order")
        d=st["submit_call_s"]
        total=st["end_to_end_s"]
        s=st["spectre_s"]; o=st["ocean_s"]
        gap=(parse(st["submit_time"])-parse(T[-1]["finished"])).total_seconds() if T else 0.
        need(gap>=0 and c-b-s-o>-.02 and total>s+o,"timing")
        T.append(dict(seq=st["seq"],candidate_uid=st["candidate_uid"],start=st["submit_time"],
             returned=st["return_time"],finished=st["finish_time"],prior_gap_s=gap,
             windows_submission_observed_s=a,wait_until_running_s=b-a,wait_for_result_s=c-a,
             spectre_s=s,ocean_s=o,running_to_result_residual_s=c-b-s-o,
             return_minus_result_observation_s=d-c,windows_verification_s=st["validation_s"],
             submit_call_s=d,other_s=total-s-o,end_to_end_s=total))
    by=lambda key: np.array([r[key] for r in T])
    elapsed=by("end_to_end_s")
    long,diagnosis=screen(elapsed,0.)
    for row,flag in zip(T,long):
        row["long_duration_flag"]=flag
    table(out/"timing_per_sample.csv",T)
    summary=[]
    for key in T[0]:
        if not key.endswith("_s"):
            continue
        v=by(key)
        avg=v.mean()
        summary.append(dict(stage=key,mean=avg,median=np.median(v),min=v.min(),max=v.max(),p90=np.percentile(v,90),
                            p95=np.percentile(v,95),std=v.std(),cv=v.std()/avg if avg else None,total=v.sum()))
    table(out/"timing_summary.csv",summary)
    wall=(parse(T[-1]["finished"])-parse(T[0]["start"])).total_seconds()
    n=elapsed.sum()
    ref=float(next(x["cli_wall_s"] for x in rows(previous) if x["mode"]=="replay"))
    estimates=[dict(samples=k,estimated_seconds=k*elapsed.mean(),estimated_minutes=k*elapsed.mean()/60,
                    estimated_hours=k*elapsed.mean()/3600) for k in [100,160,500,1000,5000,10000]]
    table(out/"serial_estimates.csv",estimates)
    info=dict(stages={s["stage"]:s for s in summary},span_s=wall,active_s=n,
              stage_break_s=T[2]["prior_gap_s"],other_gaps_s=wall-n-T[2]["prior_gap_s"],
              active_per_min=60*len(T)/n,wall_per_min=60*len(T)/wall,
              first12_mean_s=elapsed[:12].mean(),last12_mean_s=elapsed[12:].mean(),
              relative_change=elapsed[12:].mean()/elapsed[:12].mean()-1,
              without_pilot_first11_mean_s=elapsed[2:13].mean(),without_pilot_last11_mean_s=elapsed[13:].mean(),
              linear_slope_s_per_job=np.polyfit(np.arange(len(elapsed)),elapsed,1)[0],
              duration_diagnostics=diagnosis,long_ids=[r["candidate_uid"] for r in T if r["long_duration_flag"]],
              previous_replay_s=ref,mean_change_vs_previous=elapsed.mean()/ref-1,estimates=estimates,
              fractions={k:by(k).sum()/n for k in ("spectre_s","ocean_s","other_s")})
    return T,info

