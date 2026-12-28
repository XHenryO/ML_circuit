"""Offline E1-INFRA-01 analysis. No queue access, subprocess or simulation.
From a review copy: python -B code/analyze.py --out ../offline-check
"""
from pathlib import Path
import argparse, csv, json, re, sys
import numpy as np
from capture import load, save, require, sha, checkprobe, SID, IFACE, DECK, ATOL, RTOL, LIMITS

HERE = Path(__file__).resolve().parent
R = HERE.parent if HERE.name=="code" else HERE.parent/"review"
E = R/"evidence"
HIST = E/"historical"
require(sha(R/"code/ctle_vm.py")==IFACE,"interface hash")
sys.path.insert(0,str(R/"code"))
import ctle_vm
require(Path(ctle_vm.__file__).resolve()==(R/"code/ctle_vm.py").resolve(),"reader module")

def table(path, rows):
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

def rms(x):
    return float(np.sqrt(np.mean(np.abs(x)**2)))

def evidence(out):
    pre=load(E/"preflight.json")
    win=load(E/"windows_checks.json")
    sid=load(E/"active.json")["session"]
    probe,res=(load(E/m/"result.json") for m in ("probe","replay"))
    checkprobe(probe,pre,sid)
    require(pre["op_atol"]==ATOL and pre["op_rtol"]==RTOL and pre["limits"]==LIMITS,"protocol")
    require(pre["interface_sha256"]==IFACE and win["session"]==sid and
            win["live_read_response_exact"] and win["points"]==1201,"archive")
    require(win["session_files"]==sorted([probe["job"],res["job"],"closed.json"]) and
            load(E/"closed.json")=={"closed":True} and sha(E/"closed.json")==win["closed"]["sha256"],"closure")
    require(re.fullmatch("[0-9a-f]{32}",sid) and probe["job"]!=res["job"],"identity")
    timing=[]
    for mode,reply in [("probe",probe),("replay",res)]:
        d=E/mode
        obs=load(d/"observation.json")
        req=load(d/"request.json")
        job=reply["job"]
        require(re.fullmatch("[0-9a-f]{32}",job) and req==dict(job=job,session=sid,mode=mode,params=None),"request")
        require(reply["ok"] is True and reply["session"]==obs["session"]==sid and reply["mode"]==mode and
                obs["job"]==job and obs["exit_code"]==0 and job not in obs["before"],"reply")
        require(obs["before"]==([] if mode=="probe" else [probe["job"]]),"unexpected pre-existing folder")
        cli=load(d/"stdout.txt")
        require(cli.pop("result_dir").endswith(job) and cli==reply,"CLI output")
        q=win["queue_files"][mode]
        for name,attrs in q.items():
            p=(R if name in ("response.csv","dc.tsv") else d)/name
            require(sha(p)==attrs["sha256"] and p.stat().st_size==attrs["bytes"],p)
        t={n:v["elapsed_s"] for n,v in obs["events"].items()}
        start,end,total=t["request.json"],t["result.json"],obs["elapsed_s"]
        require(0<start<end<=total,"timeline")
        sim,ocn=reply.get("spectre_s",0.),reply.get("ocean_s",0.)
        if mode=="replay":
            require(0<sim and 0<ocn and start<t["running.json"]<
                    min(t["response.csv"],t["dc.tsv"])<=max(t["response.csv"],t["dc.tsv"])<=end
                    <=t["closed.json"]<=total,"event order")
            require(re.fullmatch(r"/tmp/ctle_ind_[A-Za-z0-9_-]+",res["linux_work_dir"]),"work directory")
            require(load(d/"running.json")=={"remaining_runs":0,"mode":"replay"},"budget")
            require(res["deck_sha256"]==DECK and res["parameters_si"]==pre["parameters_si"],"replay inputs")
            require(res["points"]==1201 and res["sha256"]=={n:sha(R/n) for n in ("response.csv","dc.tsv")},"hash")
        timing.append(dict(mode=mode,session=sid,job=job,windows_cli_start=obs["start"],
                request_last_write=q["request.json"]["last_write"],request_first_seen=obs["events"]["request.json"]["first_seen"],
                result_first_seen=obs["events"]["result.json"]["first_seen"],windows_cli_end=obs["end"],
                cli_wall_s=total,cli_to_request_s=start,request_to_result_s=end-start,
                request_to_cli_end_s=total-start,request_to_running_s=t["running.json"]-start if sim else None,
                spectre_s=sim,ocean_s=ocn,tools_s=sim+ocn,request_result_residual_s=end-start-sim-ocn,
                cli_residual_s=total-sim-ocn,result_to_cli_end_s=total-end,exit_code=obs["exit_code"]))
    table(out/"timing_summary.csv",timing)
    save(out/"communication_check.json",dict(roundtrip_pass=True,probe=probe,request_ids_match=True,
         ready_gates_pass=True,pdk_readable_via_inspect_vm=True,license_checked_by_probe=False,
         linux_session_closed=True,shared_folder=pre["source"]+"\\.ctle_vm",probe_timing=timing[0]))
    save(out/"simulation_status.json",dict(result=res,request=load(E/"replay/request.json"),
         running=load(E/"replay/running.json"),timing=timing[1],error=res.get("error"),
         replay_jobs=1,closed=True,hashes_verified=True,independent_new_job=True,
         evidence="Fresh job, budget 1 to 0, distinct /tmp directory, positive tool times, successful PSF and extraction gates, ordered file events.",
         limits="Worker does not export live code hash, process logs, PSF hashes or raw new four-port AC."))
    return pre,res,timing,win

def dc(path):
    pairs=[s.split("\t") for s in path.read_text().splitlines()]
    d={k:v if k.endswith(".path") else float(v) for k,v in pairs}
    require(len(d)==len(pairs) and d["ac_analysis"]==d["dc_analysis"]==1,"analysis markers or duplicate keys")
    require(all(np.isfinite(v) for v in d.values() if not isinstance(v,str)),"DC numeric")
    for m in ("M2","M3"):
        require(d[m+".path"]==m and d[m+".region"].is_integer(),m)
    return d

def operating_points(out,ref):
    a,b=dc(HIST/"dc.tsv"),dc(R/"dc.tsv")
    require(set(a)==set(b) and len(b)==61,"DC and MOS field completeness")
    record=load(HIST/"record.json")
    circuit,=ref["circuit_op"]
    recmos={r["device_name"]:r for r in record["mos_op"]}
    mos={r["device_name"]:r for r in ref["mos_op"]}
    require(len(mos)==len(recmos)==2 and all(mos[m]["op_path"]==m for m in ("M2","M3")),"MOS paths")
    rows=[]
    def add(scope,k,unit,x,y,summary,prior):
        x,y=float(x),float(y)
        atol=ATOL[unit]
        rtol=RTOL if unit!="code" else 0.
        tol=atol+rtol*abs(x)
        delta=y-x
        require(x==float(summary)==float(prior),f"historical OP discrepancy: {scope}.{k}")
        rows.append(dict(scope=scope,quantity=k,unit=unit,history=x,replay=y,history_summary=float(summary),
                         delta=delta,abs_error=abs(delta),relative_error=abs(delta/x) if abs(x)>atol else None,
                         atol=atol,rtol=rtol,limit=tol,exact=x==y,passed=abs(delta)<=tol))
    def circuit_values(d):
        return dict(vdd_v=d["vdd_v"],vin_cm_v=(d["vin_p_v"]+d["vin_n_v"])/2,
                    vout_cm_v=(d["vout_p_v"]+d["vout_n_v"])/2,vout_diff_dc_v=d["vout_p_v"]-d["vout_n_v"],
                    i_vdd_a=-d["i_vdd_a"],i_bias1_a=d["i_bias1_a"],i_bias2_a=d["i_bias2_a"],
                    p_vdd_w=-d["i_vdd_a"]*d["vdd_v"])
    for k,x in circuit_values(a).items():
        add("CTLE",k,k[-1].upper(),x,circuit_values(b)[k],circuit[k],record["circuit_op"][k])
    for m in ("M2","M3"):
        for k in "vgs_v vds_v vth_v vdsat_v id_a gm_s gds_s cgs_f cgd_f cdb_f region_raw".split():
            source=m+"."+k.split("_")[0]
            add(m,k,"code" if k=="region_raw" else k[-1].upper(),a[source],b[source],mos[m][k],recmos[m][k])
    table(out/"op_comparison.csv",rows)
    return rows,dict(fields=len(b),raw_bytes_identical=sha(HIST/"dc.tsv")==sha(R/"dc.tsv"),
                     all_fields_equal=a==b,raw_i_vdd_history_a=a["i_vdd_a"],raw_i_vdd_replay_a=b["i_vdd_a"],
                     quantities=len(rows),exact=sum(r["exact"] for r in rows),passed=sum(r["passed"] for r in rows),
                     all_pass=all(r["passed"] for r in rows),atol=ATOL,rtol_except_region=RTOL)

def ac_inputs(res,pre):
    ref=load(HIST/"selection.json")
    require(ref["sample_id"]==SID and ref["subset_sha256"]==sha(HIST/"ac_response.npz"),"subset")
    for key in ("sampling_manifest","validation","mos_op","circuit_op"):
        require(len(ref[key])==(2 if key=="mos_op" else 1) and all(r["sample_id"]==SID for r in ref[key]),key)
    require(all(float(ref["sampling_manifest"][0][k])==v for k,v in res["parameters_si"].items()),"manifest")
    require(load(HIST/"parameters.json")==dict(res["parameters_si"],sample_id=SID) and
            load(HIST/"record.json")["deck_sha256"]==DECK,"original")
    for name in ("ac.tsv","dc.tsv","frequency.npy","record.json","parameters.json","ac_response.npz"):
        item,=[i for i in pre["inventory"] if Path(i["path"].replace("\\","/")).name==name]
        require(item["sha256"]==(ref["source_npz_sha256"] if name.endswith("npz") else sha(HIST/name)),name)
    grid=np.load(HIST/"frequency.npy",allow_pickle=False)
    with np.load(HIST/"ac_response.npz",allow_pickle=False) as z:
        row,=np.flatnonzero(z["sample_ids"]==SID)
        old=z["H_real"][row]+1j*z["H_imag"][row]
    a=np.loadtxt(HIST/"ac.tsv",ndmin=2)
    require(a.shape==(1201,12) and np.isfinite(a).all(),"history AC")
    ip,im,op,om=(a[:,1::3]+1j*a[:,2::3]).T
    require(np.max(abs(ip-.5))<5.01e-7 and np.max(abs(im+.5))<5.01e-7 and
            np.max(abs(ip-im-1))<1.001e-6,"differential drive")
    h_tsv=(op-om)/(ip-im)
    require(np.allclose(h_tsv,old,rtol=1e-14,atol=0),"historical differential AC mismatch")
    header=(R/"response.csv").read_bytes().splitlines()[0]
    require(header==b"frequency_hz,H_real,H_imag,gain_db,phase_deg","columns")
    raw=np.loadtxt(R/"response.csv",delimiter=",",skiprows=1,ndmin=2)
    require(raw.shape==(1201,5) and np.isfinite(raw).all(),"new AC")
    f,re_part,im_part,gain,phase=raw.T
    new=re_part+1j*im_part
    rf,rh=ctle_vm.read_response(dict(res,result_dir=R))
    require(np.array_equal(rf,f) and np.array_equal(rh,new),"interface reader")
    require(f[0]==1e5 and f[-1]==1e11 and np.all(np.diff(f)>0) and np.min(abs(new))>0,"sweep")
    require(grid.shape==f.shape==old.shape and np.allclose(grid,np.logspace(5,11,1201),rtol=1e-12,atol=0)
            and np.allclose(f,grid,rtol=1e-8,atol=0) and np.all(a[:,::3]==f[:,None]),"frequency grids")
    gain_diff=float(np.max(abs(gain-20*np.log10(abs(new)))))
    phase_diff=float(np.max(abs(phase-np.angle(new,deg=True))))
    require(gain_diff<1e-12 and phase_diff<1e-12,"derived columns")
    info=dict(points=len(f),start_hz=float(f[0]),stop_hz=float(f[-1]),strictly_increasing=True,
              all_finite=True,zero_H=int(np.count_nonzero(new==0)),zero_real=int(np.count_nonzero(re_part==0)),
              zero_imag=int(np.count_nonzero(im_part==0)),min_abs_H=float(min(abs(new))),
              raw_grid_exact=True,canonical_grid_exact=bool(np.array_equal(f,grid)),
              canonical_grid_max_abs_hz=float(max(abs(f-grid))),canonical_grid_max_relative=float(max(abs(f-grid)/grid)),
              gain_csv_recalc_max_abs_db=gain_diff,phase_csv_recalc_max_abs_deg=phase_diff,
              old_four_port_vs_npz_max_abs_H=float(max(abs(h_tsv-old))),
              replay_vs_old_four_port_max_abs_H=float(max(abs(h_tsv-new))),
              exact_complex_points=int(np.sum((old.real==new.real)&(old.imag==new.imag))),
              input_diff_max_deviation=float(max(abs(ip-im-1))),read_response_exact=True,
              independent_new_four_port_export=False,reference_index0=ref["source_row0"],reference_count=ref["source_rows"])
    return ref,grid,f,old,new,h_tsv,info

def screen(label,err,f,floor):
    """Inspect absolute errors before gating. Ties sorted by ascending raw frequency."""
    x=np.abs(err)
    q1,med,q3=np.percentile(x,[25,50,75])
    iqr=q3-q1
    mad=np.median(np.abs(x-med))
    z=np.zeros_like(x)
    if mad>0:
        z=.6744897501960817*(x-med)/mad
    by_iqr=(x>q3+1.5*iqr)&(x>floor)
    by_mad=(z>3.5)&(x>floor) if mad>0 else (x>med+floor)
    flags=by_iqr|by_mad
    squares=x**2
    ss=float(np.sum(squares))
    share=squares/ss if ss else [None]*len(x)
    full=np.sqrt(ss/len(x))
    loo=np.sqrt(np.maximum(0.,ss-squares)/(len(x)-1))
    order=np.argsort(-x,kind="stable")
    i=int(order[0])
    top=[dict(metric=label,rank=rank,index0=int(j),frequency_hz=f[j],abs_error=x[j],
              signed_or_magnitude=err[j],sse_fraction=share[j],rmse_all=full,rmse_omit=loo[j],
              rmse_change_if_omitted=loo[j]-full,iqr_flag=by_iqr[j],mad_flag=by_mad[j],
              tied_max_count=int(np.sum(x==x[i])),above_floor=x[j]>floor)
         for rank,j in enumerate(order[:10],1)]
    stats=dict(metric=label,n=len(x),q1=float(q1),median=float(med),q3=float(q3),iqr=float(iqr),
               mad=float(mad),sse=ss,max_abs=float(x[i]),max_first_frequency_hz=float(f[i]),
               max_ties=int(np.sum(x==x[i])),max_sse_fraction=float(share[i]) if ss else None,
               sumsq_zero=ss==0,roundoff_floor=float(floor),at_roundoff=bool(x[i]<=floor),
               max_abs_loo_rmse_change=float(np.max(np.abs(loo-full))),rmse_without_first_max=float(loo[i]),
               iqr_outliers=int(sum(by_iqr)),mad_outliers=int(sum(by_mad)),outliers=int(sum(flags)))
    return flags,stats,top,share,loo

def metrics(mask,grid,f,old,new,g0,g1,ge,pe,diff):
    def basic(name,x,unit):
        e=x[mask]
        ae=np.abs(e)
        j=int(np.flatnonzero(mask)[np.argmax(ae)])
        return {name+"_"+k+"_"+unit:float(v) for k,v in dict(rmse=rms(e),mae=np.mean(ae),max_abs=np.max(ae),
                p95_abs=np.percentile(ae,95),p99_abs=np.percentile(ae,99)).items()} | {
                name+"_max_first_hz":float(f[j]),name+"_max_ties":int(np.sum(ae==ae.max()))}
    idx=np.flatnonzero(mask)
    i0,i1=(int(idx[np.argmax(g[mask])]) for g in (g0,g1))
    sel=diff[mask]
    m=dict(n=len(idx),**basic("gain",ge,"db"),**basic("phase",pe,"deg"),
           low_frequency_hz=float(f[idx[0]]),low_gain_history_db=float(g0[idx[0]]),
           low_gain_replay_db=float(g1[idx[0]]),low_delta_db=float(ge[idx[0]]),
           peak_gain_history_db=float(g0[i0]),peak_gain_replay_db=float(g1[i1]),
           peak_delta_db=float(g1[i1]-g0[i0]),peak_history_grid_hz=float(grid[i0]),
           peak_history_raw_hz=float(f[i0]),peak_replay_raw_hz=float(f[i1]),
           peak_raw_delta_hz=float(f[i1]-f[i0]),peak_canonical_delta_hz=float(grid[i1]-grid[i0]),
           peak_replay_raw_minus_history_grid_hz=float(f[i1]-grid[i0]),
           real_rmse=rms(sel.real),imag_rmse=rms(sel.imag),complex_rmse=rms(sel),
           normalized_complex_rmse=rms(sel)/rms(old[mask]),complex_max_abs=float(max(abs(sel))),
           complex_max_first_hz=float(f[idx[np.argmax(abs(sel))]]),complex_max_ties=int(np.sum(abs(sel)==max(abs(sel)))))
    return m

def compare(out,grid,f,old,new,tsv):
    g0,g1=[20*np.log10(np.abs(h)) for h in (old,new)]
    u0,u1=[np.rad2deg(np.unwrap(np.angle(h))) for h in (old,new)]
    ge=g1-g0
    pe=np.angle(new*np.conj(old),deg=True)
    diff=new-old
    eps=64*np.finfo(float).eps
    screens={key:screen(key,e,f,eps*scale) for key,e,scale in [
        ("gain_db",ge,max(1.,max(abs(g0)))),("phase_deg",pe,180.),
        ("abs_delta_H",abs(diff),max(1.,max(abs(old))))]}
    bad=np.logical_or.reduce([s[0] for s in screens.values()])
    anom=[x[1] for x in screens.values()]
    table(out/"anomaly_analysis.csv",anom)
    table(out/"top10_errors.csv",[row for v in screens.values() for row in v[2]])
    rows=[]
    for i in range(len(f)):
        row=dict(sample_id=SID,index0=i,frequency_hz=f[i],canonical_hz=grid[i],raw_minus_grid_hz=f[i]-grid[i],
                 history_real=old[i].real,history_imag=old[i].imag,history_tsv_real=tsv[i].real,
                 history_tsv_imag=tsv[i].imag,replay_real=new[i].real,replay_imag=new[i].imag,
                 history_gain_db=g0[i],replay_gain_db=g1[i],gain_error_db=ge[i],
                 history_unwrapped_deg=u0[i],replay_unwrapped_deg=u1[i],wrapped_error_deg=pe[i],
                 delta_real=diff[i].real,delta_imag=diff[i].imag,abs_delta_H=abs(diff[i]),outlier=bad[i])
        for key,(flags,_,_,share,loo) in screens.items():
            row[key+"_sse_fraction"]=share[i]
            row[key+"_rmse_omit"]=loo[i]
            row[key+"_outlier"]=flags[i]
        rows.append(row)
    table(out/"frequency_point_comparison.csv",rows)
    full=metrics(np.ones(len(f),dtype=bool),grid,f,old,new,g0,g1,ge,pe,diff)
    summaries=[dict(scope="full_official",**full)]
    if bad.any() and (~bad).any():
        summaries.append(dict(scope="excluding_flagged_diagnostic",**metrics(~bad,grid,f,old,new,g0,g1,ge,pe,diff)))
    table(out/"frequency_error_metrics.csv",summaries)
    return full,anom,int(sum(bad)),(g0,g1,u0,u1,ge,pe,abs(diff))

def run(out,plots):
    out.mkdir(exist_ok=True,parents=True)
    pre,res,timing,win=evidence(out)
    ref,grid,f,old,new,tsv,info=ac_inputs(res,pre)
    # Use the project's canonical GRID after exact new/old raw-grid equality and tolerance checks.
    # H is always taken directly from the returned CSV. No interpolation.
    np.save(out/"frequency.npy",grid,allow_pickle=False)
    np.save(out/"frequency_raw.npy",f,allow_pickle=False)
    require(np.array_equal(np.load(out/"frequency_raw.npy",allow_pickle=False),f),"raw frequency export")
    np.savez(out/"ac_response.npz",sample_ids=np.array([SID]),H_real=new.real[None,:],H_imag=new.imag[None,:])
    with np.load(out/"ac_response.npz",allow_pickle=False) as z:
        require(z["sample_ids"].tolist()==[SID] and z["H_real"].shape==z["H_imag"].shape==(1,1201)
                and np.array_equal(z["H_real"][0]+1j*z["H_imag"][0],new),"export")
    require(np.array_equal(np.load(out/"frequency.npy",allow_pickle=False),grid),"frequency export")
    op_rows,op=operating_points(out,ref)
    m,anomalies,count,series=compare(out,grid,f,old,new,tsv)
    gates={k:dict(value=m[k],limit=v,passed=m[k]<=v) for k,v in LIMITS.items()}
    passed=op["all_pass"] and all(v["passed"] for v in gates.values())
    status=dict(A_communication=True,B_spectre_ocean=True,C_return_integrity=True,D_reproducibility=passed)
    summary=dict(experiment="E1-INFRA-01",topology="CTLE-IND",source="FITTING-C3B-01",sample_id=SID,
        acceptance=status,session=res["session"],job=res["job"],tools=load(E/"probe/result.json")["tools"],
        replay_count=1,gui_automation=False,simulation=res,interface_sha256=IFACE,source_files_unchanged=win["unchanged_inputs"],
        timing=timing,frequency=info,metrics=m,frequency_gates=gates,working_points=op,anomaly_summary=anomalies,
        flagged_frequency_count=count,historical_numeric_op_pass=ref["validation"][0]["numeric_op_pass"],
        historical_final_valid=ref["validation"][0]["final_valid"],electrical_qualification=False,
        frequency_export="Verified canonical project grid; exact raw frequencies in frequency_raw.npy and response.csv. H from replay only.",
        python=sys.version,numpy=np.__version__,independent_new_four_node_check=False,
        limitations=["No exported live worker hash, Linux logs, PSF or new four-port AC.",
                     "One replay only. Batch reliability and new-parameter optimization are untested."])
    save(out/"experiment_summary.json",summary)
    print(json.dumps(dict(acceptance=status,metrics=m,anomalies=anomalies,op=op),indent=2))
    if plots:
        from plots import draw
        draw(out/"figures",f,series,op_rows,m)
    require(passed,"outside full-band thresholds; retain all results")

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=HERE.name=="code",default=R)
    parser.add_argument("--plots",action="store_true")
    args=parser.parse_args()
    if HERE.name=="code":
        require(not args.out.exists(),"use a new folder outside review")
    run(args.out,args.plots)

