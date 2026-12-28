"""Shared file, identity, AC and OP checks. No simulation on import."""
import csv, datetime as dt, hashlib, json, math, os, sys, uuid
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
EXP=HERE.parent
ROOT=EXP.parents[1]
RUN=EXP/"runs"
REVIEW=EXP/"review" if HERE.name=="scripts" else EXP
HID="E1B04A-20261228T101842Z-836aa"
E2=ROOT.parent/"E2E/review/e1b04a"/HID
A3=E2/"A3"
HIST=ROOT/"dataset/setup/inverse/e1b04a"/HID/"CTLE-IND"
DATA=HIST/"data"
IFACE="da726ce403b95db0b1a0cf73651429072592e00b46f2a1b757cd8a71dbada069"
FIELDS="w_finger_m l_m rl_ohm rs_ohm cs_f ibias_a ind_h".split()
LABELS="anchor_uid candidate_uid simulation_uid version initial_category difficulty topology".split()
PILOT=["E1B04A_001_BASE","E1B04A_005_POS"]
LIMITS=dict(gain_rmse_db=.001,gain_max_abs_db=.01,phase_rmse_deg=.01,phase_max_abs_deg=.1,normalized_complex_rmse=1e-4)
ATOL=dict(V=1e-6,A=1e-10,W=1e-10,S=1e-9,F=1e-20,code=0.)
RTOL=1e-5
FILES=["request.json","running.json","result.json","response.csv","dc.tsv"]
def need(ok,msg):
    if not ok:
        raise ValueError(str(msg))
def now():
    return dt.datetime.now().astimezone().isoformat(timespec="microseconds")
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))
def save(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name("."+uuid.uuid4().hex+".tmp")
    with tmp.open("x",encoding="utf-8") as f:
        json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False,default=lambda x:x.item())
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp,p)
def rows(p):
    with p.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))
def table(p,items):
    items=list(items)
    cols=list(dict.fromkeys(k for r in items for k in r))
    with p.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=cols,lineterminator="\n")
        w.writeheader()
        w.writerows(items)
def index(items,key="sample_id",n=24):
    d={r[key]:r for r in items}
    need(len(items)==len(d)==n,"duplicate or missing "+key)
    return d
def signals(p):
    with np.load(p,allow_pickle=False) as z:
        ids=z["sample_ids"].tolist()
        need(len(set(ids))==len(ids)==24 and all(z[k].shape==(24,1201) and z[k].dtype==np.float64 and
             np.isfinite(z[k]).all() for k in ("H_real","H_imag")),p)
        return dict(zip(ids,z["H_real"]+1j*z["H_imag"]))
def rms(x):
    return float(np.sqrt(np.mean(np.abs(x)**2)))
def errors(x,y):
    return 20*np.log10(abs(x))-20*np.log10(abs(y)),np.angle(x*y.conj(),deg=True),x-y
def limits(x,y):
    g,p,d=errors(x,y)
    return dict(gain_rmse_db=rms(g),gain_max_abs_db=float(max(abs(g))),phase_rmse_deg=rms(p),
                phase_max_abs_deg=float(max(abs(p))),normalized_complex_rmse=rms(d)/rms(y))
def dc(path):
    pairs=[s.split("\t") for s in path.read_text().splitlines()]
    raw={k:v if k.endswith(".path") else float(v) for k,v in pairs}
    need(len(raw)==len(pairs)==61 and raw["ac_analysis"]==raw["dc_analysis"]==1 and
         all(math.isfinite(v) for v in raw.values() if not isinstance(v,str)),path)
    c={k:raw[k] for k in "vdd_v vin_p_v vin_n_v vout_p_v vout_n_v vsource1_v vsource2_v i_bias1_a i_bias2_a".split()}
    c.update(vin_cm_v=(c["vin_p_v"]+c["vin_n_v"])/2,vout_cm_v=(c["vout_p_v"]+c["vout_n_v"])/2,
             vout_diff_dc_v=c["vout_p_v"]-c["vout_n_v"],i_vdd_a=-raw["i_vdd_a"],p_vdd_w=-raw["i_vdd_a"]*c["vdd_v"])
    ops={("CTLE",k):c[k] for k in "vdd_v vin_cm_v vout_cm_v vout_diff_dc_v i_vdd_a i_bias1_a i_bias2_a p_vdd_w".split()}
    mos=[]
    for m in ("M2","M3"):
        need(raw[m+".path"]==m and raw[m+".region"].is_integer(),m)
        dev=dict(device_name=m,op_path=m)
        for k in "vgs_v vds_v vth_v vdsat_v id_a gm_s gds_s cgs_f cgd_f cdb_f region_raw".split():
            v=raw[m+"."+k.split("_")[0]]
            ops[m,k]=dev[k]=v
        for k in "vgd_v vgb_v vbs_v gmb_s".split():
            dev[k]=raw[m+"."+("gmbs" if k=="gmb_s" else k.split("_")[0])]
        for t in "dgsb":
            dev["v"+t+"_v"]=raw[m+".ext_"+t]
        mos.append(dev)
    return c,mos,ops,raw
def compare_op(cid,new,old):
    need(new.keys()==old.keys() and len(new)==30,cid)
    for (scope,k),x in new.items():
        y=old[scope,k]
        u="code" if k=="region_raw" else k[-1].upper()
        atol=ATOL[u]
        r=0. if u=="code" else RTOL
        yield dict(candidate_uid=cid,scope=scope,quantity=k,unit=u,history=y,actual=x,abs_error=abs(x-y),
                   rel_error=abs((x-y)/y) if abs(y)>atol else None,atol=atol,rtol=r,limit=atol+r*abs(y),
                   exact=x==y,passed=abs(x-y)<=atol+r*abs(y))
def check_csv(job,reply,grid,raw_grid,reader):
    for n in ("response.csv","dc.tsv"):
        need(sha(job/n)==reply["sha256"][n],n)
    f,h=map(np.asarray,reader(dict(reply,result_dir=job)))
    v=np.loadtxt(job/"response.csv",delimiter=",",skiprows=1)
    need(v.shape==(1201,5) and np.isfinite(v).all() and np.all(np.abs(h)>0) and np.all(np.diff(f)>0)
         and f[0]==1e5 and f[-1]==1e11 and np.array_equal(f,raw_grid) and np.allclose(f,grid,rtol=1e-8,atol=0)
         and np.array_equal(v[:,0],f) and np.array_equal(h,v[:,1]+1j*v[:,2]),"AC data or grid")
    gd=float(max(abs(v[:,3]-20*np.log10(abs(h)))))
    pd=float(max(abs(v[:,4]-np.angle(h,deg=True))))
    need(max(gd,pd)<1e-12,"AC derived columns")
    return f,h,dict(gain_recalculation_max_db=gd,phase_recalculation_max_deg=pd)
def verify_identity(entry,folder,seq,session,jid):
    req,run,res=[load(folder/n) for n in FILES[:3]]
    need(req==dict(mode="simulate",params=entry["params"],job=jid,session=session),"request mismatch")
    need(run==dict(mode="simulate",remaining_runs=24-seq),"budget mismatch")
    need(res["mode"]=="simulate" and res["job"]==jid and res["session"]==session and res["ok"] is True
         and res["parameters_si"]==entry["params"] and res["deck_sha256"]==entry["historical_sha256"]
         and res["points"]==1201 and res["spectre_s"]>0 and res["ocean_s"]>0
         and res["linux_work_dir"].startswith("/tmp/ctle_ind_"),"result identity")
    return res
