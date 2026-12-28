"""Read-only checks against the signed E1-B-04A return. Never submit a job."""
from core02 import *
import tempfile
sys.path.insert(0,str(ROOT))
need(sha(ROOT/"ctle_vm.py")==IFACE,"unexpected interface")
import ctle_vm as vm

class WindowsScratch:
    """Display drive-relative POSIX spelling to prepare(), write via the real Windows Path."""
    def __init__(self,path):
        self.path=path.resolve()
        need(self.path.drive==ROOT.drive and RUN in self.path.parents,"scratch scope")
    def __str__(self):
        return self.path.as_posix()[len(self.path.drive):]
    def __truediv__(self,name):
        return self.path/name

def verify():
    inv={}
    def read(p,kind,digest=None):
        need(p.is_file(),p)
        actual=sha(p)
        if digest:
            need(actual==digest,"SHA256 "+str(p))
        inv[str(p)]=dict(path=str(p),role=kind,bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns,
                         sha256=actual,expected_sha256=digest)
        return actual
    read(ROOT/"ctle_vm.py","client",IFACE)
    for f in ["scripts/capture.py","scripts/analyze.py","reports/E1-INFRA-01.md","review/timing_summary.csv"]:
        read(EXP.parent/"E1-INFRA-01"/f,"previous")
    for site in [E2,A3]:
        read(site/"checksums.sha256","integrity")
        for line in (site/"checksums.sha256").read_text().splitlines():
            expected,name=line.split("  ",1)
            read(site/name,"E1-B-04A",expected)
    for name,sig in load(A3/"return_signatures.json").items():
        read(DATA/name,"return",sig)
    summary=load(DATA/"summary.json")
    read(ROOT/"script/inverse_e1b04a.py","driver",summary["driver_sha256"])
    read(ROOT/"script/inverse_e1b04a_candidates.json","freeze",summary["manifest_sha256"])
    read(E2/"candidate_manifest.json","freeze",summary["manifest_sha256"])
    need(load(A3/"spectre_summary.json")==summary and summary["technical_success"]==24 and
         load(E2/"experiment_manifest.json")["run_id"]==summary["run_id"]==HID,"run")
    for n,t in [("spectre_ac_response.npz","ac_response.npz"),("frequency.npy","frequency.npy"),
                ("spectre_parameters.csv","parameters.csv"),("spectre_validation.csv","validation.csv"),
                ("spectre_op_data.csv","circuit_op.csv"),("spectre_mos_op.csv","mos_op.csv")]:
        need(sha(A3/n)==sha(DATA/t),n)
    templates={}
    for n,(rel,sig) in vm.FILES.items():
        p=ROOT/rel
        read(p,"template")
        b=p.read_bytes().replace(b"\r\n",b"\n").rstrip(b"\n")+b"\n"
        need(vm.digest(b)==sig,n)
        inv[str(p)].update(normalized_sha256=sig)
        templates[n]=b.decode()
    doc=load(E2/"candidate_manifest.json")
    cfg=load(E2/"resolved_config.json")
    need(all(cfg[k]==v for k,v in doc["config"].items()) and doc["production"]["order"]==FIELDS,"config")
    for spec in cfg["parameters"]:
        need(tuple(vm.SPEC[spec["field"]])==(spec["netlist"],spec["min"],spec["max"],spec.get("step")),"limits")
    mapping=load(E2/"candidate_mapping.json")
    need(mapping==doc["candidate_to_simulation"] and len(mapping)==len(set(mapping.values()))==24,"mapping")
    cand=index(doc["candidates"],"candidate_uid")
    need(index(load(DATA/"candidate_mapping.json"),"candidate_uid")==cand,"returned mapping")
    candidates=index(rows(E2/"candidate_parameters.csv"),"candidate_uid")
    audit=index(rows(E2/"deck_audit.csv"),"simulation_uid")
    status=index(rows(A3/"spectre_status.csv"))
    samples=index(rows(DATA/"sampling_manifest.csv"))
    pars=index(rows(DATA/"parameters.csv"))
    circuit=index(rows(DATA/"circuit_op.csv"))
    valid=index(rows(DATA/"validation.csv"))
    mos={(x["sample_id"],x["device_name"]):x for x in rows(DATA/"mos_op.csv")}
    need(len(mos)==48,"MOS")
    hist=signals(DATA/"ac_response.npz")
    grid=np.load(DATA/"frequency.npy",allow_pickle=False)
    need(np.allclose(grid,np.logspace(5,11,1201),rtol=1e-12,atol=0),"grid")
    anchors={}
    result=[]
    raw_grid=None
    for slot in range(1,7):
        for version in ("BASE","NEG","POS","RAND"):
            cid=f"E1B04A_{slot:03d}_{version}"
            c=cand[cid]
            s=mapping[cid]
            src=candidates[cid]
            m=samples[s]
            need(all(src[k]==c[k] for k in LABELS) and src["run_id"]==c["run_id"]==HID and
                 c["version"]==version and c["topology"]==m["topology"]=="CTLE-IND" and
                 m["candidate_ids"]==status[s]["candidate_uid"]==cid and status[s]["simulation_uid"]==
                 m["simulation_uid"]==m["actual_uid"]==m["frozen_uid"]==c["simulation_uid"]==s and
                 c["difficulty"] in ("Regular","Difficult") and valid[s]["ac_data_pass"]=="pass",cid)
            need(anchors.setdefault(slot,c["anchor_uid"])==c["anchor_uid"],"anchor")
            p=c["parameters_si"]
            vm.validate(p)
            need(set(p)==set(FIELDS) and all(math.isfinite(x) for x in p.values()) and
                 all({k:float(t[k]) for k in FIELDS}==p for t in [src,status[s],pars[s],m]),"SI "+cid)
            old=HIST/m["diagnostics_path"]
            need(old==ROOT/c["spectre_directory"] and old.name==s,"work path")
            for n in ("input.scs","parameters.json","record.json","ac.tsv","dc.tsv","execution.json","spectre.log"):
                read(old/n,"raw")
            rec=load(old/"record.json")
            need(load(old/"parameters.json")==dict(p,sample_id=s) and rec["sample_id"]==s and
                 rec["execution"]==load(old/"execution.json") and rec["execution"]["returncode"]==0,"record")
            deck=sha(old/"input.scs")
            need(deck==audit[s]["deck_sha256"]==status[s]["deck_sha256"]==m["deck_sha256"]==rec["deck_sha256"],"deck "+cid)
            with tempfile.TemporaryDirectory(dir=RUN,prefix="offline_") as tmp:
                tmp=Path(tmp)
                got=vm.prepare(WindowsScratch(tmp),templates,p)
                need(got==sha(tmp/"input.scs")==deck and vm.ORIGINAL not in (tmp/"fixed.ocn").read_text(),"offline "+cid)
            a=np.loadtxt(old/"ac.tsv")
            need(a.shape==(1201,12) and np.isfinite(a).all() and np.all(a[:,::3]==a[:,0,None]) and
                 np.allclose(a[:,0],grid,rtol=1e-8,atol=0),"reference grid")
            if raw_grid is None:
                raw_grid=a[:,0]
            need(np.array_equal(raw_grid,a[:,0]),"historical grids")
            ip,im,op,om=(a[:,1::3]+1j*a[:,2::3]).T
            need(np.max(abs(ip-.5))<5.01e-7 and np.max(abs(im+.5))<5.01e-7 and
                 np.allclose((op-om)/(ip-im),hist[s],rtol=1e-14,atol=0),cid+" AC")
            _,_,values,_=dc(old/"dc.tsv")
            for (scope,k),v in values.items():
                need(float((circuit[s] if scope=="CTLE" else mos[s,scope])[k])==v,cid+" "+k)
            result.append(dict({k:c[k] for k in LABELS},sample_id=s,params=p,reference_dir=c["spectre_directory"],
                          historical_sha256=deck,offline_sha256=got,deck_audit=audit[s]["deck_sha256"],
                          status_sha256=status[s]["deck_sha256"]))
    need(len(set(anchors.values()))==6 and len({tuple(x["params"][k] for k in FIELDS) for x in result})==
         len({x["historical_sha256"] for x in result})==24,"duplicate")
    return dict(source_run=HID,interface_sha256=IFACE,limits=LIMITS,atol=ATOL,rtol=RTOL,
                entries=result,pilot=PILOT,order=PILOT+[x["candidate_uid"] for x in result if x["candidate_uid"] not in PILOT]),list(inv.values())

if __name__=="__main__":
    plan,inventory=verify()
    need(not (RUN/"session.json").exists(),"already acquired")
    save(EXP/"configs/frozen.json",plan)
    save(RUN/"before.json",inventory)
    table(REVIEW/"input_inventory.csv",inventory)
    print("Offline OK:",len(inventory),"files; 24/24 unique, exact templates and OP; zero submissions")
