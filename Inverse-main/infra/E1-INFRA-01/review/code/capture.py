"""E1-INFRA-01. Single-use Windows acquisition. Only calls ctle_vm.py probe/replay.
Never delete the evidence or retry a submitted replay. Offline analysis is separate.
"""
from pathlib import Path
import csv, datetime as dt, hashlib, json, re, shutil, subprocess, sys, time

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
RUN = EXP / "runs"
VM = ROOT / "ctle_vm.py"
QUEUE = ROOT / ".ctle_vm"
SID = "C3B_041"
BASE = ROOT / "dataset/setup/inverse/step_c3b/FITTING-C3B-01/CTLE-IND"
OLD = BASE / "_work_tmp/fixed" / SID
DATA = BASE / "data"
MAPPING = ROOT / "dataset/setup/stage4/CTLE-IND/stage4b/mapping.il"
IFACE = "da726ce403b95db0b1a0cf73651429072592e00b46f2a1b757cd8a71dbada069"
DECK = "10a6e13a5f5bbbac373197dcb2b6d859b457eb00e344c3b1cb39a8655096a611"
TEMPLATES = {OLD / "input.scs": DECK, OLD / "fixed.ocn":
             "66f57869dd28b1a64b54cbf5e95111d2e1269476db7c82f9d45e20e480e65503",
             MAPPING: "b5b48426492cc7762b60d84a993a769330c9c055d80745b1562e07ab166df84e"}
LIMITS = dict(gain_rmse_db=1e-3, gain_max_abs_db=1e-2, phase_rmse_deg=1e-2,
              phase_max_abs_deg=0.1, normalized_complex_rmse=1e-4)
# |new-old| <= absolute floor + rtol * |old|. Region must match exactly.
ATOL = dict(V=1e-6, A=1e-10, W=1e-10, S=1e-9, F=1e-20, code=0.)
RTOL = 1e-5

def require(ok, message):
    if not ok:
        raise ValueError(str(message))

def load(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))

def save(p, obj):
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")

def hashof(data):
    return hashlib.sha256(data).hexdigest()

def sha(p):
    return hashof(p.read_bytes())

def now():
    return dt.datetime.now().astimezone().isoformat(timespec="microseconds")

def matched(file):
    with (DATA / file).open(encoding="utf-8-sig", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["sample_id"] == SID]
    require(len(rows) == (2 if file == "mos_op.csv" else 1), file)
    return rows

def inventory():
    roles = {VM:"interface", **{p:"required_template" for p in TEMPLATES}}
    for f in ("inverse_step_c3b.py","ctle_ind_stage4b.py","ctle_ind_stage4c.py",
              "ctle_ind_stage4c.ocn","stage4c_batch_support.py"):
        roles[ROOT/"script"/f] = "historical_method"
    for p in OLD.iterdir():
        if p.is_file() and p not in roles:
            roles[p] = "input_crosscheck" if p.name in ("parameters.json","record.json") else "historical_evidence"
    for p in DATA.iterdir():
        if p.is_file():
            roles[p] = "historical_summary"
    result = []
    for p, role in sorted(roles.items()):
        raw = p.read_bytes()
        item = dict(path=str(p), role=role, bytes=len(raw), sha256=hashof(raw), mtime_ns=p.stat().st_mtime_ns)
        if p.suffix not in (".npy",".npz"):
            item["lf_sha256"] = hashof(raw.replace(b"\r\n",b"\n").rstrip(b"\n")+b"\n")
        if p in TEMPLATES:
            item["expected_normalized_sha256"] = TEMPLATES[p]
            require(item["lf_sha256"] == TEMPLATES[p],p)
        result.append(item)
    return result

def preflight():
    require(sha(VM)==IFACE,"Changed interface")
    for folder, files in [(OLD,"parameters.json ac.tsv dc.tsv record.json execution.json spectre.log"),
                          (DATA,"frequency.npy ac_response.npz validation.csv circuit_op.csv mos_op.csv sampling_manifest.csv")]:
        for f in files.split():
            require((folder/f).stat().st_size>0, folder/f)
    files = inventory()
    deck = (OLD/"input.scs").read_text()
    line, = [s for s in deck.splitlines() if s.startswith("parameters ")]
    param = dict(pair.split("=") for pair in line.split()[1:])
    names = dict(w_finger_m="W",l_m="L",rl_ohm="RL",rs_ohm="Rs",cs_f="CS",ibias_a="ibias",ind_h="IND")
    si = {k:float(param[v]) for k,v in names.items()}
    require([float(param[k]) for k in ("Vdd","Vin","Vdc","CL")] == [.9,.5,.5,4e-14],line)
    for token in ('iPDK_CRN28HPC/models/spectre/toplevel.scs" section=top_tt',
                  'temp=27 tnom=27 reltol=1e-3 vabstol=1e-6 iabstol=1e-12','acResp ac start=100k stop=100G dec=200'):
        require(deck.count(token)==1,token)
    require(deck.count("nmos_rf_ulvt_nw")==2,"MOS")
    par, rec = load(OLD/"parameters.json"),load(OLD/"record.json")
    man, = matched("sampling_manifest.csv")
    require(par==dict(sample_id=SID,**si) and rec["sample_id"]==SID and man["topology"]=="CTLE-IND","Identity")
    require(si=={k:float(man[k]) for k in si},"SI precision")
    require(rec["parameters_sha256"]==sha(OLD/"parameters.json"),"parameters digest")
    require(man["deck_sha256"]==rec["deck_sha256"]==DECK and rec["ocn_sha256"]==TEMPLATES[OLD/"fixed.ocn"],"history")
    require(rec["execution"]==load(OLD/"execution.json") and rec["execution"]["returncode"]==0,"reference")
    ocn=(OLD/"fixed.ocn").read_text()
    shared="/mnt/hgfs/Inverse-main/"
    require(ocn.count(shared+OLD.relative_to(ROOT).as_posix())==2 and
            ocn.count(shared+MAPPING.relative_to(ROOT).as_posix())==1 and ocn.count(shared)==3, "OCN paths")
    require('ctlePorts=list("net3" "net4" "Vout+" "Vout-")' in MAPPING.read_text(),"ports")
    procedures=(ROOT/"script/ctle_ind_stage4c.ocn").read_text().split("procedure(ctle4cCall(")[0]
    require(ocn.startswith(procedures),"OCN procedures")
    validation,=matched("validation.csv")
    for key in ("numeric_op_pass","final_valid","failure_reason"):
        require(validation[key]==rec["validation"][key],key)
    return dict(inventory=files, parameters_si=si, declaration=line, interface_sha256=IFACE,
                historical_validation=validation, limits=LIMITS, op_atol=ATOL, op_rtol=RTOL,
                source=str(ROOT), original_linux_root=shared, ocn_procedures_match=True)

def checkprobe(p, pre, sid):
    require(p["session"]==sid and p["mode"]=="probe" and p["ok"] is True and
            p["ready_for_trial"] is True and p["issues"]==[] and p["remaining_runs"]==1 and
            p["candidates_allowed"] is False and p["historical_ac_present"] is True and
            p["example_parameters_si"]==pre["parameters_si"] and
            all(p["tools"][t].startswith("/") for t in ("spectre","ocean")),p)

def main(mode):
    require(mode in ("probe","replay") and ROOT==Path.cwd() and sys.platform=="win32","Windows project root only")
    pre=preflight()
    sid=load(QUEUE/"active.json")["session"]
    require(re.fullmatch("[0-9a-f]{32}",sid),sid)
    session=QUEUE/sid
    require(session.is_dir() and not session.is_symlink() and not (session/"closed.json").exists(),sid)
    before=sorted(x.name for x in session.iterdir())
    if mode=="probe":
        require(not before and not (RUN/"preflight.json").exists(),"Expected unused session")
        save(RUN/"preflight.json",pre)
        shutil.copyfile(VM,RUN/"ctle_vm.py")
        shutil.copyfile(QUEUE/"active.json",RUN/"active.json")
    else:
        require(pre==load(RUN/"preflight.json"),"Inputs changed after probe")
        p=load(RUN/"probe/result.json")
        checkprobe(p,pre,sid)
        require(before==[p["job"]] and load(session/p["job"]/"result.json")==p,"Unexpected session activity")
        require(load(RUN/"probe/observation.json")["exit_code"]==0,"probe failure")
    dest=RUN/mode
    dest.mkdir(exist_ok=False)  # one-shot guard BEFORE subprocess, including on timeout
    cmd=[sys.executable,"ctle_vm.py",mode]
    info=dict(command=cmd, session=sid, before=before, python=sys.version, start=now())
    save(dest/"start.json",info)
    start=time.perf_counter()
    events={}
    job=None
    with (dest/"stdout.txt").open("xb") as out, (dest/"stderr.txt").open("xb") as err:
        proc=subprocess.Popen(cmd,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=out,stderr=err)
        while True:
            ended=proc.poll() is not None
            if job is None:
                jobs=[d for d in session.iterdir() if d.name not in before and re.fullmatch("[0-9a-f]{32}",d.name)]
                if len(jobs)==1:
                    job=jobs[0]
            if job is not None:
                for name in ("request.json","running.json","response.csv","dc.tsv","result.json","closed.json"):
                    path=(session if name=="closed.json" else job)/name
                    if name not in events and path.is_file():
                        events[name]=dict(first_seen=now(),elapsed_s=time.perf_counter()-start)
            if ended:
                break
            time.sleep(.005)
    info.update(end=now(),elapsed_s=time.perf_counter()-start,events=events,exit_code=proc.returncode,
                job=job.name if job else None)
    save(dest/"observation.json",info)
    if job:
        for n in ("request.json","running.json","result.json","response.csv","dc.tsv"):
            if (job/n).is_file():
                shutil.copyfile(job/n,dest/n)
    if (session/"closed.json").is_file():
        shutil.copyfile(session/"closed.json",RUN/"closed.json")
    print(json.dumps(info,indent=2))
    print((dest/"stderr.txt").read_text(),(dest/"stdout.txt").read_text())
    require(proc.returncode==0 and job,"Inspect original job, never resubmit")
    req,res=load(dest/"request.json"),load(dest/"result.json")
    require(req==dict(mode=mode,params=None,session=sid,job=job.name),"request")
    require(res["session"]==sid and res["job"]==job.name and res["mode"]==mode and res["ok"] is True,"result")
    require(load(dest/"stdout.txt")==dict(res,result_dir=str(job)),"CLI vs result")
    if mode=="probe":
        checkprobe(res,pre,sid)
    else:
        require(res["deck_sha256"]==DECK and res["parameters_si"]==pre["parameters_si"],"deck")
        require(all(sha(dest/n)==res["sha256"][n] for n in ("response.csv","dc.tsv")),"hashes")
        require(load(dest/"running.json")==dict(mode=mode,remaining_runs=0),"budget")
        require(preflight()==pre,"Historical inputs changed")
if __name__=="__main__":
    main(*sys.argv[1:])

