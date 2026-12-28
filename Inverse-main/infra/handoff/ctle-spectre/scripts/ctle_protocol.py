"""Wire format and pure validation shared by Python 3.6 Linux and Windows."""
import time, datetime, hashlib, json, math, os, re, stat, uuid
from pathlib import Path

VERSION = "2.1.0"
PROTOCOL = 2
TOPOLOGY = "CTLE-IND"
CHANNEL = ".ctle_spectre_v2"
SENTINEL = "ctle-spectre-v2-inverse-9af5c67d58e14efa9cc1f78902d03771"
PIN = "da726ce403b95db0b1a0cf73651429072592e00b46f2a1b757cd8a71dbada069"
LIMITS = dict(w_finger_m=(3e-7,2.7e-6,1e-8), l_m=(3e-8,2.16e-7,1e-9),
              rl_ohm=(75,600,None), rs_ohm=(50,1000,None), cs_f=(1e-14,3e-13,None),
              ibias_a=(1e-4,.0015,None), ind_h=(2e-10,3.6e-9,None))
END = ("SUCCEEDED","FAILED","CANCELLED","UNRESOLVED")
FILES = ("response.csv","dc.tsv","ac.tsv")
FIELDS = dict(create="experiment_id topology max_simulations", experiment="experiment_id",
              close="experiment_id", submit="experiment_id run_id job_id candidate_id parameters audit",
              jobs="experiment_id", job="job_id", cancel="job_id", restore="job_id",
              ack="job_id sha256", probe="", cleanup_status="")
def now():
    return datetime.datetime.utcnow().isoformat(timespec="microseconds")+"Z"
def uid():
    return uuid.uuid4().hex
def digest(b):
    return hashlib.sha256(b).hexdigest()
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()
def require(test,why):
    if not test:
        raise ValueError(why)
def token(v):
    require(isinstance(v,str) and re.fullmatch("[0-9a-f]{32}",v),"INVALID_ID")
    return v
def name(v):
    require(isinstance(v,str) and re.fullmatch("[A-Za-z0-9][A-Za-z0-9_-]{0,63}",v),"INVALID_NAME")
    return v
def encode(obj):
    return json.dumps(obj,allow_nan=False,ensure_ascii=True,sort_keys=True,separators=(",",":")).encode("ascii")
def checked_pairs(pairs):
    d=dict(pairs)
    require(len(d)==len(pairs),"DUPLICATE_KEY")
    return d
def decode(b):
    return json.loads(b.decode("utf-8"),object_pairs_hook=checked_pairs,
                      parse_constant=lambda x: require(False,"NONFINITE"))
def read(p,limit=65536):
    require(not p.is_symlink() and stat.S_ISREG(p.stat().st_mode),"INVALID_FILE")
    with p.open("rb") as s:
        b=s.read(limit+1)
    require(len(b)<=limit,"OVERSIZE")
    return b
def load(p,limit=65536):
    return decode(read(p,limit))
def write(p,data,durable=False):
    raw=data if isinstance(data,bytes) else encode(data)+b"\n"
    temp=p.with_name("."+uid()+".tmp")
    try:
        with temp.open("xb") as f:
            f.write(raw)
            if durable:
                f.flush()
                os.fsync(f.fileno())
        # A Windows reader may temporarily deny FILE_SHARE_DELETE. Retry only
        # this exact rename, never dispatch another simulation.
        for attempt in range(6):
            try:
                os.replace(str(temp),str(p))
                break
            except PermissionError:
                if attempt==5: raise
                time.sleep(.005*(attempt+1))
    finally:
        try: temp.unlink()
        except FileNotFoundError: pass
def directory(path):
    require(not path.is_symlink(),"BAD_DIRECTORY")
    path.mkdir(exist_ok=True)
    require(path.is_dir() and not path.is_symlink(),"BAD_DIRECTORY")
    return path
def validate(p):
    require(type(p) is dict and set(p)==set(LIMITS),"INVALID_PARAMETERS")
    for k,(lo,hi,step) in LIMITS.items():
        x=p[k]
        require(type(x) in (int,float) and lo<=x<=hi and math.isfinite(x),"INVALID_PARAMETER_"+k)
        if step:
            require(abs(x/step-round(x/step))<1e-6,"OFF_GRID_"+k)
    return {k:float(p[k]) for k in LIMITS}
def param_hash(p):
    return digest(encode({k:x.hex() for k,x in validate(p).items()}))
def schema(op,a):
    require(isinstance(op,str) and op in FIELDS and type(a) is dict and set(a)==set(FIELDS[op].split()),"INVALID_OPERATION")
    for k in ("job_id","run_id"):
        if k in a: token(a[k])
    for k in ("candidate_id","experiment_id"):
        if k in a: name(a[k])
    if op=="create":
        require(a["topology"]==TOPOLOGY,"INVALID_TOPOLOGY")
        n=a["max_simulations"]
        require(n is None or (type(n) is int and 0<n<2**31),"INVALID_BUDGET")
    if op=="submit":
        validate(a["parameters"])
        require(type(a["audit"]) is bool,"INVALID_AUDIT")
    if op=="ack":
        require(type(a["sha256"]) is dict and set(a["sha256"])<=set(FILES) and
                all(isinstance(v,str) and re.fullmatch("[0-9a-f]{64}",v) for v in a["sha256"].values()),"INVALID_ACK")
def op_values(raw):
    try:
        pairs=[line.split("\t") for line in raw.decode("ascii").splitlines()]
        d={k:v if k.endswith(".path") else float(v) for k,v in pairs}
        require(len(d)==len(pairs) and d["dc_analysis"]==d["ac_analysis"]==1 and
                all(math.isfinite(v) for v in d.values() if not isinstance(v,str)),"INVALID_OP")
        c={k:d[k] for k in ("vdd_v","vin_p_v","vin_n_v","vout_p_v","vout_n_v","vsource1_v","vsource2_v","i_bias1_a","i_bias2_a")}
        c.update(i_vdd_a=-d["i_vdd_a"],p_vdd_w=-d["i_vdd_a"]*d["vdd_v"],
                 vin_cm_v=(d["vin_p_v"]+d["vin_n_v"])/2,vout_cm_v=(d["vout_p_v"]+d["vout_n_v"])/2,
                 vout_diff_dc_v=d["vout_p_v"]-d["vout_n_v"])
        mos={}
        for m in ("M2","M3"):
            require(d[m+".path"]==m and d[m+".region"].is_integer(),"INVALID_OP")
            mos[m]={k:d[m+"."+k] for k in "vgs vds vth vdsat id gm gds gmbs cgs cgd cdb region".split()}
        return c,mos
    except (KeyError,ValueError,TypeError,UnicodeError):
        raise ValueError("INVALID_OP")
def numeric(c,mos,p):
    # Infrastructure sanity only. No inference about SOA, region labels or layout.
    checks=dict(supply=abs(c["vdd_v"]-.9)<=1e-5,common_mode=abs(c["vin_cm_v"]-.5)<=1e-5,
                power=c["p_vdd_w"]>0,output=0<=c["vout_cm_v"]<=c["vdd_v"]+1e-5,
                bias=all(math.isclose(c[k],p["ibias_a"],rel_tol=1e-4,abs_tol=1e-10) for k in ("i_bias1_a","i_bias2_a")),
                devices=all(x["id"]>0 and x["gm"]>0 and x["gds"]>0 for x in mos.values()))
    return checks
