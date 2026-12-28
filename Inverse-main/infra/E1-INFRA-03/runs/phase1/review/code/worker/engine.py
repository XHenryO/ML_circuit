"""Fixed Spectre/OCEAN backend. Local paths only, no request-provided files."""
import collections, os, re, signal, subprocess, time
from pathlib import Path
from ctle_protocol import *
import ctle_vm as legacy

PSF=("logFile","dcOp.dc","acResp.ac","dcOpInfo.info")
CONDITIONS=dict(model="iPDK_CRN28HPC",mos="nmos_rf_ulvt_nw",corner="top_tt",temperature_c=27,
                tnom_c=27,vdd_v=.9,vin_cm_v=.5,input_ac_v=[.5,.5],input_phase_deg=[0,180],
                cl_f=4e-14,reltol=.001,vabstol=1e-6,iabstol=1e-12,ac_hz=[1e5,1e11],dec=200,points=1201)
def templates(local):
    out={}
    for n,(_,expected) in legacy.FILES.items():
        b=read(local/n,100000).replace(b"\r\n",b"\n").rstrip(b"\n")+b"\n"
        require(digest(b)==expected,"TEMPLATE_HASH")
        out[n]=b.decode("utf-8")
    require({k:tuple(v[1:]) for k,v in legacy.SPEC.items()}==LIMITS,"PARAMETER_SPEC")
    return out

def measure(work):
    return sum((Path(root)/n).stat().st_size for root,ds,files in os.walk(str(work))
               for n in files if not (Path(root)/n).is_symlink() and (Path(root)/n).is_file())

class Engine:
    mock=False
    def __init__(self,release,environment,lock_fd):
        self.release=release
        self.env=environment
        self.lock_fd=lock_fd
        self.tools=environment["tools"]
        self.info=self.probe()
    def probe(self):
        info=dict(backend="spectre",license_checked=False)
        try:
            require(sha(Path(legacy.__file__))==PIN,"LEGACY_HASH")
            tpl=templates(self.release/"templates")
            model=Path(re.search(r'(?m)^include "([^"]+)"',tpl["input.scs"]).group(1))
            info.update(pdk_readable=model.is_file() and os.access(str(model),os.R_OK),
                        templates_verified=True)
            for key in ("spectre","ocean"):
                p=Path(self.tools[key])
                info[key]=p.is_absolute() and p.is_file() and os.access(str(p),os.X_OK)
            info["ready"]=all(info[k] for k in ("pdk_readable","spectre","ocean"))
        except (ValueError,OSError):
            info.update(ready=False,templates_verified=False)
        self.info=info
        return info
    def execute(self,args,work,output,timeout):
        env=dict(self.env["env"])
        with (work/output).open("xb") as log:
            child=subprocess.Popen(args,cwd=str(work),env=env,stdin=subprocess.DEVNULL,
                                   stdout=log,stderr=subprocess.STDOUT,start_new_session=True,
                                   pass_fds=(self.lock_fd,))
            try:
                return child.wait(timeout=timeout)
            except BaseException:
                try:
                    os.killpg(child.pid,signal.SIGTERM)
                    child.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid,signal.SIGKILL)
                    child.wait()
                except ProcessLookupError:
                    pass
                raise
    def run(self,job,work,out):
        params=validate(job["parameters"])
        legacy.validate(params)
        ev=dict(conditions=CONDITIONS,spectre_exit=None,ocean_exit=None,psf={},extraction_pass=False,
                spectre_time=None,ocean_time=None,warning_count=None,warning_codes={},
                spectre_version="not_reported",ocean_version="not_reported",ac_data_valid=False,op_data_valid=False)
        stage="INFRASTRUCTURE"
        try:
            ev["deck_sha256"]=legacy.prepare(work,templates(self.release/"templates"),params)
            require(sha(work/"input.scs")==ev["deck_sha256"],"DECK")
            ev["ocean_script_sha256"]=sha(work/"fixed.ocn")
            stage="SPECTRE"
            start=time.monotonic()
            try:
                ev["spectre_exit"]=self.execute([self.tools["spectre"],"input.scs","-format","psfbin","-raw","psf",
                                                  "+log","spectre.log"],work,"console.log",900)
            finally:
                ev["spectre_time"]=time.monotonic()-start
            if (work/"spectre.log").is_file():
                log=(work/"spectre.log").read_text(errors="replace")
                version=re.search(r"(?m)^Version\s+([0-9][A-Za-z0-9._-]{0,50})",log)
                if version: ev["spectre_version"]=version.group(1)
                counts=collections.Counter(re.findall(r"WARNING\s+\(([A-Z0-9_-]{1,40})\)",log))
                ev["warning_codes"]=dict(counts.most_common(50))
                count=re.search(r"completes with \d+ errors?, (\d+) warnings?",log)
                ev["warning_count"]=int(count.group(1)) if count else sum(counts.values())
            require(ev["spectre_exit"]==0,"SPECTRE_EXIT")
            for n in PSF:
                p=work/"psf"/n
                require(p.is_file() and p.stat().st_size>0,"PSF_INCOMPLETE")
                ev["psf"][n]=dict(bytes=p.stat().st_size,sha256=sha(p))
            stage="OCEAN"
            start=time.monotonic()
            try:
                ev["ocean_exit"]=self.execute([self.tools["ocean"],"-nograph","-restore",str(work/"fixed.ocn")],
                                              work,"ocean_console.log",600)
            finally:
                ev["ocean_time"]=time.monotonic()-start
            banner=(work/"ocean_console.log").read_text(errors="replace")
            m=re.search(r"\b(?:IC(?:ADVM)?[0-9][a-zA-Z0-9._-]*|[0-9]{1,2}\.[0-9]+\.[0-9]+(?:\.[0-9]+)*)\b",banner)
            if not m:
                m=re.search(r"/(IC[0-9]{3,4})/",self.tools["ocean"])
            if m: ev["ocean_version"]=m.group(1)[:48]
            require(ev["ocean_exit"]==0 and (work/"extracted.txt").read_text().strip()=="pass","EXTRACT_MARKER")
            log=(work/"extraction.log").read_text(errors="replace")
            if log.strip():
                stage="OP_INCOMPLETE" if ("OP_" in log or "DC_" in log or "BIAS_" in log) else (
                    "AC_INCOMPLETE" if "AC_" in log else "OCEAN")
                raise ValueError("EXTRACTION_DIAGNOSTICS")
            ev["extraction_pass"]=True
            stage="OP_INCOMPLETE"
            c,mos=op_values(read(work/"dc.tsv"))
            ev.update(op_data_valid=True,numeric_checks=numeric(c,mos,params))
            ev["numeric_op_pass"]=all(ev["numeric_checks"].values())
            stage="AC_INCOMPLETE"
            raw=read(work/"ac.tsv",1024*1024)
            ev["raw_ac_sha256"]=digest(raw)
            result=legacy.extract(work,out,False)
            ev.update(ac_data_valid=True,points=result["points"],sha256=result["sha256"])
            if job["audit"]:
                write(out/"ac.tsv",raw,True)
                ev["sha256"]["ac.tsv"]=ev["raw_ac_sha256"]
            stage="INFRASTRUCTURE"
            for k,h in ev["sha256"].items():
                require(sha(out/k)==h,"LOCAL_HASH")
            ev.update(simulation_success=True,failure_type=None,failure_reason=None)
        except Exception as err:
            # Never transfer tool log lines, environment or local exception strings.
            ev.update(simulation_success=False,failure_type=stage,
                      failure_reason=stage+"_"+("TIMEOUT" if isinstance(err,subprocess.TimeoutExpired) else type(err).__name__))
        return ev
