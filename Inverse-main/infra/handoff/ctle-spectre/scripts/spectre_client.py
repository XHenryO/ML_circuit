"""User-facing, file-only Spectre API. Only NumPy required on Windows."""
import csv, time
import numpy as np
from types import SimpleNamespace
from ctle_protocol import *

class ServiceError(RuntimeError):
    def __init__(self,reason,job_id=None):
        self.reason,self.job_id=reason,job_id
        super().__init__(reason+(" job="+job_id if job_id else ""))

class SimulationFailed(ServiceError):
    def __init__(self,row):
        self.job=row
        super().__init__(row.get("failure_type") or row["status"],row["job_id"])

class Result(SimpleNamespace):
    """Attributes retain SI units, raw region codes and model capacitance signs."""
    pass

def parse_result(row,blobs):
    require(row["status"]=="SUCCEEDED" and row["simulation_success"] and row["ac_data_valid"] and
            row["op_data_valid"] and row["protocol_version"]==PROTOCOL and row["topology"]==TOPOLOGY,"RESULT_STATE")
    require(param_hash(row["parameters"])==row["parameter_hash"] and row["parameters"]==row["effective_parameters"]
            ==row["requested_parameters"] and re.fullmatch("[0-9a-f]{64}",row["deck_sha256"]),"RESULT_IDENTITY")
    expect=set(FILES if row["audit"] else FILES[:2])
    require(set(row["sha256"])==set(blobs)==expect and all(digest(b)==row["sha256"][n] for n,b in blobs.items()),"DATA_HASH")
    c,m=op_values(blobs["dc.tsv"])
    checks=numeric(c,m,row["parameters"])
    require(checks==row["numeric_checks"] and row["numeric_op_pass"]==all(checks.values()),"OP_CHECKS")
    lines=blobs["response.csv"].decode("ascii").splitlines()
    require(len(lines)==1202 and lines[0]=="frequency_hz,H_real,H_imag,gain_db,phase_deg","CSV_HEADER")
    a=np.array([[float(v) for v in line.split(",")] for line in lines[1:]],dtype=np.float64)
    require(a.shape==(1201,5) and np.isfinite(a).all(),"CSV_VALUES")
    f,re_part,im_part,g,p=a.T
    h=re_part+1j*im_part
    require(np.all(np.diff(f)>0) and np.allclose(f,np.logspace(5,11,1201),rtol=1e-8,atol=0)
            and np.all(abs(h)>0) and np.max(abs(g-20*np.log10(abs(h))))<1e-10
            and np.max(abs((p-np.angle(h,deg=True)+180)%360-180))<1e-10,"AC_CHECK")
    ports=None
    if row["audit"]:
        b=np.loadtxt(blobs["ac.tsv"].splitlines())
        require(b.shape==(1201,12) and np.isfinite(b).all() and np.all(b[:,::3]==f[:,None])
                and digest(blobs["ac.tsv"])==row["raw_ac_sha256"],"RAW_AC")
        ip,im,op,om=(b[:,1::3]+1j*b[:,2::3]).T
        require(max(abs(ip-.5))<=5.01e-7 and max(abs(im+.5))<=5.01e-7 and
                np.allclose((op-om)/(ip-im),h,rtol=1e-13,atol=0),"RAW_TRANSFER")
        ports=dict(vin_p=ip,vin_n=im,vout_p=op,vout_n=om)
    return Result(**row,frequency_hz=f,H_real=re_part,H_imag=im_part,H_complex=h,gain_db=g,phase_deg=p,
                  power_w=c["p_vdd_w"],circuit_op=c,mos_op=m,raw_ac=ports,
                  numeric_status="NUMERIC_PASS" if row["numeric_op_pass"] else "CONSTRAINT_VIOLATION")

class SpectreClient:
    def __init__(self,project=None,timeout=12,poll=.1,journal=None,allow_mock=False):
        default=Path(__file__).resolve().parents[3]
        self.project=Path(project or default).resolve()
        self.queue=self.project/CHANNEL
        self.timeout=float(timeout)
        self.poll=float(poll)
        self.allow_mock=allow_mock
        self.journal=Path(journal or Path.home()/".ctle-spectre-client")
        self.journal.mkdir(parents=True,exist_ok=True)
        self.last_job_id=None
        self.last_rpc_s=None
        self.boot=None
        self.experiments={}
        self.last_live=0.
        require(self.timeout>0 and self.poll>0,"TIMEOUT")
    def status(self):
        for attempt in range(6):
            try:
                h=load(self.queue/"heartbeat.json")
                require(h["protocol_version"]==PROTOCOL,"VERSION")
                token(h["worker_instance_id"])
                return h
            except (ValueError,KeyError,OSError,TypeError):
                if attempt<5: time.sleep(.01)
        return dict(state="OFFLINE",online=False)
    def health(self,timeout=None):
        start=time.monotonic()
        limit=self.timeout if timeout is None else float(timeout)
        first=self.status()
        while True:
            h=self.status()
            if (h.get("state") not in ("OFFLINE","STOPPING") and
                (h.get("worker_instance_id")!=first.get("worker_instance_id") or h.get("sequence")!=first.get("sequence"))):
                self.boot=h["worker_instance_id"]
                self.last_live=time.monotonic()
                return dict(h,online=True,query_s=self.last_live-start)
            if time.monotonic()-start>=limit or h.get("state")=="OFFLINE" and first.get("state")=="OFFLINE":
                self.boot=None
                return dict(h,online=False,last_state=h.get("state"),state="OFFLINE",query_s=time.monotonic()-start)
            time.sleep(self.poll)
    def _rpc(self,op,a,timeout=None):
        schema(op,a)
        start=time.monotonic()
        bound=self.timeout if timeout is None else timeout
        if self.boot is None or time.monotonic()-self.last_live>8:
            if not self.health(bound)["online"]: raise ServiceError("OFFLINE",a.get("job_id"))
        info=self.status()
        if info.get("state") in ("OFFLINE","STOPPING"):
            raise ServiceError("OFFLINE",a.get("job_id"))
        if info.get("worker_instance_id")!=self.boot:
            self.boot=None
            raise ServiceError("INSTANCE_CHANGED",a.get("job_id"))
        if not self.allow_mock and info["environment"]["backend"]!="spectre":
            raise ServiceError("MOCK_NOT_ALLOWED")
        rid=uid()
        envelope=dict(id=rid,instance=self.boot,protocol=PROTOCOL,op=op,args=a)
        response=self.queue/"out"/(rid+".json")
        try:
            write(self.queue/"inbox"/(rid+".json"),envelope)
            while not response.is_file():
                if time.monotonic()-start>=bound:
                    raise ServiceError("TIMEOUT_CHECK_ORIGINAL",a.get("job_id"))
                time.sleep(self.poll)
            reply=load(response,8*1024*1024)
            require(reply["id"]==rid and reply["instance"]==self.boot and reply["protocol"]==PROTOCOL,"FOREIGN_REPLY")
            try: response.unlink()
            except OSError: pass
        except OSError as exc:
            raise ServiceError("COMMUNICATION",a.get("job_id")) from exc
        self.last_live=time.monotonic()
        self.last_rpc_s=self.last_live-start
        if not reply["ok"]:
            raise ServiceError(reply["error"],a.get("job_id"))
        return reply["data"]
    def probe(self):
        return self._rpc("probe",{})
    def cleanup_status(self):
        return self._rpc("cleanup_status",{})
    def create_experiment(self,experiment_id,max_simulations=None,topology=TOPOLOGY):
        """With a 2.1 worker, omit max_simulations for an unlimited experiment."""
        x=self._rpc("create",dict(experiment_id=experiment_id,topology=topology,max_simulations=max_simulations))
        self.experiments[experiment_id]=x
        return x
    def get_experiment(self,experiment_id):
        x=self._rpc("experiment",dict(experiment_id=experiment_id))
        self.experiments[experiment_id]=x
        return x
    def close_experiment(self,experiment_id):
        return self._rpc("close",dict(experiment_id=experiment_id))
    def list_jobs(self,experiment_id):
        return self._rpc("jobs",dict(experiment_id=experiment_id))
    def submit(self,experiment_id,parameters,candidate_id=None,job_id=None,audit=False):
        validate(parameters)
        e=self.experiments.get(name(experiment_id)) or self.get_experiment(experiment_id)
        j=uid() if job_id is None else token(job_id)
        a=dict(experiment_id=experiment_id,run_id=e["run_id"],job_id=j,candidate_id=j if candidate_id is None else candidate_id,
               parameters=dict(parameters),audit=audit)
        schema("submit",a)
        local=self.journal/(j+".json")
        if local.exists(): require(load(local)==a,"LOCAL_JOB_CONFLICT")
        else: write(local,a,True)
        self.last_job_id=j
        res=self._rpc("submit",a)
        require(all(res[k]==v for k,v in a.items()),"WRONG_ACK")
        return j
    def get_job(self,job_id,timeout=None):
        j=token(job_id)
        row=self._rpc("job",dict(job_id=j),timeout)
        require(row["job_id"]==j and row["protocol_version"]==PROTOCOL,"JOB_ID")
        local=self.journal/(j+".json")
        if local.exists(): require(all(row[k]==v for k,v in load(local).items()),"JOB_MISMATCH")
        return row
    def cancel_pending(self,job_id):
        return self._rpc("cancel",dict(job_id=job_id))
    def wait(self,job_id,timeout=1650):
        deadline=time.monotonic()+timeout
        while time.monotonic()<deadline:
            row=self.get_job(job_id,min(self.timeout,max(.01,deadline-time.monotonic())))
            if row["status"] in END:
                return row
            time.sleep(self.poll)
        raise ServiceError("TIMEOUT_CHECK_ORIGINAL",job_id)
    def get_result(self,job_id):
        row=self.get_job(job_id)
        if row["status"]!="SUCCEEDED": raise SimulationFailed(row)
        if row["backend"]!="spectre" and not self.allow_mock: raise ServiceError("MOCK_NOT_ALLOWED")
        try:
            pieces={n:read(self.queue/"results"/(job_id+"."+n),1048576)
                    for n in (FILES if row["audit"] else FILES[:2])}
            result=parse_result(row,pieces)
        except (ValueError,KeyError,OSError) as exc:
            raise ServiceError("RETURN_INTEGRITY",job_id) from exc
        if not row["acknowledged"]:
            self._rpc("ack",dict(job_id=job_id,sha256=row["sha256"]))
            result.acknowledged=True
        return result
    def recover(self,job_id):
        self._rpc("restore",dict(job_id=job_id))
        return self.get_result(job_id)
    def simulate(self,experiment_id,parameters,candidate_id=None,job_id=None,audit=False,timeout=1650):
        j=self.submit(experiment_id,parameters,candidate_id,job_id,audit)
        self.wait(j,timeout)
        return self.get_result(j)
    def simulate_batch(self,experiment_id,parameters,candidate_ids=None,**options):
        values=list(parameters)
        ids=[None]*len(values) if candidate_ids is None else list(candidate_ids)
        require(len(values)==len(ids) and "job_id" not in options,"BATCH")
        for p in values: validate(p)
        return [self.simulate(experiment_id,p,candidate_id=k,**options) for k,p in zip(ids,values)]

def export_results(results,destination):
    """Never fill missing runs. Only verified results from one backend."""
    results=list(results)
    require(results and len({r.backend for r in results})==1 and len({r.job_id for r in results})==len(results),"MIXED_OR_DUPLICATE")
    out=Path(destination)
    out.mkdir(parents=True,exist_ok=False)
    def table(n,rows):
        with (out/n).open("w",encoding="utf-8",newline="") as s:
            w=csv.DictWriter(s,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    ids=[r.job_id for r in results]
    grid=results[0].frequency_hz
    require(all(np.array_equal(r.frequency_hz,grid) and r.simulation_success for r in results),"GRID")
    np.save(out/"frequency.npy",np.logspace(5,11,1201),allow_pickle=False)
    np.save(out/"frequency_raw.npy",grid,allow_pickle=False)
    np.savez(out/"ac_response.npz",sample_ids=np.array(ids),H_real=np.stack([r.H_real for r in results]),
             H_imag=np.stack([r.H_imag for r in results]))
    table("parameters.csv",[dict(sample_id=r.job_id,**r.parameters) for r in results])
    table("circuit_op.csv",[dict(sample_id=r.job_id,**r.circuit_op) for r in results])
    fields=dict(vgs="vgs_v",vds="vds_v",vth="vth_v",vdsat="vdsat_v",id="id_a",gm="gm_s",gds="gds_s",
                gmbs="gmb_s",cgs="cgs_f",cgd="cgd_f",cdb="cdb_f",region="region_raw")
    table("mos_op.csv",[dict(sample_id=r.job_id,device_name=k,op_path=k,**{fields[x]:v for x,v in data.items()})
                        for r in results for k,data in r.mos_op.items()])
    table("validation.csv",[dict(sample_id=r.job_id,run_status="completed",ac_data_pass="pass",op_data_pass="pass",
          numeric_op_pass=r.numeric_op_pass,electrical_feasibility=r.electrical_feasibility,final_valid="unknown",
          warning_count=r.warning_count) for r in results])
    table("sampling_manifest.csv",[dict(sample_id=r.job_id,candidate_uid=r.candidate_id,simulation_uid=r.job_id,
          run_id=r.run_id,experiment_id=r.experiment_id,topology=r.topology,backend=r.backend,
          parameter_hash=r.parameter_hash,deck_sha256=r.deck_sha256) for r in results])
