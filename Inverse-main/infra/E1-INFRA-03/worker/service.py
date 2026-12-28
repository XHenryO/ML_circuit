"""Single Linux-local owner. SQLite writes run on this loop; one engine thread."""
from ctle_protocol import *
from ledger import Ledger
import concurrent.futures, logging, math, shutil, time, threading

def mount_type(p):
    found=[]
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        left,right=line.split(" - ",1)
        loc=left.split()[4].replace("\\040"," ")
        if str(p)==loc or str(p).startswith(loc.rstrip("/")+"/"):
            found.append((len(loc),right.split()[0]))
    return max(found)[1] if found else ""

def mounted(project):
    if mount_type(project) not in ("fuse.vmhgfs-fuse","vmhgfs","fuse.vmhgfs"):
        return False
    marker=project/"infra/E1-INFRA-03/configs/share.id"
    return (not project.is_symlink() and project.resolve()==project and os.access(str(project),os.R_OK|os.W_OK)
            and read(marker,128).decode().strip()==SENTINEL)

def policy_ok(p):
    for k in ("max_per_experiment","lifetime_simulations","lifetime_experiments","free_min_mib",
              "free_warn_mib","share_min_mib","share_warn_mib","success_keep_hours","failure_keep_hours"):
        require(type(p[k]) is int and 0<p[k]<=1000000,"INVALID_POLICY")
    require(type(p["cleanup_dry_run"]) is bool and 1<=p["heartbeat_s"]<=15 and
            .05<=p["poll_s"]<=2 and 1<=p["share_retry_s"]<=120,"INVALID_POLICY")
    return p

def free(path):
    return shutil.disk_usage(str(path)).free//1048576

class Worker:
    def __init__(self,project,home,backend,policy,code,mount=mounted,disk=free):
        self.project,self.home,self.backend=project,home,backend
        self.mount,self.disk=mount,disk
        self.policy=policy_ok(policy)
        self.code=code
        self.boot=uid()
        self.born=now()
        self.started=time.monotonic()
        self.queue=project/CHANNEL
        self.quit=threading.Event()
        self.future=self.active=None
        self.seq=0
        self.state="STARTING"
        self.last_beat=self.next_gc=self.next_probe=0
        self.changed=True
        self.attached=False
        self.pool=concurrent.futures.ThreadPoolExecutor(max_workers=1)
        require(not (home/"identity").exists() or (home/"ledger.sqlite").is_file(),"MISSING_EXISTING_LEDGER")
        self.ledger=Ledger(home,self.policy)
        self.work=directory(home/"work")
        self.spool=directory(home/"spool")
        self.health=backend.probe()
        self.previous_cpu=time.process_time()
        self.previous_time=time.monotonic()
        self.last_success=self.ledger.last("SUCCEEDED","finish_time")
        self.last_failure=self.ledger.last("FAILED","failure_reason")
        self.identity=home/"identity"
        if not self.identity.exists(): write(self.identity,dict(service_id=uid()),True)
        self.owner=load(self.identity)
        self.local_free=self.tmp_free=self.shared_free=None
        self.reason=None
        self.working_at=0
        self.transition("INITIALIZING")
    def transition(self,state):
        if self.state!=state:
            self.state=state
            self.changed=True
            logging.info("state=%s",state)
            write(self.home/"status.json",dict(state=state,worker_instance_id=self.boot,pid=os.getpid(),at=now()))
    def attach(self):
        if not self.mount(self.project): return False
        directory(self.queue)
        for name_ in ("inbox","out","results"):
            directory(self.queue/name_)
        own=self.queue/"owner.json"
        if not own.exists():
            if any((self.queue/"inbox").iterdir()) or any((self.queue/"results").iterdir()):
                return False
            write(own,self.owner)
        require(load(own)==self.owner,"QUEUE_OWNER")
        if not (self.queue/".gitignore").exists(): write(self.queue/".gitignore",b"*\n")
        if not self.attached:
            self.attached=True
            self.last_beat=0
            self.next_probe=0
        return True
    def resources(self):
        self.local_free=self.disk(self.home)
        self.tmp_free=self.disk(Path("/tmp") if os.name=="posix" else self.home)
        self.shared_free=self.disk(self.project)
        self.reason=None
        if not self.health["ready"]: self.reason="ENVIRONMENT"
        if (min(self.local_free,self.tmp_free)<self.policy["free_min_mib"]
            or self.shared_free<self.policy["share_min_mib"]): self.reason="LOW_DISK"
        if self.ledger.totals()["unresolved"]: self.reason="UNRESOLVED"
    def beat(self):
        t=time.monotonic()
        cpu=time.process_time()
        self.seq+=1
        mem=None
        if os.name=="posix":
            import resource
            mem=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        a=self.active
        stats=self.ledger.totals()
        d=dict(state=self.state,reason=self.reason,version=VERSION,protocol_version=PROTOCOL,code_sha256=self.code,
               worker_instance_id=self.boot,started_at=self.born,uptime_s=t-self.started,sequence=self.seq,
               interval_s=self.policy["heartbeat_s"],environment=self.health,current_job=a["job_id"] if a else None,
               current_experiment=a["experiment_id"] if a else None,job_elapsed_s=t-self.working_at if a else 0,
               remaining_budget=self.ledger.experiment(a["experiment_id"])["remaining_budget"] if a else None,
               last_success=self.last_success,last_failure=self.last_failure,service_id=self.owner["service_id"],
               local_free_mib=self.local_free,tmp_free_mib=self.tmp_free,share_free_mib=self.shared_free,
               disk_warning=min(self.local_free or 0,self.tmp_free or 0)<self.policy["free_warn_mib"]
               or (self.shared_free or 0)<self.policy["share_warn_mib"],
               worker_cpu_percent=100*(cpu-self.previous_cpu)/max(.001,t-self.previous_time),max_rss_kib=mem,
               limits={k:self.policy[k] for k in ("max_per_experiment","lifetime_simulations","lifetime_experiments")},
               **stats)
        write(self.queue/"heartbeat.json",d)
        self.last_beat=t
        self.previous_time,self.previous_cpu=t,cpu
        self.changed=False
    def publish(self,j):
        if j["status"]!="SUCCEEDED": return
        ident=token(j["job_id"])
        for n,sig in j["sha256"].items():
            require(n in FILES,"RESULT_KEY")
            data=read(self.spool/ident/n,1024*1024)
            require(digest(data)==sig,"SPOOL_HASH")
            p=self.queue/"results"/(ident+"."+n)
            if not p.is_file() or p.is_symlink() or p.stat().st_size!=len(data) or sha(p)!=sig:
                write(p,data)
    def rpc(self,path):
        rid=token(path.stem)
        op="invalid"
        try:
            r=load(path,8192)
            require(isinstance(r,dict) and set(r)=={"id","op","args","protocol","instance"} and
                    rid==r["id"] and r["protocol"]==PROTOCOL,"BAD_ENVELOPE")
            require(r["instance"]==self.boot,"STALE_WORKER")
            a=r["args"]
            schema(r["op"],a)
            op=r["op"]
            if op=="probe":
                self.health=self.backend.probe()
                self.resources()
                result=dict(self.health,reason=self.reason,service_id=self.owner["service_id"])
            else:
                if op=="submit" and (self.reason or self.quit.is_set()):
                    raise ValueError(self.reason or "STOPPING")
                result=self.ledger.dispatch(op,a)
                if op in ("restore","job") and result["status"]=="SUCCEEDED":
                    self.publish(result)
                if op in ("create","close","submit","cancel"): self.changed=True
            reply=dict(ok=True,data=result)
        except Exception as ex:
            reason=str(ex) if isinstance(ex,ValueError) and re.fullmatch("[A-Z0-9_]{1,64}",str(ex)) else "INVALID_OR_UNAVAILABLE"
            reply=dict(ok=False,error=reason)
        write(self.queue/"out"/path.name,dict(reply,id=rid,instance=self.boot,protocol=PROTOCOL))
        path.unlink()
    def prepare_job(self):
        job=self.ledger.next(self.boot,self.code,self.health["backend"])
        if not job: return
        self.active=job
        ident=job["job_id"]
        self.working_at=time.monotonic()
        logging.info("reserved job=%s",ident)
        def execute():
            out=self.spool/ident
            w=directory(self.work/job["run_id"])/ident
            w.mkdir()
            out.mkdir()
            write(w/".ctle-owned",dict(id=ident,nonce=nonce),True)
            result=self.backend.run(job,w,out)
            result.update(work_bytes=sum(p.stat().st_size for p in w.rglob("*")
                                          if p.is_file() and not p.is_symlink()))
            return result
        nonce=self.ledger.value("SELECT nonce FROM job WHERE id=?",(ident,))
        self.future=self.pool.submit(execute)
    def collect(self):
        if self.future is None or not self.future.done(): return
        j=self.active["job_id"]
        try:
            ev=self.future.result()
        except Exception as ex:
            ev=dict(simulation_success=False,failure_type="INFRASTRUCTURE",failure_reason=type(ex).__name__)
        ev["total_time"]=time.monotonic()-self.working_at
        row=self.ledger.finish(j,ev)
        self.active=self.future=None
        self.changed=True
        logging.info("job=%s state=%s",j,row["status"])
        if row["status"]=="SUCCEEDED":
            self.last_success=row["finish_time"]
            # If HGFS vanished, the authoritative spool remains local. A later
            # job/restore request re-publishes it without touching the budget.
            try:
                if self.attached and self.mount(self.project) and load(self.queue/"owner.json")==self.owner:
                    require(not (self.queue/"results").is_symlink(),"BAD_DIRECTORY")
                    self.publish(row)
            except (OSError,ValueError):
                logging.warning("publication deferred job=%s",j)
        else: self.last_failure=row["failure_reason"]
    def garbage(self,dry=True):
        actions=[]
        db=self.ledger.db
        for r in list(db.execute("SELECT * FROM job WHERE ended IS NOT NULL AND cleaned=0 AND state IN ('SUCCEEDED','FAILED')")):
            ok=r["state"]=="SUCCEEDED"
            if time.time()-r["ended"]<3600*self.policy["success_keep_hours" if ok else "failure_keep_hours"]: continue
            j=self.ledger.get(r["id"])
            w=self.work/token(j["run_id"])/token(r["id"])
            try:
                if not ok or not r["acked"]:
                    action="KEEP_DIAGNOSTIC" if not ok else "KEEP_UNACKNOWLEDGED"
                else:
                    require(w.resolve()==w and w.parent.parent==self.work and not w.is_symlink()
                            and load(w/".ctle-owned")==dict(id=r["id"],nonce=r["nonce"]),"OWNER")
                    require(all(n in FILES and sha(self.spool/r["id"]/n)==v for n,v in j["sha256"].items()),"SPOOL")
                    require(all(not p.is_symlink() and not os.path.ismount(str(p)) for p in w.rglob("*"))
                            and not os.path.ismount(str(w)),"UNSAFE_TREE")
                    action="DRY_RUN"
                    if not dry and not self.policy["cleanup_dry_run"]:
                        shutil.rmtree(str(w))
                        action="CLEANED"
            except (OSError,ValueError):
                action="SKIP_UNSAFE"
            with db:
                if action=="CLEANED": db.execute("UPDATE job SET cleaned=1 WHERE id=?",(r["id"],))
                db.execute("INSERT INTO housekeeping VALUES(?,?,?)",(r["id"],now(),action))
            actions.append((r["id"],action))
        return actions
    def tick(self):
        self.collect()
        t=time.monotonic()
        try:
            if not self.attach(): raise OSError("SHARE")
            if t>=self.next_probe:
                self.health=self.backend.probe()
                self.next_probe=t+30
            self.resources()
            inbox=self.queue/"inbox"
            if not self.quit.is_set():
                for p in sorted(x for x in inbox.iterdir() if re.fullmatch(r"[0-9a-f]{32}\.json",x.name))[:32]:
                    if re.fullmatch(r"[0-9a-f]{32}\.json",p.name) and not p.is_symlink() and p.is_file():
                        self.rpc(p)
                if not self.active and not self.reason:
                    self.prepare_job()
                if not self.active and t>=self.next_gc:
                    self.garbage(self.policy["cleanup_dry_run"])
                    self.next_gc=t+86400
            self.transition("STOPPING" if self.quit.is_set() else "BUSY" if self.active else
                            "DEGRADED" if self.reason else "IDLE")
            if self.changed or t-self.last_beat>=self.policy["heartbeat_s"]: self.beat()
        except (OSError,ValueError):
            self.attached=False
            self.transition("WAITING_FOR_SHARE")
        return self.policy["poll_s"] if self.attached else self.policy["share_retry_s"]
    def loop(self):
        try:
            while True:
                delay=self.tick()
                if self.quit.is_set():
                    if not self.future: break
                    time.sleep(min(.2,delay))
                else: self.quit.wait(delay)
        finally:
            self.pool.shutdown(wait=True)
            self.collect()
            self.transition("OFFLINE")
            if self.attached:
                try: self.beat()
                except OSError: pass
            self.ledger.db.close()
