"""Linux-local SQLite authority. One writer, no shared database or network."""
import sqlite3,time
from ctle_protocol import *

class Ledger:
    def __init__(self,home,policy):
        self.policy=policy
        self.db=sqlite3.connect(str(home/"ledger.sqlite"),timeout=5,isolation_level="IMMEDIATE")
        self.db.row_factory=sqlite3.Row
        self.db.executescript("""
            PRAGMA journal_mode=DELETE;
            PRAGMA synchronous=FULL;
            CREATE TABLE IF NOT EXISTS exp(id TEXT PRIMARY KEY,run TEXT UNIQUE,created TEXT,
              quota INTEGER NOT NULL,started INTEGER DEFAULT 0,closed INTEGER DEFAULT 0);
            CREATE TABLE IF NOT EXISTS job(id TEXT PRIMARY KEY,ex TEXT,candidate TEXT,state TEXT,
              data TEXT,nonce TEXT,acked INTEGER DEFAULT 0,ended REAL,cleaned INTEGER DEFAULT 0,
              UNIQUE(ex,candidate));
            CREATE TABLE IF NOT EXISTS events(job TEXT,stamp TEXT,state TEXT);
            CREATE TABLE IF NOT EXISTS housekeeping(job TEXT,stamp TEXT,action TEXT);
            CREATE INDEX IF NOT EXISTS states ON job(state);
        """)
        with self.db:
            for row in list(self.db.execute("SELECT id FROM job WHERE state='RUNNING'")):
                self.change(row["id"],"UNRESOLVED",failure_type="INTERRUPTED",
                            failure_reason="WORKER_EXIT_AFTER_RESERVATION",finish_time=now())
    def value(self,q,args=()):
        return self.db.execute(q,args).fetchone()[0]
    def get(self,j):
        row=self.db.execute("SELECT state,data,acked,cleaned FROM job WHERE id=?",(j,)).fetchone()
        require(row,"UNKNOWN_JOB")
        return dict(json.loads(row["data"]),status=row["state"],acknowledged=bool(row["acked"]),cleaned=bool(row["cleaned"]))
    def events(self,j):
        return [dict(x) for x in self.db.execute("SELECT stamp,state FROM events WHERE job=? ORDER BY rowid",(j,))]
    def change(self,j,state,**extra):
        d=self.get(j)
        d.update(extra,status=state)
        self.db.execute("UPDATE job SET state=?,data=?,ended=? WHERE id=?",
                        (state,encode(d).decode(),time.time() if state in END else None,j))
        self.db.execute("INSERT INTO events VALUES(?,?,?)",(j,now(),state))
        return d
    def experiment(self,e):
        r=self.db.execute("SELECT * FROM exp WHERE id=?",(e,)).fetchone()
        require(r,"UNKNOWN_EXPERIMENT")
        counts=dict(self.db.execute("SELECT state,count(*) FROM job WHERE ex=? GROUP BY state",(e,)))
        left=r["quota"]-r["started"]
        blocked=counts.get("ACCEPTED",0)
        return dict(experiment_id=e,run_id=r["run"],topology=TOPOLOGY,created_at=r["created"],
                    max_simulations=r["quota"],submitted_count=sum(counts.values()),started_count=r["started"],
                    completed_count=counts.get("SUCCEEDED",0),failed_count=counts.get("FAILED",0),
                    cancelled_count=counts.get("CANCELLED",0),unresolved_count=counts.get("UNRESOLVED",0),
                    accepted_count=blocked,running_count=counts.get("RUNNING",0),remaining_budget=left,
                    available_to_submit=0 if r["closed"] else left-blocked,
                    status="CLOSED" if r["closed"] else "EXHAUSTED" if not left else "OPEN")
    def totals(self):
        return dict(experiments=self.value("SELECT count(*) FROM exp"),
                    allocated=self.value("SELECT coalesce(sum(quota),0) FROM exp"),
                    started=self.value("SELECT coalesce(sum(started),0) FROM exp"),
                    queue_length=self.value("SELECT count(*) FROM job WHERE state='ACCEPTED'"),
                    unresolved=self.value("SELECT count(*) FROM job WHERE state='UNRESOLVED'"))
    def dispatch(self,op,a):
        schema(op,a)
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            e=a.get("experiment_id")
            j=a.get("job_id")
            if op=="create":
                n=a["max_simulations"]
                if self.value("SELECT count(*) FROM exp WHERE id=?",(e,)):
                    r=self.experiment(e)
                    require(r["max_simulations"]==n,"EXPERIMENT_CONFLICT")
                    return r
                t=self.totals()
                require(n<=self.policy["max_per_experiment"] and t["allocated"]+n<=self.policy["lifetime_simulations"]
                        and t["experiments"]<self.policy["lifetime_experiments"],"SERVICE_BUDGET_LIMIT")
                self.db.execute("INSERT INTO exp(id,run,created,quota) VALUES(?,?,?,?)",(e,uid(),now(),n))
                return self.experiment(e)
            if op in ("close","experiment","jobs","submit"):
                exp=self.experiment(e)
                if op=="experiment": return exp
                if op=="jobs":
                    return [r[0] for r in self.db.execute("SELECT id FROM job WHERE ex=? ORDER BY rowid",(e,))]
                if op=="close":
                    require(not (exp["accepted_count"] or exp["running_count"]),"EXPERIMENT_BUSY")
                    self.db.execute("UPDATE exp SET closed=1 WHERE id=?",(e,))
                    return self.experiment(e)
                require(a["run_id"]==exp["run_id"],"RUN_MISMATCH")
                if self.value("SELECT count(*) FROM job WHERE id=?",(j,)):
                    old=self.get(j)
                    require(all(old[k]==v for k,v in a.items()),"JOB_CONFLICT")
                    return old
                require(not self.value("SELECT count(*) FROM job WHERE ex=? AND candidate=?",(e,a["candidate_id"])),
                        "CANDIDATE_CONFLICT")
                require(exp["status"]=="OPEN" and exp["available_to_submit"]>0,"BUDGET_EXHAUSTED")
                d=dict(a,parameter_hash=param_hash(a["parameters"]),submit_time=now(),topology=TOPOLOGY,
                       requested_parameters=a["parameters"],effective_parameters=validate(a["parameters"]),
                       parameter_changes={},protocol_version=PROTOCOL,worker_version=VERSION,
                       simulation_success=False,ac_data_valid=False,op_data_valid=False,numeric_op_pass=None,
                       electrical_feasibility="NOT_ASSESSED",failure_type=None,failure_reason=None,warning_count=None)
                self.db.execute("INSERT INTO job(id,ex,candidate,state,data,nonce) VALUES(?,?,?,?,?,?)",
                                (j,e,a["candidate_id"],"PENDING",encode(d).decode(),uid()))
                self.db.execute("INSERT INTO events VALUES(?,?,?)",(j,now(),"PENDING"))
                return self.change(j,"ACCEPTED")
            if op=="cleanup_status":
                return [dict(r) for r in self.db.execute("SELECT * FROM housekeeping ORDER BY rowid DESC LIMIT 30")]
            row=self.get(j)
            if op=="cancel":
                if row["status"]=="CANCELLED": return row
                require(row["status"]=="ACCEPTED","ALREADY_STARTED")
                return self.change(j,"CANCELLED",finish_time=now())
            if op=="ack":
                require(row["status"]=="SUCCEEDED" and row["sha256"]==a["sha256"],"UNVERIFIED_ACK")
                self.db.execute("UPDATE job SET acked=1 WHERE id=?",(j,))
                return self.get(j)
            return dict(row,events=self.events(j))
    def next(self,boot,code,backend):
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            t=self.totals()
            if t["unresolved"] or not t["queue_length"] or t["started"]>=self.policy["lifetime_simulations"]:
                return None
            require(not self.value("SELECT count(*) FROM job WHERE state='RUNNING'"),"ALREADY_RUNNING")
            row=self.db.execute("SELECT id,ex FROM job WHERE state='ACCEPTED' ORDER BY rowid LIMIT 1").fetchone()
            cursor=self.db.execute("UPDATE exp SET started=started+1 WHERE id=? AND closed=0 AND started<quota AND started<?",
                                   (row["ex"],self.policy["max_per_experiment"]))
            require(cursor.rowcount==1,"BUDGET_INVARIANT")
            return self.change(row["id"],"RUNNING",worker_instance_id=boot,code_sha256=code,
                               backend=backend,start_time=now(),work_id=row["id"])
    def finish(self,j,values):
        with self.db:
            require(self.get(j)["status"]=="RUNNING","STATE_CONFLICT")
            return self.change(j,"SUCCEEDED" if values["simulation_success"] else "FAILED",finish_time=now(),**values)
    def last(self,state,field):
        r=self.db.execute("SELECT data FROM job WHERE state=? ORDER BY ended DESC LIMIT 1",(state,)).fetchone()
        return json.loads(r[0]).get(field) if r else None
