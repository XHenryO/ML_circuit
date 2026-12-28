"""Windows-only isolated tests. No external simulator, launcher or production queue."""
import ast,csv,io,math,os,shutil,subprocess,sys,tempfile,threading,time,traceback,unittest
from pathlib import Path
from unittest.mock import patch
EXP=Path(__file__).resolve().parents[1]
ROOT=EXP.parents[1]
sys.path[:0]=[str(EXP/"client"),str(EXP/"worker"),str(ROOT)]
from ctle_protocol import *
from engine import Engine,PSF,templates
from ledger import Ledger
from service import Worker
from spectre_client import SpectreClient,ServiceError,SimulationFailed,parse_result,export_results
import ctle_vm as old
import numpy as np

PLAN=load(EXP.parent/"E1-INFRA-02/configs/frozen.json",200000)["entries"]
P=PLAN[0]["params"]
NOVEL=dict(P,rl_ohm=132.1234567890123,cs_f=1.337e-13)
SAVED_PREPARE=old.prepare

class SandboxPath:
    def __init__(self,p): self.p=p
    def __str__(self): return "/tmp/ctle_sandbox/"+self.p.name
    def __truediv__(self,k): return self.p/k

class Fixture(Engine):
    mock=True
    def __init__(self,release):
        self.release=release
        self.tools={"spectre":"mock-spectre","ocean":"mock-ocean"}
        self.starts=0
        self.fail=""
        self.pause=0
        self.available=True
    def probe(self):
        return dict(backend="mock",ready=self.available,spectre=False,ocean=False,license_checked=False)
    def execute(self,args,work,output,timeout):
        if args[0]=="mock-spectre":
            require(args[1:]==["input.scs","-format","psfbin","-raw","psf","+log","spectre.log"] and timeout==900,"FIXED_COMMAND")
            self.starts+=1
            time.sleep(self.pause)
            if self.fail=="SPECTRE": return 7
            (work/"psf").mkdir()
            for n in PSF: (work/"psf"/n).write_bytes(b"MOCK_ONLY")
            (work/"spectre.log").write_text("Version 0.mock\nWARNING (T-1): synthetic\nspectre completes with 0 errors, 1 warning")
            return 0
        require(args==["mock-ocean","-nograph","-restore",str(work/"fixed.ocn")] and timeout==600,"FIXED_COMMAND")
        if self.fail=="OCEAN": return 2
        (work/"ocean_console.log").write_text("MOCK")
        line=next(s for s in (work/"input.scs").read_text().splitlines() if s.startswith("parameters "))
        p={k:float(v) for k,v in (x.split("=") for x in line.split()[1:])}
        dc=dict(ac_analysis=1,dc_analysis=1,vdd_v=.9,vin_p_v=.5,vin_n_v=.5,vsource1_v=.1,vsource2_v=.1,
                vout_p_v=.8,vout_n_v=.8,i_vdd_a=-2*p["ibias"],i_bias1_a=p["ibias"],i_bias2_a=p["ibias"])
        for m in ("M2","M3"):
            for k in "vgs vds vth vdsat gm gds gmbs cgs cgd cdb".split(): dc[m+"."+k]=.01
            dc[m+".region"]=3
            dc[m+".id"]=p["ibias"]
            dc[m+".path"]=m
        if self.fail=="OP": del dc["M3.gmbs"]
        if self.fail=="CONSTRAINT": dc["M2.gm"]=-.001
        (work/"dc.tsv").write_bytes("".join("%s\t%s\n"%x for x in dc.items()).encode())
        a=io.StringIO()
        for i in range(1201):
            f=10**(5+i/200.)
            h=-p["RL"]/300/(1+1j*f/2e10)
            a.write("\t".join("%.17g"%v for v in (f,.5,0,f,-.5,0,f,h.real/2,h.imag/2,f,-h.real/2,-h.imag/2))+"\n")
        (work/"ac.tsv").write_bytes(a.getvalue().encode() if self.fail!="AC" else b"1 2 3\n")
        (work/"extracted.txt").write_text("pass")
        (work/"extraction.log").write_text("")
        return 0
    def run(self,job,work,out):
        with patch.object(old,"prepare",side_effect=lambda w,t,p:SAVED_PREPARE(SandboxPath(w),t,p)):
            return super().run(job,work,out)

class Cases(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=str(EXP/"runs"),prefix="offline_")
        self.root=Path(self.temp.name).resolve()
        self.release=self.root/"local"
        self.project=directory(self.root/"shared")
        self.home=directory(self.root/"state")
        (self.release/"templates").mkdir(parents=True)
        for n,(src,sig) in old.FILES.items():
            shutil.copyfile(ROOT/src,self.release/"templates"/n)
        self.engine=Fixture(self.release)
        self.share=True
        self.space=50000
        self.policy=load(EXP/"configs/policy.json")
        self.policy.update(poll_s=.05,share_retry_s=1)
        self.worker=None
        self.errors=[]
        self.q=self.project/CHANNEL
        self.c=self.client()
    def client(self):
        return SpectreClient(self.project,journal=self.root/"client",timeout=3,poll=.008,allow_mock=True)
    def start(self,connected=True):
        ready=threading.Event()
        def run():
            try:
                self.worker=Worker(self.project,self.home,self.engine,self.policy.copy(),"mock-release",
                    lambda p:self.share,lambda path:self.space)
                self.worker.policy.update(heartbeat_s=.055,poll_s=.01,share_retry_s=.05)
                ready.set()
                self.worker.loop()
            except BaseException:
                self.errors.append(traceback.format_exc())
                ready.set()
        self.t=threading.Thread(target=run,daemon=True)
        self.t.start()
        self.assertTrue(ready.wait(3))
        self.assertFalse(self.errors,self.errors)
        if connected:
            self.until(lambda:(self.q/"heartbeat.json").exists() and self.c.status().get("worker_instance_id")==self.worker.boot)
            self.assertTrue(self.c.health()["online"])
    def until(self,f):
        end=time.monotonic()+4
        while not f():
            if time.monotonic()>end: self.fail(str(self.errors) or "timeout")
            time.sleep(.01)
    def stop(self):
        if self.worker:
            self.worker.quit.set()
            self.t.join(4)
            self.assertFalse(self.t.is_alive())
            self.worker=None
        self.assertFalse(self.errors,self.errors)
    def tearDown(self):
        self.stop()
        self.temp.cleanup()
    def setup_exp(self,n=2):
        self.start()
        return self.c.create_experiment("A",n)
    def test_01_novel_and_raw(self):
        self.setup_exp()
        self.assertNotIn(NOVEL,[x["params"] for x in PLAN])
        r=self.c.simulate("A",NOVEL,audit=True)
        self.assertEqual(r.backend,"mock")
        self.assertEqual(r.requested_parameters,NOVEL)
        self.assertEqual(len(r.frequency_hz),1201)
        self.assertEqual(len(r.psf),4)
        self.assertEqual(r.warning_count,1)
        self.assertTrue(r.numeric_op_pass and r.acknowledged and r.raw_ac)
        self.assertEqual(r.electrical_feasibility,"NOT_ASSESSED")
    def test_02_continuous_24(self):
        self.policy.update(max_per_experiment=24,lifetime_simulations=24)
        self.setup_exp(24)
        data=self.c.simulate_batch("A",[e["params"] for e in PLAN],[e["candidate_uid"] for e in PLAN])
        self.assertEqual(self.engine.starts,24)
        self.assertEqual([x.deck_sha256 for x in data],[x["historical_sha256"] for x in PLAN])
        self.assertEqual(len({r.job_id for r in data}),24)
        self.assertEqual(sum(len(x.H_complex) for x in data),28824)
        self.assertTrue(all(x.backend=="mock" for x in data))
    def test_03_two_experiments(self):
        self.setup_exp()
        self.c.create_experiment("B",1)
        self.c.simulate("A",P)
        self.c.simulate("B",P)
        self.assertEqual(self.c.get_experiment("A")["remaining_budget"],1)
        self.assertEqual(self.c.get_experiment("B")["remaining_budget"],0)
        self.assertEqual(self.engine.starts,2)
    def test_04_budget_and_service_cap(self):
        self.setup_exp()
        self.c.simulate_batch("A",[P,NOVEL])
        with self.assertRaisesRegex(ServiceError,"BUDGET_EXHAUSTED"): self.c.submit("A",P)
        with self.assertRaisesRegex(ServiceError,"SERVICE_BUDGET_LIMIT"): self.c.create_experiment("B",2)
        self.c.create_experiment("B",1)
        self.c.simulate("B",P)
        with self.assertRaises(ServiceError): self.c.create_experiment("C",1)
        self.assertEqual(self.engine.starts,3)
        self.assertTrue(self.c.health()["online"])
    def test_05_idle_after_close(self):
        self.setup_exp(1)
        self.c.simulate("A",P)
        self.c.close_experiment("A")
        before=self.c.health()
        self.assertTrue(self.c.probe()["ready"])
        self.assertEqual(self.c.health()["worker_instance_id"],before["worker_instance_id"])
        self.assertEqual(self.c.status()["state"],"IDLE")
    def test_06_duplicate(self):
        self.setup_exp()
        j=uid()
        self.c.simulate("A",P,"fixed",j)
        self.assertEqual(self.c.submit("A",P,"fixed",j),j)
        with self.assertRaisesRegex(ServiceError,"CANDIDATE_CONFLICT"): self.c.submit("A",P,"fixed")
        with self.assertRaises(ValueError): self.c.submit("A",NOVEL,"fixed",j)
        self.assertEqual(self.engine.starts,1)
    def test_07_illegal_parameter(self):
        for p in ({},dict(P,filename="x"),dict(P,rl_ohm=True),dict(P,w_finger_m=1.011e-6),dict(P,l_m=3.05e-8)):
            with self.assertRaises(ValueError): validate(p)
    def test_08_outside_limits(self):
        for k,(lo,hi,step) in LIMITS.items():
            for v in [lo*.99,hi*1.01]:
                with self.assertRaises(ValueError): validate(dict(P,**{k:v}))
    def test_09_topology_and_budget_validation(self):
        for t,n in [("CTLE-RC",2),(TOPOLOGY,0),(TOPOLOGY,True),(TOPOLOGY,None)]:
            with self.assertRaises(ValueError): self.c.create_experiment("a",n,t)
    def test_10_paths_and_unknown_keys(self):
        self.start()
        for a in [dict(experiment_id="../x",topology=TOPOLOGY,max_simulations=1),
                  dict(experiment_id="x",topology=TOPOLOGY,max_simulations=1,command="invalid")]:
            i=uid()
            write(self.q/"inbox"/(i+".json"),dict(op="create",id=i,args=a,protocol=2,instance=self.worker.boot))
            self.until(lambda:(self.q/"out"/(i+".json")).exists())
            self.assertFalse(load(self.q/"out"/(i+".json"))["ok"])
        write(self.q/"inbox"/".notpublished.tmp",b"{")
        self.assertTrue(self.c.health()["online"])
        self.assertEqual(self.engine.starts,0)
    def test_11_missing_result_recovery(self):
        self.setup_exp()
        r=self.c.simulate("A",P)
        path=self.q/"results"/(r.job_id+".dc.tsv")
        path.unlink()
        self.c.recover(r.job_id)
        self.assertEqual(sha(path),r.sha256["dc.tsv"])
        self.assertEqual(self.engine.starts,1)
    def test_12_corrupt_csv(self):
        self.setup_exp()
        r=self.c.simulate("A",P)
        raw={n:(self.q/"results"/(r.job_id+"."+n)).read_bytes() for n in FILES[:2]}
        raw["response.csv"]+=b"bad"
        with self.assertRaisesRegex(ValueError,"DATA_HASH"): parse_result(self.c.get_job(r.job_id),raw)
    def test_13_missing_mos_field(self):
        self.setup_exp()
        self.engine.fail="OP"
        with self.assertRaisesRegex(SimulationFailed,"OP_INCOMPLETE"): self.c.simulate("A",P)
        self.assertEqual(self.c.get_experiment("A")["failed_count"],1)
    def test_14_nonfinite(self):
        for x in (float("nan"),float("inf"),-float("inf")):
            with self.assertRaises(ValueError): validate(dict(P,ind_h=x))
        with self.assertRaises(ValueError): decode(b'{"x":NaN}')
    def test_15_client_restart(self):
        self.setup_exp()
        j=self.c.submit("A",P)
        fresh=self.client()
        fresh.wait(j)
        self.assertEqual(fresh.get_result(j).job_id,j)
        self.assertEqual(self.engine.starts,1)
    def test_16_worker_restart_completed(self):
        self.setup_exp(1)
        r=self.c.simulate("A",P)
        self.stop()
        self.start()
        self.assertNotEqual(r.worker_instance_id,self.worker.boot)
        self.assertEqual(self.c.recover(r.job_id).job_id,r.job_id)
        self.assertEqual(self.c.get_experiment("A")["remaining_budget"],0)
        self.assertEqual(self.engine.starts,1)
    def test_17_stale_heartbeat(self):
        self.start()
        prev=self.c.status()
        self.stop()
        write(self.q/"heartbeat.json",dict(prev,started_at="2099-01-01"))
        self.assertFalse(self.c.health(.13)["online"])
    def test_18_mount_wait_and_restore(self):
        self.share=False
        self.start(False)
        self.until(lambda:self.worker.state=="WAITING_FOR_SHARE")
        self.assertFalse(self.q.exists())
        self.share=True
        self.until(lambda:self.c.status()["state"]=="IDLE")
        before=self.worker.boot
        self.share=False
        self.until(lambda:self.worker.state=="WAITING_FOR_SHARE")
        self.share=True
        self.assertEqual(self.c.health()["worker_instance_id"],before)
    def test_19_disk_protection(self):
        self.space=100
        self.setup_exp()
        with self.assertRaisesRegex(ServiceError,"LOW_DISK"): self.c.submit("A",P)
        self.assertEqual(self.engine.starts,0)
        self.assertEqual(self.c.get_experiment("A")["remaining_budget"],2)
    def test_20_cleanup_dry_run(self):
        self.setup_exp()
        r=self.c.simulate("A",P)
        self.stop()
        db=Ledger(self.home,self.policy)
        db.db.execute("UPDATE job SET ended=1")
        db.db.commit()
        db.db.close()
        self.start()
        self.assertEqual(self.c.cleanup_status()[0]["action"],"DRY_RUN")
        self.assertTrue((self.home/"work"/r.run_id/r.job_id/"psf").is_dir())
    def test_21_linux_syntax_and_hashes(self):
        bash=Path(shutil.which("git")).parents[1]/"bin/bash.exe"
        for p in (EXP/"linux").glob("*.sh"):
            self.assertNotIn(b"\r",p.read_bytes())
            subprocess.run([str(bash),"--noprofile","--norc","-n",p.as_posix()],check=True)
        for folder in ("worker","linux","client"):
            for p in (EXP/folder).glob("*.py"): ast.parse(p.read_text(encoding="utf8"),feature_version=(3,6))
        m=load(EXP/"configs/release.json")
        self.assertIn(sha(EXP/"configs/release.json"),(EXP/"linux/install.sh").read_text())
        for n,src in m["source"].items(): self.assertEqual(sha(ROOT/src),m["sha256"][n])
    def test_22_compatible_export(self):
        self.setup_exp()
        data=self.c.simulate_batch("A",[P,NOVEL])
        export_results(data,self.root/"dataset")
        with np.load(self.root/"dataset/ac_response.npz",allow_pickle=False) as z:
            self.assertEqual(z["H_real"].shape,(2,1201))
            self.assertEqual(z["sample_ids"].tolist(),[x.job_id for x in data])
        for n in ("parameters","circuit_op","mos_op","validation","sampling_manifest"):
            self.assertTrue((self.root/"dataset"/(n+".csv")).exists())
    def test_23_interrupted_reservation(self):
        db=Ledger(self.home,self.policy)
        ex=db.dispatch("create",dict(experiment_id="A",max_simulations=1,topology=TOPOLOGY))
        j=uid()
        db.dispatch("submit",dict(job_id=j,candidate_id="x",parameters=P,experiment_id="A",run_id=ex["run_id"],audit=False))
        db.next(uid(),"mock","mock")
        db.db.close()
        self.start()
        self.assertEqual(self.c.get_job(j)["status"],"UNRESOLVED")
        self.assertEqual(self.c.get_experiment("A")["remaining_budget"],0)
        self.assertEqual(self.engine.starts,0)
    def test_24_live_heartbeat_timeout_and_cancel(self):
        self.setup_exp()
        self.engine.pause=.45
        j=self.c.submit("A",P)
        with self.assertRaises(ServiceError): self.c.wait(j,.001)
        j2=self.c.submit("A",NOVEL)
        self.assertEqual(self.c.cancel_pending(j2)["status"],"CANCELLED")
        h=self.c.health()
        self.assertEqual(h["state"],"BUSY")
        self.assertEqual(h["current_job"],j)
        self.assertEqual(self.c.wait(j)["status"],"SUCCEEDED")
        self.assertEqual(self.engine.starts,1)
    def test_25_tool_fault_isolation(self):
        self.policy.update(max_per_experiment=4,lifetime_simulations=4)
        self.setup_exp(4)
        for src,typ in [("SPECTRE","SPECTRE"),("OCEAN","OCEAN"),("AC","AC_INCOMPLETE")]:
            self.engine.fail=src
            with self.assertRaisesRegex(SimulationFailed,typ): self.c.simulate("A",P)
        self.engine.fail="CONSTRAINT"
        r=self.c.simulate("A",P)
        self.assertEqual(r.numeric_status,"CONSTRAINT_VIOLATION")
        self.assertTrue(r.simulation_success and not r.numeric_op_pass)
        self.assertEqual(self.c.get_experiment("A")["failed_count"],3)
    def test_26_template_tamper(self):
        (self.release/"templates/mapping.il").write_text("broken")
        with self.assertRaisesRegex(ValueError,"TEMPLATE_HASH"): templates(self.release/"templates")
    def test_27_stale_instance_request(self):
        self.start()
        i=uid()
        write(self.q/"inbox"/(i+".json"),dict(op="create",id=i,args=dict(experiment_id="STALE",max_simulations=1,
              topology=TOPOLOGY),protocol=2,instance=uid()))
        self.until(lambda:(self.q/"out"/(i+".json")).exists())
        self.assertEqual(load(self.q/"out"/(i+".json"))["error"],"STALE_WORKER")
        self.assertEqual(self.engine.starts,0)

    def test_28_lost_ledger_does_not_reset_budget(self):
        self.start()
        self.stop()
        (self.home/"ledger.sqlite").rename(self.home/"missing-test")
        with self.assertRaisesRegex(ValueError,"MISSING_EXISTING_LEDGER"):
            Worker(self.project,self.home,self.engine,self.policy,"mock",lambda p:True)
        self.assertFalse((self.home/"ledger.sqlite").exists())
    def test_29_share_loss_during_job(self):
        self.setup_exp()
        self.engine.pause=.2
        jid=self.c.submit("A",NOVEL)
        self.until(lambda:self.engine.starts==1)
        self.share=False
        self.until(lambda:self.worker.state=="WAITING_FOR_SHARE")
        self.until(lambda:self.worker.future is None)
        self.share=True
        self.assertTrue(self.c.health()["online"])
        self.assertEqual(self.c.recover(jid).job_id,jid)
        self.assertEqual(self.engine.starts,1)
    def test_30_graceful_stop_busy(self):
        self.setup_exp()
        self.engine.pause=.12
        jid=self.c.submit("A",P)
        self.until(lambda:self.engine.starts==1)
        self.stop()
        self.start()
        self.assertEqual(self.c.recover(jid).job_id,jid)
        self.assertEqual(self.engine.starts,1)
    def test_31_default_client_refuses_mock(self):
        self.start()
        other=SpectreClient(self.project,journal=self.root/"testclient",timeout=3,poll=.01)
        with self.assertRaisesRegex(ServiceError,"MOCK_NOT_ALLOWED"): other.create_experiment("X",1)
    def test_32_unacknowledged_cleanup_guard(self):
        self.setup_exp()
        j=self.c.submit("A",P)
        self.c.wait(j)
        self.stop()
        db=Ledger(self.home,self.policy)
        db.db.execute("UPDATE job SET ended=1")
        db.db.commit()
        db.db.close()
        self.start()
        self.assertEqual(self.c.cleanup_status()[0]["action"],"KEEP_UNACKNOWLEDGED")
    def test_33_bad_and_partial_requests(self):
        self.start()
        for raw in (b"{",b"x"*9000,b'{"op":"job","op":"submit"}'):
            rid=uid()
            write(self.q/"inbox"/(rid+".json"),raw)
            self.until(lambda:(self.q/"out"/(rid+".json")).exists())
            self.assertFalse(load(self.q/"out"/(rid+".json"))["ok"])
        self.assertEqual(self.engine.starts,0)
        self.assertTrue(self.c.probe()["ready"])

if __name__=="__main__":
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(Cases)
    names=[c.id() for c in suite]
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    bad={x.id() for x,msg in result.failures+result.errors}
    skipped={x.id() for x,msg in result.skipped}
    with (EXP/"runs/offline_test_results.csv").open("w",newline="",encoding="utf8") as f:
        out=csv.writer(f)
        out.writerow(["case","scope","result","real_starts"])
        for n in names:
            out.writerow([n.split(".")[-1],"WINDOWS_OFFLINE","FAIL" if n in bad else "SKIP" if n in skipped else "PASS",0])
    sys.exit(0 if result.wasSuccessful() else 1)
