"""Standard-library-only compatibility smoke. No systemd or simulator invocation."""
from pathlib import Path
import sys,sqlite3,time,tempfile,shutil
EXP=Path(__file__).resolve().parents[1]
ROOT=EXP.parents[1]
sys.path[:0]=[str(EXP/"client"),str(EXP/"worker"),str(ROOT)]
from service import Worker
from ctle_protocol import *
from engine import templates
import ctle_vm

class Mock:
    def probe(self):
        return dict(ready=True,backend="compatibility_mock")
    def run(self,job,work,out):
        ctle_vm.validate(job["parameters"])
        return dict(simulation_success=False,failure_type="OFFLINE_MOCK",failure_reason="no simulator")

def main():
    print("Windows embedded Python",sys.version,"SQLite",sqlite3.sqlite_version)
    require(sys.version_info[:3]==(3,6,8),"Expected Python 3.6.8")
    for f in ["client","linux","worker"]:
        for p in (EXP/f).glob("*.py"):
            compile(p.read_bytes(),str(p),"exec")
    plan=load(EXP.parent/"E1-INFRA-02/configs/frozen.json",200000)
    with tempfile.TemporaryDirectory(dir=str(EXP/"runs")) as td:
        tmp=Path(td)
        project=directory(tmp/"shared")
        state=directory(tmp/"local")
        template_dir=directory(tmp/"templates")
        for n,(src,h) in ctle_vm.FILES.items():
            shutil.copyfile(str(ROOT/src),str(template_dir/n))
        tpl=templates(template_dir)
        class Mapping:
            def __str__(self):return "/tmp/mock"
            def __truediv__(self,n):return tmp/n
        for item in plan["entries"]:
            require(ctle_vm.prepare(Mapping(),tpl,item["params"])==item["historical_sha256"],"deck")
        config=load(EXP/"configs/policy.json")
        def launch(): return Worker(project,state,Mock(),config,"compatibility_mock",lambda p:True,lambda p:50000)
        w=launch()
        w.tick()
        def request(op,**data):
            i=uid()
            write(w.queue/"inbox"/(i+".json"),dict(instance=w.boot,protocol=2,id=i,op=op,args=data))
            w.tick()
            resp=load(w.queue/"out"/(i+".json"))
            require(resp["ok"],str(resp))
            return resp["data"]
        a=request("create",experiment_id="A",topology=TOPOLOGY,max_simulations=1)
        j=uid()
        request("submit",job_id=j,candidate_id="one",experiment_id="A",run_id=a["run_id"],
                parameters=plan["entries"][0]["params"],audit=False)
        for _ in range(40):
            time.sleep(.01)
            w.tick()
            if not w.active: break
        require(request("job",job_id=j)["failure_type"]=="OFFLINE_MOCK","mock")
        w.quit.set()
        w.loop()
        w=launch()
        w.tick()
        require(request("experiment",experiment_id="A")["remaining_budget"]==0,"lost budget")
        require(request("job",job_id=j)["status"]=="FAILED","lost state")
        w.quit.set()
        w.loop()
    print("PASS compile, templates, 24 decks, service RPC, mock failure isolation, restart and persistent budget")
if __name__=="__main__":
    main()
