"""Isolated fault tests on copies of recorded files. Never submit anything."""
from core02 import *
import batch as b
import tempfile,shutil
from unittest.mock import patch

def main():
    meta=load(RUN/"session.json")
    sid=meta["session"]
    first=PILOT[0]
    src=RUN/"tasks"/first
    st=load(src/"state.json")
    with tempfile.TemporaryDirectory(dir=RUN,prefix="offline_test_") as t:
        t=Path(t)
        local=t/"runs"; d=local/"tasks"/first
        d.mkdir(parents=True)
        q=t/"mock"/sid
        target=q/st["job_id"]
        target.mkdir(parents=True)
        for n in ("session.json","before.json"):
            shutil.copyfile(RUN/n,local/n)
        for n in ("request.json","running.json"):
            shutil.copyfile(src/n,target/n)
        work={k:st[k] for k in ["run_id","seq","session_id","job_id","submit_time","candidate_uid"]}
        work.update(index(load(EXP/"configs/frozen.json")["entries"],"candidate_uid")[first])
        b.transition(d/"state.json",work,"RUNNING")
        with patch.object(b.vm,"QUEUE",q.parent), patch.object(b,"RUN",local), \
             patch.object(b,"submit",side_effect=AssertionError("unexpected dispatch")) as sender:
            try:
                b.run("recover",1)
            except ValueError as e:
                need("pending" in str(e),e)
            need(load(d/"state.json")["status"]=="UNRESOLVED","missing result")
            for n in ("result.json","response.csv","dc.tsv"):
                shutil.copyfile(src/n,target/n)
            b.run("recover",1)
            need(load(d/"state.json")["status"]=="COMPLETED","recovered")
            b.run("recover",1)
            need(not sender.called,"reissued")
            bad=q/("0"*32)
            bad.mkdir()
            req=load(target/"request.json"); req["job"]=bad.name
            save(bad/"request.json",req)
            try:
                b.match_job(q,work,sid)
                raise AssertionError("missed duplicate")
            except ValueError as ex:
                need("duplicate" in str(ex),ex)
            damaged=target/"response.csv"
            damaged.write_bytes(damaged.read_bytes()+b"X")
            try:
                b.read_response(dict(load(target/"result.json"),result_dir=target))
                raise AssertionError("missed corruption")
            except ValueError as ex:
                need("changed" in str(ex),ex)
    save(RUN/"offline_recovery.json",dict(offline_only=True,submit_count=0,unresolved_when_result_missing=True,
         recovered_original=True,completed_skipped=True,duplicate_request_rejected=True,corrupt_csv_rejected=True))
    print("Offline recovery tests passed")
if __name__=="__main__":
    main()
