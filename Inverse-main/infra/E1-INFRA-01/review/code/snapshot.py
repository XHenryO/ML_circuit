"""Freeze existing files only. No submission or simulator entry points."""
from capture import (preflight, load, save, matched, require, sha, ROOT, EXP, RUN, QUEUE,
                     IFACE, OLD, DATA, SID, checkprobe, now)
from pathlib import Path
import csv, datetime as dt, shutil, sys
import numpy as np

R = EXP/"review"
E = R/"evidence"
H = E/"historical"
CODE=R/"code"

def windows_info(path):
    st=path.stat()
    return dict(bytes=st.st_size,sha256=sha(path),mtime_ns=st.st_mtime_ns,
                last_write=dt.datetime.fromtimestamp(st.st_mtime).astimezone().isoformat(timespec="microseconds"))

def main():
    before=load(RUN/"preflight.json")
    require(before==preflight(),"historical files or code changed")
    require(sha(RUN/"ctle_vm.py")==IFACE,"stored interface")
    sys.path.insert(0,str(ROOT))
    import ctle_vm
    require(sha(ctle_vm.ROOT/"ctle_vm.py")==IFACE and ctle_vm.ROOT==ROOT,"reader version")
    probe=load(RUN/"probe/result.json")
    result=load(RUN/"replay/result.json")
    sid=load(RUN/"active.json")["session"]
    checkprobe(probe,before,sid)
    folder=QUEUE/sid
    require(set(p.name for p in folder.iterdir())=={probe["job"],result["job"],"closed.json"},"session files")
    require(load(folder/"closed.json")=={"closed":True},"session not closed")
    paths={}
    for mode,reply in [("probe",probe),("replay",result)]:
        job=folder/reply["job"]
        expected={"request.json","result.json"}
        if mode=="replay":
            expected.update(["running.json","response.csv","dc.tsv"])
        require(set(p.name for p in job.iterdir())==expected,"job files")
        paths[mode]={}
        for n in sorted(expected):
            src=job/n
            require(sha(src)==sha(RUN/mode/n),n)
            paths[mode][n]=windows_info(src)
    job=folder/result["job"]
    f,h=ctle_vm.read_response(dict(result,result_dir=job))
    raw=np.loadtxt(job/"response.csv",delimiter=",",skiprows=1)
    require(np.array_equal(f,raw[:,0]) and np.array_equal(h,raw[:,1]+1j*raw[:,2]),"read_response")
    H.mkdir(parents=True,exist_ok=True)
    CODE.mkdir(exist_ok=True)
    shutil.copyfile(RUN/"ctle_vm.py",CODE/"ctle_vm.py")
    for mode in ("probe","replay"):
        (E/mode).mkdir(exist_ok=True)
        for p in (RUN/mode).iterdir():
            if p.name in ("response.csv","dc.tsv"):
                shutil.copyfile(p,R/p.name)
            elif p.name in ("request.json","result.json","running.json","observation.json","stdout.txt"):
                shutil.copyfile(p,E/mode/p.name)
    for n in ("closed.json","active.json","preflight.json"):
        shutil.copyfile(RUN/n,E/n)
    save(E/"windows_checks.json",dict(timestamp=now(),queue_files=paths,session=sid,
         session_files=sorted(x.name for x in folder.iterdir()),closed=windows_info(folder/"closed.json"),
         live_read_response_exact=True,reader=str(ctle_vm.__file__),points=len(f),unchanged_inputs=len(before["inventory"])))
    with (R/"input_inventory.csv").open("w",encoding="utf-8",newline="") as file:
        w=csv.DictWriter(file,["path","role","bytes","sha256","lf_sha256","expected_normalized_sha256",
                              "mtime_ns","post_sha256","post_mtime_ns","unchanged"])
        w.writeheader()
        for item in before["inventory"]:
            p=Path(item["path"])
            w.writerow(dict(item,post_sha256=sha(p),post_mtime_ns=p.stat().st_mtime_ns,unchanged=True))
    # Preserve only this sample's historical context in the review directory.
    for n in ("ac.tsv","dc.tsv","record.json","parameters.json"):
        shutil.copyfile(OLD/n,H/n)
    shutil.copyfile(DATA/"frequency.npy",H/"frequency.npy")
    with np.load(DATA/"ac_response.npz",allow_pickle=False) as z:
        ids=z["sample_ids"]
        positions=np.flatnonzero(ids==SID)
        require(len(positions)==1,"sample_id must be unique")
        require(z["H_real"].shape==z["H_imag"].shape==(len(ids),1201),"historical matrix shape")
        np.savez(H/"ac_response.npz",**{k:z[k][positions] for k in ("sample_ids","H_real","H_imag")})
        ref=dict(source=str(DATA),sample_id=SID,source_row0=int(positions[0]),source_rows=len(ids),
                 source_npz_sha256=sha(DATA/"ac_response.npz"),subset_sha256=sha(H/"ac_response.npz"))
    for name in ("validation","sampling_manifest","circuit_op","mos_op"):
        ref[name]=matched(name+".csv")
    require({row["device_name"] for row in ref["mos_op"]}=={"M2","M3"},"MOS keys")
    save(H/"selection.json",ref)
    print("Verified on original queue:",len(f),"points.",len(before["inventory"]),"unchanged sources.")
    print("Selected",SID,"by ID. Unique index",ref["source_row0"],"of",ref["source_rows"])

if __name__=="__main__":
    main()
