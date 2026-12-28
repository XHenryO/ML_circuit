"""Read-only historical inputs, no simulation, no deployed queue."""
import sys, shutil, tempfile
from offline import EXP, ROOT, PLAN, SandboxPath, old, templates, parse_result, np
from ctle_protocol import sha, digest, require, op_values, numeric, param_hash
sys.path.insert(0,str(EXP.parent/"E1-INFRA-02/scripts"))
import core02 as c

def audit():
    hist=c.signals(c.DATA/"ac_response.npz")
    checked=[]
    with tempfile.TemporaryDirectory(dir=str(EXP/"runs")) as scratch:
        tmp=type(EXP)(scratch)
        for n,(rel,_) in old.FILES.items():
            shutil.copyfile(ROOT/rel,tmp/n)
        tpl=templates(tmp)
        for i,entry in enumerate(PLAN):
            src=ROOT/entry["reference_dir"]
            name=entry["candidate_uid"]
            p=entry["params"]
            w=tmp/str(i)
            w.mkdir()
            deck=old.prepare(SandboxPath(w),tpl,p)
            require(deck==sha(src/"input.scs")==entry["historical_sha256"],name)
            require(c.load(src/"parameters.json")==dict(p,sample_id=entry["sample_id"]),name)
            resp=old.extract(src,w,False)
            raw=(src/"ac.tsv").read_bytes()
            files={n:(w/n).read_bytes() for n in resp["sha256"]}
            files["ac.tsv"]=raw
            co,mos=op_values(files["dc.tsv"])
            checks=numeric(co,mos,p)
            # Construct a parser fixture only in memory. Never publish an RPC, result or receipt.
            row=dict(backend="ARCHIVE_ONLY",status="SUCCEEDED",simulation_success=True,protocol_version=2,
                     topology="CTLE-IND",parameters=p,requested_parameters=p,effective_parameters=p,
                     parameter_hash=param_hash(p),deck_sha256=deck,op_data_valid=True,ac_data_valid=True,
                     numeric_checks=checks,numeric_op_pass=all(checks.values()),audit=True,
                     raw_ac_sha256=digest(raw),sha256={n:digest(b) for n,b in files.items()})
            r=parse_result(row,files)
            require(np.array_equal(r.H_complex,hist[entry["sample_id"]]),name)
            archived=c.dc(src/"dc.tsv")[2]
            mapped={(m,k):r.circuit_op[k] if m=="CTLE" else r.mos_op[m][k.split("_")[0]]
                    for m,k in archived}
            require(mapped==archived and len(mapped)==30,name)
            checked.append(dict(scope="ARCHIVE_ONLY",candidate_id=name,classification=entry["difficulty"],
                          history_sha256=entry["historical_sha256"],offline_deck_sha256=deck,
                          parameters_exact=len(p),complex_exact=len(r.H_complex),op_exact=len(mapped),real_starts=0))
    require(len(checked)==24,"expected 24")
    c.table(EXP/"runs/archive_compatibility.csv",checked)
    print("PASS ARCHIVE_ONLY: 24 regenerated decks, 168 parameter values, 28824 complex points, 720 OP fields. 0 simulations.")
if __name__=="__main__":
    audit()
