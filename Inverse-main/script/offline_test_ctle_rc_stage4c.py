"""Synthetic offline acceptance tests; never invokes Ocean or Spectre.

python3 script/offline_test_ctle_rc_stage4c.py
All manifests created here live only in TemporaryDirectory; they are NOT
the frozen manifests and have no standing as simulation candidates.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import tempfile
import time
from unittest.mock import patch

import numpy as np
import ctle_rc_stage4c as c


def fixture_rows(groups):
    dev=[];blind=[];res=[]
    for split,rows in (("development",dev),("blind",blind)):
        for g in groups:
            for i in range(g[split+"_count"]):
                rows.append({"topology":"CTLE-RC","group":g["name"],"split":split,
                             "parameters_si":{k:v["lower"] for k,v in g["parameter_bounds"].items()},
                             "group_index":i+1,"lhs_strata":{},"random_stream_id":"test"})
        # Artificial order still respects the group quotas.
        for j,row in enumerate(rows,1):
            row["candidate_id"]="RC_4C_%s_%06d"%("D" if split=="development" else "B",j)
            row["uid"]="CTLE-RC|stage4c|"+row["candidate_id"]
            row["batch_id"]=split+"_%03d"%((j-1)//500+1)
    for g in groups:
        for i in range(1,65):
            cid="RC_4C_R_%s_%03d"%(g["name"],i)
            res.append({"topology":"CTLE-RC","group":g["name"],"split":"reserve_unscheduled",
                        "parameters_si":{k:v["lower"] for k,v in g["parameter_bounds"].items()},
                        "candidate_id":cid,"uid":"CTLE-RC|stage4c|"+cid,
                        "batch_id":"unscheduled_reserve","group_index":i,
                        "reserve_for":"development" if i%2 else "blind",
                        "reserve_order_within_split":(i+1)//2})
    return dev,blind,res


def mock_frozen(root):
    public=root/"stage4c_preflight"; private=public/"private_blind"
    private.mkdir(parents=True)
    for name in ("stage4c_preflight_config.json","netlist_mapping_review.json"):
        shutil.copyfile(c.PRE/name,public/name)
    config_hash=c.sha(public/"stage4c_preflight_config.json")
    groups=c.group_config()["groups"]
    dev,blind,res=fixture_rows(groups)
    for row in dev+blind+res:row["config_sha256"]=config_hash
    other_dev=[{"topology":"synthetic-other"}]*13500
    other_blind=[{"topology":"synthetic-other"}]*1500
    other_res=[{"topology":"synthetic-other"}]*1024
    pairs=((public/"development_manifest.jsonl",dev+other_dev,dev,"development"),
           (private/"blind_manifest.jsonl",blind+other_blind,blind,"blind"),
           (private/"reserve_manifest.jsonl",res+other_res,res,"reserve"))
    report={"status":"STATIC_PASS_PENDING_RESEARCH_REVIEW","groups":[{
        "topology":"CTLE-RC","template_sha256":c.sha(c.SOURCE/"template.scs"),
        "topology_sha256":c.sha(c.SOURCE/"topology.json")}]}
    for path,all_rows,subset,key in pairs:
        path.write_bytes(c.canonical(all_rows))
        report[key+"_sha256"]=c.sha(path)
        report["groups"][0][key+"_manifest_sha256" if key!="reserve" else "reserve_sha256"]=hashlib.sha256(c.canonical(subset)).hexdigest()
    (public/"preflight_results.json").write_text(json.dumps(report))
    (public/"validation_report.json").write_text(json.dumps({"offline_checks_status":"PASS"}))
    anchors={"public_files_sha256":{
        name:c.sha(public/name) for name in
        ("stage4c_preflight_config.json","preflight_results.json","validation_report.json",
         "netlist_mapping_review.json")},
        "global_manifest_sha256":{"development":report["development_sha256"],
                                  "blind":report["blind_sha256"],"reserve":report["reserve_sha256"]},
        "ctle_rc_manifest_sha256":{
            "development":report["groups"][0]["development_manifest_sha256"],
            "blind":report["groups"][0]["blind_manifest_sha256"],
            "reserve":report["groups"][0]["reserve_sha256"]},
        "stage4b_template_sha256":report["groups"][0]["template_sha256"],
        "stage4b_topology_sha256":report["groups"][0]["topology_sha256"]}
    return public,private,anchors


def check_fixture():
    with tempfile.TemporaryDirectory(prefix="ctle_rc_4c_fake_inputs_") as temp:
        public,private,anchors=mock_frozen(Path(temp))
        with patch.object(c,"PRE",public),patch.object(c,"PRIVATE",private),patch.object(c,"ANCHORS",anchors):
            freeze=c.frozen_inputs()
            assert len(freeze["development"])==4500
            assert len(freeze["blind"])==500
            assert len(freeze["reserve"])==512
            for r in freeze["development"][:2]:
                assert r["candidate_id"].startswith("RC_4C_D_")
            fake=freeze["reserve"][0].copy()
            fake["reserve_order_within_split"]=99
            try:c.validate_row(fake,"reserve_unscheduled",freeze["config_hash"],freeze["groups"])
            except ValueError:pass
            else:raise AssertionError("Reserve ordering accepted tampering")
            with (private/"blind_manifest.jsonl").open("ab") as f:f.write(b"\n")
            try:c.frozen_inputs()
            except ValueError as exc:assert "SHA-256" in str(exc)
            else:raise AssertionError("Private manifest tampering went unnoticed")
            (private/"blind_manifest.jsonl").write_bytes(
                (private/"blind_manifest.jsonl").read_bytes().rstrip(b"\n")+b"\n")
            # Public report tampering must fail before trusting reported hashes.
            with (public/"preflight_results.json").open("ab") as f:f.write(b" ")
            try:c.frozen_inputs()
            except ValueError as exc:assert "Pinned public" in str(exc)
            else:raise AssertionError("Public report tampering went unnoticed")
    print("PASS synthetic frozen SHA/UID/quota/group bounds/reserve order")


def check_runtime_cache():
    with tempfile.TemporaryDirectory(prefix="ctle_rc_4c_cache_") as temp:
        public,private,anchors=mock_frozen(Path(temp))
        with patch.object(c,"PRE",public),patch.object(c,"PRIVATE",private),patch.object(c,"ANCHORS",anchors):
            start=time.perf_counter();frozen=c.frozen_inputs();full_times=[time.perf_counter()-start]
            for _ in range(2):
                start=time.perf_counter();c.frozen_inputs();full_times.append(time.perf_counter()-start)
            c.STATE.clear()
            c.STATE.update(split="development",rows=frozen["development"],reserve=frozen["reserve"],
                           frozen=frozen,groups=frozen["groups"],
                           manifest_sha=frozen["report"]["development_manifest_sha256"])
            file,key=c.create_session("development",1)
            env={"CTLE_RC_4C_OWNER":str(os.getpid()),
                 "CTLE_RC_4C_OWNER_ID":c.core.proc_identity(os.getpid()),
                 "CTLE_RC_4C_BATCH":"1","CTLE_RC_4C_SPLIT":"development",
                 "CTLE_RC_4C_SESSION_FILE":str(file),"CTLE_RC_4C_SESSION_KEY":key}
            with patch.dict(os.environ,env):
                times=[]
                for _ in range(7):
                    start=time.perf_counter();result=c.runtime_inputs("development")
                    times.append(time.perf_counter()-start)
                    assert len(result["development"])==4500
                    assert len(result["reserve"])==256
                with patch.object(c.core,"proc_identity",return_value=None):
                    try:c.runtime_inputs("development")
                    except ValueError as exc:assert "process ended" in str(exc)
                    else:raise AssertionError("Dead driver owner accepted")
                raw=file.read_bytes()
                assert b"RC_4C_D_000001" in raw
                file.write_bytes(raw.replace(b"RC_4C_D_000001",b"RC_4C_D_999999",1))
                try:c.runtime_inputs("development")
                except ValueError as exc:assert "HMAC" in str(exc)
                else:raise AssertionError("Tampered cache accepted")
            file.unlink()
            cache,token=c.create_session("development",1)
            with patch.dict(os.environ,{**env,"CTLE_RC_4C_SESSION_FILE":str(cache),
                                         "CTLE_RC_4C_SESSION_KEY":token}):
                with (public/"validation_report.json").open("ab") as stream:stream.write(b" ")
                try:c.runtime_inputs("development")
                except ValueError as exc:assert "Frozen source changed" in str(exc)
                else:raise AssertionError("Changed source metadata accepted")
            print("BENCHMARK full_manifest_median_s=%.4f cached_helper_median_s=%.4f"%
                  (statistics.median(full_times),statistics.median(times)))
    print("PASS authenticated cache/source change/dead parent")


def check_default_split():
    with tempfile.TemporaryDirectory(prefix="ctle_rc_4c_default_") as temp:
        public,private,anchors=mock_frozen(Path(temp))
        with patch.object(c,"PRE",public),patch.object(c,"PRIVATE",private),patch.object(c,"ANCHORS",anchors):
            frozen=c.frozen_inputs()
            splits=[]
            with patch.object(c,"git_isolation"),patch.object(c,"frozen_inputs",return_value=frozen),patch.object(
                    c,"run",side_effect=lambda _:splits.append(c.STATE["split"])):
                c.main(["run"])
                c.main(["run","--blind"])
            assert splits==["development","blind"],splits
    print("PASS default development only; blind requires --blind")


def check_git_isolation():
    with tempfile.TemporaryDirectory(prefix="ctle_rc_4c_git_") as temp:
        root=Path(temp)
        subprocess.run(["git","init","-q"],cwd=root,check=True)
        base=root/"dataset/setup/stage4/stage4c_preflight"
        base.mkdir(parents=True)
        (base/".gitignore").write_text("/private_blind/\n")
        private=base/"private_blind"
        private.mkdir()
        with patch.object(c,"PROJECT",root),patch.object(c,"PRIVATE",private):
            c.git_isolation()
            target=private/"private_seeds.json"
            target.write_text("{}")
            subprocess.run(["git","add","-f",str(target)],cwd=root,check=True)
            try:c.git_isolation()
            except ValueError as exc:assert "tracks private_blind" in str(exc)
            else:raise AssertionError("Tracked private file accepted")
            subprocess.run(["git","rm","--cached","-q",str(target)],cwd=root,check=True)
            (base/".gitignore").write_text("")
            try:c.git_isolation()
            except ValueError as exc:assert "not ignored" in str(exc)
            else:raise AssertionError("Missing Git ignore accepted")
    print("PASS Git check-ignore/ls-files privacy gates")


def check_netlist():
    with tempfile.TemporaryDirectory(prefix="ctle_rc_4c_deck_") as temp:
        model=Path(temp)/"model.scs"
        model.write_text("simulator lang=spectre\n")
        with patch.dict(c.CFG,{"model_include":str(model)}):
            topo,lines,symbols,_=c.topology_and_template()
            topo["parameter_symbols"]=symbols
            assert topo["additional_rc_connectivity_verified"]
            assert len(topo["devices"])==2
            assert all((d["nr"],d["multi"])==(8,1) for d in topo["devices"])
            for group in (c.group_config()["groups"][3], c.group_config()["groups"][5],
                          c.group_config()["groups"][-1]):
                point={k:v["lower"] for k,v in group["parameter_bounds"].items()}
                point["sample_id"]="SYNTHETIC_"+group["name"]
                path=Path(temp)/(group["name"]+".scs")
                path.write_text(c.core.render(lines,symbols,point,topo))
                c.core.verify_deck(path,point,topo)
                assert "parameters " in path.read_text() and "RLF=" in path.read_text()
                assert "CLF=" in path.read_text()
    print("PASS mock-model deck generation/parameter injection/RC wiring/geometry")


def check_replacement_and_op():
    with tempfile.TemporaryDirectory(prefix="ctle_rc_4c_state_") as temp:
        root=Path(temp)
        (root/"_state").mkdir()
        (root/"_work_tmp").mkdir()
        group=c.group_config()["groups"][0]
        p={k:v["lower"] for k,v in group["parameter_bounds"].items()}
        orig={"uid":"CTLE-RC|stage4c|RC_4C_D_000001","candidate_id":"RC_4C_D_000001",
              "parameters_si":p,"group":"global_lhs","batch_id":"development_001"}
        reserve={"uid":"CTLE-RC|stage4c|RC_4C_R_global_lhs_001","candidate_id":"RC_4C_R_global_lhs_001",
                 "parameters_si":p,"group":"global_lhs","reserve_for":"development",
                 "reserve_order_within_split":1}
        c.select("development")
        with patch.object(c.core,"BATCH",root):
            c.STATE.clear()
            c.STATE.update(split="development",rows=[orig],reserve=[reserve],
                by_uid={r["uid"]:r for r in (orig,reserve)},batch="development_001")
            previous=c.ensure_state(1,1)
            assert previous["attempt_ids"]==[orig["uid"]]
            with patch.object(c,"classify",return_value=(None,True)):
                for k in ("execution.json","extraction_status.json"):
                    c.put(c.work(orig["candidate_id"])/k,{})
                assert c.decide(1,1)==2
            item=c.active(1,1)
            assert item["attempt_ids"]==[orig["uid"],reserve["uid"]]
            assert c.ensure_state(1,1)==item  # restart skips durable assignment
            with patch.object(c,"classify",return_value=(None,False)):
                for k in ("execution.json","extraction_status.json"):
                    c.put(c.work(reserve["candidate_id"])/k,{})
                assert c.decide(1,1)==0
                assert c.decide(1,1)==0
            assert c.active(1,1)["accepted_uid"]==reserve["uid"]
            assert len(list((root/"_state").glob("*/*.json")))==1
        c.STATE.clear()
    c.STATE["topology"]={}
    validation={"run_status":"completed","failure_reason":"SAT_MARGIN",
                "region_pass":"unknown","ac_data_pass":"pass","op_data_pass":"pass",
                "dc_success":"pass","ac_success":"pass"}
    validation.update({name:"pass" for name in c.core.NUMERIC if name!="saturation_pass"})
    validation["saturation_pass"]="fail"
    with tempfile.TemporaryDirectory(prefix="ctle_rc_4c_op_") as temp:
        path=Path(temp)
        c.put(path/"execution.json",{"status":"completed"})
        c.put(path/"extraction_status.json",{"status":"returned","file_hashes":{}})
        with patch.object(c.core,"collect",return_value=({},[],{},validation,object())):
            _,technical=c.classify(path)
            assert not technical
            assert validation["numeric_op_pass"]=="fail"
    print("PASS durable technical replacement/restart + numeric OP fail retained")


def check_checkpoint_merge():
    """One synthetic 500-row batch; exercise Stage 4B serialization, restore and finalize."""
    with tempfile.TemporaryDirectory(prefix="ctle_rc_4c_batch_") as temp:
        root=Path(temp)
        for folder in ("_work_tmp","_state","_checkpoints","diagnostics"):
            (root/folder).mkdir()
        g=c.group_config()["groups"][0]
        p={k:v["lower"] for k,v in g["parameter_bounds"].items()}
        rows=[]
        for j in range(1,501):
            cid="RC_4C_D_%06d"%j
            r={"candidate_id":cid,"uid":"CTLE-RC|stage4c|"+cid,
               "parameters_si":p,"group":"global_lhs","batch_id":"development_001",
               "group_index":j,"lhs_strata":{},"split":"development","random_stream_id":"synthetic"}
            rows.append(r)
        with patch.object(c.core,"BATCH",root), patch.object(c,"batches",return_value=range(1,2)):
            topo={"devices":[{"name":"M2"},{"name":"M3"}],"circuit_op_extra_fields":[]}
            c.STATE.clear()
            c.STATE.update(split="development",rows=rows,reserve=[],batch="development_001",
                           by_uid={r["uid"]:r for r in rows},topology=topo,
                           groups={g["name"]:g},frozen={"config_hash":"synthetic"},
                           manifest_sha="synthetic")
            for r in rows:
                state=c.ensure_state(1,int(r["candidate_id"][-6:]))
                state["accepted_uid"]=r["uid"]
                c.put(c.slot_state(1,int(r["candidate_id"][-6:])),state)
                d=c.work(r["candidate_id"]);d.mkdir()
                c.put(d/"parameters.json",c.point(r))
                (d/"input.scs").write_text("synthetic only")
                c.put(d/"execution.json",{"status":"completed"})
                c.put(d/"extraction_status.json",{"status":"returned","file_hashes":{}})
            h=c.dataset_headers(topo)
            def fake_collect(directory, _):
                sid=directory.name
                val={k:"" for k in h["validation"]}
                val.update({k:"pass" for k in c.core.NUMERIC})
                val.update(sample_id=sid,run_status="completed",failure_reason="",ac_data_pass="pass",
                           ac_success="pass",dc_success="pass",op_data_pass="pass",
                           region_pass="unknown")
                if sid.endswith("001"):
                    val["saturation_pass"]="fail";val["failure_reason"]="SAT_MARGIN"
                mos=[dict.fromkeys(h["mos_op"],"") for _ in range(2)]
                for d,mosrow in zip(topo["devices"],mos):
                    mosrow.update(sample_id=sid,device_name=d["name"])
                circuit=dict.fromkeys(h["circuit_op"],"");circuit["sample_id"]=sid
                freq=np.log10(c.core.GRID)
                response=np.asarray(0.8+0.1j+0.01*freq,dtype=np.complex128)
                return c.point(c.STATE["by_uid"]["CTLE-RC|stage4c|"+sid]),mos,circuit,val,response
            for key,value in (("config.json",c.CFG),("topology.json",topo),
                              ("sampling_plan.json",{"split":"development","frozen_uids":[r["uid"] for r in rows],
                                                     "frozen_manifest_sha256":"synthetic"})):
                c.core.save_json(root/key,value)
            (root/"template.scs").write_text("synthetic")
            (root/"mapping.il").write_text("synthetic")
            for file,key in (("config.json","config_sha256"),("template.scs","template_sha256"),
                             ("mapping.il","mapping_sha256"),("sampling_plan.json","sampling_plan_sha256")):
                topo[key]=c.sha(root/file)
            c.core.save_json(root/"topology.json",topo)
            with patch.object(c.core,"collect",side_effect=fake_collect):
                c.finish(1)
                s=c.verify_checkpoint(1)
                assert s["attempted_count"]==500 and s["numeric_op_pass_count"]==499
                c.cleanup_batch(1)
                with patch.object(c.subprocess,"Popen",side_effect=AssertionError("finalize invoked simulator")):
                    c.finalize()
                    assert c.verify_final()["planned_count"]==500
                    c.finalize()
                    c.cleanup()
                    assert c.verify_final()["cleanup_status"]=="complete"
                    c.run(None)
    print("PASS synthetic 500-row batch/checkpoint/finalize/verify/resume/cleanup (no simulator)")


if __name__=="__main__":
    check_fixture()
    check_runtime_cache()
    check_default_split()
    check_git_isolation()
    check_netlist()
    check_replacement_and_op()
    check_checkpoint_merge()
