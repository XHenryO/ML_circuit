"""CTLE-RC Stage 4C frozen-candidate simulation driver.

Run from Inverse-main: python3 script/ctle_rc_stage4c.py run [--blind].
Never generates candidates. The Stage 4B module supplies the circuit, AC and
OP implementation; this module owns Stage 4C identity, replacement and commits.
"""
import csv
import fcntl
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import re
import shutil
import secrets
import subprocess
import sys
import tempfile
import time
import uuid
from collections import Counter

import numpy as np
import ctle_rc_stage4b as core

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
CONFIG_FILE = HERE / "ctle_rc_stage4c_v02.json"
SPEC = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
CFG = SPEC["config"]
ANCHORS = SPEC["frozen_anchors"]
PRE = PROJECT / SPEC["frozen_inputs"]["preflight_dir"]
PRIVATE = PROJECT / SPEC["frozen_inputs"]["private_dir"]
SOURCE = PROJECT / "dataset/setup/stage4/CTLE-RC/stage4b"
DEV = PROJECT / "dataset/setup/stage4/CTLE-RC/stage4c"
BLIND = PRIVATE / "CTLE-RC/stage4c"
FIELDS = [p["field"] for p in SPEC["topology"]["parameters"]]
NAMES = tuple(g["name"] for g in SPEC["groups"])
EXTRA = ("frozen_uid", "actual_uid", "replacement_for_uid",
         "attempt_number", "split", "frozen_config_sha256",
         "frozen_manifest_sha256", "technical_failure_count")
core.CFG = CFG
core.MANIFEST_FIELDS = core.MANIFEST_FIELDS + list(EXTRA)
core.PLAN = {"field_order": FIELDS}
core.BATCH = DEV  # set explicitly for every selected split before using core helpers


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    core.atomic_json(path, value)


def canonical(rows):
    return b"".join((json.dumps(r, sort_keys=True, separators=(",", ":"),
                              ensure_ascii=False) + "\n").encode("utf-8") for r in rows)


def jsonl(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("Missing or unsafe frozen manifest")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def group_config():
    config = read(PRE / "stage4c_preflight_config.json")
    return next(t for t in config["topologies"] if t["topology"] == "CTLE-RC")


def frozen_source_paths():
    return [PRE/name for name in ANCHORS["public_files_sha256"]] + [
        PRE/"development_manifest.jsonl",
        PRIVATE/"blind_manifest.jsonl",
        PRIVATE/"reserve_manifest.jsonl",
        SOURCE/"template.scs",
        SOURCE/"topology.json"]


def source_stat(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("Frozen source missing or symlinked: "+path.name)
    s=path.stat()
    return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns]


def validate_row(r, split, cfg_hash, groups):
    if r.get("topology") != "CTLE-RC" or r.get("config_sha256") != cfg_hash:
        raise ValueError("Candidate identity/config mismatch")
    g = groups.get(r.get("group"))
    if g is None or r.get("split") != split or set(r.get("parameters_si", {})) != set(FIELDS):
        raise ValueError("Candidate split/group/field mismatch")
    if r.get("uid") != "CTLE-RC|stage4c|" + r.get("candidate_id", ""):
        raise ValueError("Candidate UID mismatch")
    if split == "reserve_unscheduled":
        if r.get("batch_id") != "unscheduled_reserve" or r.get("reserve_for") not in ("blind", "development"):
            raise ValueError("Reserve identity mismatch")
        i = r.get("group_index")
        if not isinstance(i, int) or not 1 <= i <= 64 or r.get("reserve_order_within_split") != (i+1)//2 or (i%2 == 1) != (r["reserve_for"] == "development"):
            raise ValueError("Reserve order/split mismatch")
        if r.get("candidate_id") != "RC_4C_R_%s_%03d" % (r["group"], i):
            raise ValueError("Reserve UID mismatch")
    else:
        code = "D" if split == "development" else "B"
        if not re.fullmatch("RC_4C_" + code + r"_\d{6}", r["candidate_id"]):
            raise ValueError("Frozen UID format mismatch")
        number = int(r["candidate_id"][-6:])
        if number < 1 or number > (4500 if split == "development" else 500):
            raise ValueError("Frozen UID sequence mismatch")
        b = (number-1)//500+1
        if r.get("batch_id") != split + "_%03d" % b:
            raise ValueError("Frozen batch mismatch")
    for field in FIELDS:
        spec = g["parameter_bounds"][field]
        x = r["parameters_si"][field]
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
            raise ValueError("Nonfinite or nonnumeric SI parameter")
        lo, hi = spec["lower"], spec["upper"]
        if x < lo - max(1e-20, abs(lo)*1e-12) or x > hi + max(1e-20, abs(hi)*1e-12):
            raise ValueError("Parameter outside its frozen GROUP bounds: " + field)
        step = spec["quantization_step"]
        if step and not math.isclose((x-lo)/step, round((x-lo)/step), abs_tol=1e-7):
            raise ValueError("Geometry off frozen grid: " + field)
    return r


def frozen_inputs():
    """Validate whole-file and per-topology hashes before any simulation."""
    for name,expected in ANCHORS["public_files_sha256"].items():
        if sha(PRE/name)!=expected:
            raise ValueError("Pinned public preflight SHA-256 mismatch: "+name)
    cfg_hash = sha(PRE / "stage4c_preflight_config.json")
    published = read(PRE / "preflight_results.json")
    if published.get("status") != "STATIC_PASS_PENDING_RESEARCH_REVIEW" or read(PRE / "validation_report.json").get("offline_checks_status") != "PASS":
        raise ValueError("Frozen preflight did not pass")
    report = next(g for g in published["groups"] if g["topology"] == "CTLE-RC")
    tp = group_config()
    groups = {g["name"]: g for g in tp["groups"]}
    if list(groups) != list(NAMES):
        raise ValueError("Frozen group order mismatch")
    for g in SPEC["groups"]:
        actual = groups[g["name"]]
        if (actual["development_count"], actual["blind_count"]) != (g["development_count"], g["blind_count"]):
            raise ValueError("Frozen quota differs from executable config")
    paths = (PRE / "development_manifest.jsonl",
             PRIVATE / "blind_manifest.jsonl", PRIVATE / "reserve_manifest.jsonl")
    for p, expected in zip(paths, ("development", "blind", "reserve")):
        if published[expected+"_sha256"]!=ANCHORS["global_manifest_sha256"][expected] or sha(p)!=ANCHORS["global_manifest_sha256"][expected]:
            raise ValueError("Full frozen manifest SHA-256 mismatch: " + p.name)
    all_dev, all_blind, all_res = (jsonl(p) for p in paths)
    if (len(all_dev), len(all_blind), len(all_res)) != (18000, 2000, 1536):
        raise ValueError("Frozen global manifest count mismatch")
    dev = [r for r in all_dev if r.get("topology") == "CTLE-RC"]
    blind = [r for r in all_blind if r.get("topology") == "CTLE-RC"]
    reserve = [r for r in all_res if r.get("topology") == "CTLE-RC"]
    for rows, split, count, key, anchor in (
            (dev, "development", 4500, "development_manifest_sha256", "development"),
            (blind, "blind", 500, "blind_manifest_sha256", "blind"),
            (reserve, "reserve_unscheduled", 512, "reserve_sha256", "reserve")):
        if report[key]!=ANCHORS["ctle_rc_manifest_sha256"][anchor] or len(rows)!=count or hashlib.sha256(canonical(rows)).hexdigest()!=ANCHORS["ctle_rc_manifest_sha256"][anchor]:
            raise ValueError("Per-topology frozen manifest hash/count mismatch")
        for row in rows:
            validate_row(row, split, cfg_hash, groups)
    for rows, split in ((dev, "development"), (blind, "blind")):
        n = len(rows)
        ids = [r["candidate_id"] for r in rows]
        code = "D" if split == "development" else "B"
        if ids != ["RC_4C_%s_%06d" % (code,i) for i in range(1,n+1)]:
            raise ValueError("Manifest UID order mismatch")
        measured = Counter(r["group"] for r in rows)
        if measured != Counter({name: groups[name][split+"_count"] for name in NAMES}):
            raise ValueError("Frozen group quota mismatch")
        if Counter(r["batch_id"] for r in rows) != Counter({split+"_%03d"%b:500 for b in range(1, 10 if split=="development" else 2)}):
            raise ValueError("Frozen batch quotas mismatch")
    if len({r["uid"] for r in dev+blind+reserve}) != 5512:
        raise ValueError("Frozen UID collision")
    if Counter((r["group"],r["reserve_for"]) for r in reserve) != Counter({(g,s):32 for g in NAMES for s in ("development","blind")}):
        raise ValueError("Frozen reserve quota mismatch")
    for name in NAMES:
        for split in ("development", "blind"):
            order = sorted(r["reserve_order_within_split"] for r in reserve if (r["group"],r["reserve_for"]) == (name,split))
            if order != list(range(1,33)):
                raise ValueError("Frozen reserve order mismatch")
    if (report["template_sha256"]!=ANCHORS["stage4b_template_sha256"]
        or report["topology_sha256"]!=ANCHORS["stage4b_topology_sha256"]
        or sha(SOURCE/"template.scs")!=ANCHORS["stage4b_template_sha256"]
        or sha(SOURCE/"topology.json")!=ANCHORS["stage4b_topology_sha256"]):
        raise ValueError("Archived Stage 4B netlist/topology differs from preflight")
    mapping = read(PRE/"netlist_mapping_review.json")
    relevant = [x for x in mapping if x.get("template","").endswith("CTLE-RC/stage4b/template.scs")]
    if {x["field"] for x in relevant if x["field"] in FIELDS and x.get("declared") and x.get("used")} != set(FIELDS):
        raise ValueError("Frozen netlist binding review differs")
    return {"development":dev,"blind":blind,"reserve":reserve,
            "report":report,"config_hash":cfg_hash,"groups":groups}


def git_isolation():
    """Fail closed if the private directory could be added to Git."""
    root_result=subprocess.run(["git","rev-parse","--show-toplevel"],cwd=PROJECT,
                               capture_output=True,text=True,check=False)
    if root_result.returncode!=0:
        raise ValueError("Git checkout required for blind isolation check")
    gitroot=Path(root_result.stdout.strip()).resolve()
    private_rel=PRIVATE.resolve().relative_to(gitroot)
    tracked=subprocess.run(["git","ls-files","-z","--",str(private_rel)],
                           cwd=gitroot,capture_output=True,check=True)
    if tracked.stdout:
        raise ValueError("Git tracks private_blind files; remove from Git index before running")
    targets=[private_rel/"blind_manifest.jsonl",
             private_rel/"reserve_manifest.jsonl",
             private_rel/"private_seeds.json",
             private_rel/"CTLE-RC/stage4c/data/parameters.csv",
             private_rel/"CTLE-RC/stage4c/raw/sample/input.scs",
             private_rel/"CTLE-RC/_runtime/session.json"]
    for target in targets:
        result=subprocess.run(["git","check-ignore","-q","--",str(target)],cwd=gitroot,check=False)
        if result.returncode!=0:
            raise ValueError("Private path not ignored by Git: "+target.name)


def session_directory():
    return PRIVATE/"CTLE-RC/_runtime"


def session_payload(split,b):
    parent=os.getpid()
    return {"split":split,"batch":b,"owner":parent,
            "owner_identity":core.proc_identity(parent),
            "rows":STATE["rows"],
            "reserve":[r for r in STATE["reserve"] if r["reserve_for"]==split],
            "groups":STATE["groups"],
            "config_hash":STATE["frozen"]["config_hash"],
            "manifest_sha":STATE["manifest_sha"],
            "source_stats":[source_stat(p) for p in frozen_source_paths()],
            "driver_sha256":sha(Path(__file__)),
            "stage4b_sha256":sha(HERE/"ctle_rc_stage4b.py"),
            "ocn_sha256":sha(HERE/"ctle_rc_stage4c.ocn"),
            "driver_config_sha256":sha(CONFIG_FILE)}


def create_session(split,b):
    if PRIVATE.is_symlink() or not PRIVATE.is_dir():
        raise ValueError("Unsafe private_blind directory")
    os.chmod(PRIVATE,0o700)
    directory=session_directory()
    directory.mkdir(parents=True,exist_ok=True,mode=0o700)
    os.chmod(directory,0o700)
    secret=secrets.token_bytes(32)
    payload=session_payload(split,b)
    if not payload["owner_identity"]:
        raise ValueError("Cannot establish driver process identity")
    body=json.dumps(payload,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode("utf-8")
    signature=hmac.new(secret,body,hashlib.sha256).hexdigest().encode("ascii")
    path=directory/("session_%d_%s.cache"%(os.getpid(),uuid.uuid4().hex))
    descriptor=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(descriptor,"wb") as stream:
        stream.write(body+b"\n"+signature+b"\n")
        stream.flush();os.fsync(stream.fileno())
    return path,secret.hex()


def runtime_inputs(split):
    """Helper-only, authenticated snapshot; never reads four-topology JSONL."""
    raw_path=os.environ["CTLE_RC_4C_SESSION_FILE"]
    path=Path(raw_path)
    directory=session_directory().resolve()
    if (path.is_symlink() or not path.is_file() or path.parent.resolve()!=directory
        or path.stat().st_mode & 0o077 or path.stat().st_uid!=os.getuid()):
        raise ValueError("Unsafe runtime cache")
    try:key=bytes.fromhex(os.environ["CTLE_RC_4C_SESSION_KEY"])
    except ValueError as exc:raise ValueError("Invalid session key") from exc
    if len(key)!=32:raise ValueError("Invalid session key length")
    contents=path.read_bytes()
    body,sep,signature=contents.rstrip(b"\n").rpartition(b"\n")
    if not sep or not hmac.compare_digest(hmac.new(key,body,hashlib.sha256).hexdigest().encode("ascii"),signature):
        raise ValueError("Runtime cache HMAC mismatch")
    payload=json.loads(body)
    owner=int(os.environ["CTLE_RC_4C_OWNER"])
    if (payload["owner"]!=owner or payload["owner_identity"]!=os.environ["CTLE_RC_4C_OWNER_ID"]
        or core.proc_identity(owner)!=payload["owner_identity"]):
        raise ValueError("Driver process ended or identity changed")
    if (payload["split"]!=split or payload["batch"]!=int(os.environ["CTLE_RC_4C_BATCH"])
        or os.environ["CTLE_RC_4C_SPLIT"]!=split):
        raise ValueError("Runtime split/batch mismatch")
    for name,file in (("driver_sha256",Path(__file__)),
                      ("stage4b_sha256",HERE/"ctle_rc_stage4b.py"),
                      ("ocn_sha256",HERE/"ctle_rc_stage4c.ocn"),
                      ("driver_config_sha256",CONFIG_FILE)):
        if sha(file)!=payload[name]:
            raise ValueError("Runtime source changed: "+name)
    if [source_stat(p) for p in frozen_source_paths()]!=payload["source_stats"]:
        raise ValueError("Frozen source changed during run; resume performs full hash verification")
    if (payload["manifest_sha"]!=ANCHORS["ctle_rc_manifest_sha256"][split] or
        payload["config_hash"]!=ANCHORS["public_files_sha256"]["stage4c_preflight_config.json"]):
        raise ValueError("Runtime cache differs from pinned anchors")
    rows=payload["rows"];reserve=payload["reserve"]
    if len(rows)!=(500 if split=="blind" else 4500) or len(reserve)!=256:
        raise ValueError("Runtime snapshot count mismatch")
    if len({r["uid"] for r in rows+reserve})!=len(rows)+256:
        raise ValueError("Runtime snapshot UID collision")
    return {split:rows,"reserve":reserve,"groups":payload["groups"],
            "config_hash":payload["config_hash"],
            "report":{split+"_manifest_sha256":payload["manifest_sha"]}}


def select(split):
    core.BATCH = BLIND if split == "blind" else DEV
    return core.BATCH


def batch_id(split,b):
    return split+"_%03d"%b


def batches(split):
    return range(1,2 if split=="blind" else 10)


def slot(b,i):
    if b not in batches(STATE["split"]) or not 1 <= i <= 500:
        raise ValueError("Invalid batch/slot")
    return (b-1)*500+i


def work(uid):
    return core.BATCH/"_work_tmp"/uid


def slot_state(b,i):
    return core.BATCH/"_state"/batch_id(STATE["split"],b)/("%03d"%i+".json")


def active(b,i):
    path = slot_state(b,i)
    return read(path) if path.exists() else None


def point(r):
    return dict(r["parameters_si"], sample_id=r["candidate_id"])


def sample_row(r):
    """Stage 4B field order plus frozen provenance; no private seed exported."""
    p=point(r); split=STATE["split"]
    public_seed=split=="development" and r["split"]=="development"
    return dict(sample_id=p["sample_id"],topology="CTLE-RC",stage="stage4c",
                batch_id=r["batch_id"] if r["split"]!= "reserve_unscheduled" else STATE["batch"],
                sampling_group=r["group"],random_seed=r.get("random_stream_id","") if public_seed else "",
                group_seed=r.get("random_stream_id","") if public_seed else "",
                sampling_method="frozen_independent_group_lhs",sampling_config_version="v01",
                include_in_formal_stage4=True,batch_assignment_seed="",group_row=r["group_index"],
                lhs_strata=r["lhs_strata"] if public_seed else {},
                outside_global_bounds=";".join(f for f in FIELDS if
                    p[f]<STATE["groups"]["global_lhs"]["parameter_bounds"][f]["lower"] or
                    p[f]>STATE["groups"]["global_lhs"]["parameter_bounds"][f]["upper"]),
                exploratory_group=r["group"] in ("low_rlf","high_clf"),
                **{k:p[k] for k in FIELDS})


def topology_and_template():
    topo = json.loads(json.dumps(SPEC["topology"]))
    source = SOURCE/"template.scs"
    # Core verifies the actual MOS and the series RLF/CLF topology.
    lines, symbols, includes = core.prepare_netlist(source,topo)
    return topo,lines,symbols,includes


def create_attempt(r,original_uid,number):
    p=point(r); dest=work(p["sample_id"])
    if dest.is_symlink():raise ValueError("Unsafe attempt directory")
    dest.mkdir(parents=True,exist_ok=True)
    identity={"uid":r["uid"],"frozen_uid":original_uid,
              "split":STATE["split"],"group":r["group"],"attempt_number":number}
    if (dest/"parameters.json").exists() and read(dest/"parameters.json")!=p:
        raise ValueError("Existing attempt parameters changed")
    if (dest/"identity.json").exists() and read(dest/"identity.json")!=identity:
        raise ValueError("Existing attempt identity changed")
    if not (dest/"parameters.json").exists():put(dest/"parameters.json",p)
    if not (dest/"identity.json").exists():put(dest/"identity.json",identity)
    deck=core.render(STATE["lines"],STATE["symbols"],p,STATE["topology"])
    if (dest/"input.scs").exists() and (dest/"input.scs").read_text(encoding="utf-8")!=deck:
        raise ValueError("Existing attempt deck changed")
    if not (dest/"input.scs").exists():(dest/"input.scs").write_text(deck,encoding="utf-8")
    core.verify_deck(dest/"input.scs",p,STATE["topology"])
    return dest


def ensure_state(b,i):
    position=slot(b,i); original=STATE["rows"][position-1]
    path=slot_state(b,i)
    if path.exists():
        item=read(path)
        if item["frozen_uid"] != original["uid"] or item["group"]!=original["group"]:
            raise ValueError("Changed slot identity")
        return item
    item={"frozen_uid":original["uid"],"group":original["group"],
          "attempt_ids":[original["uid"]],"accepted_uid":None,"batch":batch_id(STATE["split"],b)}
    put(path,item)
    return item


def candidate_by_uid(uid):
    return STATE["by_uid"][uid]


def current(b,i):
    item=ensure_state(b,i)
    return candidate_by_uid(item["attempt_ids"][-1]), item


def assign_reserve(b,i,item):
    group=item["group"]; consumed=set()
    for path in (core.BATCH/"_state").glob("*/*.json"):
        if path == slot_state(b,i):
            continue
        other=read(path)
        consumed.update(other["attempt_ids"][1:])
    consumed.update(item["attempt_ids"])
    candidates=sorted((r for r in STATE["reserve"] if r["group"]==group and
                       r["reserve_for"]==STATE["split"]),
                      key=lambda r:r["reserve_order_within_split"])
    nxt=next((r for r in candidates if r["uid"] not in consumed),None)
    if nxt is None:
        raise ValueError("Frozen reserve exhausted for group "+group)
    item["attempt_ids"].append(nxt["uid"])
    put(slot_state(b,i),item)
    return nxt


def init_output():
    if core.BATCH.exists() or core.BATCH.is_symlink():
        raise ValueError("Output already exists; inspect/resume existing run")
    for program in ("spectre","ocean"):
        if not shutil.which(program):
            raise ValueError("Cadence executable unavailable: "+program)
    topo,lines,symbols,includes=topology_and_template()
    root=core.BATCH
    root.parent.mkdir(parents=True,exist_ok=True)
    if STATE["split"]=="blind":
        PRIVATE.mkdir(parents=True,exist_ok=True)
        os.chmod(PRIVATE,0o700)
    stage=Path(tempfile.mkdtemp(prefix=".stage4c_init_",dir=str(root.parent)))
    try:
        for name in ("_work_tmp","_state","_checkpoints","diagnostics","raw"):
            (stage/name).mkdir()
        shutil.copyfile(SOURCE/"template.scs",stage/"template.scs")
        topo["template_sha256"]=sha(stage/"template.scs")
        topo["source_netlist"]=str(SOURCE/"template.scs")
        topo["parameter_symbols"]=symbols
        topo["sampling_mode"]="stage4c_frozen_preflight_v01"
        topo["frozen_preflight_config_sha256"]=STATE["frozen"]["config_hash"]
        version=subprocess.run(["spectre","-W"],capture_output=True,text=True,env=core.cadence_env(),timeout=CFG["timeout_s"])
        config=json.loads(json.dumps(CFG))
        config["provenance"]={"spectre_version":version.stdout.strip() if version.returncode==0 else None,
            "extraction_backend":"OCEAN","resolved_model_files":includes,"effective_options":None}
        core.save_json(stage/"config.json",config)
        topo["config_sha256"]=sha(stage/"config.json")
        mapping={"nodes":dict(zip(("vdd_v","vin_p_v","vin_n_v","vout_p_v","vout_n_v","vsource1_v","vsource2_v"),
             (topo["nodes"][key] for key in ("vdd","in_p","in_n","out_p","out_n","source1","source2")))),
             "sources":dict(zip(("i_vdd_a","i_bias1_a","i_bias2_a"),(topo["sources"][key] for key in ("supply","bias1","bias2")))),
             "devices":{d["name"]:d["name"] for d in topo["devices"]},
             "ports":[topo["ports"][k] for k in ("in_p","in_n","out_p","out_n")]}
        for node in topo["dc_all_nodes"]: mapping["nodes"]["node."+node]=node
        for d in topo["devices"]:
            for t in ("d","g","s","b"):
                node=d[t]
                if node!=topo["nodes"]["ground"]:mapping["nodes"][d["name"]+".ext_"+t]=node
        def pairs(items):
            return "list("+" ".join("list(%s %s)"%(json.dumps(k),json.dumps(v)) for k,v in items.items())+")"
        (stage/"mapping.il").write_text(
            "ctleSweepCount=%d\nctleSweepMode=\"stage4c_frozen_preflight_v01\"\n"%len(STATE["rows"])+
            "ctleNodes="+pairs(mapping["nodes"])+"\nctleSources="+pairs(mapping["sources"])+
            "\nctleDevices="+pairs(mapping["devices"])+"\nctlePorts=list("+
            " ".join(json.dumps(v) for v in mapping["ports"])+")\n",encoding="utf-8")
        topo["mapping_sha256"]=sha(stage/"mapping.il")
        plan={"mode":"stage4c_frozen_preflight_v01","split":STATE["split"],
              "count":len(STATE["rows"]),"batch_size":500,"batch_count":len(batches(STATE["split"])),
              "field_order":FIELDS,"groups":[{"name":g,"quota":STATE["groups"][g][STATE["split"]+"_count"]} for g in NAMES],
              "frozen_config_sha256":STATE["frozen"]["config_hash"],
              "frozen_manifest_sha256":STATE["manifest_sha"],
              "frozen_uids":[r["uid"] for r in STATE["rows"]]}
        core.save_json(stage/"sampling_plan.json",plan)
        topo["sampling_plan_sha256"]=sha(stage/"sampling_plan.json")
        core.save_json(stage/"topology.json",topo)
        for file in stage.iterdir():
            if file.is_file():core.sync_file(file)
        core.sync_dir(stage)
        stage.rename(root); core.sync_dir(root.parent)
    except Exception:
        # Keep uncertain staging data for manual inspection.
        raise


def checked_output():
    root=core.BATCH
    if root.is_symlink() or not root.is_dir():
        raise ValueError("No safe Stage 4C output")
    topo=read(root/"topology.json"); plan=read(root/"sampling_plan.json")
    for file,key in (("config.json","config_sha256"),("template.scs","template_sha256"),
                     ("mapping.il","mapping_sha256"),("sampling_plan.json","sampling_plan_sha256")):
        if sha(root/file)!=topo[key]:
            raise ValueError("Frozen output metadata changed: "+file)
    if plan["split"]!=STATE["split"] or plan["frozen_uids"]!=[r["uid"] for r in STATE["rows"]] or plan["frozen_manifest_sha256"]!=STATE["manifest_sha"]:
        raise ValueError("Output plan differs from frozen manifest")
    cfg=read(root/"config.json")
    if {k:v for k,v in cfg.items() if k!="provenance"} != {k:v for k,v in CFG.items() if k!="provenance"}:
        raise ValueError("Stage 4C configuration changed")
    return topo


def prepare(b):
    checked_output()
    if checkpoint(b).exists() or (core.BATCH/"data").exists():
        raise ValueError("Batch committed")
    if b>1 and not checkpoint(b-1).exists():
        raise ValueError("Previous batch missing")
    for item in read(core.BATCH/"config.json")["provenance"]["resolved_model_files"]:
        if sha(Path(item["path"]))!=item["sha256"]: raise ValueError("Model file changed")
    print(str(core.BATCH),flush=True)
    return 0


def checkpoint(b):
    return core.BATCH/"_checkpoints"/batch_id(STATE["split"],b)


def next_attempt(b,i):
    r,item=current(b,i)
    if item["accepted_uid"]: return 3
    path=work(r["candidate_id"])
    if not path.exists() or not all((path/name).exists() for name in ("parameters.json","identity.json","input.scs")):
        if path.exists() and any((path/name).exists() for name in
           ("simulation_started.json","execution.json","spectre_process.json","psf")):
            raise ValueError("Incomplete attempt deck has simulation evidence; manual inspection required")
        STATE["topology"]=checked_output()
        STATE["lines"],STATE["symbols"],_=core.prepare_netlist(SOURCE/"template.scs",STATE["topology"])
        create_attempt(r,item["frozen_uid"],len(item["attempt_ids"]))
    if read(path/"identity.json")["uid"]!=r["uid"] or read(path/"parameters.json")!=point(r):
        raise ValueError("Attempt/identity mismatch")
    core.verify_deck(path/"input.scs",point(r),STATE["topology"])
    if (path/"extraction_status.json").exists():
        core.verify_extraction(path);return 2
    core.recover_execution(path)
    if not (path/"execution.json").exists():
        simulate_one(path)
    if not (path/"psf").is_dir():
        mark_extract(path,"skipped");return 2
    for name in ("ac.tsv","dc.tsv","extraction.log"):
        if (path/name).exists():
            saved=path/("interrupted_extraction_"+uuid.uuid4().hex);saved.mkdir(exist_ok=True)
            for src in (path/n for n in ("ac.tsv","dc.tsv","extraction.log") if (path/n).exists()):
                src.rename(saved/src.name)
            break
    return 0


def simulate_one(path):
    import signal
    core.mark_process(path/"helper_process.json",os.getpid())
    began=time.monotonic()
    put(path/"simulation_started.json",{"started_unix_s":time.time()})
    with (path/"console.log").open("x",encoding="utf-8") as log:
        try:
            proc=subprocess.Popen(["spectre","input.scs","-format","psfbin","-raw","psf","+log","spectre.log"],
                                  cwd=path,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=core.cadence_env())
        except OSError as exc:
            log.write(str(exc)+"\n")
            core.finish_execution(path,"sim_error",time.monotonic()-began,None);return
        core.mark_process(path/"spectre_process.json",proc.pid)
        try:
            code=proc.wait(timeout=CFG["timeout_s"]);status="completed" if code==0 else "sim_error"
        except subprocess.TimeoutExpired:
            # Only the child process group launched by this helper is targeted.
            try: os.killpg(proc.pid,signal.SIGKILL)
            except ProcessLookupError: pass
            code=proc.wait();status="timeout"
        core.finish_execution(path,status,time.monotonic()-began,code)


def mark_extract(path,status):
    if (path/"extraction_status.json").exists():
        raise ValueError("Extraction already recorded")
    if status not in ("returned","error","skipped"):
        raise ValueError("Invalid extraction status")
    names=[n for n in ("ac.tsv","dc.tsv","extraction.log") if (path/n).is_file()]
    put(path/"extraction_status.json",{"status":status,"file_hashes":core.hashes(path,names)})


def extraction(b,i,status):
    r,item=current(b,i)
    if item["accepted_uid"]:raise ValueError("Slot already accepted")
    mark_extract(work(r["candidate_id"]),status)


def classify(path):
    point_,mos,circuit,v,response=core.collect(path,STATE["topology"])
    core.apply_numeric(v)
    extraction=core.verify_extraction(path)
    elog=(path/"extraction.log").read_text(errors="replace") if (path/"extraction.log").exists() else ""
    technical=not (read(path/"execution.json")["status"]=="completed" and
                   extraction=="returned" and not re.search(core.FATAL,elog) and
                   v["run_status"]=="completed" and v["dc_success"]=="pass" and
                   v["ac_data_pass"]=="pass" and v["op_data_pass"]=="pass" and
                   "MODEL_RANGE" not in v["failure_reason"].split(";"))
    return (point_,mos,circuit,v,response),technical


def decide(b,i):
    r,item=current(b,i)
    if item["accepted_uid"]:return 0
    path=work(r["candidate_id"])
    if not (path/"execution.json").exists() or not (path/"extraction_status.json").exists():
        raise ValueError("Attempt has no terminal extraction record")
    result,failed=classify(path)
    if failed:
        # Durable replacement assignment, exactly once; keep the failed attempt.
        nxt=assign_reserve(b,i,item)
        return 2
    item["accepted_uid"]=r["uid"]
    put(slot_state(b,i),item)
    return 0


def manifest_entry(original,actual,item,v,path,failed):
    row=sample_row(actual); uid=actual["uid"]
    execution=read(path/"execution.json")
    row.update(run_status=v["run_status"],spectre_status=execution["status"],
               ac_data_pass=v["ac_data_pass"],op_data_pass=v["op_data_pass"],
               numeric_op_pass=v["numeric_op_pass"],diagnostics_retained="false",diagnostics_path="",
               extraction_status="pass",completed="true",parameter_mapping_pass="pass",
               input_sha256=sha(path/"input.scs"),
               **{k:v[k] for k in ("dc_operating_valid","region_pass","saturation_pass","voltage_pass","body_junction_pass")})
    row.update(frozen_uid=original["uid"],actual_uid=uid,
               replacement_for_uid=original["uid"] if uid!=original["uid"] else "",
               attempt_number=len(item["attempt_ids"]),split=STATE["split"],
               frozen_config_sha256=STATE["frozen"]["config_hash"],
               frozen_manifest_sha256=STATE["manifest_sha"],technical_failure_count=failed)
    row["batch_id"]=item["batch"]
    row["lhs_strata"]=json.dumps(row["lhs_strata"],separators=(",",":")) if STATE["split"]=="development" else ""
    row["include_in_formal_stage4"]="true"
    row["exploratory_group"]=str(row["exploratory_group"]).lower()
    return row


def dataset_headers(topo):
    return core.headers(topo)


def data_verify(data,summary,records):
    if data.is_symlink() or core.hashes(data,core.DATA)!=summary["data_sha256"]:
        raise ValueError("Dataset hashes differ")
    with np.load(data/"ac_response.npz",allow_pickle=False) as z:
        ids=[r["actual"]["candidate_id"] for r in records]
        if z["sample_ids"].tolist()!=ids or z["H_real"].shape!=(len(ids),1201) or z["H_imag"].shape!=(len(ids),1201):
            raise ValueError("Stage 4B NPZ format mismatch")
        if not np.isfinite(z["H_real"]).all() or not np.isfinite(z["H_imag"]).all():
            raise ValueError("Nonfinite AC response")
        metrics=core.read_csv(data/"response_metrics.csv")
        for j,sid in enumerate(ids):
            recomputed=core.serialize(core.response_metrics(sid,z["H_real"][j]+1j*z["H_imag"][j]))
            for k,v in recomputed.items():
                if metrics[j][k]==v:continue
                try:
                    if math.isclose(float(metrics[j][k]),float(v),rel_tol=1e-12,abs_tol=1e-12):continue
                except ValueError:pass
                raise ValueError("Response metric differs from saved AC: "+k)
    if not np.array_equal(np.load(data/"frequency.npy",allow_pickle=False),core.GRID):
        raise ValueError("Stage 4B frequency grid mismatch")
    expected=[r["actual"]["candidate_id"] for r in records]
    if len(expected)!=len(set(expected)):
        raise ValueError("Duplicate accepted sample UID")
    for name,h in dataset_headers(STATE["topology"]).items():
        with (data/(name+".csv")).open(newline="",encoding="utf-8") as fd:
            reader=csv.DictReader(fd);rows=list(reader)
            if reader.fieldnames!=h:raise ValueError("Stage 4B CSV header mismatch: "+name)
        if name=="mos_op":
            if [(r["sample_id"],r["device_name"]) for r in rows]!=[
                (sid,d["name"]) for sid in expected for d in STATE["topology"]["devices"]]:
                raise ValueError("MOS ID/device order mismatch")
        elif [r["sample_id"] for r in rows]!=expected:
            raise ValueError("Sample order mismatch: "+name)
    parameters=core.read_csv(data/"parameters.csv")
    manifests=core.read_csv(data/"sampling_manifest.csv")
    validations=core.read_csv(data/"validation.csv")
    for i,r in enumerate(records):
        m=manifests[i]
        if m["frozen_uid"]!=r["original"]["uid"] or m["actual_uid"]!=r["actual"]["uid"]:
            raise ValueError("Replacement identity mismatch")
        if m["split"]!=STATE["split"] or m["sampling_group"]!=r["original"]["group"]:
            raise ValueError("Split/group isolation mismatch")
        if m["frozen_config_sha256"]!=STATE["frozen"]["config_hash"] or m["frozen_manifest_sha256"]!=STATE["manifest_sha"]:
            raise ValueError("Frozen provenance mismatch")
        for field in FIELDS:
            value=r["actual"]["parameters_si"][field]
            if float(parameters[i][field])!=value or float(m[field])!=value:
                raise ValueError("Parameters differ from frozen candidate: "+field)
        expected_op=core.apply_numeric(dict(validations[i]))["numeric_op_pass"]
        if m["numeric_op_pass"]!=expected_op or m["ac_data_pass"]!="pass":
            raise ValueError("AC/numeric OP classification mismatch")


def batch_records(b):
    result=[]
    for i in range(1,501):
        original=STATE["rows"][slot(b,i)-1]
        item=active(b,i)
        if not item or not item["accepted_uid"] or item["accepted_uid"]!=item["attempt_ids"][-1]:
            raise ValueError("Batch slot unfinished")
        actual=candidate_by_uid(item["accepted_uid"])
        result.append({"original":original,"actual":actual,"item":item})
    return result


def finish(b):
    cp=checkpoint(b)
    if cp.exists():verify_checkpoint(b);return
    records=batch_records(b)
    tables={k:[] for k in dataset_headers(STATE["topology"])}
    ac=[];ids=[]; attempts=[]
    for i,record in enumerate(records,1):
        original,actual,item=record["original"],record["actual"],record["item"]
        for seq,uid in enumerate(item["attempt_ids"],1):
            ar=candidate_by_uid(uid); path=work(ar["candidate_id"])
            result,failed=classify(path)
            attempts.append(dict(batch_id=item["batch"],slot=i,frozen_uid=original["uid"],
                actual_uid=uid,group=original["group"],attempt_number=seq,
                technical_failure=str(bool(failed)).lower(),
                reason=result[3]["failure_reason"],run_status=result[3]["run_status"],
                ac_data_pass=result[3]["ac_data_pass"],numeric_op_pass=result[3]["numeric_op_pass"],
                input_sha256=sha(path/"input.scs")))
            if uid==item["accepted_uid"] and failed:raise ValueError("Accepted attempt became technical failure")
            if uid!=item["accepted_uid"] and not failed:raise ValueError("Replacement predecessor was valid")
        path=work(actual["candidate_id"])
        p,mos,circuit,v,response=classify(path)[0]
        row=manifest_entry(original,actual,item,v,path,len(item["attempt_ids"])-1)
        for key,part in (("parameters",[p]),("mos_op",mos),("circuit_op",[circuit]),
                         ("validation",[v]),("response_metrics",[core.response_metrics(p["sample_id"],response)]),
                         ("sampling_manifest",[row])):
            tables[key].extend(part)
        ids.append(p["sample_id"]);ac.append(response)
    parent=cp.parent
    parent.mkdir(parents=True,exist_ok=True)
    staging=Path(tempfile.mkdtemp(prefix=".pending_",dir=str(parent)))
    core.write_dataset(staging/"data",tables,ids,np.asarray(ac,dtype=np.complex128),STATE["topology"])
    summary={"stage":"stage4c","topology":"CTLE-RC","split":STATE["split"],"batch_id":batch_id(STATE["split"],b),
             "planned_count":500,"attempted_count":len(attempts),"technical_failure_count":len(attempts)-500,
             "technical_failure_budget":SPEC["technical_failure_budget"],
             "ac_valid_count":500,"numeric_op_pass_count":sum(x["numeric_op_pass"]=="pass" for x in tables["validation"]),
             "sampling_group_counts":dict(Counter(r["original"]["group"] for r in records)),
             "frozen_manifest_sha256":STATE["manifest_sha"],"data_sha256":core.hashes(staging/"data",core.DATA),
             "metadata_sha256":core.hashes(core.BATCH,core.META),"cleanup_status":"pending"}
    core.save_json(staging/"summary.json",summary)
    with (staging/"attempts.csv").open("w",newline="",encoding="utf-8") as fd:
        w=csv.DictWriter(fd,fieldnames=list(attempts[0]),lineterminator="\n");w.writeheader();w.writerows(attempts)
    summary["attempts_sha256"]=sha(staging/"attempts.csv")
    summary["state_sha256"]=state_hash(b)
    core.save_json(staging/"summary.json",summary)
    data_verify(staging/"data",summary,records)
    for p in staging.rglob("*"):
        if p.is_file():core.sync_file(p)
    core.sync_dir(staging)
    staging.rename(cp);core.sync_dir(parent)
    verify_checkpoint(b)


def verify_checkpoint(b):
    cp=checkpoint(b)
    if cp.is_symlink() or not cp.is_dir():raise ValueError("Missing checkpoint")
    s=read(cp/"summary.json")
    if s["split"]!=STATE["split"] or s["batch_id"]!=batch_id(STATE["split"],b) or s["metadata_sha256"]!=core.hashes(core.BATCH,core.META):
        raise ValueError("Checkpoint metadata mismatch")
    data_verify(cp/"data",s,batch_records(b))
    attempts=core.read_csv(cp/"attempts.csv")
    if sha(cp/"attempts.csv")!=s["attempts_sha256"] or state_hash(b)!=s["state_sha256"]:
        raise ValueError("Checkpoint attempt/state checksum changed")
    if len(attempts)!=s["attempted_count"] or sum(r["technical_failure"]=="true" for r in attempts)!=s["technical_failure_count"]:
        raise ValueError("Attempt ledger mismatch")
    if s["sampling_group_counts"]!=dict(Counter(r["original"]["group"] for r in batch_records(b))):
        raise ValueError("Batch group counts mismatch")
    if s["technical_failure_budget"]!=SPEC["technical_failure_budget"]:
        raise ValueError("Technical failure budget definition changed")
    if s["cleanup_status"]=="complete":
        ids={candidate_by_uid(uid)["candidate_id"] for record in batch_records(b)
             for uid in record["item"]["attempt_ids"][:-1]}
        if ids!=set(s.get("diagnostics_sha256",{})):
            raise ValueError("Technical failure archive list mismatch")
        for sid,hashes in s["diagnostics_sha256"].items():
            if core.directory_hashes(core.BATCH/"diagnostics"/sid)!=hashes:
                raise ValueError("Technical failure archive changed")
        ids={record["actual"]["candidate_id"] for record in batch_records(b)}
        if ids!=set(s.get("raw_sha256",{})):
            raise ValueError("Accepted raw archive list mismatch")
        for sid,hashes in s["raw_sha256"].items():
            if core.directory_hashes(core.BATCH/"raw"/sid)!=hashes:
                raise ValueError("Accepted raw archive changed")
    return s


def state_hash(b):
    return hashlib.sha256(canonical([active(b,i) for i in range(1,501)])).hexdigest()


def reserve_remaining():
    used=Counter()
    for path in (core.BATCH/"_state").glob("*/*.json"):
        state=read(path)
        used[state["group"]]+=len(state["attempt_ids"])-1
    return {name:SPEC["technical_failure_budget"]["reserve_per_group_per_split"]-used[name]
            for name in NAMES}


def quiescent():
    if core.active_marker(core.BATCH/"_work_tmp"/"ocean_process.json"):
        raise ValueError("OCEAN still active")
    for p in (core.BATCH/"_work_tmp").glob("*/helper_process.json"):
        if core.active_marker(p):raise ValueError("Helper still active")
    for p in (core.BATCH/"_work_tmp").glob("*/spectre_process.json"):
        if core.active_marker(p):raise ValueError("Spectre still active")


def cleanup_batch(b):
    s=verify_checkpoint(b);quiescent()
    if s["cleanup_status"]=="complete":return
    archived={}
    raw={}
    (core.BATCH/"raw").mkdir(exist_ok=True)
    for record in batch_records(b):
        for old_uid in record["item"]["attempt_ids"][:-1]:
            r=candidate_by_uid(old_uid); src=work(r["candidate_id"])
            dst=core.BATCH/"diagnostics"/r["candidate_id"]
            if src.exists() and not dst.exists():
                src.rename(dst)
            elif src.exists() and dst.exists():raise ValueError("Diagnostic collision")
            archived[r["candidate_id"]]=core.directory_hashes(dst)
        final=work(record["actual"]["candidate_id"])
        dst=core.BATCH/"raw"/record["actual"]["candidate_id"]
        if final.exists() and not dst.exists():
            final.rename(dst)
        elif final.exists() and dst.exists():raise ValueError("Raw archive collision")
        raw[record["actual"]["candidate_id"]]=core.directory_hashes(dst)
    s["diagnostics_sha256"]=archived
    s["raw_sha256"]=raw
    s["cleanup_status"]="complete"
    put(checkpoint(b)/"summary.json",s)


def verify_final():
    summary=read(core.BATCH/"summary.json")
    if summary["split"]!=STATE["split"] or summary["frozen_manifest_sha256"]!=STATE["manifest_sha"]:
        raise ValueError("Final identity mismatch")
    if core.hashes(core.BATCH/"data",core.DATA)!=summary["data_sha256"]:
        raise ValueError("Final data checksum mismatch")
    if core.hashes(core.BATCH,core.META)!=summary["metadata_sha256"]:
        raise ValueError("Final metadata mismatch")
    if [verify_checkpoint(b)["batch_id"] for b in batches(STATE["split"])]!=summary["batches"]:
        raise ValueError("Final batch summaries mismatch")
    records=[r for b in batches(STATE["split"]) for r in batch_records(b)]
    if len(records)!=len(STATE["rows"]):
        raise ValueError("Final sample count mismatch")
    if summary["sampling_group_counts"]!=dict(Counter(r["original"]["group"] for r in records)):
        raise ValueError("Final group quotas mismatch")
    if summary["technical_failure_budget"]!=SPEC["technical_failure_budget"] or summary["reserve_remaining_by_group"]!=reserve_remaining():
        raise ValueError("Technical failure budget/reserve tally mismatch")
    if len(records)==(500 if STATE["split"]=="blind" else 4500) and summary["sampling_group_counts"]!={
            name:STATE["groups"][name][STATE["split"]+"_count"] for name in NAMES}:
        raise ValueError("Frozen final group quotas mismatch")
    data_verify(core.BATCH/"data",summary,records)
    return summary


def merge():
    quiescent()
    if (core.BATCH/"summary.json").exists():return verify_final()
    summaries=[verify_checkpoint(b) for b in batches(STATE["split"])]
    if any(s["cleanup_status"]!="complete" for s in summaries):
        raise ValueError("Batch cleanup not complete")
    pending=core.BATCH/"_checkpoints"/"final_pending"
    if pending.exists():
        s=read(pending/"summary.json")
        if (core.BATCH/"data").exists():
            if core.hashes(core.BATCH/"data",core.DATA)!=s["data_sha256"]:
                raise ValueError("Final data conflict")
        else:
            if core.hashes(pending/"data",core.DATA)!=s["data_sha256"]:
                raise ValueError("Pending data conflict")
            (pending/"data").rename(core.BATCH/"data")
        put(core.BATCH/"summary.json",s)
        return verify_final()
    if (core.BATCH/"data").exists():raise ValueError("Unverified final data exists")
    tables={k:[] for k in dataset_headers(STATE["topology"])}
    ids=[];real=[];imag=[]
    for b in batches(STATE["split"]):
        d=checkpoint(b)/"data"
        for key in tables:tables[key].extend(core.read_csv(d/(key+".csv")))
        with np.load(d/"ac_response.npz",allow_pickle=False) as z:
            ids.extend(z["sample_ids"].tolist());real.append(z["H_real"]);imag.append(z["H_imag"])
    staging=Path(tempfile.mkdtemp(prefix=".final_pending_",dir=str(pending.parent)))
    arr=np.empty((len(ids),1201),dtype=np.complex128)
    arr.real=np.concatenate(real);arr.imag=np.concatenate(imag)
    core.write_dataset(staging/"data",tables,ids,arr,STATE["topology"])
    total=len(STATE["rows"])
    s={"stage":"stage4c","topology":"CTLE-RC","split":STATE["split"],
       "planned_count":total,"attempted_count":sum(x["attempted_count"] for x in summaries),
       "technical_failure_count":sum(x["technical_failure_count"] for x in summaries),
       "technical_failure_budget":SPEC["technical_failure_budget"],
       "reserve_remaining_by_group":reserve_remaining(),
       "ac_valid_count":total,"numeric_op_pass_count":sum(x["numeric_op_pass_count"] for x in summaries),
       "sampling_group_counts":dict(Counter(r["group"] for r in STATE["rows"])),
       "batches":[batch_id(STATE["split"],b) for b in batches(STATE["split"])],
       "frozen_manifest_sha256":STATE["manifest_sha"],"data_sha256":core.hashes(staging/"data",core.DATA),
       "metadata_sha256":core.hashes(core.BATCH,core.META),"cleanup_status":"pending"}
    core.save_json(staging/"summary.json",s)
    data_verify(staging/"data",s,[r for b in batches(STATE["split"]) for r in batch_records(b)])
    staging.rename(pending)
    return merge()


def finalize():
    checked_output();quiescent()
    missing=[batch_id(STATE["split"],b) for b in batches(STATE["split"]) if not checkpoint(b).exists()]
    if missing:raise ValueError("Cannot finalize; missing checkpoints: "+", ".join(missing))
    for b in batches(STATE["split"]):cleanup_batch(b)
    merge()


def cleanup():
    checked_output();quiescent()
    if not (core.BATCH/"summary.json").exists():finalize()
    s=verify_final()
    if s["cleanup_status"]=="complete":return
    for p in (core.BATCH/"_work_tmp",):
        if p.exists():core.remove_work_with_retry(p)
    s["cleanup_status"]="complete"
    put(core.BATCH/"summary.json",s)


def run(fd):
    if not core.BATCH.exists():init_output()
    STATE["topology"]=checked_output()
    quiescent()
    if (core.BATCH/"summary.json").exists():
        verify_final();cleanup();return
    for b in batches(STATE["split"]):
        STATE["batch"]=batch_id(STATE["split"],b)
        if checkpoint(b).exists():
            verify_checkpoint(b);cleanup_batch(b);continue
        session_file,session_key=create_session(STATE["split"],b)
        env=core.cadence_env()
        env.update(CTLE_RC_4C_BATCH=str(b),CTLE_RC_4C_SPLIT=STATE["split"],
                   CTLE_RC_4C_OWNER=str(os.getpid()),CTLE_RC_4C_OWNER_ID=core.proc_identity(os.getpid()),
                   CTLE_RC_4C_TOPOLOGY_SHA=sha(core.BATCH/"topology.json"),
                   CTLE_RC_4C_SESSION_FILE=str(session_file),
                   CTLE_RC_4C_SESSION_KEY=session_key)
        log=core.BATCH/("_ocean_"+batch_id(STATE["split"],b)+".log")
        proc=None
        try:
            with log.open("a",encoding="utf-8") as stream:
                proc=subprocess.Popen(["ocean","-nograph","-restore",str(HERE/"ctle_rc_stage4c.ocn")],
                                      cwd=PROJECT,env=env,stdout=stream,stderr=subprocess.STDOUT,
                                      pass_fds=(fd,),start_new_session=True)
                core.mark_process(core.BATCH/"_work_tmp"/"ocean_process.json",proc.pid)
                code=proc.wait()
        finally:
            if proc is None or proc.poll() is not None:
                session_file.unlink(missing_ok=True)
        if code!=0:raise ValueError("OCEAN failed in "+batch_id(STATE["split"],b)+"; raw work retained")
        verify_checkpoint(b)
        cleanup_batch(b)
        print(batch_id(STATE["split"],b)+" verified",flush=True)
    finalize();cleanup()


def internal(argv):
    owner=int(os.environ["CTLE_RC_4C_OWNER"])
    if core.proc_identity(owner)!=os.environ["CTLE_RC_4C_OWNER_ID"]:
        raise ValueError("No active driver owner")
    b=int(os.environ["CTLE_RC_4C_BATCH"])
    STATE["batch"]=batch_id(STATE["split"],b)
    STATE["topology"]=checked_output()
    if sha(core.BATCH/"topology.json")!=os.environ["CTLE_RC_4C_TOPOLOGY_SHA"]:
        raise ValueError("Topology changed during Ocean execution")
    if argv==["prepare"]:return prepare(b)
    if argv==["finish"]:finish(b);return 0
    if len(argv)>=2:
        i=int(argv[1]);slot(b,i)
        if argv[0]=="next" and len(argv)==2:return next_attempt(b,i)
        if argv[0]=="decide" and len(argv)==2:return decide(b,i)
        if argv[0]=="record-extraction" and len(argv)==3:
            extraction(b,i,argv[2]);return 0
        if argv[0]=="directory" and len(argv)==2:
            r,item=current(b,i)
            print(str(work(r["candidate_id"])),flush=True);return 0
    raise ValueError("Invalid internal command")


STATE={}
def main(argv=None):
    argv=list(sys.argv[1:] if argv is None else argv)
    # Blind evaluation requires an explicit --blind command.
    dev_only="--development-only" in argv
    if dev_only:argv.remove("--development-only")
    internal_command=argv and argv[0] in ("prepare","finish","next","decide","directory","record-extraction")
    split="blind" if "--blind" in argv or (internal_command and os.environ.get("CTLE_RC_4C_SPLIT")=="blind") else "development"
    if "--blind" in argv:argv.remove("--blind")
    if argv not in (["run"],["resume"],["status"],["verify"],["finalize"],["cleanup"],
                    ["prepare"],["finish"]) and not (len(argv) in (2,3) and
                    argv[0] in ("next","decide","directory","record-extraction")):
        raise ValueError("Usage: {run,resume,status,verify,finalize,cleanup} [--blind]")
    if internal_command:
        frozen=runtime_inputs(split)
    else:
        git_isolation()
        frozen=frozen_inputs()
    select(split)
    rows=frozen[split]
    STATE.update(split=split,rows=rows,reserve=frozen["reserve"],frozen=frozen,
                 groups=frozen["groups"],manifest_sha=frozen["report"][split+"_manifest_sha256"],
                 by_uid={r["uid"]:r for r in rows+frozen["reserve"]})
    if argv[0] in ("prepare","finish","next","decide","directory","record-extraction"):
        return internal(argv)
    key=hashlib.sha256(str(core.BATCH.absolute()).encode()).hexdigest()[:24]
    lock=Path("/tmp")/("ctle_rc_stage4c_"+key+".lock")
    with lock.open("a+") as stream:
        try:fcntl.flock(stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError:raise ValueError("Stage 4C driver already running")
        if argv[0] in ("run","resume"):
            if argv[0]=="resume" and not core.BATCH.exists():raise ValueError("No previous run")
            run(stream.fileno())
        elif argv[0]=="status":
            checked_output()
            print(json.dumps({"split":split,"committed_batches":[batch_id(split,b) for b in batches(split) if checkpoint(b).exists()],
                 "final":read(core.BATCH/"summary.json") if (core.BATCH/"summary.json").exists() else None},indent=2))
        elif argv[0]=="verify":
            checked_output();print(json.dumps(verify_final(),indent=2))
        elif argv[0]=="finalize":finalize()
        else:cleanup()
    return 0


if __name__=="__main__":
    try:sys.exit(main())
    except (OSError,ValueError,KeyError,RuntimeError,IndexError) as exc:
        # The developer's terminal must not reveal blind candidate parameters.
        print("CTLE-RC Stage 4C: "+(str(exc) if "--blind" in sys.argv else
              re.sub(r"/[^\s]*private_blind[^\s]*","[private path]",str(exc))),file=sys.stderr)
        sys.exit(1)
