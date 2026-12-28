"""CTLE-IND client for an already installed Worker. Default: health only."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from ctle_protocol import (VERSION, PROTOCOL, SENTINEL, TOPOLOGY, name, token,
                           validate, param_hash, require, decode, sha)
from spectre_client import SpectreClient, ServiceError, SimulationFailed, export_results

PROJECT = Path("D:/git_ML_circuit/Inverse-main")
RELEASE = "a4b599cb4b7757642a4a946c9072d8fb06ac45350abd298aef0f2342415e90c8"


def show(**values):
    print(json.dumps(values, ensure_ascii=False, allow_nan=False), flush=True)


def request_data(path, experiment, candidate):
    """The same experiment and candidate always have the same key."""
    identity = ("ctle-spectre/v1/" + name(experiment) + "/" + name(candidate)).encode("ascii")
    job = hashlib.sha256(identity).hexdigest()[:32]
    raw = Path(path).read_bytes()
    params = validate(decode(raw[3:] if raw.startswith(b"\xef\xbb\xbf") else raw))
    return job, params


def connect(root):
    root = root.resolve()
    config = root / "infra/E1-INFRA-03/configs"
    require((config / "share.id").read_text(encoding="utf8").strip() == SENTINEL, "WRONG_PROJECT")
    require(sha(config / "release.json") == RELEASE, "CHECK_PROJECT_VERSION")
    client = SpectreClient(project=root)
    h = client.health()
    require(h.get("online"), "OFFLINE")
    require(h["protocol_version"] == PROTOCOL and h["version"] == VERSION
            and h["code_sha256"] == RELEASE, "CHECK_WORKER_VERSION")
    require(h["environment"]["backend"] == "spectre", "EXPECTED_SPECTRE")
    return client, h


def inspect(client, h):
    probe = client.probe()
    require(probe["service_id"] == h["service_id"] and probe["backend"] == "spectre", "WRONG_SERVICE")
    fields = ("online", "version", "state", "reason", "worker_instance_id", "sequence", "started",
              "current_job", "queue_length", "unresolved", "unlimited_default", "limits",
              "local_free_mib", "tmp_free_mib", "share_free_mib", "disk_thresholds_mib", "disk_warning")
    try:
        require_ready(h, probe)
        blocked = None
    except ValueError as exc:
        blocked = str(exc)
    show(action="check", environment=probe, can_submit=blocked is None, blocked=blocked,
         **{k:h[k] for k in fields})
    return probe


def require_ready(h, probe):
    require(probe["ready"] and not probe["reason"] and not h["reason"], "ENVIRONMENT_OR_DISK")
    require(h["state"] == "IDLE" and not h["current_job"] and not h["queue_length"]
            and not h["unresolved"], "WORKER_NOT_IDLE")


def submit_once(client, job, params, args):
    """Do not turn an ambiguous result or an earlier intent into a new submission."""
    require(not (client.journal / (job + ".json")).exists(), "INTENT_EXISTS_USE_COLLECT")
    try:
        client.get_job(job)
    except ServiceError as exc:
        if exc.reason != "UNKNOWN_JOB":
            raise
    else:
        raise ValueError("JOB_EXISTS_USE_COLLECT")
    try:
        exp = client.get_experiment(args.experiment)
    except ServiceError as exc:
        if exc.reason != "UNKNOWN_EXPERIMENT":
            raise
        exp = client.create_experiment(args.experiment, max_simulations=args.limit)
    if args.limit is not None:
        require(exp["max_simulations"] == args.limit, "EXISTING_LIMIT_DIFFERS")
    require(exp["status"] == "OPEN" and exp["available_to_submit"] != 0, "EXPERIMENT_NOT_OPEN")
    accepted = client.submit(args.experiment, params, candidate_id=args.candidate, job_id=job, audit=True)
    require(accepted == job, "JOB_ID_MISMATCH")
    show(action="accepted", job_id=job, run_id=exp["run_id"])


def collect(client, job, out, timeout):
    row = client.wait(job, timeout=timeout)
    if row["status"] != "SUCCEEDED":
        raise SimulationFailed(row)
    result = client.get_result(job)
    require(result.job_id == job and result.topology == TOPOLOGY and result.backend == "spectre"
            and result.spectre_exit == result.ocean_exit == 0 and result.extraction_pass,
            "TOOL_OR_IDENTITY_MISMATCH")
    if out is not None:
        export_results([result], out)
        (out / "receipt.json").write_text(json.dumps(row, indent=2, allow_nan=False) + "\n", encoding="utf8")
    show(action="result", status=result.status, experiment_id=result.experiment_id,
         candidate_id=result.candidate_id, job_id=job, worker_version=result.worker_version,
         parameter_hash=result.parameter_hash, deck_sha256=result.deck_sha256,
         points=len(result.H_complex), power_w=result.power_w, numeric_status=result.numeric_status,
         electrical_feasibility=result.electrical_feasibility, warning_count=result.warning_count,
         spectre_s=result.spectre_time, ocean_s=result.ocean_time, worker_s=result.total_time,
         output=str(out.resolve()) if out else None)


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--project", type=Path, default=PROJECT, help="Windows Inverse-main root")
    commands = p.add_subparsers(dest="action")
    commands.add_parser("check", help="health and probe only")
    plan = commands.add_parser("plan", help="offline validation only", allow_abbrev=False)
    sim = commands.add_parser("run", help="submit one candidate only when --execute is present", allow_abbrev=False)
    for a in (plan, sim):
        a.add_argument("--params", type=Path, required=True)
        a.add_argument("--experiment", required=True)
        a.add_argument("--candidate", required=True)
    sim.add_argument("--execute", required=True, action="store_true")
    sim.add_argument("--limit", type=int, help="optional explicit limit for this experiment")
    read = commands.add_parser("collect", help="wait for and read an existing job; never submit", allow_abbrev=False)
    read.add_argument("--job", required=True)
    for a in (sim, read):
        a.add_argument("--out", type=Path, help="new local export directory, must not exist")
        a.add_argument("--timeout", type=int, default=1650)
    args = p.parse_args()
    job = None
    try:
        if args.action in ("run", "plan"):
            job, params = request_data(args.params, args.experiment, args.candidate)
            show(action="plan", job_id=job, experiment_id=args.experiment, candidate_id=args.candidate,
                 parameter_hash=param_hash(params), parameters=params)
            if args.action == "plan":
                return 0
            require(args.limit is None or 0 < args.limit < 2**31, "INVALID_LIMIT")
        if args.action == "collect":
            job = token(args.job)
        if job:
            require(args.timeout > 0, "INVALID_TIMEOUT")
            require(args.out is None or (not args.out.exists() and not args.out.is_symlink()), "OUTPUT_EXISTS")
        client, h = connect(args.project)
        if args.action in (None, "check"):
            probe = inspect(client, h)
            require_ready(h, probe)
            return 0
        if args.action == "run":
            require_ready(h, inspect(client, h))
            submit_once(client, job, params, args)
        collect(client, job, args.out, args.timeout)
        return 0
    except SimulationFailed as exc:
        show(error=exc.reason, status=exc.job["status"], reason=exc.job.get("failure_reason"), job_id=job)
    except ServiceError as exc:
        show(error=exc.reason, job_id=job or exc.job_id)
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        show(error=str(exc), job_id=job)
    return 2


if __name__ == "__main__":
    sys.exit(main())
