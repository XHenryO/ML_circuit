"""python -m freqsource {preflight,smoke,train,resume,status,recheck,plot,analyze,verify}"""

import argparse, msvcrt
from pathlib import Path
import torch, pandas as pd, numpy as np
from .core import (
    B,
    D,
    ROOT,
    C,
    CFG,
    reg,
    T,
    RULES,
    prepare,
    rows,
    frozen,
    sha,
    read,
    atomic,
    require,
    fingerprint,
    csv,
)
from .engine import Source, diagnose, differences, accelerators, evaluate, ck, same


def load(p):
    return torch.load(p, weights_only=True, map_location="cpu")


def source():
    return {
        p.name: sha(p)
        for p in [
            Path(__file__),
            Path(__file__).with_name("engine.py"),
            Path(__file__).with_name("core.py"),
            ROOT / "reg_engine.py",
            ROOT / "oxf_engine.py",
            ROOT / "oxf_core.py",
            ROOT / "scale_release.py",
        ]
    }


def run(t, r):
    name = r["name"]
    p = D / name
    p.mkdir(exist_ok=True)
    hp = B / "histories" / (name + ".csv")
    if (p / "complete.json").exists():
        verify_run(r)
        print("verified skip", name)
        return
    last = p / "resume.pt"
    state = load(last) if last.exists() else None
    e = Source(t, r, p, state)
    if state:
        for key, ep in e.best.items():
            ck.save(p / (key + ".pt"), load(p / f"epoch{ep}.pt"))
    print("begin", name, len(e.history), flush=True)
    while len(e.history) < 300:
        changed = e.cycle()
        n = len(e.history)
        if changed:
            snap = dict(model=e.model.state_dict(), epoch=n, identity=r)
            ck.save(p / f"epoch{n}.pt", snap)
            for k in changed:
                ck.save(p / (k + ".pt"), snap)
        if n % 10 == 0:
            ck.save(last, e.state())
            atomic(hp, pd.DataFrame(e.history))
            atomic(p / "progress.json", dict(epoch=n, best=e.best))
            if n % 50 == 0:
                print(
                    name,
                    n,
                    round(sum(v["seconds"] for v in e.history), 1),
                    e.best,
                    flush=True,
                )
    require(frozen(t) == t.frozen, "frozen")
    ck.save(p / "final.pt", e.state())
    atomic(
        p / "complete.json",
        dict(
            best=e.best,
            weights={k: sha(p / (k + ".pt")) for k in [*RULES, "final"]},
            history=sha(hp),
            states=frozen(t),
            plan=sha(B / "plan.json"),
        ),
    )
    verify_run(r)


def verify_run(r):
    p = D / r["name"]
    h = B / "histories" / (r["name"] + ".csv")
    info = read(p / "complete.json")
    require(
        info["plan"] == sha(B / "plan.json")
        and info["history"] == sha(h)
        and all(sha(p / (k + ".pt")) == v for k, v in info["weights"].items()),
        r["name"],
    )
    df = csv(h)
    require(
        len(df) == 300
        and info["best"] == {k: int(df[v].argmin() + 1) for k, v in RULES.items()},
        "selection",
    )
    return df, info


def preflight(t):
    plan = dict(
        config=C,
        base=CFG,
        index=list(rows()),
        loss_space="O2",
        selection=RULES,
        code=source(),
        inputs=t.audit["files"],
        data=t.audit["source"],
        scaler=t.stats,
        states=t.frozen,
    )
    if (B / "plan.json").exists():
        require(read(B / "plan.json") == plan, "frozen plan")
    else:
        atomic(B / "plan.json", plan)
    atomic(B / "dataset_audit.json", t.audit)
    atomic(B / "groups.csv", t.groups)
    atomic(B / "phase1c.csv", t.sel)
    atomic(B / "axis.csv", pd.DataFrame(dict(index_1201=t.idx, frequency_hz=t.hz)))
    atomic(B / "finite_difference.csv", differences(t))
    np.savez_compressed(
        D / "reference.npz",
        truth=t.ds["val"].si,
        target=t.ds["val"].input_magnitude_db,
        **t.refs,
    )
    atomic(
        B / "integrity.json",
        dict(
            missing_required=[],
            migrated=[
                dict(
                    path=str(ROOT.parent / "demo-Fitting/models/forward_rc.py"),
                    alternative="models/__init__.py forward_rc -> predict_response -> three.evaluate",
                    impact="none, archived C6 predictions reproduced",
                )
            ],
            config_resolution="ABC device auto resolved to cuda in archived config",
            overlap=t.audit["overlap"],
            replay=t.audit["replay"],
            files=t.audit["files"],
        ),
    )
    print("preflight passed")


def smoke(t):
    tests = []
    checks = {}
    for r in rows():
        tests.append(diagnose(t, r, D))
        if r["source"] == "gnn01" or r["seed"] == 44:
            e = Source(t, r, D)
            e.cycle()
            ck.save(D / "smoke.pt", e.state())
            e.cycle()
            f = Source(t, r, D, load(D / "smoke.pt"))
            f.cycle()
            for u in [e, f]:
                for rec in u.history:
                    rec.pop("seconds")
            require(same(e.state(), f.state()), "resume")
            checks[r["name"]] = dict(
                resume=True,
                r2_batch_epoch=r["source"] == "gnn01",
                first_total=e.history[0]["online_total"],
            )
    df = pd.DataFrame(tests)
    require(
        df.groupby("initial").dropout_output.nunique().tolist() == [1] * 3
        and frozen(t) == t.frozen,
        "paired",
    )
    atomic(B / "gradients.csv", df)
    atomic(
        B / "smoke.json", dict(plan=sha(B / "plan.json"), tests=checks, frozen=t.frozen)
    )
    print("smoke passed")


def recheck(t):
    index = []
    for r in rows():
        p = D / r["name"]
        df, info = verify_run(r)
        require(info["states"] == t.frozen, "proxy")
        m = reg.make(r)
        for k, ep in {**info["best"], "final": 300}.items():
            s = load(p / (k + ".pt"))
            require(s["identity"] == r and s["epoch"] == ep, k)
            m.load_state_dict(s["model"], strict=True)
            for split in ["train", "val"]:
                d, arr = evaluate(t, m, r["source"], r["lam"], split, True)
                for j, v in d.items():
                    require(df[j].iloc[ep - 1] == v, f"{p} {k} {j}")
            np.savez_compressed(p / (k + ".npz"), **arr)
            index.append(
                dict(
                    name=r["name"],
                    variant=r["variant"],
                    seed=r["seed"],
                    checkpoint=k,
                    epoch=ep,
                    model_sha256=info["weights"][k],
                    arrays_sha256=sha(p / (k + ".npz")),
                    data_sha256=fingerprint(t.audit["source"]),
                    **d,
                )
            )
        print("rechecked", r["name"], flush=True)
    require(frozen(t) == t.frozen, "frozen")
    atomic(B / "checkpoints.csv", pd.DataFrame(index))
    atomic(
        B / "recheck.json",
        dict(
            count=len(index),
            train=4000,
            val=500,
            exact=True,
            states=frozen(t),
            checks=sha(B / "checkpoints.csv"),
            reference=sha(D / "reference.npz"),
        ),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "cmd",
        choices=[
            "preflight",
            "smoke",
            "train",
            "resume",
            "status",
            "recheck",
            "plot",
            "analyze",
            "verify",
        ],
    )
    ap.add_argument("--run", choices=[r["name"] for r in rows()])
    a = ap.parse_args()
    if a.cmd == "status":
        for r in rows():
            p = D / r["name"]
            print(
                r["name"],
                "complete"
                if (p / "complete.json").exists()
                else read(p / "progress.json")["epoch"]
                if (p / "progress.json").exists()
                else "pending",
            )
        return
    D.mkdir(exist_ok=True, parents=True)
    with (D / "lock").open("a+b") as lock:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        if a.cmd in ["plot", "analyze", "verify"]:
            from .export import process

            return process(a.cmd)
        t = prepare()
        if a.cmd == "recheck":
            return recheck(t)
        preflight(t)
        if a.cmd == "preflight":
            return
        accelerators(t)
        smoke(t)
        if a.cmd == "smoke":
            return
        for r in rows():
            if a.run in (None, r["name"]):
                run(t, r)
        if not a.run:
            recheck(t)


if __name__ == "__main__":
    main()
