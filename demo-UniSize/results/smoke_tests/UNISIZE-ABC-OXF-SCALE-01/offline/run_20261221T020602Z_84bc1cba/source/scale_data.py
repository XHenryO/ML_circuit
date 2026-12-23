"""Pinned AB transformations and UID-aligned development views."""

from oxf_core import (
    CFG,
    CLASSES,
    DEV,
    REP,
    ROOT,
    Top,
    Proxy,
    read,
    require,
    settings,
    sha,
    gpu,
    host,
    tensor_hash,
    seed_everything,
)
from oxf_tests import replay
from scale_release import Release, scale, UniSizeDataset
import ast
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

C = read(ROOT / "configs/abc_scale01.json")
BASE = ROOT / "reports" / C["task"] / C["study"]
OUT = ROOT / "results/unisize" / C["task"] / C["study"]
PLAN = BASE / "plan.json"


def csv(p):
    return pd.read_csv(p, float_precision="round_trip")


def history():
    p = read(REP / "plan.json")
    require(
        sha(REP / "plan.json") == C["ab_plan"] and p["config"] == CFG, "historical plan"
    )
    for root, files in [(ROOT, p["code"]), (REP, p["files"])]:
        for f, h in files.items():
            require(sha(root / f) == h, f)
    idx = csv(REP / "run_index.csv").set_index("id")
    lam = csv(REP / "tables/lambda.csv").set_index("topology")
    gap = csv(REP / "tables/gap.csv")
    rows = []
    for t, i in CLASSES.items():
        for trial, (ids, fe, pe) in C["trials"].items():
            k = ids[i]
            r = p["index"][k - 1]
            rec = idx.loc[k]
            path = ROOT / r["run"]
            require(
                r
                == dict(
                    id=k,
                    trial=trial,
                    topology=t,
                    seed=42 + i,
                    run=rec.run,
                    lam=lam.loc[t, "lam"],
                    initial=rec.initial,
                )
                and r["lam"] == C["lambda"][i]
                and rec.status == "COMPLETE",
                "AB index",
            )
            hashes = ast.literal_eval(rec.hashes)
            for f, h in hashes.items():
                require(sha(path / f) == h, f)
            h = csv(path / "history.csv")
            m = read(path / "metrics.json")
            require(
                len(h) == 300
                and h.candidate_mean.argmin() + 1 == fe[i] == rec.best_freq
                and h.z_mse.argmin() + 1 == pe[i] == rec.best_param,
                "AB selection",
            )
            for row in gap[(gap.trial == trial) & (gap.topology == t)].itertuples():
                require(
                    m[row.rule]["gap"][row.metric] == row.gap
                    and h.loc[row.epoch - 1, row.metric] == row.val,
                    "AB gap",
                )
            rows.append(dict(**r, archive=hashes, new=f"run_abc_scale01_{k:02d}"))
    return rows


def setup():
    seed_everything(42)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)
    rows = history()
    ab = Release(CFG)
    abc = Release(settings())
    pr = Proxy(ab)
    require(
        pr.info["files"]["best.pt"] == C["gnn"]
        and abc.identity["signature"]["split_sha"] == C["abc_split"],
        "pins",
    )
    require(
        np.array_equal(ab.hz, abc.hz) and np.array_equal(ab.indices, abc.indices),
        "frequency",
    )
    old = ab.rows.set_index("uid")
    new = abc.rows.set_index("uid").loc[old.index]
    for col in ["split", "topology", "stage", "label", "duplicate_group", "sample_id"]:
        require(old[col].equals(new[col]), col)
    require(
        set(abc.rows.loc[~abc.rows.uid.isin(old.index), "stage"]) == {"4C"},
        "new stages",
    )
    tops = {}
    groups = []
    for t, i in CLASSES.items():
        top = Top(ab, pr, t)
        tops[t] = top
        group, _, ref = replay(top)
        frozen = csv(REP / "groups.csv").query("topology==@t").reset_index(drop=True)
        require(
            np.array_equal(group.uid, frozen.uid)
            and np.array_equal(group.reference_db, frozen.reference_db),
            "AB replay",
        )
        for r in rows:
            if r["topology"] == t:
                require(
                    read(ROOT / r["run"] / "scaler.json") == top.stats
                    and tensor_hash(top.fresh().state_dict()) == r["initial"],
                    "scaler or init",
                )
                top.lam = r["lam"]
        a, part, db, _ = abc.blocks[t]
        b = ab.blocks[t][0]
        for key in ("bindings", "order", "parameters"):
            require(a[key] == b[key], key)

        def boxes(s):
            return {tuple(np.ravel(x)) for x in s["sampling_boxes"].values()}

        require(boxes(a) == boxes(b) and len(boxes(a)) == C["boxes"][i], "geometry")
        require(
            sha(abc.root / t / "graph.json") == sha(ab.root / t / "graph.json"), "graph"
        )
        live = part[part.split != "test"]
        x = torch.zeros(len(part), 200)
        ii = live.merged_row.to_numpy()
        x[ii] = torch.tensor(scale(db[ii], ab.scalers), dtype=torch.float32)
        scaler = StandardScaler()
        scaler.mean_, scaler.scale_ = (
            np.array(top.stats["mean"]),
            np.array(top.stats["scale"]),
        )
        top.views = {}
        top.audit = {}
        with (
            np.load(ab.root / t / "ac_response.npz") as u,
            np.load(abc.root / t / "ac_response.npz") as v,
        ):
            require(np.array_equal(u["frequency"], v["frequency"]), "full axis")
            uu, vv = u["magnitude_db"], v["magnitude_db"]
        for split, n, nc in [("train", 4000, 3600), ("val", 500, 450)]:
            prev = top.ds[split]
            ds = UniSizeDataset(
                live[live.split == split].sort_values("position"),
                db,
                x,
                ab.hz,
                top.names,
                scaler,
            )
            oldidx = pd.Index(ds.rows.uid).get_indexer(prev.rows.uid)
            ci = np.flatnonzero(ds.rows.stage == "4C")
            require(
                len(ci) == nc
                and len(ds) == n + nc
                and np.array_equal(np.sort(np.r_[oldidx, ci]), np.arange(len(ds))),
                split,
            )
            require(
                np.array_equal(
                    uu[prev.rows.merged_row], vv[ds.rows.merged_row.iloc[oldidx]]
                )
                and np.array_equal(prev.si, ds.si[oldidx])
                and torch.equal(prev.tensors[0], ds.tensors[0][oldidx]),
                "common SI/dB/X",
            )
            for name in ["numeric_op_pass", "sampling_group", "core_target", "label"]:
                require(
                    np.array_equal(prev.rows[name], ds.rows[name].iloc[oldidx]), name
                )
            y = ds.si.copy()
            proj, audit = top.dom.project(y)
            require(
                np.allclose(proj, y, atol=0, rtol=1e-9)
                and not audit["joint_out"].any(),
                "grid",
            )
            y[:, top.j :] = np.log(y[:, top.j :])
            mix = (y - np.array(top.stats["mixed_mean"])) / np.array(
                top.stats["mixed_scale"]
            )
            require(np.array_equal(mix[oldidx], host(top.inputs[split][2])), "mixed")
            top.ds[split] = ds
            top.inputs[split] = (
                *[z.to(DEV) for z in ds.tensors],
                gpu(mix),
                gpu(ds.input_magnitude_db),
            )
            top.views[split] = {"ab": oldidx, "c": ci, "abc": np.arange(len(ds))}
            top.audit[split] = dict(
                common=n,
                added=nc,
                n=len(ds),
                covered=len(ds),
                op_fail=int((~ds.rows.numeric_op_pass).sum()),
                boxes=len(boxes(a)),
            )
        with torch.no_grad():
            cref = host(top.predict(gpu(ds.si[ci])))
        added = ds.rows.iloc[ci][list(frozen.columns[:7])].copy()
        added["reference_db"] = np.sqrt(
            ((cref - ds.input_magnitude_db[ci]) ** 2).mean(1)
        )
        added["fence"] = frozen.fence.iloc[0]
        added["difficulty"] = np.where(
            added.reference_db > added.fence, "Difficult", "Regular"
        )
        top.ref = np.empty_like(ds.input_magnitude_db)
        top.ref[oldidx], top.ref[ci] = ref, cref
        groups.extend([frozen, added])
        print(
            t,
            top.audit,
            frozen.reference_db.mean(),
            added.reference_db.mean(),
            flush=True,
        )
    g = pd.concat(groups, ignore_index=True)
    require(
        g.uid.is_unique
        and g[g.stage != "4C"].difficulty.value_counts().to_dict()
        == {"Regular": 1892, "Difficult": 108},
        "group identity",
    )
    return (
        rows,
        tops,
        g,
        dict(
            ab=ab.identity,
            abc=abc.identity,
            proxy=pr.info,
            coverage={t: v.audit for t, v in tops.items()},
        ),
    )


if __name__ == "__main__":
    setup()
