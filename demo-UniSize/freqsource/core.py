"""Phase 2A. Bind the frozen AB data to three differentiable forward maps."""

import importlib.util, sys
from copy import copy
import numpy as np, pandas as pd, torch, joblib
import reg_engine as reg
from oxf_core import (
    ROOT,
    DEMO,
    DEV,
    CFG,
    G,
    Proxy,
    Top,
    require,
    read,
    sha,
    settings,
    fingerprint,
    stats_sha,
    imports,
    host,
    gpu,
    tensor_hash,
)
from oxf_engine import trace_proxy
from oxf import atomic
from reg_engine import csv, T, L

CONF = ROOT / "configs/freqsource01.json"
C = read(CONF)
B = ROOT / "reports" / C["task"]
D = ROOT / "results/unisize" / C["task"]
A = DEMO / "results/gnn/GNN-ABC-01/run_20261219T044024Z_abb38f93"
F = ROOT.parent / "demo-Fitting"
M = F / "models"
R = F / "results/forward" / T
V = ROOT / "reports/UNISIZE-RC-PHASE1C/run_reg01_s44_20261221/selected_targets.csv"
PROX = C["sources"][1:]
RULES = {
    "best_param": "val_z",
    **{"best_freq_" + p: "val_" + p + "_full" for p in PROX},
}


def rows():
    base = csv(reg.BASE / "run_index.csv").query("variant=='R2'").set_index("seed")
    for i, src in enumerate(C["sources"]):
        for seed in C["seeds"]:
            yield dict(
                name=f"O2_F{i}_R2_s{seed}",
                variant=f"F{i}",
                seed=seed,
                model=dict(CFG["model"], hidden_dim=256, dropout=0.2),
                optimizer="Adam",
                weight_decay=0,
                initial=base.loc[seed, "initial"],
                source=src,
                lam=L if i else 0.0,
            )


def abc(t):
    root = DEMO / "dataset_4abc"
    ident = read(A / "identity.json")
    cfg = settings(A / "config.yaml")
    s = torch.load(A / "best.pt", map_location="cpu", weights_only=False)
    ref = read(DEMO / "results/inverse/STEP4A_2/run_20261220T160139Z/run_metadata.json")
    template = settings(DEMO / "configs/gnn_abc_01.yaml")
    require(template["training"]["device"] == "auto", "device")
    template["training"]["device"] = "cuda"
    require(
        sha(A / "best.pt") == C["abc_sha"] == ref["checkpoint_sha256"]
        and ident == s["identity"] == ref["identity"]
        and cfg == template == s["config"]
        and s["epoch"] == 51,
        "ABC provenance",
    )
    for name, h in ident["sources"].items():
        require(sha(DEMO / name) == h, name)
    for name, h in ident["data"]["files"].items():
        if name != "gnn_test_data.pt":
            require(sha(root / name) == h, name)
    require(
        sha(root / "splits.csv") == ident["splits_csv"]
        and sha(A / "samples.csv") == s["samples_file_sha"]
        and sha(A / "scaler.pkl") == s["scaler_file_sha"],
        "ABC files",
    )
    z = joblib.load(A / "scaler.pkl")
    require(
        len(z) == 200
        and stats_sha(z) == ident["scaler_stats_sha"]
        and all(u.n_samples_seen_ == 30400 for u in z),
        "ABC scaler",
    )
    p = Proxy.__new__(Proxy)
    p.mean, p.sd = [gpu([getattr(u, k)[0] for u in z]) for k in ("mean_", "scale_")]
    ds, enc, net = imports()
    p.regenerate = ds.regenerate_edge_features
    p.templates = settings(root / "param_templates.yaml")
    p.model = net.CircuitGNN(
        **cfg["model"],
        out_dim=200,
        param_templates=p.templates,
        str_params_templates=settings(root / "str_params_templates.yaml"),
    ).to(DEV)
    p.model.load_state_dict(s["state_dict"], strict=True)
    p.model.eval().requires_grad_(False)
    p.initial = tensor_hash(s["state_dict"])
    p.check()
    alt = copy(t)
    alt.proxy = p
    graph = read(root / T / "graph.json")
    require(
        graph == read(DEMO / "dataset" / T / "graph.json")
        and p.templates == t.proxy.templates,
        "symbol bindings",
    )
    alt.graph = copy(t.graph)
    alt.graph.flat_edge_attrs = list(graph["edge_attr_dict"].values())
    alt.graph.x = gpu(graph["x"]).float()
    alt.graph.edge_index = torch.tensor(graph["edge_index"], device=DEV)
    return alt


def load_c():
    spec = importlib.util.spec_from_file_location("frozen_ctle_c6", M / "__init__.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def predict_response(t, surrogate_name, topology, parameters_si, frequency_hz):
    require(
        topology == T
        and np.array_equal(frequency_hz, t.hz)
        and parameters_si.ndim == 2
        and parameters_si.shape[1] == 8,
        "interface",
    )
    return t.forward_db[surrogate_name](parameters_si)


def frozen(t):
    for p in [t.proxy, t.alt.proxy]:
        p.check()
    return [
        t.proxy.initial,
        t.alt.proxy.initial,
        tensor_hash({"theta": t.c._load(T, DEV)}),
    ]


def history(s):
    return csv(reg.BASE / f"histories/R2_s{s}.csv")


def prepare():
    B.mkdir(exist_ok=True)
    D.mkdir(exist_ok=True, parents=True)
    (B / "histories").mkdir(exist_ok=True)
    t, audit, groups, _ = reg.setup()
    t.alt = abc(t)
    t.c = mod = load_c()
    regc = mod.REGISTRY[T]
    freeze = read(R / "freeze.json")
    require(
        regc["order"] == t.names
        and regc["model"] == "C6"
        and regc["sha256"]
        == freeze["hashes"][T + "/coefficients.json"]
        == sha(M / T / "coefficients.json")
        and sha(R / "identity.csv") == freeze["hashes"][T + "/identity.csv"],
        "C6",
    )
    require(
        C["lambda"] == L
        and all(
            read(reg.BASE / "training_config.json")[k] == v for k, v in reg.C.items()
        )
        and reg.C["variants"]["R2"] == [256, 0.2, "Adam", 0],
        "R2",
    )
    t.f = gpu(t.hz)
    t.forward_db = dict(
        gnn01=t.predict,
        gnnabc=t.alt.predict,
        modelc=lambda x: mod.predict_response(T, x, t.f),
    )
    t.graphs = dict(
        gnn01=t.fx,
        gnnabc=trace_proxy(t.alt),
        modelc=lambda x: mod.evaluate(T, x, t.f),
        none=None,
    )
    t.frozen = frozen(t)
    t.groups = groups
    t.old = {s: history(s) for s in C["seeds"]}
    for s, h in t.old.items():
        require(
            len(h) == 300
            and h.equals(
                csv(
                    ROOT
                    / f"reports/UNISIZE-AB-DROPOUT-01/dropout01/histories/D0_s{s}.csv"
                )
            ),
            "D0 linkage",
        )
    require(t.old[44].candidate_mean.argmin() + 1 == 203, "S2")
    sel = csv(V)
    val = t.ds["val"]
    chk = groups.iloc[sel.shared_row].reset_index(drop=True)
    require(
        sel.target_uid.nunique() == len(sel) == 40
        and chk.uid.equals(sel.target_uid)
        and chk.sample_id.equals(sel.target_sample_id)
        and chk.difficulty.equals(sel.difficulty),
        "phase1c",
    )
    audit.update(
        abc=read(A / "identity.json"),
        modelc=regc,
        phase1c=40,
        states=t.frozen,
        overlap={},
        replay={},
        files={},
    )
    paths = [
        CONF,
        V,
        R / "freeze.json",
        R / "identity.csv",
        R / "project200_val.npz",
        M / "model_registry.json",
        M / T / "coefficients.json",
        M / "__init__.py",
        M / "three.py",
        reg.BASE / "plan.json",
        reg.BASE / "training_config.json",
        *[reg.BASE / f"histories/R2_s{s}.csv" for s in C["seeds"]],
    ]
    for root in [A, G]:
        paths.extend(
            root / f
            for f in [
                "best.pt",
                "scaler.pkl",
                "samples.csv",
                "config.yaml",
                "identity.json",
                "validation/responses.npz",
            ]
        )
    audit["files"] = {p.relative_to(ROOT.parent).as_posix(): sha(p) for p in paths}
    ids = groups.uid
    require(
        ids.equals(val.rows.uid.reset_index(drop=True)) and ids.nunique() == 500, "uids"
    )
    train = set(t.ds["train"].rows.uid)
    with np.load(G / "validation/responses.npz") as z:
        idx = z["indices"]
    true = val.input_magnitude_db
    refs = {}
    for k, folder in zip(PROX, [G, A, R]):
        fit = k == "modelc"
        df = csv(folder / ("identity.csv" if fit else "samples.csv"))
        if not fit:
            pin = read(folder / "identity.json")
            for sp in ["train", "val"]:
                require(
                    fingerprint(df.loc[df.split == sp, "uid"].tolist())
                    == pin["uid_sha"][sp],
                    k + sp,
                )
        rc = df[df.topology == T]
        used = set(rc.loc[rc.split == "train", "uid"])
        groups[k + "_fit"] = ids.isin(used)
        audit["overlap"][k] = dict(
            train_rc=len(used),
            train_ab_shared=len(train & used),
            val_in_train=len(set(ids) & used),
            val_in_val=len(set(ids) & set(rc.loc[rc.split == "val", "uid"])),
            by_stage=rc[rc.split == "train"].stage.value_counts().to_dict(),
        )
        with np.load(
            folder / ("project200_val.npz" if fit else "validation/responses.npz")
        ) as z:
            ii = pd.Index(z["uid"]).get_indexer(ids)
            require(
                min(ii) >= 0
                and np.array_equal(z["idx" if fit else "indices"], idx)
                and np.array_equal(z["f" if fit else "frequency_hz"], t.hz)
                and np.allclose(
                    z["y" if fit else "true_db"][ii], true, atol=1e-9, rtol=0
                ),
                "archive " + k,
            )
            with torch.no_grad():
                pred = host(predict_response(t, k, T, gpu(val.si), t.hz))
            gap = float(abs(pred - z["C6" if fit else "predicted_db"][ii]).max())
            require(gap < 1e-4 and pred.shape == (500, 200), f"{k} reference {gap}")
            refs[k] = pred
            audit["replay"][k] = dict(
                max_db_difference=gap,
                mean_rmse=float(np.sqrt(((pred - true) ** 2).mean(1)).mean()),
            )
    groups["common_clean"] = ~groups[[p + "_fit" for p in PROX]].any(axis=1)
    audit["common_clean"] = int(groups.common_clean.sum())
    t.refs = refs
    t.idx = idx
    t.sel = sel
    t.audit = audit
    print(audit["overlap"], audit["replay"], flush=True)
    return t
