"""Historical AB only. Fixed topology templates and differentiable SI -> dB."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import hashlib
import importlib.util
import sys
from copy import copy
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import torch
import torch_geometric

from models.unisize_net import UniSizeNet
from train import checkpoints as ck  # noqa: F401
from train.inputs import CLASSES, SPLIT_SHA, Release, stats_sha
from utils.io_tools import (
    AB,
    DEMO,
    ROOT,
    fingerprint,
    read,
    require,
    runtime,
    seed_everything,
    settings,
    sha,
)

G = DEMO / "results/gnn/GNN-01/run_20261215T032617Z_ab72488b"
OLD = (
    ROOT
    / "results/unisize/UNISIZE-01/summary/run_20261220T023749Z_f18d1bdc/registry.json"
)
CFG = settings(AB)
DEV = torch.device("cuda")
TASK = "UNISIZE-AB-OXF-01"
STUDY = "ab01"
REP = ROOT / "reports" / TASK / STUDY
OUT = ROOT / "results/unisize" / TASK / STUDY
TRIALS = [f"O{i}_F{j}" for i in range(5) for j in range(2)]


def module(name, file):
    spec = importlib.util.spec_from_file_location(name, DEMO / file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def imports():
    dataset = module("ab_circuit_dataset", "data_modules/circuit_dataset.py")
    require("utils.encoders" not in sys.modules, "unexpected encoder module")
    try:
        encoder = module("utils.encoders", "utils/encoders.py")
        gnn = module("ab_circuit_gnn", "models/circuit_gnn.py")
    finally:
        sys.modules.pop("utils.encoders", None)
    return dataset, encoder, gnn


def tensor_hash(state):
    h = hashlib.sha256()
    for name, val in state.items():
        h.update(name.encode())
        h.update(val.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def host(x):
    return x.detach().cpu().numpy()


def gpu(x):
    return torch.as_tensor(x, device=DEV, dtype=torch.float64)


def setup():
    seed_everything(42)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)
    data = Release(CFG)
    require(
        set(data.rows.stage) == {"4A", "4B"} and data.root == DEMO / "dataset",
        "release",
    )
    return data, Proxy(data)


class Proxy:
    def __init__(self, data):
        root = data.root
        ident = read(G / "identity.json")
        cfg = settings(G / "config.yaml")
        meta = read(root / "gnn_config.json")
        checksum = meta.pop("checksum")
        files = [
            "best.pt",
            "config.yaml",
            "identity.json",
            "scaler.pkl",
            "samples.csv",
            "validation/responses.npz",
            "runtime.json",
            "summary.json",
        ]
        for name in files:
            with (G / name).open("rb") as f:
                require(not f.read(120).startswith(b"version https://git-lfs"), name)
        for path, dig in ident["sources"].items():
            require(sha(DEMO / path) == dig, path)
        for path, dig in meta["files"].items():
            if path != "gnn_test_data.pt":
                require(sha(root / path) == dig, path)
        s = torch.load(G / "best.pt", map_location="cpu", weights_only=False)
        summary = read(G / "summary.json")
        require(
            s["identity"] == ident
            and s["config"] == cfg == settings(DEMO / "configs/gnn_01.yaml")
            and s["runtime"] == read(G / "runtime.json")
            and ident["curve"] is None
            and ident["experiment"] == cfg["experiment"] == "GNN-01"
            and ident["version"] == CFG["dataset_version"] == "ctle-2.5.1"
            and s["best_epoch"] == s["epoch"] == summary["best_epoch"] == 47
            and (summary["training_count"], summary["val"]["n"]) == (16000, 2000)
            and meta == ident["data"]
            and fingerprint(meta) == checksum
            and meta["signature"]["split_sha"] == SPLIT_SHA
            and meta["signature"]["manifest_sha"] == sha(root / "manifest.json")
            and ident["splits_csv"] == data.identity["splits_csv"]
            and np.array_equal(data.indices, meta["indices"])
            and np.array_equal(data.hz, meta["frequency_hz"])
            and meta["order"] == ["magnitude_db"]
            and cfg["model"] == ident["model"],
            "GNN identity",
        )
        require(
            s["scaler_file_sha"] == sha(G / "scaler.pkl")
            and s["samples_file_sha"] == sha(G / "samples.csv"),
            "run files",
        )
        scales = joblib.load(G / "scaler.pkl")
        require(
            len(scales) == 200
            and stats_sha(scales) == ident["scaler_stats_sha"]
            and all(z.n_samples_seen_ == 16000 for z in scales),
            "GNN scaler",
        )
        self.mean, self.sd = [
            gpu([getattr(z, k)[0] for z in scales]) for k in ("mean_", "scale_")
        ]
        samples = pd.read_csv(G / "samples.csv")
        for key, ii in data.ids.items():
            part = samples[samples.split == key].reset_index(drop=True)
            require(
                part[data.rows.columns].equals(
                    data.rows.iloc[ii].reset_index(drop=True)
                )
                and fingerprint(part.uid.tolist()) == ident["uid_sha"][key],
                key,
            )
        with np.load(G / "validation/responses.npz", allow_pickle=False) as z:
            require(
                np.array_equal(z["uid"], data.rows.iloc[data.ids["val"]].uid)
                and np.array_equal(z["frequency_hz"], data.hz)
                and np.array_equal(z["indices"], data.indices),
                "archive",
            )
            self.true, self.pred = z["true_db"], z["predicted_db"]
        dataset, enc, net = imports()
        self.regenerate = dataset.regenerate_edge_features
        self.templates = settings(root / "param_templates.yaml")
        self.model = net.CircuitGNN(
            **cfg["model"],
            out_dim=200,
            param_templates=self.templates,
            str_params_templates=settings(root / "str_params_templates.yaml"),
        ).to(DEV)
        self.model.load_state_dict(s["state_dict"], strict=True)
        self.model.eval().requires_grad_(False)
        self.initial = tensor_hash(s["state_dict"])
        self.check()
        self.info = dict(
            path=str(G),
            files={f: sha(G / f) for f in files},
            modules=[m.__file__ for m in (dataset, enc, net)],
            unisize=sys.modules[UniSizeNet.__module__].__file__,
            state_sha=self.initial,
            identity=ident,
            cfg=cfg,
            epoch=47,
            train=16000,
            val=2000,
            runtime=runtime(DEV),
            pyg=torch_geometric.__version__,
            deterministic=torch.are_deterministic_algorithms_enabled(),
            cublas=os.environ["CUBLAS_WORKSPACE_CONFIG"],
            cudnn_deterministic=torch.backends.cudnn.deterministic,
            tf32=torch.backends.cuda.matmul.allow_tf32,
            original_runtime=s["runtime"],
            reference=summary["val"],
        )

    def check(self):
        require(
            not any(m.training for m in self.model.modules())
            and all(
                p.grad is None and not p.requires_grad for p in self.model.parameters()
            )
            and tensor_hash(self.model.state_dict()) == self.initial,
            "frozen proxy mutation",
        )


class Domain:
    def __init__(self, boxes, step, scale):
        self.names = sorted(boxes)
        self.boxes = np.array([boxes[n] for n in self.names], float)
        self.a, self.b = self.boxes.transpose(2, 0, 1)
        self.lo, self.hi = self.a.min(0), self.b.max(0)
        self.step, self.scale = np.array(step), scale
        d = self.step > 0
        self.discrete = d
        self.low, self.high = self.a.copy(), self.b.copy()
        self.low[:, d] = np.ceil(self.a[:, d] / self.step[d] - 1e-8) * self.step[d]
        self.high[:, d] = np.floor(self.b[:, d] / self.step[d] + 1e-8) * self.step[d]
        self.skip = (self.low > self.high).any(1)
        require(not self.skip.all(), "all boxes empty")

    def inside(self, x):
        return (
            (x[:, None] >= self.a * (1 - 1e-10)) & (x[:, None] <= self.b * (1 + 1e-10))
        ).all(2)

    def project(self, x):
        d = self.discrete
        y = x.copy()
        y[:, d] = np.rint(x[:, d] / self.step[d]) * self.step[d]
        pts = np.clip(y[:, None], self.low, self.high)
        cost = (((pts - x[:, None]) / self.scale) ** 2).sum(2)
        cost[:, self.skip] = np.inf
        inside = self.inside(x)
        best = cost.argmin(1)
        i = np.arange(len(x))
        old = np.where(
            (inside & ~self.skip).any(1)[:, None] & ~inside, np.inf, cost
        ).argmin(1)
        c = pts[i, best]
        require(
            np.isfinite(c).all()
            and (c > 0).all()
            and self.inside(c)[i, best].all()
            and (
                abs(c[:, d] / self.step[d] - np.rint(c[:, d] / self.step[d])) < 1e-7
            ).all(),
            "candidate",
        )
        return c, dict(
            box=np.array(self.names)[best],
            distance2=cost[i, best],
            joint_out=~inside.any(1),
            old_box_diff=best != old,
            old_point_diff=(pts[i, old] != c).any(1),
            offgrid=abs(x - y) > self.step * 1e-6,
            box_clip=c != y,
            delta=c - x,
        )


class Top:
    def __init__(self, data, proxy, t):
        self.t, self.proxy = t, proxy
        self.seed = 42 + CLASSES[t]
        schema, rows, db, x = data.blocks[t]
        # No test tensors enter the study. Reuse the verified training scaler.
        block = data.topology(t)
        self.names = block.names
        self.ds = {k: block.sets[k] for k in ("train", "val")}
        rules = schema["parameters"]
        mask = np.array([r["sampling_scale"] == "log" for r in rules])
        self.j = int((~mask).sum())
        require(
            [p["sampling_scale"] for p in rules]
            == ["linear" if n.endswith("_m") else "log" for n in self.names]
            and mask[self.j :].all()
            and not mask[: self.j].any(),
            t,
        )
        boxes = schema["sampling_boxes"]
        require({n.split("/")[0] for n in boxes} == {"4A", "4B"}, "AB domains")
        train = self.ds["train"].si
        mu, sd = train.mean(0), train.std(0)
        require(
            np.allclose(mu, block.scaler.mean_, rtol=1e-13, atol=0)
            and np.allclose(sd, block.scaler.scale_, rtol=1e-13, atol=0),
            "scaler",
        )
        self.dom = d = Domain(boxes, [p.get("step") or 0 for p in rules], sd)
        for n, lo, hi in [
            ("rlf_ohm", 125, 1000),
            ("clf_f", 1e-14, 1.2e-13),
            ("rl_ohm", 75, 600),
        ]:
            if n in self.names and (n != "rl_ohm" or t == "CTLE-IND"):
                k = self.names.index(n)
                require(
                    np.allclose([d.lo[k], d.hi[k]], [lo, hi], atol=0, rtol=1e-10), n
                )
        self.inputs = {}
        coverage = {}
        for split, ds in self.ds.items():
            y = ds.si
            c, audit = d.project(y)
            require(
                (y > 0).all()
                and np.allclose(c, y, rtol=1e-9, atol=0)
                and not audit["joint_out"].any(),
                split,
            )
            trans = y.copy()
            trans[:, mask] = np.log(y[:, mask])
            if split == "train":
                mt, st = trans.mean(0), trans.std(0)
                require(np.all(st > 0) and np.isfinite(st).all(), t)
            mixed = (trans - mt) / st
            inv = mixed * st + mt
            inv[:, mask] = np.exp(inv[:, mask])
            require(np.allclose(inv, y, rtol=1e-12, atol=0), split)
            coverage[split] = dict(
                n=len(y),
                covered=int((~audit["joint_out"]).sum()),
                OP_pass=int(ds.rows.numeric_op_pass.sum()),
            )
            self.inputs[split] = (
                ds.tensors[0].to(DEV),
                ds.tensors[1].to(DEV),
                gpu(mixed),
                gpu(ds.input_magnitude_db),
            )
        self.mu, self.sd, self.mt, self.st, self.lo, self.hi, self.a, self.b = map(
            gpu, (mu, sd, mt, st, d.lo, d.hi, d.a, d.b)
        )
        self.stats = dict(
            **block.stats,
            log=mask.tolist(),
            mixed_mean=mt.tolist(),
            mixed_scale=st.tolist(),
            lower=d.lo.tolist(),
            upper=d.hi.tolist(),
            step=d.step.tolist(),
            boxes=boxes,
            skipped=np.array(d.names)[d.skip].tolist(),
            coverage=coverage,
            identity=block.identity,
        )
        graph = read(data.root / t / "graph.json")
        self.graph = SimpleNamespace(
            x=gpu(graph["x"]).float(),
            edge_index=torch.tensor(graph["edge_index"], device=DEV),
            flat_edge_attrs=list(graph["edge_attr_dict"].values()),
            param_names=self.names,
            batch=torch.zeros(len(graph["x"]), dtype=torch.long, device=DEV),
        )
        point = gpu(train[0]).float().requires_grad_()
        gen = proxy.regenerate(copy(self.graph), point, param_templates=proxy.templates)
        counts = dict.fromkeys(self.names, 0)
        for attr, edge in zip(
            self.graph.flat_edge_attrs, gen.edge_features, strict=True
        ):
            for field, val in zip(
                proxy.templates[edge["type"].split("_")[0]], edge["params"], strict=True
            ):
                symbol = attr["parametric_attrs"].get(field)
                if symbol:
                    k = self.names.index(symbol)
                    grad = torch.autograd.grad(val, point, retain_graph=True)[0]
                    require(
                        torch.equal(grad, torch.eye(len(point), device=DEV)[k])
                        and val == point[k],
                        symbol,
                    )
                    counts[symbol] += 1
                else:
                    require(val == attr["numeric_attrs"][field], "fixed edge")
        require(min(counts.values()) > 0, t)
        self.stats["symbol_slots"] = counts
        self.hz = data.hz

    def predict(self, si):
        def one(point):
            g = self.proxy.regenerate(
                copy(self.graph), point.float(), param_templates=self.proxy.templates
            )
            return self.proxy.model(g)[0]

        return torch.vmap(one)(si) * self.proxy.sd + self.proxy.mean

    def decode(self, o, a):
        j = self.j
        if o in (0, 4):
            return self.mu + self.sd * a, a
        if o == 2:
            z = self.mt + self.st * a
            return torch.cat([z[:, :j], z[:, j:].exp()], 1), a
        p = a.double().sigmoid()
        lin = self.lo + (self.hi - self.lo) * p
        if o == 1:
            return lin, (lin - self.mu) / self.sd
        ll = self.lo[j:].log()
        log = ll + (self.hi[j:].log() - ll) * p[:, j:]
        return torch.cat([lin[:, :j], log.exp()], 1), (
            torch.cat([lin[:, :j], log], 1) - self.mt
        ) / self.st

    def bound(self, raw):
        return (
            ((self.lo - raw) / self.sd).relu().square()
            + ((raw - self.hi) / self.sd).relu().square()
        ).mean()

    def fresh(self):
        seed_everything(self.seed)
        return UniSizeNet(self.t, len(self.names), **CFG["model"]).to(DEV)
