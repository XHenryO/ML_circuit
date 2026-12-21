"""Phase 1. Reuse ab01 training, evaluation and graph capture without changing ab01."""

import ast
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from oxf_core import (
    CFG,
    DEV,
    REP,
    ROOT,
    Top,
    Proxy,
    UniSizeNet,
    ck,
    read,
    require,
    sha,
    tensor_hash,
    seed_everything,
    fingerprint,
)
from oxf_engine import Engine, components, evaluate, same, trace_proxy
from oxf_tests import replay
from oxf import load_state
from scale_release import Release

C = read(ROOT / "configs/reg01.json")
T = C["topology"]
L = C["lambda"]
OUT = ROOT / "results/unisize" / C["task"] / C["study"]
BASE = ROOT / "reports" / C["task"] / C["study"]
PLAN = BASE / "plan.json"
HIST = ROOT / "results/unisize/UNISIZE-AB-OXF-01/ab01/O2_F1/CTLE-RC/run_ab01_26"


def csv(p):
    return pd.read_csv(p, float_precision="round_trip")


def setup():
    seed_everything(44)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)
    p = read(REP / "plan.json")
    require(
        sha(REP / "plan.json") == C["ab_plan"] and p["config"] == CFG, "historical plan"
    )
    for root, files in [(ROOT, p["code"]), (REP, p["files"])]:
        for f, h in files.items():
            require(sha(root / f) == h, f)
    row = p["index"][25]
    idx = csv(REP / "run_index.csv").set_index("id").loc[26]
    require(
        row["lam"]
        == L
        == idx.lam
        == csv(REP / "tables/lambda.csv").set_index("topology").loc[T, "lam"]
        and row["trial"] == C["trial"] == "O2_F1"
        and row["seed"] == 44
        and ROOT / row["run"] == HIST
        and idx.run == row["run"],
        "historical run",
    )
    hashes = ast.literal_eval(idx.hashes)
    for f, h in hashes.items():
        require(sha(HIST / f) == h, f)
    data = Release(CFG)
    pr = Proxy(data)
    require(
        data.identity == read(REP / "preflight.json")["source"]
        and pr.info["files"]["best.pt"] == C["gnn"]
        and set(data.rows.stage) == {"4A", "4B"},
        "AB release",
    )
    top = Top(data, pr, T)
    require(
        top.stats == read(HIST / "scaler.json")
        and tensor_hash(top.fresh().state_dict()) == idx.initial
        and top.j == 2,
        "AB scaler/init",
    )
    group, ref, pred = replay(top)
    frozen = csv(REP / "groups.csv").query("topology==@T").reset_index(drop=True)
    require(
        frozen.uid.equals(group.uid)
        and np.array_equal(frozen.reference_db, group.reference_db)
        and frozen.difficulty.value_counts().to_dict()
        == {"Regular": 480, "Difficult": 20},
        "groups",
    )
    old = read(HIST / "metrics.json")
    h = csv(HIST / "history.csv")
    require(
        len(h) == 300
        and h.z_mse.argmin() + 1 == idx.best_param == 30
        and h.candidate_mean.argmin() + 1 == idx.best_freq == 44,
        "historical best",
    )
    for key in old:
        s = load_state(HIST, read(HIST / "config.json"), key)
        m = top.fresh()
        m.load_state_dict(s["model"], strict=True)
        val, arr = evaluate(top, m, 2, "val")
        require(
            val == old[key]["val"] and np.array_equal(arr["uid"], frozen.uid),
            "historical replay " + key,
        )
    require(len(top.ds["train"]) == 4000 and len(top.ds["val"]) == 500, "counts")
    audit = dict(
        source=data.identity,
        proxy=pr.info,
        scaler=top.stats,
        reference=ref,
        counts=dict(
            train=4000, val=500, test_identity_only=500, regular=480, difficult=20
        ),
        uid_sha={k: fingerprint(x.rows.uid.tolist()) for k, x in top.ds.items()},
        historical=dict(
            row=row,
            hashes=hashes,
            first_loss=h.total[0],
            best_param=h.z_mse.min(),
            best_freq=h.candidate_mean.min(),
            last_param=h.z_mse.iloc[-1],
            last_freq=h.candidate_mean.iloc[-1],
        ),
    )
    top.fx = trace_proxy(top)
    top.historical = h
    return top, audit, frozen, pred


def make(row):
    seed_everything(row["seed"])
    return UniSizeNet(T, 8, **row["model"]).to(DEV)


def rows():
    result = []
    for variant, (width, drop, opt, decay) in C["variants"].items():
        for seed in C["seeds"]:
            name = f"{variant}_s{seed}"
            model = dict(CFG["model"], hidden_dim=width, dropout=drop)
            r = dict(
                name=name,
                variant=variant,
                seed=seed,
                model=model,
                optimizer=opt,
                weight_decay=decay,
                run=f"{variant}/{T}/seed_{seed}",
            )
            m = make(r)
            r.update(
                initial=tensor_hash(m.state_dict()),
                parameters=sum(p.numel() for p in m.parameters() if p.requires_grad),
                model_bytes=sum(p.nbytes for p in m.state_dict().values()),
            )
            result.append(r)
    return result


def extra(train, val):
    d = {}
    for label, x in [("train_eval", train), ("val", val)]:
        values = dict(
            original_z_mse=x["z_mse"],
            original_z_rmse=x["z_mse"] ** 0.5,
            mixed_parameter_loss=x["val_param"],
            frequency_loss=x["val_freq"],
            full_frequency_rmse=x["candidate_mean"],
            core_frequency_rmse=x["candidate_core_mean"],
            continuous_frequency_rmse=x["continuous_mean"],
            out_of_bound_rate=x["val_clamp"],
            joint_out_rate=x["val_joint_out"],
            total_loss=x["val_param"] + L * x["val_freq"],
        )
        d.update({label + "_" + k: v for k, v in values.items()})
    d.update(
        parameter_generalization_gap=val["z_mse"] - train["z_mse"],
        frequency_generalization_gap=val["candidate_mean"] - train["candidate_mean"],
    )
    return d


class Reg(Engine):
    def __init__(self, top, row, path, state=None):
        self.ident = row
        self.top, self.path, self.o, self.lam, self.trial = top, path, 2, L, "O2_F1"
        # Recreate the historical CPU DataLoader stream for every width.
        self.model = make(row)
        self.initial = tensor_hash(self.model.state_dict())
        require(self.initial == row["initial"], "initial tensors")
        if row["model"]["hidden_dim"] != 256:
            make(dict(row, model=CFG["model"]))
        self.opt = getattr(torch.optim, row["optimizer"])(
            self.model.parameters(), lr=1e-4, weight_decay=row["weight_decay"]
        )
        self.sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.opt, T_max=300, eta_min=1e-6
        )
        self.history, self.best = [], {}
        if state is not None:
            require(
                state["identity"] == row
                and state["initial"] == self.initial
                and state["scaler"] == top.stats,
                "resume identity",
            )
            self.model.load_state_dict(state["model"], strict=True)
            self.opt.load_state_dict(state["optimizer"])
            self.sched.load_state_dict(state["scheduler"])
            self.history, self.best = list(state["history"]), dict(state["best"])
            require(
                self.sched.last_epoch == len(self.history) == state["epoch"]
                and self.sched.get_last_lr()[0] == self.opt.param_groups[0]["lr"]
                and torch.equal(state["sampler"], state["rng"]["cpu"]),
                "restore phase",
            )
            ck.restore_rng(state["rng"], DEV)
        self.batch = tuple(x[:32].clone() for x in top.inputs["train"])
        self.capture()

    def state(self):
        s = super().state()
        return dict(
            **s,
            sampler=s["rng"]["cpu"],
            scaler=self.top.stats,
            optimizer_steps=len(self.history) * 125,
            training=CFG["training"]
            | dict(
                seed=self.ident["seed"],
                optimizer=self.ident["optimizer"],
                weight_decay=self.ident["weight_decay"],
                loss="O2_F1",
                lam=L,
            ),
        )

    def full_epoch(self):
        tic = time.perf_counter()
        keys = super().epoch()
        r = self.history[-1]
        rng = ck.rng_state(DEV)
        tr, _ = evaluate(self.top, self.model, 2, "train")
        require(same(rng, ck.rng_state(DEV)) and not self.model.training, "eval RNG")
        r.update(
            extra(tr, r),
            optimizer_steps=125 * r["epoch"],
            learning_rate=r["lr"],
            gradient_norm=r["grad_norm"],
            train_online_total_loss=r["total"],
            train_online_parameter_loss=r["param"],
            train_online_frequency_loss=r["freq"],
            epoch_time=time.perf_counter() - tic,
        )
        require(
            all(np.isfinite(v) for v in r.values() if not isinstance(v, str)), "finite"
        )
        return keys


def smoke(top, row, path):
    e = Reg(top, row, path)
    m = e.model
    drops = [u for u in m.modules() if isinstance(u, nn.Dropout)]
    require(
        len(drops) == 5
        and all(d.p == row["model"]["dropout"] for d in drops)
        and m.blocks[0].attention.dropout == 0
        and m.output.out_features == 8,
        "architecture",
    )
    x, z, y, h = e.batch
    m.eval()
    require(torch.equal(m(x), m(x)) and not any(u.training for u in drops), "eval mode")
    m.train()
    # Two replays without an optimizer step must match two eager stochastic passes.
    rng = ck.rng_state(DEV)
    outputs = []
    for _ in range(2):
        e.cg.replay()
        outputs.append(e.out[2].clone())
    require(not torch.equal(*outputs), "replayed dropout")
    ck.restore_rng(rng, DEV)
    for out in outputs:
        a = m(x)
        require(torch.equal(a, out) and a.shape == (32, 8), "eager dropout")
    terms = components(top, 2, a, z, y, h, L, top.predict)
    fg = torch.autograd.grad(terms[-2], tuple(m.parameters()), retain_graph=True)
    norm = torch.stack([g.norm() for g in fg]).norm().item()
    grads = torch.autograd.grad(terms[-1], tuple(m.parameters()))
    require(
        np.isfinite(norm)
        and norm > 0
        and all(
            torch.isfinite(g).all() and torch.equal(g, p.grad)
            for g, p in zip(grads, m.parameters())
        ),
        "gradient",
    )
    if row["optimizer"] == "AdamW":
        opt = e.opt
        require(
            len(opt.param_groups) == 1
            and len(opt.param_groups[0]["params"]) == len(list(m.parameters())),
            "AdamW group",
        )
        before = [p.detach().clone() for p in m.parameters()]
        opt.zero_grad(set_to_none=False)
        opt.step()
        factor = 1 - 1e-4 * row["weight_decay"]
        # 1-1e-8 rounds to 1 in FP32. Verify the configured update in both precisions.
        require(
            all(torch.equal(p, q * factor) for p, q in zip(m.parameters(), before)),
            "AdamW factor",
        )
        probe = nn.Parameter(torch.ones(1, dtype=torch.float64, device=DEV))
        probe.grad = torch.zeros_like(probe)
        torch.optim.AdamW([probe], lr=1e-4, weight_decay=row["weight_decay"]).step()
        require(probe.item() == factor < 1, "decay probe")
    e = Reg(top, row, path)
    e.epoch(64)
    require(tensor_hash(e.model.state_dict()) != e.initial, "update")
    ck.save(path / "resume.pt", e.state())
    e.epoch(64)
    f = Reg(
        top,
        row,
        path,
        torch.load(path / "resume.pt", weights_only=True, map_location="cpu"),
    )
    f.epoch(64)
    for a in [e, f]:
        for r in a.history:
            r.pop("seconds")
    require(same(e.state(), f.state()), "resume")
    top.proxy.check()
    return dict(
        freq_grad=norm,
        dropout_exact=True,
        resume_exact=True,
        proxy_frozen=True,
        adamw_fp32_first_factor=float(np.float32(1 - 1e-4 * row["weight_decay"])),
    )
