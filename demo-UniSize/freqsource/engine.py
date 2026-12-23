"""Frozen forward passes, captured training, fixed-weight diagnostics."""

import time
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader
from oxf_engine import KEYS, components, same
from oxf_core import ck, DEV, host, gpu, require, tensor_hash, fingerprint
import reg_engine as reg
from .core import PROX, RULES, T, frozen


@torch.no_grad()
def accelerators(t):
    # Equal batch shape to REG-01 (2 x 500 or 8 x 1000).
    from torch.fx.experimental.proxy_tensor import make_fx

    t.fast = {}
    for p in PROX:
        x = gpu(t.ds["train"].si[:1000])
        fn = t.forward_db[p]
        y = fn(x)
        if p != "modelc":
            fx = make_fx(lambda u: fn(u), _error_on_data_dependent_ops=False)(x)
            fx.graph.eliminate_dead_code()
            fx.recompile()
        else:
            fx = t.graphs[p]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                fx(x)
        torch.cuda.current_stream().wait_stream(stream)
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg, stream=stream):
            out = fx(x)

        def run(v, cg=cg, x=x, out=out, fx=fx):
            x.copy_(v)
            cg.replay()
            return out.clone()

        for start in [0, 1000]:
            u = gpu(t.ds["train"].si[start : start + 1000])
            require(torch.equal(run(u), fn(u)), p + " eval capture")
        t.fast[p] = run


@torch.no_grad()
def evaluate(t, m, src, lam, split, independent=False):
    m.eval()
    ds = t.ds[split]
    x, _, mix, _ = t.inputs[split]
    a = torch.cat([m(chunk) for chunk in x.split(256)])
    raw, z = t.decode(2, a)
    cont = raw.clamp(t.lo, t.hi)
    y, v = host(raw), host(cont)
    c, au = t.dom.project(y)
    zz = (((y - ds.si) / t.dom.scale) ** 2).mean(1)
    clamp = y != v
    boundary = (
        np.isclose(c, t.dom.lo, rtol=1e-9, atol=0)
        | np.isclose(c, t.dom.hi, rtol=1e-9, atol=0)
    ).any(1)
    arr = dict(
        output=host(a),
        raw=y,
        continuous=v,
        candidate=c,
        z=zz,
        clamp=clamp,
        boundary=boundary,
        **au,
    )
    d = dict(
        z=(((y - ds.si) / t.dom.scale) ** 2).mean(),
        param=(z - mix).square().mean().item(),
        outside=clamp.any(1).mean(),
        clamp=clamp.mean(),
        joint=au["joint_out"].mean(),
        projection=(c != y).any(1).mean(),
        distance=np.sqrt(au["distance2"]).mean(),
        boundary=boundary.mean(),
        box_clip=au["box_clip"].any(1).mean(),
    )
    inputs = torch.cat([cont, gpu(c)])
    core = (t.hz >= 1e10) & (t.hz <= 4e10)
    fns = t.forward_db if independent else t.fast
    for p in PROX:
        db = host(torch.cat([fns[p](u) for u in inputs.split(1000)])).reshape(
            2, len(ds), 200
        )
        err = (db - ds.input_magnitude_db) ** 2
        full = np.sqrt(err.mean(2))
        d[p + "_mse"] = (full[0] ** 2).mean()
        d[p + "_full"] = full[1].mean()
        d[p + "_core"] = np.sqrt(err[1][:, core].mean(1)).mean()
        arr[p] = db[1]
    d["freq"] = d.get(src + "_mse", 0.0)
    d["total"] = d["param"] + lam * d["freq"]
    return {split + "_" + k: float(v) for k, v in d.items()}, arr


class Source(reg.Reg):
    def capture(self):
        self.lam = self.ident["lam"]
        self.trial = "O2_" + self.ident["variant"]
        self.top.fx = self.top.graphs[self.ident["source"]]
        super().capture()
        require(
            set(self.model.parameters()) == set(self.opt.param_groups[0]["params"]),
            "optimizer",
        )

    def state(self):
        st = super().state()
        st["training"].update(loss=self.trial, lam=self.lam)
        return st

    def cycle(self):
        tic = time.perf_counter()
        t = self.top
        self.model.train()
        order = torch.cat(list(DataLoader(range(4000), batch_size=32, shuffle=True)))
        stats = []
        for i, ii in enumerate(order.to(DEV).split(32)):
            for src, dst in zip(t.inputs["train"], self.batch):
                torch.index_select(src, 0, ii, out=dst)
            stats.append(self.step())
        s = host(torch.stack(stats))
        require(np.isfinite(s).all(), "nonfinite step")
        e = len(self.history) + 1
        rec = dict(
            epoch=e,
            lr=self.opt.param_groups[0]["lr"],
            steps=125 * e,
            uid_sha=fingerprint(t.ds["train"].rows.uid.iloc[order.numpy()].tolist()),
            grad_max=float(s[:, -1].max()),
            **{
                "online_" + k: v
                for k, v in zip(KEYS, host(torch.stack(stats).mean(0)).tolist())
            },
        )
        torch.empty((), dtype=torch.int64).random_()
        rng = ck.rng_state(DEV)
        rec["rng_sha"] = tensor_hash(dict(cpu=rng["cpu"], cuda=rng["cuda"]))
        for split in ["val", "train"]:
            d, _ = evaluate(t, self.model, self.ident["source"], self.lam, split)
            rec.update(d)
        require(
            same(rng, ck.rng_state(DEV))
            and all(np.isfinite(v) for v in rec.values() if not isinstance(v, str)),
            "eval or RNG",
        )
        for k in ["param", "z", "total", "freq"] + [p + "_full" for p in PROX]:
            rec["gap_" + k] = rec["val_" + k] - rec["train_" + k]
        old = t.old[self.ident["seed"]].iloc[e - 1]
        require(
            all(rec[k] == old[k] for k in ["lr", "uid_sha", "rng_sha"]), f"pairing {e}"
        )
        if self.ident["variant"] == "F1":
            for k, v in [
                ("online_param", "param"),
                ("online_freq", "freq"),
                ("online_total", "total"),
                ("val_z", "z_mse"),
                ("val_gnn01_full", "candidate_mean"),
                ("train_gnn01_full", "train_eval_full_frequency_rmse"),
            ]:
                require(rec[k] == old[v], f"historical {e} {k} {rec[k]} vs {old[v]}")
        rec["seconds"] = time.perf_counter() - tic
        self.sched.step()
        self.history.append(rec)
        keys = []
        for k, col in RULES.items():
            if k not in self.best or rec[col] < self.history[self.best[k] - 1][col]:
                keys.append(k)
                self.best[k] = e
        return keys


def norm(v):
    return torch.linalg.vector_norm(v).item()


def cos(u, v):
    return torch.nn.functional.cosine_similarity(u, v, dim=0).item()


def diagnose(t, row, path):
    e = Source(t, row, path)
    m = e.model
    order = torch.cat(list(DataLoader(range(4000), batch_size=32, shuffle=True)))
    for src, dst in zip(t.inputs["train"], e.batch):
        torch.index_select(src, 0, order[:32].to(DEV), out=dst)
    x, z, mix, h = e.batch
    rng = ck.rng_state(DEV)
    e.cg.replay()
    out = e.out[2].clone()
    grads = torch.cat([p.grad.flatten() for p in m.parameters()])
    e.cg.replay()
    require(not torch.equal(e.out[2], out), "dropout")
    ck.restore_rng(rng, DEV)
    a = m(x)
    require(torch.equal(a, out), "eager")
    fn = t.forward_db.get(row["source"])
    raw, cont, p, _, _, f, total = components(t, 2, a, z, mix, h, e.lam, fn)

    def grad(y):
        return torch.cat(
            [
                g.flatten()
                for g in torch.autograd.grad(
                    y, tuple(m.parameters()), retain_graph=True
                )
            ]
        )

    u = grad(p)
    w = grad(total)
    v = grad(f) if e.lam else u * 0
    require(
        torch.equal(grads, w)
        and torch.isfinite(w).all()
        and (e.lam or torch.equal(w, u)),
        "backward",
    )
    n = sum(p.numel() for p in m.output.parameters())
    require(not e.lam or min(norm(v[-n:]), norm(v[:-n])) > 0, "output and body")
    if row["variant"] == "F1":
        old = reg.Reg(t, row, path)
        for dst, src in zip(old.batch, e.batch):
            dst.copy_(src)
        ck.restore_rng(rng, DEV)
        old.cg.replay()
        require(
            torch.equal(old.out[2], a)
            and torch.equal(
                grads, torch.cat([p.grad.flatten() for p in old.model.parameters()])
            ),
            "R2 batch",
        )
    return dict(
        name=row["name"],
        at="first_batch",
        initial=e.initial,
        dropout_output=tensor_hash({"out": out}),
        parameter=p.item(),
        frequency=f.item(),
        weighted=e.lam * f.item(),
        param_norm=norm(u),
        freq_norm=norm(v),
        output_norm=norm(v[-n:]),
        body_norm=norm(v[:-n]),
        cosine=cos(u, v) if e.lam else None,
        ratio=e.lam * norm(v) / norm(u),
        weighted_over_total=e.lam * norm(v) / norm(w),
        clamp=(raw != cont).double().mean().item(),
    )


def differences(t):
    ds = t.ds["val"]
    dist = np.minimum(
        (ds.si - t.dom.lo) / t.dom.scale, (t.dom.hi - ds.si) / t.dom.scale
    ).min(1)
    ix = np.r_[dist.argsort()[-4:], dist.argsort()[:4]]
    base = gpu(ds.si[ix])
    dirs = {}
    rows = []
    for p, fn in t.forward_db.items():
        x = base.clone().requires_grad_()
        w = torch.linspace(0.4, 1.6, 200, device=DEV, dtype=x.dtype)

        def scalar(y):
            return (fn(y) * w).mean(1)

        a = scalar(x)
        g = host(torch.autograd.grad(a.sum(), x)[0] * x)
        # d response / d log(SI), central relative perturbations.
        r = 1e-5 if p == "modelc" else 0.0005
        step = torch.eye(8, device=DEV, dtype=x.dtype)[:, None, :] * r
        with torch.no_grad():
            fd = (
                host(
                    (
                        scalar((base * (1 + step)).flatten(0, 1))
                        - scalar((base * (1 - step)).flatten(0, 1))
                    )
                    / (2 * r)
                )
                .reshape(8, -1)
                .T
            )
        dirs[p] = g
        for i, j in enumerate(ix):
            rel = float(np.linalg.norm(fd[i] - g[i]) / np.linalg.norm(g[i]))
            rows.append(
                dict(
                    proxy=p,
                    uid=ds.rows.uid.iloc[j],
                    kind="interior" if i < 4 else "boundary",
                    step=r,
                    relative=rel,
                    **{"grad_" + k: v for k, v in zip(t.names, g[i])},
                    **{"fd_" + k: v for k, v in zip(t.names, fd[i])},
                )
            )
        print(p, "FD", max(r["relative"] for r in rows if r["proxy"] == p))
    for i, row in enumerate(rows):
        for p in PROX:
            row["cos_" + p] = cos(gpu(dirs[row["proxy"]][i % 8]), gpu(dirs[p][i % 8]))
    frame = pd.DataFrame(rows)
    require(
        np.isfinite(frame.relative).all() and frame.relative.max() < 0.06, "FD gradient"
    )
    return frame
