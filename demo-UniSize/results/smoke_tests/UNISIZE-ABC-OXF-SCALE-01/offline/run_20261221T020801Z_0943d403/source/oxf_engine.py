"""Fixed 32-row forward/backward capture. Adam and epoch state stay eager."""

import time

import numpy as np
import torch
from torch.fx.experimental.proxy_tensor import make_fx
from torch.utils.data import DataLoader

from oxf_core import CFG, DEV, ck, fingerprint, gpu, host, require, tensor_hash

KEYS = [
    "param",
    "bound",
    "weighted_bound",
    "base",
    "freq",
    "weighted_freq",
    "total",
    "clamp_element",
    "clamp_uid",
    "raw_joint_out",
    "continuous_joint_out",
    "zero_outside_fraction",
    "grad_norm",
]
BEST = {"best_freq": "candidate_mean", "best_param": "z_mse"}


def direct(x):
    return x.detach().clone()


def same(x, y):
    if isinstance(x, dict):
        return x.keys() == y.keys() and all(same(v, y[k]) for k, v in x.items())
    if isinstance(x, (tuple, list)):
        return len(x) == len(y) and all(same(a, b) for a, b in zip(x, y))
    return torch.equal(x, y) if torch.is_tensor(x) else x == y


def trace_proxy(top):
    # Constants (including graph count=1 in vmap) are topology-only.
    y = gpu(top.ds["train"].si[:32]).requires_grad_()
    f = make_fx(lambda x: top.predict(x), _error_on_data_dependent_ops=False)(y)
    f.graph.eliminate_dead_code()
    f.recompile()
    for i in (0, 32):
        x = gpu(top.ds["train"].si[i : i + 32]).requires_grad_()
        a, b = top.predict(x), f(x)
        require(
            torch.equal(a, b)
            and torch.equal(
                torch.autograd.grad(a.square().mean(), x)[0],
                torch.autograd.grad(b.square().mean(), x)[0],
            ),
            "proxy trace mismatch",
        )
    return f


def components(top, o, a, z, mixed, db, lam, predict):
    raw, output = top.decode(o, a)
    param = (
        torch.nn.functional.mse_loss(output.float(), z)
        if o in (0, 4)
        else (output - (mixed if o in (2, 3) else z.double())).square().mean()
    )
    cont = raw.clamp(top.lo, top.hi)
    bound = top.bound(raw)
    base = param + bound if o == 4 else param
    freq = (predict(cont) - db).square().mean() if lam else base.new_zeros(())
    return raw, cont, param, bound, base, freq, base + lam * freq if lam else base


def joint_out(top, x):
    return ~(
        (x[:, None] >= top.a * (1 - 1e-10)) & (x[:, None] <= top.b * (1 + 1e-10))
    ).all(2).any(1)


class Engine:
    def __init__(self, top, trial, lam, ident, path, state=None, capture=True):
        self.top, self.trial, self.ident, self.path = top, trial, ident, path
        self.o, self.lam = int(trial[1]), lam if trial.endswith("1") else 0.0
        self.model = top.fresh()
        self.initial = tensor_hash(self.model.state_dict())
        tr = CFG["training"]
        self.opt = torch.optim.Adam(
            self.model.parameters(), lr=tr["lr"], weight_decay=tr["weight_decay"]
        )
        self.sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.opt, T_max=300, eta_min=tr["eta_min"]
        )
        self.history = []
        self.best = {}
        if state:
            require(
                state["identity"] == ident and state["initial"] == self.initial,
                "resume identity",
            )
            self.model.load_state_dict(state["model"], strict=True)
            self.opt.load_state_dict(state["optimizer"])
            self.sched.load_state_dict(state["scheduler"])
            self.history, self.best = list(state["history"]), dict(state["best"])
            require(
                self.sched.last_epoch == len(self.history) == state["epoch"]
                and self.opt.param_groups[0]["lr"] == self.sched.get_last_lr()[0],
                "phase",
            )
            ck.restore_rng(state["rng"], DEV)
        self.batch = tuple(t[:32].clone() for t in top.inputs["train"])
        if capture:
            self.capture()

    def backward(self):
        top = self.top
        self.opt.zero_grad(set_to_none=True)
        x, z, m, h = self.batch
        a = self.model(x)
        raw, cont, p, b, base, f, total = components(
            top, self.o, a, z, m, h, self.lam, top.fx
        )
        total.backward()
        with torch.no_grad():
            norm = torch.linalg.vector_norm(
                torch.stack(
                    torch._foreach_norm(list(v.grad for v in self.model.parameters()))
                )
            )
            cl = raw != cont
            stats = torch.stack(
                [
                    p,
                    b,
                    b if self.o == 4 else b * 0,
                    base,
                    f,
                    f * self.lam,
                    total,
                    cl.double().mean(),
                    cl.any(1).double().mean(),
                    joint_out(top, raw).double().mean(),
                    joint_out(top, cont).double().mean(),
                    cl.double().mean(),
                    norm,
                ]
            )
            return stats, raw.detach(), a.detach()

    def capture(self):
        rng = ck.rng_state(DEV)
        self.model.train()
        self.top.proxy.check()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.backward()
        torch.cuda.current_stream().wait_stream(stream)
        self.cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.cg, stream=stream):
            self.out = self.backward()
        ck.restore_rng(rng, DEV)

    def step(self):
        self.cg.replay()
        self.opt.step()
        return direct(self.out[0])

    def epoch(self, n=4000):
        top = self.top
        tic = time.perf_counter()
        self.model.train()
        require(not top.proxy.model.training, "proxy training")
        lr = self.opt.param_groups[0]["lr"]
        order = torch.cat(list(DataLoader(range(n), batch_size=32, shuffle=True)))
        batches = order.to(DEV).split(32)
        stats = []
        for i, ii in enumerate(batches):
            for src, dst in zip(top.inputs["train"], self.batch):
                torch.index_select(src, 0, ii, out=dst)
            stats.append(self.step())
            if not torch.isfinite(stats[-1]).all().item():
                self.fault(i, host(ii))
        # Maintain the historical sampler stream (one validation iterator seed).
        torch.empty((), dtype=torch.int64).random_()
        train = dict(zip(KEYS, host(torch.stack(stats).mean(0)).tolist()))
        if not self.lam:
            train["freq"] = None
        rows = top.ds["train"].rows
        rec = dict(
            epoch=len(self.history) + 1,
            lr=lr,
            uid_sha=fingerprint(rows.uid.iloc[order.numpy()].tolist()),
            rng_sha=tensor_hash(
                dict(cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state())
            ),
            **train,
        )
        metrics, _ = evaluate(top, self.model, self.o, "val", 500 if n == 4000 else 64)
        rec.update(metrics)
        rec["val_weighted_freq"] = self.lam * rec["val_freq"]
        rec["val_weighted_bound"] = rec["val_bound"] if self.o == 4 else 0.0
        rec["val_total"] = (
            rec["val_param"] + rec["val_weighted_freq"] + rec["val_weighted_bound"]
        )
        self.sched.step()
        rec["seconds"] = time.perf_counter() - tic
        self.history.append(rec)
        changed = []
        for k, col in BEST.items():
            if k not in self.best or rec[col] < self.history[self.best[k] - 1][col]:
                self.best[k] = rec["epoch"]
                changed.append(k)
        return changed

    def fault(self, i, idx):
        ck.save(
            self.path / "fault.pt",
            dict(
                epoch=len(self.history) + 1,
                batch=i,
                uid=self.top.ds["train"].rows.uid.iloc[idx].tolist(),
                parameters=self.top.names,
                inputs=self.batch,
                out=self.out,
                grad={k: p.grad for k, p in self.model.named_parameters()},
            ),
        )
        raise FloatingPointError(
            f"epoch {len(self.history) + 1} batch {i} see fault.pt"
        )

    def state(self):
        return dict(
            epoch=len(self.history),
            history=self.history,
            identity=self.ident,
            best=self.best,
            initial=self.initial,
            model=self.model.state_dict(),
            optimizer=self.opt.state_dict(),
            scheduler=self.sched.state_dict(),
            rng=ck.rng_state(DEV),
        )


@torch.no_grad()
def evaluate(top, model, o, split, n=None):
    model.eval()
    ds = top.ds[split]
    n = n or len(ds)
    x, z, mixed, db = [v[:n] for v in top.inputs[split]]
    a = torch.cat([model(v) for v in x.split(256)])
    raw, output = top.decode(o, a)
    cont = raw.clamp(top.lo, top.hi)
    y, continuous = host(raw), host(cont)
    require(np.isfinite(y).all(), "nonfinite validation raw")
    c, audit = top.dom.project(y)
    response = torch.cat(
        [top.predict(v) for v in torch.cat([cont, gpu(c)]).split(1000)]
    )
    pred = host(response)
    require(np.isfinite(pred).all(), "nonfinite dB")
    target = ds.input_magnitude_db[:n]
    e = np.sqrt(np.mean((pred.reshape(2, n, 200) - target) ** 2, axis=2))
    z2 = ((y - ds.si[:n]) / top.dom.scale) ** 2
    param = (output - (mixed if o in (2, 3) else z)).square().mean().item()
    stats = dict(
        z_mse=float(z2.mean()),
        continuous_mean=float(e[0].mean()),
        candidate_mean=float(e[1].mean()),
        val_param=param,
        val_bound=top.bound(raw).item(),
        val_freq=float((e[0] ** 2).mean()),
        val_clamp=float((y != continuous).mean()),
        val_joint_out=float(audit["joint_out"].mean()),
        val_continuous_out=float((~top.dom.inside(continuous).any(1)).mean()),
        val_corrected=float((c != y).any(1).mean()),
        val_old_point_diff=int(audit["old_point_diff"].sum()),
    )
    core = (top.hz >= 1e10) & (top.hz <= 4e10)
    ce = np.sqrt(
        np.mean((pred.reshape(2, n, 200)[:, :, core] - target[:, core]) ** 2, axis=2)
    )
    for label, full, band in zip(["continuous", "candidate"], e, ce):
        for key, v in [
            ("full", full),
            ("core", band),
            ("both", np.maximum(full, band)),
        ]:
            if key != "both":
                for k, s in zip(
                    ["mean", "median", "p90", "p95", "max", "pooled"],
                    [
                        v.mean(),
                        *np.quantile(v, [0.5, 0.9, 0.95]),
                        v.max(),
                        np.sqrt((v * v).mean()),
                    ],
                ):
                    stats[f"{label}_{key}_{k}"] = float(s)
            for threshold in (0.1, 0.25, 0.5, 1, 2):
                stats[f"{label}_{key}_le{threshold}"] = int((v <= threshold).sum())
    return stats, dict(
        uid=ds.rows.uid.to_numpy(dtype=str)[:n],
        frequency=top.hz,
        truth=ds.si[:n],
        target=target,
        raw=y,
        continuous=continuous,
        candidate=c,
        continuous_db=pred[:n],
        candidate_db=pred[n:],
        **audit,
    )
