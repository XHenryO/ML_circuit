"""Full 32 and 16 row CUDA graphs with distinct gradient buffers, eager Adam."""

import time
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.fx.experimental.proxy_tensor import make_fx
from oxf_core import DEV, host, gpu, ck, require, tensor_hash, fingerprint
from oxf_engine import Engine, KEYS, components, same, trace_proxy
from oxf import atomic
import pandas as pd

RULES = {
    f"best_{kind}_{view}{n}": f"val_{view}_{metric}"
    for kind, metric in [("freq", "candidate_mean"), ("param", "z_mse")]
    for view, n in [("ab", 500), ("abc", 950)]
}


def traces(top):
    top.graphs = {32: trace_proxy(top)}
    for n in (16,):
        x = gpu(top.ds["train"].si[-n:]).requires_grad_()
        f = make_fx(lambda v: top.predict(v), _error_on_data_dependent_ops=False)(x)
        f.graph.eliminate_dead_code()
        f.recompile()
        a, b = f(x), top.predict(x)
        require(
            torch.equal(a, b)
            and torch.equal(
                torch.autograd.grad(a.square().mean(), x)[0],
                torch.autograd.grad(b.square().mean(), x)[0],
            ),
            "tail FX",
        )
        top.graphs[n] = f


@torch.no_grad()
def fixed(top, model, o, save=None):
    was = model.training
    rng = ck.rng_state(DEV)
    model.eval()
    result = {}
    core = (top.hz >= 1e10) & (top.hz <= 4e10)
    for split in ("val", "train"):
        ds = top.ds[split]
        x, _, mix, _ = top.inputs[split]
        n = len(ds)
        views = top.views[split]
        # Keep AB batch sizes and order identical to archived inference.
        order = np.r_[views["ab"], views["c"]]
        idx = torch.tensor(order, device=DEV)
        args = x[idx].split([len(views["ab"]), len(views["c"])])
        a = torch.cat([model(chunk) for sub in args for chunk in sub.split(256)])
        raw, z = top.decode(o, a)
        cont = raw.clamp(top.lo, top.hi)
        y = host(raw)
        c, audit = top.dom.project(y)
        db = ds.input_magnitude_db[order]
        si = ds.si[order]
        # Evaluate contiguous AB and C blocks with continuous and projected parameters.
        responses = []
        for part in [views["ab"], views["c"]]:
            start = 0 if part is views["ab"] else len(views["ab"])
            sl = slice(start, start + len(part))
            inp = torch.cat([cont[sl], gpu(c[sl])])
            responses.append(
                host(torch.cat([top.predict(v) for v in inp.split(1000)])).reshape(
                    2, len(part), 200
                )
            )
        pred = np.concatenate(responses, axis=1)
        require(np.isfinite(pred).all() and np.isfinite(y).all(), "nonfinite eval")
        sq = (pred - db) ** 2
        d = dict(
            z_mse=(((y - si) / top.dom.scale) ** 2).mean(1),
            mixed=host((z - mix[idx]).square().mean(1)),
            freq=sq[0].mean(1),
            candidate_mean=np.sqrt(sq[1].mean(1)),
            core=np.sqrt(sq[1][:, core].mean(1)),
            continuous_mean=np.sqrt(sq[0].mean(1)),
            joint_out=audit["joint_out"],
            clamp=(y != host(cont)).mean(1),
        )
        for view, sl in [
            ("ab", slice(None, len(views["ab"]))),
            ("c", slice(len(views["ab"]), None)),
            ("abc", slice(None)),
        ]:
            v = {k: float(arr[sl].mean()) for k, arr in d.items()}
            v.update(
                z_rmse=v["z_mse"] ** 0.5,
                total=v["mixed"] + top.lam * v["freq"],
                pooled=float(np.sqrt(np.mean(d["candidate_mean"][sl] ** 2))),
                n=len(views[view]),
            )
            result.update({f"{split}_{view}_{k}": b for k, b in v.items()})
        if save:
            np.savez_compressed(
                save / f"{split}.npz",
                uid=ds.rows.uid.to_numpy(str)[order],
                truth=si,
                target=db,
                frequency=top.hz,
                raw=y,
                continuous=host(cont),
                candidate=c,
                continuous_db=pred[0],
                candidate_db=pred[1],
                mixed=d["mixed"],
                **audit,
            )
    model.train(was)
    require(same(rng, ck.rng_state(DEV)), "evaluation RNG")
    return result


class Scale(Engine):
    def __init__(self, top, ident, path, state=None):
        super().__init__(
            top, ident["trial"], top.lam, ident, path, state=state, capture=False
        )
        require(self.initial == ident["initial"], "initial")
        self.caps = {}
        for size in (32, 16):
            self.batch = tuple(t[-size:].clone() for t in top.inputs["train"])
            top.fx = top.graphs[size]
            self.capture()
            self.caps[size] = (
                self.cg,
                self.batch,
                self.out,
                [p.grad for p in self.model.parameters()],
            )
        self.active = None
        self.steps = state["steps"] if state else 0
        self.order = state["order"] if state else None

    def select(self, n):
        if n != self.active:
            self.cg, self.batch, self.out, grads = self.caps[n]
            for p, g in zip(self.model.parameters(), grads):
                p.grad = g
            self.active = n

    def state(self):
        return dict(**super().state(), steps=self.steps, order=self.order)

    def epoch(self, smoke=False):
        tic = time.perf_counter()
        top = self.top
        n = 48 if smoke else 7600
        self.model.train()
        lr = self.sched.get_last_lr()[0]
        epoch = len(self.history) + 1
        self.order = order = torch.cat(
            list(DataLoader(range(n), batch_size=32, shuffle=True))
        )
        require(torch.equal(order.sort().values, torch.arange(n)), "sampler")
        batches = order.to(DEV).split(32)
        require(
            len(batches) == (2 if smoke else 238) and len(batches[-1]) == 16, "tail"
        )
        stats = []
        for i, ii in enumerate(batches, 1):
            self.select(len(ii))
            for src, dst in zip(top.inputs["train"], self.batch):
                torch.index_select(src, 0, ii, out=dst)
            stats.append(self.step())
            self.steps += 1
            if self.steps == 37500:
                require((epoch, i) == (158, 134), "match step")
                s = self.state()
                s.update(
                    batch=i,
                    partial_epoch=epoch,
                    lr=lr,
                    fixed=fixed(top, self.model, self.o),
                    partial_stats=torch.stack(stats),
                )
                ck.save(self.path / "step37500.pt", s)
        torch.empty((), dtype=torch.int64).random_()
        data = host(torch.stack(stats))
        require(np.isfinite(data).all() and data[-1, -1] > 0, "batch metrics")
        online = dict(zip(KEYS, ((data[:-1].sum(0) * 32 + data[-1] * 16) / n).tolist()))
        rec = dict(
            epoch=epoch,
            steps=self.steps,
            lr=lr,
            uid_sha=fingerprint(top.ds["train"].rows.uid.iloc[order.numpy()].tolist()),
            rng_sha=tensor_hash(
                dict(cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state())
            ),
            **online,
        )
        if not smoke:
            atomic(
                self.path / "batches" / f"{epoch:03d}.csv",
                pd.DataFrame(data, columns=KEYS).assign(
                    batch=np.arange(1, 239), n=[32] * 237 + [16]
                ),
            )
        rec.update(fixed(top, self.model, self.o))
        self.sched.step()
        rec["seconds"] = time.perf_counter() - tic
        self.history.append(rec)
        changed = []
        for key, col in RULES.items():
            if key not in self.best or rec[col] < self.history[self.best[key] - 1][col]:
                self.best[key] = epoch
                changed.append(key)
        return changed


def smoke(top, ident, path):
    args = top, ident, path
    e = Scale(*args)
    checks = {}
    for n in (32, 16):
        e.select(n)
        x, z, m, h = e.batch
        rng = ck.rng_state(DEV)
        model = top.fresh()
        model.load_state_dict(e.model.state_dict())
        opt = torch.optim.Adam(model.parameters(), lr=1e-4)
        opt.load_state_dict(
            e.opt.state_dict()
            if not e.opt.state
            else __import__("copy").deepcopy(e.opt.state_dict())
        )
        ck.restore_rng(rng, DEV)
        loss = e.step()
        after = ck.rng_state(DEV)
        ck.restore_rng(rng, DEV)
        a = model(x)
        terms = components(top, e.o, a, z, m, h, top.lam, top.predict)
        fg = torch.autograd.grad(terms[-2], list(model.parameters()), retain_graph=True)
        norm = torch.stack([g.norm() for g in fg]).norm().item()
        terms[-1].backward()
        opt.step()
        require(
            torch.equal(a, e.out[2])
            and terms[-1].item() == loss[6].item()
            and same(after, ck.rng_state(DEV))
            and same(model.state_dict(), e.model.state_dict())
            and all(
                torch.equal(p.grad, q.grad)
                for p, q in zip(model.parameters(), e.model.parameters())
            )
            and np.isfinite(norm)
            and norm > 0,
            "eager/graph mismatch",
        )
        checks[str(n)] = dict(freq_grad=norm, exact=True)
    e = Scale(*args)
    e.epoch(True)
    ck.save(path / "resume.pt", e.state())
    e.epoch(True)
    f = Scale(
        *args,
        state=torch.load(path / "resume.pt", map_location="cpu", weights_only=True),
    )
    f.epoch(True)
    for q in [e, f]:
        for rec in q.history:
            rec.pop("seconds")
    require(same(e.state(), f.state()), "resume")
    top.proxy.check()
    return dict(batches=checks, resume=True, proxy=True)
