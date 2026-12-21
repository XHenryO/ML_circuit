"""Acceptance tests run before freezing the formal plan."""

from time import perf_counter

import numpy as np
import pandas as pd
import torch

from oxf_core import (
    CFG,
    CLASSES,
    DEV,
    OLD,
    ROOT,
    Domain,
    Top,
    ck,
    gpu,
    host,
    read,
    require,
    sha,
    tensor_hash,
)
from oxf_engine import Engine, components, same, trace_proxy
from train.baseline import run_epoch


def projection():
    d = Domain(
        {"a": [[1.3, 2.0]], "b": [[0.9, 1.1]], "empty": [[2.1, 2.2]]}, [1.0], np.ones(1)
    )
    x = np.array([[1.32], [1.5], [1.9]])
    y, a = d.project(x)
    require(
        y[:, 0].tolist() == [1.0, 2.0, 2.0]
        and a["old_point_diff"].tolist() == [True, False, False]
        and np.array_equal(d.project(y)[0], y)
        and d.skip.tolist() == [False, False, True],
        "grid priority",
    )
    return dict(
        raw=x.tolist(),
        candidate=y.tolist(),
        legacy_different=a["old_point_diff"].tolist(),
    )


def transform(top):
    n = len(top.names)
    a = gpu([[-1000.0] * n, [0.0] * n, [1000.0] * n])
    for o in (1, 3):
        y, _ = top.decode(o, a)
        require(
            torch.allclose(y[0], top.lo, rtol=1e-12, atol=0)
            and torch.allclose(y[2], top.hi, rtol=1e-12, atol=0)
            and ((y[1] > top.lo) & (y[1] < top.hi)).all(),
            str(o),
        )
    x = gpu(top.ds["train"].si)
    require(
        torch.allclose(top.decode(2, top.inputs["train"][2])[0], x, rtol=1e-12, atol=0),
        "O2",
    )
    out = torch.stack([top.lo - top.sd, top.hi + top.sd]).requires_grad_()
    grad = torch.autograd.grad(top.bound(out), out)[0]
    require(
        top.bound((top.lo + top.hi) / 2) == 0
        and (grad[0] < 0).all()
        and (grad[1] > 0).all()
        and (torch.autograd.grad(out.clamp(top.lo, top.hi).sum(), out)[0] == 0).all(),
        "O4/clamp",
    )
    cand, _ = top.dom.project(host(top.decode(2, a[1:2])[0]))
    require(np.array_equal(cand, top.dom.project(cand)[0]), "idempotent")


def norm(grads):
    return torch.linalg.vector_norm(
        torch.stack([g.double().norm() for g in grads])
    ).item()


def calibrate(top):
    model = top.fresh().eval()
    x, z, m, h = (v[:256] for v in top.inputs["train"])
    raw, _, p, _, _, d, _ = components(top, 0, model(x), z, m, h, 1.0, top.predict)
    lam = p.item() / max(d.item(), 1e-8)
    norms = {
        k: norm(torch.autograd.grad(v, tuple(model.parameters()), retain_graph=True))
        for k, v in dict(
            param=p, freq=d, weighted_freq=lam * d, total=p + lam * d
        ).items()
    }
    require(
        all(np.isfinite(v) and v > 0 for v in [lam, d.item(), *norms.values()]),
        "lambda",
    )
    return dict(
        P0=p.item(),
        D0=d.item(),
        lam=lam,
        grad=norms,
        first256=top.ds["train"].rows.uid[:256].tolist(),
        initial=tensor_hash(model.state_dict()),
    )


def direction(top, o):
    model = top.fresh().eval()
    x, z, m, h = (v[:1] for v in top.inputs["train"])
    # A probe-only bias shift places the real input at a=0 without changing the Jacobian.
    with torch.no_grad():
        model.output.bias.sub_(model(x)[0])
    a = model(x)

    def objective(v):
        y = top.decode(o, v)[0]
        require(((y > top.lo) & (y < top.hi)).all(), "probe not interior")
        return (top.predict(y.clamp(top.lo, top.hi)) - h).square().mean()

    f = objective(a)
    a.retain_grad()
    f.backward()
    g = a.grad.double()
    direction = g / g.norm()
    eps = 0.001
    with torch.no_grad():
        fd = (
            (
                objective(a.double() + eps * direction)
                - objective(a.double() - eps * direction)
            )
            / (2 * eps)
        ).item()
    analytic = g.norm().item()
    ratio = abs(fd - analytic) / analytic
    rec = dict(
        output=model.output.weight.grad.norm().item(),
        trunk=model.input[0].weight.grad.norm().item(),
        fd=fd,
        analytic=analytic,
        relative=ratio,
    )
    require(
        all(
            np.isfinite(v) and v > 0
            for v in [fd, analytic, rec["output"], rec["trunk"]]
        )
        and ratio < 0.08,
        str(rec),
    )
    return rec


def one_step(top, trial, cal, path):
    lam = cal["lam"]
    e = Engine(top, trial, lam, {}, path)
    require(e.initial == cal["initial"], "seed")
    s = ck.rng_state(DEV)
    result = host(e.step())
    require(
        np.isfinite(result).all() and tensor_hash(e.model.state_dict()) != e.initial,
        "update",
    )
    rng = ck.rng_state(DEV)
    model = top.fresh()
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    ck.restore_rng(s, DEV)
    x, z, m, h = e.batch
    if trial == "O0_F0":
        outputs = []
        handle = model.register_forward_hook(
            lambda mdl, args, a: outputs.append(a.detach())
        )
        loader = type("Single", (list,), {"dataset": range(32)})([(x, z)])
        loss = run_epoch(model, loader, DEV, opt)
        handle.remove()
        require(torch.equal(e.out[2], outputs[0]), "historical forward")
    else:
        a = model(x)
        require(torch.equal(a, e.out[2]), "paired dropout")
        terms = components(top, e.o, a, z, m, h, e.lam, top.predict)
        loss = terms[-1].item()
        terms[-1].backward()
        opt.step()
    require(
        loss == result[6]
        and same(rng, ck.rng_state(DEV))
        and same(model.state_dict(), e.model.state_dict())
        and all(
            torch.equal(p.grad, q.grad)
            for p, q in zip(model.parameters(), e.model.parameters())
        ),
        "step " + trial,
    )
    top.proxy.check()
    return dict(
        base=float(result[3]), loss=loss, exact_forward_grad_adam=True, rng=True
    )


def restore(top, cal, path):
    trial = "O0_F1"
    args = (top, trial, cal["lam"], dict(smoke=True, t=top.t), path)
    e = Engine(*args)
    e.epoch(64)
    ck.save(path / "last.pt", e.state())
    e.epoch(64)
    saved = torch.load(path / "last.pt", map_location="cpu", weights_only=True)
    a = e.state()
    b = Engine(*args, state=saved)
    b.epoch(64)
    other = b.state()
    for state in [a, other]:
        state["history"] = [
            {k: v for k, v in r.items() if k != "seconds"} for r in state["history"]
        ]
    for k, v in a.items():
        require(same(v, other[k]), "resume " + k)
    return list(a)


def replay(top):
    ds, pr = top.ds["val"], top.proxy
    ii = ds.rows.position.to_numpy()
    y = gpu(ds.si)
    with torch.no_grad():
        pred = host(top.predict(y))
        diff = float(abs(pr.pred[ii] - pred).max())
        bat = host(top.predict(torch.cat([y[:1], y[70:101]])))
        one = host(top.predict(y[:1]))
        shift = float(max(abs(bat[0] - one[0]).max(), abs(pred[0] - one[0]).max()))
    require(
        np.array_equal(pr.true[ii], ds.input_magnitude_db) and max(shift, diff) < 1e-4,
        "archive replay",
    )
    r = np.sqrt(((pred - ds.input_magnitude_db) ** 2).mean(1))
    q1, q3 = np.quantile(r, [0.25, 0.75])
    fence = q3 + 1.5 * (q3 - q1)
    frame = ds.rows[
        [
            "topology",
            "uid",
            "position",
            "core_target",
            "numeric_op_pass",
            "stage",
            "sample_id",
        ]
    ].copy()
    frame["reference_db"], frame["fence"], frame["difficulty"] = (
        r,
        fence,
        np.where(r > fence, "Difficult", "Regular"),
    )
    return (
        frame,
        dict(
            max_diff=diff,
            batch_shift=shift,
            fence=float(fence),
            difficult=int((r > fence).sum()),
        ),
        pred,
    )


def test(data, pr, folder):
    old = read(OLD) if OLD.exists() else {}
    allinfo, frames, curves = {}, [], {}
    for t in CLASSES:
        tic = perf_counter()
        top = Top(data, pr, t)
        path = folder / t
        path.mkdir(parents=True)
        hist = dict(available=False)
        if t in old and (ROOT / old[t]).exists():
            block = data.topology(t)
            _, state = ck.load(ROOT / old[t], block, CFG, DEV)
            hist = dict(
                available=True,
                path=old[t],
                epoch=state["epoch"],
                sha=sha(ROOT / old[t]),
            )
        frame, ref, pred = replay(top)
        frames.append(frame)
        curves[t] = pred
        transform(top)
        top.fx = trace_proxy(top)
        cal = calibrate(top)
        grads, steps = {}, {}
        for o in range(5):
            grads[str(o)] = direction(top, o)
            a, b = (f"O{o}_F{j}" for j in (0, 1))
            for trial in (a, b):
                steps[trial] = one_step(top, trial, cal, path)
            require(steps[a]["base"] == steps[b]["base"], "paired base")
        checked = restore(top, cal, path)
        pr.check()
        allinfo[t] = dict(
            historical=hist,
            reference=ref,
            scaler=top.stats,
            calibration=cal,
            gradients=grads,
            steps=steps,
            resume_equal_except_wall_time=checked,
            seconds=perf_counter() - tic,
        )
        print(t, hist.get("epoch"), ref, cal["lam"], "OK", flush=True)
    frame = pd.concat(frames, ignore_index=True)
    r = frame.reference_db
    require(
        len(r) == frame.uid.nunique() == 2000
        and abs(r.mean() - 0.4654090475) < 1e-5
        and abs(np.sqrt((r * r).mean()) - 0.7560614374) < 1e-5,
        "aggregate",
    )
    return allinfo, frame, curves
