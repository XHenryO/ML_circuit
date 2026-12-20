import io
import runpy
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.functional import mse_loss

from data_modules.unisize_dataset import CLASSES, limits
from models.fastkan import FastKANLayer
from models.unisize_net import UniSizeNet
from predict_unisize import export, normalize, predict
from train import checkpoints as ck
from train.baseline import train
from train.classifier import classifier
from train.inputs import SCALER, check_hash
from utils.io_tools import DEMO, ROOT, dump, read, release, require, seed_everything


def rejects(action):
    try:
        action()
    except (ValueError, FileNotFoundError) as exc:
        return str(exc).replace(str(ROOT.parent), "..")
    raise AssertionError("invalid input was accepted")


@torch.inference_mode()
def check_release(data, device):
    cfg = data.cfg
    model = classifier(data, device)
    require(
        not model.training and all(not p.requires_grad for p in model.parameters()),
        "MLP freeze",
    )
    original = runpy.run_path(str(DEMO / "models/mlp_classifier.py"))["MLPClassifier"](
        200, 256, 4
    )
    state = torch.load(
        ROOT / cfg["mlp_run"] / "best.pt", map_location="cpu", weights_only=False
    )
    original.load_state_dict(state["state_dict"], strict=True)
    original.to(device).eval()
    idx = data.ids["test"]
    x = data.x[idx].to(device)
    pred = model(x)
    diff = (pred - original(x)).abs().max().item()
    require(diff == 0, "MLP logits differ")
    y = torch.tensor(data.rows.label.iloc[idx].to_numpy(), device=device)
    order = pred.argsort(dim=1, descending=True)
    top = [
        (order[:, :k] == y[:, None]).any(1).double().mean().item() for k in (1, 2, 3)
    ]
    summary = read(ROOT / cfg["mlp_run"] / "summary.json")
    np.testing.assert_allclose(
        top, [summary["test"][f"top_{k}"] for k in (1, 2, 3)], atol=1e-7
    )
    details = {}
    for t in CLASSES:
        b = data.topology(t)
        training = b.sets["train"]
        np.testing.assert_allclose(
            training.si.mean(0), b.scaler.mean_, rtol=1e-12, atol=0
        )
        np.testing.assert_allclose(
            training.si.std(0), b.scaler.scale_, rtol=1e-12, atol=0
        )
        y_all = np.concatenate([ds.si for ds in b.sets.values()])
        flags = limits(y_all, b.schema)[1]
        details[t] = {
            "stats": b.stats,
            "split": {k: len(v) for k, v in b.sets.items()},
            "op_pass": int(data.rows[data.rows.topology == t].numeric_op_pass.sum()),
            "nominal_exceptions": flags["out_of_range"].sum(0).tolist(),
            "uid_sha": b.identity["uid_sha"],
            "max_roundtrip_relative_error": float(
                np.max(
                    abs(b.scaler.inverse_transform(b.scaler.transform(y_all)) - y_all)
                    / abs(y_all)
                )
            ),
        }
    return {
        "identity": data.identity,
        "total": len(data.rows),
        "counts": {k: len(v) for k, v in data.ids.items()},
        "mlp": {
            "run": cfg["mlp_run"],
            "sha": release(cfg)["best"],
            "epoch": state["epoch"],
            "top_k": top,
            "max_logit_difference": diff,
            "frozen": True,
        },
        "topologies": details,
        "all_features_equal": True,
    }


def check_model(data, t, device):
    seed_everything(42)
    b = data.topology(t, True)
    x, y = [a[:32].to(device) for a in b.sets["train"].tensors]
    # Probe both modes even if the chosen training config uses the single-token reference.
    cfg = data.cfg["model"] | {"attention_mode": "grouped"}
    net = UniSizeNet(t, len(b.names), **cfg).to(device)
    require(
        len({id(v) for v in net.blocks}) == 5
        and sum(isinstance(m, FastKANLayer) for m in net.modules()) == 2
        and sum(isinstance(m, nn.MultiheadAttention) for m in net.modules()) == 1,
        "architecture",
    )
    attn = net.blocks[0].attention
    shapes = {}

    def observe(name):
        def hook(module, args, out):
            z = out[0] if isinstance(out, tuple) else out
            require(torch.isfinite(z).all(), name)
            if isinstance(module, nn.GroupNorm):
                ref = args[0].reshape(len(z), module.num_groups, -1)
                ref = (ref - ref.mean(-1, keepdim=True)) / (
                    ref.var(-1, unbiased=False, keepdim=True) + module.eps
                ).sqrt()
                torch.testing.assert_close(z, ref.reshape_as(z), rtol=1e-4, atol=1e-5)
            if isinstance(module, nn.MultiheadAttention):
                require(
                    z.shape
                    == (len(z), cfg["tokens"], cfg["hidden_dim"] // cfg["tokens"]),
                    "MHA shape",
                )
            else:
                require(z.shape == (len(z), cfg["hidden_dim"]), name)
            shapes.setdefault(name, []).append(list(z.shape))

        return hook

    hooks = [
        m.register_forward_hook(observe(name))
        for name, m in net.named_modules()
        if isinstance(m, (FastKANLayer, nn.GroupNorm, nn.MultiheadAttention))
        or m in net.blocks
        or m is net.input
    ]
    net.eval()
    with torch.no_grad():
        alone = net(x[:1])
        together = net(x)
        require(
            alone.shape == (1, len(b.names)) and together.shape == y.shape,
            "regression shape",
        )
        for h in hooks:
            h.remove()
        gap = float((alone - together[:1]).abs().max())
        torch.testing.assert_close(alone, together[:1], rtol=1e-4, atol=2e-5)
        altered = x.clone()
        altered[1:] = 0
        torch.testing.assert_close(net(altered)[:1], together[:1], rtol=0, atol=1e-6)
        z = net.input(x)
        branch = net.blocks[0].branch
        activity = []
        for layer in (branch[0], branch[2]):
            activity.append(
                float((layer.rbf(layer.norm(z)).amax(-1) > 1e-5).float().mean())
            )
            z = layer(z).relu()
        require(min(activity) > 0.5, "inactive RBF")
        seq = branch(net.input(x)).reshape(len(x), cfg["tokens"], -1)
        weights = attn(seq, seq, seq, average_attn_weights=False)[1]
        require(
            weights.std(-1).mean() > 1e-5 and weights[..., 0, 1].mean() > 0,
            "no feature interaction",
        )
        initial = mse_loss(together, y).item()
    net.train()
    with torch.no_grad():
        seed_everything(42)
        first = net(x)[:1]
        seed_everything(42)
        torch.testing.assert_close(first, net(altered)[:1], rtol=0, atol=1e-6)
    seed_everything(42)
    opt = torch.optim.Adam(net.parameters(), lr=1e-4)
    before = {k: v.detach().clone() for k, v in net.named_parameters()}
    for step in range(12):
        opt.zero_grad(set_to_none=True)
        loss = mse_loss(net(x), y)
        loss.backward()
        if step == 0:
            grads = {k: float(v.grad.norm()) for k, v in net.named_parameters()}
            require(
                all(np.isfinite(n) and n > 0 for n in grads.values()),
                f"invalid gradients {grads}",
            )
            qkv = [float(g.norm()) for g in attn.in_proj_weight.grad.chunk(3)]
            require(min(qkv) > 0, "disconnected QKV")
        opt.step()
    require(
        all(
            torch.isfinite(p).all() and not torch.equal(p, before[k])
            for k, p in net.named_parameters()
        ),
        "missing parameter update",
    )
    with torch.no_grad():
        net.eval()
        out = net(x)
        final = mse_loss(out, y).item()
        require(final < initial, "fixed-batch learning")
        buf = io.BytesIO()
        torch.save(net.state_dict(), buf)
        buf.seek(0)
        clone = UniSizeNet(t, len(b.names), **cfg).to(device).eval()
        clone.load_state_dict(torch.load(buf, map_location=device, weights_only=True))
        delta = float((clone(x) - out).abs().max())
        require(delta == 0, "save/reload error")
        single = (
            UniSizeNet(t, len(b.names), **(cfg | {"attention_mode": "single"}))
            .to(device)
            .eval()
        )
        for n in (1, 32):
            result = single(x[:n])
            require(
                result.shape == y[:n].shape and torch.isfinite(result).all(),
                "single token shape",
            )
        s = single.blocks[0].branch(single.input(x))[:, None, :]
        w = single.blocks[0].attention(s, s, s)[1]
        require(torch.all(w == 1), "single token reference")
    return {
        "parameters": sum(v.numel() for v in net.parameters()),
        "shapes": shapes,
        "grad_norm": grads,
        "qkv_norm": qkv,
        "rbf_active": activity,
        "batch_delta": gap,
        "attention_std": float(weights.std(-1).mean()),
        "single_token_weight": 1,
        "initial": initial,
        "final": final,
        "steps": 12,
        "reload_delta": delta,
    }


def checkpoint_test(data, other, device):
    t = "SD-CTLE"
    b = data.topology(t, True)
    partial = train(data, t, device, True, stop_after=2)
    resumed = train(data, t, device, True, resume=partial / "last.pt")
    uninterrupted = train(data, t, device, True)
    left = ck.inspect_checkpoint(resumed / "last.pt", True)
    right = ck.inspect_checkpoint(uninterrupted / "last.pt", True)
    for key in ("optimizer", "scheduler", "state_dict"):
        torch.testing.assert_close(left[key], right[key], rtol=1e-5, atol=1e-7)
    diff = max(
        float((v - right["state_dict"][k]).abs().max())
        for k, v in left["state_dict"].items()
    )
    path = resumed / "best.pt"
    _, best = ck.load(path, b, data.cfg, device)
    require(best["epoch"] == right["best_epoch"], "best epoch changed")
    negative = {
        "wrong_topology": rejects(
            lambda: ck.load(path, data.topology("CTLE-IND", True), data.cfg, device)
        ),
        "wrong_version": rejects(
            lambda: ck.load(path, other.topology(t, True), other.cfg, device)
        ),
        "wrong_config": rejects(
            lambda: ck.load(path, b, data.cfg | {"model": {}}, device)
        ),
        "smoke_as_formal": rejects(lambda: ck.inspect_checkpoint(path, False)),
        "last_as_best": rejects(
            lambda: ck.load(resumed / "last.pt", b, data.cfg, device)
        ),
        "wrong_input_scaler": rejects(
            lambda: check_hash(other.root / SCALER, data.meta["files"][SCALER])
        ),
        "wrong_dataset": rejects(
            lambda: release(data.cfg | {"dataset_root": other.cfg["dataset_root"]})
        ),
    }

    def altered(p):
        return (
            other.topology(t, True).stats
            if p.name == "parameter_scaler.json"
            else read(p)
        )

    with patch.object(ck, "read", side_effect=altered):
        negative["wrong_output_scaler"] = rejects(
            lambda: ck.load(path, b, data.cfg, device)
        )
    return resumed, {
        "resume_delta": diff,
        "optimizer_scheduler_close": True,
        "negative": negative,
        "partial": partial.name,
        "resumed": resumed.name,
        "continuous": uninterrupted.name,
    }


def routing(data, runs, device, folder):
    registry = {
        t: (r / "best.pt").relative_to(ROOT).as_posix() for t, r in runs.items()
    }
    dump(folder / "registry.json", registry)
    ds = data.topology("SD-CTLE", True).sets["val"]
    response = {
        "quantity": "magnitude_db",
        "frequency_unit": "Hz",
        "normalized": False,
        "frequency_hz": data.hz.tolist(),
        "magnitude_db": ds.input_magnitude_db[0].tolist(),
        "uid": ds.rows.uid.iloc[0],
    }
    dump(folder / "response.json", response)
    x = normalize(data, response)
    require(torch.equal(x, ds.tensors[0][:1]), "normalization")
    errors = [
        rejects(lambda override=override: normalize(data, response | override))
        for override in [
            {"normalized": True},
            {"quantity": "linear"},
            {"frequency_hz": response["frequency_hz"][::-1]},
        ]
    ]
    errors.append(rejects(lambda: predict(data, response, {}, device, smoke=True)))
    expected = {}
    for t in CLASSES:
        block = data.topology(t, True)
        model, _ = ck.load(ROOT / registry[t], block, data.cfg, device)
        with torch.inference_mode():
            z = model(x.to(device)).cpu().numpy().astype(float)[0]
        expected[t] = z * block.scaler.scale_ + block.scaler.mean_
    with torch.inference_mode():
        probs = classifier(data, device)(x.to(device)).softmax(-1)[0]
    order = [list(CLASSES)[i] for i in probs.argsort(descending=True).tolist()]
    for target in [*CLASSES, 1, 2, 3, 4]:
        known = isinstance(target, str)
        selected = [target] if known else order[:target]
        result = predict(
            data,
            response,
            registry,
            device,
            smoke=True,
            topology=target if known else None,
            top_k=1 if known else target,
            process=target == 4,
        )
        require((result["classification"] is None) == known, "classifier bypass")
        require(
            [v["topology"] for v in result["candidates"]] == selected, "wrong routing"
        )
        for v in result["candidates"]:
            t = v["topology"]
            require(
                v["parameter_names"] == data.blocks[t][0]["order"], "wrong target order"
            )
            np.testing.assert_allclose(
                v["raw_prediction_si"], expected[t], rtol=1e-6, atol=0
            )
            if not known:
                require(
                    v["classification_probability"] == float(probs[CLASSES[t]]),
                    "probability",
                )
            if target == 4:
                require(
                    v["processed_validation"]["all_within_default_and_grid"] == 1,
                    "postprocess",
                )
    out = export(result)
    require(
        len(pd.read_csv(out / "parameters.csv")) == 32
        and read(out / "prediction.json") == result,
        "export mismatch",
    )
    return {
        "known": list(CLASSES),
        "top_k": [1, 2, 3, 4],
        "order": order,
        "negative": errors,
        "export": out.relative_to(ROOT).as_posix(),
    }
