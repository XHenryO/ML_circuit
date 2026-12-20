"""Train-only neighbourhoods, effective boxes and two fixed CTLE-Path cases."""

import json

import numpy as np
import pandas as pd

from inverse.stratified_analysis import CASES, DB, RUN, SIM, G, M, N, R, csv, db


def investigate(out, x, z):
    def write(path, frame):
        pd.DataFrame(frame).to_csv(path, index=False)

    tables = out / "tables"
    split = csv(DB / "splits.csv").set_index("uid")
    starts = csv(RUN / "all_starts.csv")
    history = csv(RUN / "optimization_history.csv")
    assert len(starts) == 240 and len(history) == 48240 and starts.selected.sum() == 80
    assert (starts.iterations == 200).all()
    boundary = []
    compact = []
    density = []
    neighbours = []
    for top, g in x.groupby("topology"):
        cfg = json.loads((DB / top / "design.json").read_text(encoding="utf8"))
        fields = cfg["order"]
        specs = {v["field"]: v for v in cfg["parameters"]}
        log = np.array([specs[k]["sampling_scale"] == "log" for k in fields])

        def arr(y, fields=fields):
            if isinstance(y, str):
                y = json.loads(y)
            return np.array([y[k] for k in fields])

        def transform(y, log=log):
            return np.where(log, np.log(y), y)

        base = np.array([[specs[k][s] for k in fields] for s in ["min", "max"]])
        bot, up = transform(base)

        def global_z(y, bot=bot, up=up):
            return (transform(y) - bot) / (up - bot)

        pool = split[
            (split.topology == top) & (split.split == "train") & split.ac_valid & split.numeric_op_pass
        ]
        selected = set(pool.index)
        if top == "CTLE-Path":
            selected.update(g[g.short.isin(CASES)].target_uid)
        idx = set(split.loc[list(selected)].merged_row)
        frame = csv(
            DB / top / "dataset.csv",
            usecols=["uid", *fields],
            skiprows=lambda i, idx=idx: i != 0 and i - 1 not in idx,
        ).set_index("uid")
        assert set(frame.index) == selected
        vals = frame.loc[pool.index, fields].to_numpy()
        points = global_z(vals)
        domains = {}
        for key, w in pool.groupby(["stage", "sampling_group"]):
            stage, label = key
            custom = cfg["sampling"][stage]["groups"][label]["bounds_si"]
            limits = []
            for j, k in enumerate(fields):
                b = custom.get(k, base[:, j])
                limits.append([b["lower"], b["upper"]] if isinstance(b, dict) else b)
            conf = np.array(limits).T
            v = frame.loc[w.index, fields].values
            domains[key] = (conf, np.array([np.maximum(v.min(0), conf[0]), np.minimum(v.max(0), conf[1])]))

        def box(r, domains=domains, frame=frame, log=log):
            conf, domain = domains[r.init_stage, r.init_group]
            lo, hi = transform(domain)
            span = hi - lo
            init = arr(r.init_si)
            final = arr(r.quantized_si)
            assert np.array_equal(init, arr(frame.loc[r.init_uid]))
            z0 = np.clip((transform(init) - lo) / np.where(span == 0, 1, span), 0, 1)
            zl = np.maximum(z0 - 0.12, 0)
            zh = np.where(span == 0, 0, np.minimum(z0 + 0.12, 1))
            actual = np.array([arr(r.local_min_si), arr(r.local_max_si)])
            raw = lo + np.array([zl, zh]) * span
            np.testing.assert_allclose(actual, np.where(log, np.exp(raw), raw), rtol=1e-9, atol=0)
            return conf, domain, actual, init, final, zl, zh

        for r in starts[starts.topology == top].itertuples():
            box(r)
        if top == "CTLE-Path":
            with np.load(DB / top / "ac_response.npz") as ac:
                row = pool.merged_row.values
                assert np.array_equal(ac["sample_ids"][row], pool.index)
                low = z["frequency_hz"] <= 1e8
                train_h = ac["H_real"][row][:, low] + 1j * ac["H_imag"][row][:, low]
                train_lf = db(train_h)
                train_sign = train_h[:, 0].real < 0
        for uid, u in g.groupby("target_uid"):
            r1 = u[u.method == R].iloc[0]
            r2 = u[u.method == G].iloc[0]
            desc = {
                "target_uid": uid,
                "short": r1.short,
                "topology": top,
                "random_stage": r1.init_stage,
                "opt_stage": r2.init_stage,
                "random_group": r1.init_group,
                "opt_group": r2.init_group,
            }
            limits = []
            for row in (r1, r2):
                conf, dom, lim, init, final, _, _ = box(row)
                limits.append(lim)
                span = np.diff(transform(dom), axis=0)[0]
                displacement = (transform(final) - transform(init)) / np.where(span == 0, 1, span)
                for j, k in enumerate(fields):
                    boundary.append(
                        dict(
                            **desc,
                            method=row.method,
                            candidate_uid=row.candidate_uid,
                            field=k,
                            source_stage=row.init_stage,
                            source_group=row.init_group,
                            initial=init[j],
                            final=final[j],
                            delta=final[j] - init[j],
                            abs_delta=abs(final[j] - init[j]),
                            relative=final[j] / init[j] - 1,
                            global_delta=(global_z(final) - global_z(init))[j],
                            local_delta=displacement[j],
                            base_min=base[0, j],
                            base_max=base[1, j],
                            configured_min=conf[0, j],
                            configured_max=conf[1, j],
                            domain_min=dom[0, j],
                            domain_max=dom[1, j],
                            local_min=lim[0, j],
                            local_max=lim[1, j],
                            train_min=vals[:, j].min(),
                            train_max=vals[:, j].max(),
                            inside_train=vals[:, j].min() * (1 - 1e-9)
                            <= final[j]
                            <= vals[:, j].max() * (1 + 1e-9),
                            at_bound=np.isclose(final[j], lim[:, j], rtol=1e-9, atol=0).any(),
                        )
                    )
            v, w = limits
            overlap = np.minimum(v[1], w[1]) >= np.maximum(v[0], w[0]) * (1 - 1e-10)
            equal = np.isclose(v, w, rtol=1e-9, atol=0).all(0)
            compact.append(
                dict(
                    **desc,
                    dimensions=len(fields),
                    same_group=r1.init_group == r2.init_group,
                    same_stage=r1.init_stage == r2.init_stage,
                    same_box=equal.all(),
                    same_dims=equal.sum(),
                    disjoint_dims=(~overlap).sum(),
                    disjoint_fields=",".join(np.array(fields)[~overlap]),
                )
            )
        for i, r in g.iterrows():
            v = arr(r.quantized_si)
            dist = np.sqrt(((points - global_z(v)) ** 2).mean(1))
            np.testing.assert_allclose(dist.min(), r.nearest_train_rms, atol=1e-10)
            ii = dist.argsort()[:20]
            row = {
                "candidate_uid": r.candidate_uid,
                "method": r.method,
                "topology": top,
                "short": r.short,
                "n_train": len(pool),
                "d1": dist.min(),
                "d5": dist[ii[4]],
                "d20": dist[ii[-1]],
                "n_005": (dist <= 0.05).sum(),
                "n_010": (dist <= 0.10).sum(),
                "n_015": (dist <= 0.15).sum(),
                "norm_move": np.sqrt(np.mean((global_z(v) - global_z(arr(r.init_si))) ** 2)),
                "boundaries": r.boundary_count,
                "actual": r.true1201_full,
                "surrogate": r.surrogate200_full,
            }
            if top == "CTLE-Path":
                curve = z["spectre"][i, low]
                dl = np.sqrt(((train_lf - db(curve)) ** 2).mean(1))
                row.update(
                    train_negative=train_sign.sum(),
                    nearest20_negative=train_sign[ii].sum(),
                    nearest20_opposite=(train_sign[ii] != (curve[0].real < 0)).sum(),
                    lf_min=dl.min(),
                    lf_within_1=(dl <= 1).sum(),
                    lf_nearest20_min=dl[ii].min(),
                    lf_gain_100khz=db(curve[0]),
                    nearest20_min_db=train_lf[ii, 0].min(),
                    nearest20_max_db=train_lf[ii, 0].max(),
                    historical_difficulty=r.difficulty_rmse_db,
                    nearest20_pred_lf_rmse=np.sqrt(np.mean((train_lf[ii, 0] - z["pred_db"][i, 0]) ** 2)),
                )
                for k in ii:
                    neighbours.append(
                        {
                            "candidate_uid": r.candidate_uid,
                            "train_uid": pool.index[k],
                            "distance": dist[k],
                            "phase": np.angle(train_h[k, 0], deg=True),
                            "gain_db": train_lf[k, 0],
                            "lf_rmse": dl[k],
                            "negative_real": train_sign[k],
                        }
                    )
            density.append(row)
        if top == "CTLE-Path":
            cases(out, g, frame, fields, z, starts, history, box, boundary)
    write(tables / "parameter_boundary_comparison.csv", compact)
    write(tables / "effective_bounds.csv", boundary)
    write(tables / "training_density.csv", density)
    write(tables / "path_neighbours.csv", neighbours)


def cases(out, g, frame, keys, z, starts, history, box, boundary):
    f = z["frequency_hz"]
    ix = z["indices"]
    top = "CTLE-Path"
    data = SIM / top / "data"
    mos = csv(data / "mos_op.csv")
    op = csv(data / "circuit_op.csv")
    # Only recorded Train starts for historical OP and the two explicitly requested targets for offline diagnosis.
    selected = g[g.short.isin(CASES)]
    allowed = set(selected.init_uid) | set(selected.target_uid)

    def local(name):
        path = DB / top / name
        idx = csv(path, usecols=["uid"]).uid
        use = set(idx.index[idx.isin(allowed)])
        return csv(path, skiprows=lambda i: i != 0 and i - 1 not in use)

    hist_m = local("mos_op.csv")
    hist_op = local("op_data.csv")
    for name in CASES:
        u = g[g.short == name].set_index("method", drop=False)
        opt = u.loc[G]
        cid = opt.candidate_uid
        folder = out / "abnormal_cases" / cid
        folder.mkdir(exist_ok=True)
        assert len(u) == 3 and u.ac_valid.all()

        def save(fn, v, folder=folder):
            pd.DataFrame(v).to_csv(folder / (fn + ".csv"), index=False)

        params = pd.DataFrame(boundary)
        params = params[params.target_uid == opt.target_uid].copy()
        params["target_si"] = params.field.map(frame.loc[opt.target_uid])
        params["nn_si"] = params.field.map(json.loads(u.loc[N].quantized_si))
        save("parameter_comparison", params)
        rows = {}
        lf = []
        states = []
        ids = dict(
            target=opt.target_uid,
            **{m + "_init": u.loc[m].init_uid for m in [R, G]},
            **{m: u.loc[m].candidate_uid for m in M},
        )
        for label, uid in ids.items():
            if label in M:
                dev = mos[mos.sample_id == uid]
                dc = op[op.sample_id == uid]
                status = u.loc[label].op
                assert dc.i_ibiass1_a.item() == json.loads(u.loc[label].quantized_si)["ibiass_a"]
            else:
                dev = hist_m[hist_m.uid == uid]
                dc = hist_op[hist_op.uid == uid]
                status = (
                    "pass"
                    if label != "target"
                    else (
                        "pass"
                        if csv(RUN / "targets.csv").set_index("target_uid").loc[uid, "numeric_op_pass"]
                        else "fail"
                    )
                )
            assert len(dev) == 4 and len(dc) == 1
            for _, d in dev.iterrows():
                states.append(
                    dict(
                        curve=label,
                        reference_uid=uid,
                        op=status,
                        **{k: v for k, v in dc.iloc[0].items() if k != "uid"},
                        **{k: v for k, v in d.items() if k not in ("uid", "sample_id")},
                    )
                )
        save("op_comparison", states)
        rows["hz"] = f
        rows["prediction_index"] = np.isin(np.arange(len(f)), ix)
        curves = {"target": z["target"][int(opt.prediction_row)]}
        for m in M:
            i = int(u.loc[m].prediction_row)
            h = z["spectre"][i]
            curves[m] = h
            if m != N:
                curves[m + "_init"] = z["initial"][i]
            for suff, q in [("pred_db", z["pred_db"][i]), ("residual_db", z["pred_db"][i] - db(h[ix]))]:
                a = np.full(len(f), np.nan)
                a[ix] = q
                rows[m + "_" + suff] = a
        for label, h in curves.items():
            phase = np.angle(h, deg=True)
            for k, v in [
                ("real", h.real),
                ("imag", h.imag),
                ("db", db(h)),
                ("wrapped_deg", phase),
                ("unwrapped_deg", np.rad2deg(np.unwrap(np.angle(h)))),
            ]:
                rows[label + "_" + k] = v
            lf.append(
                {
                    "curve": label,
                    "real": h[0].real,
                    "imag": h[0].imag,
                    "amplitude": abs(h[0]),
                    "db": db(h[0]),
                    "phase": phase[0],
                    "delta_target_deg": np.angle(h[0] / curves["target"][0], deg=True),
                    "delta_init_deg": np.angle(h[0] / curves[label + "_init"][0], deg=True)
                    if label in [G, R]
                    else np.nan,
                    "lf_min_db": db(h[f <= 1e8]).min(),
                    "real_sign_changes_lf": np.count_nonzero(np.diff(np.sign(h[f <= 1e8].real))),
                }
            )
        save("frequency_response", rows)
        save("low_frequency", lf)
        summary = []
        traces = []
        ss = starts[starts.target_uid == opt.target_uid]
        for _, r in ss.iterrows():
            q = history[
                (history.target_uid == opt.target_uid)
                & (history.method == r.method)
                & (history.start == r.start)
            ].copy()
            assert np.array_equal(q.iteration, np.arange(201)) and q.loss_db2.argmin() == r.best_iteration
            _conf, _domain, _lim, _initial, _final, low, high = box(r)
            v = q[["z_" + k for k in keys]].values
            grad = q[["grad_" + k for k in keys]].values
            assert np.isfinite(grad).all()
            at = np.isclose(v, low, rtol=0, atol=1e-8) | np.isclose(v, high, rtol=0, atol=1e-8)
            q["at_bounds"] = at.sum(1)
            q["grad_norm"] = np.linalg.norm(grad, axis=1)
            q["move_rms"] = np.sqrt(np.mean((v - v[0]) ** 2, axis=1))
            q["bound_names"] = [",".join(np.array(keys)[mask]) for mask in at]
            traces.append(q.dropna(axis=1, how="all"))
            summary.append(
                dict(
                    **r.to_dict(),
                    step200_loss=q.loss_db2.iloc[-1],
                    grad_start=q.grad_norm.iloc[0],
                    grad_end=q.grad_norm.iloc[-1],
                    max_grad=q.grad_norm.max(),
                    max_bounds=q.at_bounds.max(),
                    move_end=q.move_rms.iloc[-1],
                    first_bound=int(q[q.at_bounds > 0].iteration.min()) if at.any() else np.nan,
                    best_bound=q.at_bounds.iloc[r.best_iteration],
                    loss_quant_delta=r.loss_db2 - r.continuous_loss_db2,
                )
            )
            if r.selected:
                assert (
                    r.init_uid == u.loc[r.method].init_uid and r.quantized_si == u.loc[r.method].quantized_si
                )
        save("optimization_summary", summary)
        save("trajectory", pd.concat(traces))
