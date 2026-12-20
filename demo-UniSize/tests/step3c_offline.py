"""Offline only. Run as a separate process from demo-UniSize. No real launcher."""

import contextlib
import io
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import step3c_physical as p

m = p.new


def rejected(fn, *args):
    try:
        fn(*args)
    except (ValueError, KeyError, FileNotFoundError):
        return
    raise AssertionError("Bad input accepted")


def deck_test(d, rows):
    path = p.RESULTS / "step4a" / p.old.RUN / d.top
    identity = m.read_json(path / "identity.json")
    assert d.dependencies == dict(
        identity["scripts"], **{"inverse_step4a.py": identity["driver"]}
    )
    production = next(path.rglob("input.scs")).read_text()

    def mask(deck):
        return re.sub("^parameters .*$", "parameters", deck, flags=re.M)

    for c in rows:
        path, point = d.attempt("fixed", dict(c, candidate_id=c["candidate_uid"]))
        deck = (path / "input.scs").read_text()
        m.verify_deck(d, deck, point)
        assert mask(deck) == mask(production)
        assert m.read_json(path / "parameters.json") == point
        script = m.ocean_script(d, [path])
        assert "ctleStage4C(" not in script and "ctle4cCall(" not in script
        b = (
            m.HERE / (d.spec["entry"].replace("stage4c", "stage4b") + ".ocn")
        ).read_text(encoding="utf8")
        body = script.partition("procedure(step4aExtract(")[0]
        assert body[body.index("procedure(ctleMatch") : body.rfind(")") + 1] in b


def fixture(d, rows, root, mixed, hz):
    """Synthetic interface payload, explicitly isolated from all published directories."""
    d.out = root / d.top
    ids = [r["candidate_uid"] for r in rows]
    calls = Counter()

    def sim(path, out):
        assert root in path.parents
        i = ids.index(path.name)
        calls[i] += 1
        (path / "psf").mkdir()
        m.save(
            path / "execution.json",
            dict(status="sim_error" if mixed and i == 3 else "completed"),
        )
        (path / "console.log").write_text("TEST ONLY")

    def extract(driver, path, lock):
        i = ids.index(path.name)
        if mixed and i == 4 and not (path / "test_interrupted").exists():
            (path / "test_interrupted").touch()
            raise InterruptedError("TEST ONLY")
        (path / "extracted.txt").write_text("pass")
        (path / "extraction.log").write_text("")
        m.save(path / "ocean_done.json", dict(marker=m.sha(path / "extracted.txt")))

    def collect(path, top):
        cid = path.name
        i = ids.index(cid)
        point = m.read_json(path / "parameters.json")
        valid = dict(
            sample_id=cid,
            run_status="completed",
            dc_success="pass",
            ac_data_pass="pass",
            op_data_pass="fail" if mixed and i == 2 and calls[i] == 1 else "pass",
            numeric_op_pass=(
                {1: "fail", 5: "unknown"}.get(i, "pass") if mixed else "pass"
            ),
        )
        mos = [dict(sample_id=cid, device_name=x["name"]) for x in top["devices"]]
        return (
            point,
            mos,
            dict(sample_id=cid, p_vdd_w=0.001),
            valid,
            1 / (1 + 1j * hz / 1e10),
        )

    with (
        patch.object(d.adapter, "simulate", sim),
        patch.object(m, "extract", extract),
        patch.object(d.adapter, "collect", collect),
        patch.object(d.adapter, "numeric", lambda _: None),
        patch.object(d.adapter, "complete_op", lambda *_: True),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        if mixed:
            try:
                m.simulate(d, rows, None)
            except InterruptedError:
                pass
            else:
                raise AssertionError("Missing interruption")
            cp = d.raw("fixed", ids[0]) / "record.json"
            saved = cp.read_bytes()
            cp.write_bytes(saved.replace(b"S3C_", b"BAD_"))
            rejected(m.simulate, d, rows, None)
            cp.write_bytes(saved)
        attempts = m.simulate(d, rows, None)
        assert m.simulate(d, rows, None) == attempts
        assert [calls[i] for i in range(10)] == (
            [1, 1, 2, 2] + [1] * 6 if mixed else [1] * 10
        )
        m.publish(d, rows, attempts)
        result = m.verify_data(d, rows, d.out / "data")
        m.save(d.out / "summary.json", result)
        m.status(d, rows)
    assert result["launches"] == (12 if mixed else 10)
    physical = p.published(d.out, rows, hz, True)
    if mixed:
        assert (
            physical[ids[1]]["op_pass"] is False and physical[ids[1]]["launches"] == 1
        )
        assert (
            physical[ids[2]]["launches"] == 2 and physical[ids[2]]["technical_success"]
        )
        assert (
            not physical[ids[3]]["technical_success"]
            and physical[ids[5]]["op_pass"] is None
        )
    else:
        assert all(v["technical_success"] and v["op_pass"] for v in physical.values())
    data = d.out / "data"
    csv = data / "sampling_manifest.csv"
    payload = csv.read_bytes()
    csv.write_bytes(payload + b" ")
    rejected(p.published, d.out, rows, hz, True)
    lines = payload.splitlines(keepends=True)
    for invalid in (
        [lines[0], lines[2], lines[1]] + lines[3:],
        lines[:-1],
        [
            lines[0],
            lines[1].replace(
                rows[0]["target_uid"].encode(), rows[1]["target_uid"].encode()
            ),
        ]
        + lines[2:],
    ):
        csv.write_bytes(b"".join(invalid))
        revised = dict(result, data_sha256=m.hash_files(data, d.data_names()))
        for f in (data, d.out):
            m.save(f / "summary.json", revised)
        rejected(p.published, d.out, rows, hz, True)
    csv.write_bytes(payload)
    for f in (data, d.out):
        m.save(f / "summary.json", result)
    return physical


def audit():
    rows, wanted, hz, ix = p.inputs()
    actual = p.history(rows, hz)
    historical = p.score(rows, actual, wanted, hz, ix)
    baseline = pd.read_csv(
        p.ARCHIVE / "candidate_physical_results.csv", float_precision="round_trip"
    ).set_index("candidate_uid")
    peak = 0
    for cid, info in actual.items():
        y = next(r for r in rows if r["candidate_uid"] == cid)
        target = wanted[y["topology"], y["target_uid"]][1]
        db = 20 * np.log10(abs(info["ac"]))
        metrics = p.ev.errors("true1201", db, target, hz) | p.ev.errors(
            "true200", db[ix], target[ix], hz[ix]
        )
        if pd.notna(baseline.loc[cid, "true1201_full"]):
            peak = max(
                peak, max(abs(v - baseline.loc[cid, k]) for k, v in metrics.items())
            )
    assert peak < 1e-8
    print(
        "Step 4A real measurements",
        len(actual),
        "max RMSE deviation",
        peak,
        historical.iloc[:120].source.value_counts().to_dict(),
    )
    with (
        tempfile.TemporaryDirectory(prefix="STEP3C TEST ONLY ") as tmp,
        patch("subprocess.Popen", side_effect=AssertionError("Forbidden process")),
    ):
        root = Path(tmp)
        (root / "TEST_ONLY").touch()
        bad = root / "changed.json"
        bad.write_bytes(m.DEFAULT.read_bytes() + b" ")
        rejected(m.prepare, "sd_ctle", bad, True)
        doc = m.read_json(m.DEFAULT)
        doc["candidates"][0]["candidate_uid"] = "S3C_012"
        rejected(m.validate, doc)
        mixed = {}
        original = set()
        for stem in m.TOPS:
            d, c = m.prepare(stem, m.DEFAULT, True)
            assert d.out == m.EXPERIMENT / m.RUN / d.top and d.out not in original
            original.add(d.out)
            d.out = root / "decks" / d.top
            deck_test(d, c)
            import fcntl

            with (
                (root / "lock").open("a+") as lock,
                patch.multiple(
                    fcntl,
                    create=True,
                    LOCK_EX=2,
                    LOCK_NB=4,
                    flock=lambda *_: (_ for _ in ()).throw(BlockingIOError()),
                ),
            ):
                rejected(m.acquire, lock, d.top)
            fixture(d, c, root / "all-success", False, hz)
            mixed.update(fixture(d, c, root / "mixed", True, hz))
            print(d.top, "10 decks + fixtures PASS")
        # Artificial four-method fixture. No historical results used as model B.
        fake = {
            r["candidate_uid"]: dict(
                ac=1 / (1 + 1j * hz / 1e10),
                op_pass=True,
                technical_success=True,
                power_w=0.001,
                launches=1,
                source="TEST_ONLY",
            )
            for r in rows
        }
        fake.update(mixed)
        frame = p.score(rows, fake, wanted, hz, ix)
        stats, pairs = p.summarize(frame.sample(frac=1, random_state=0))
        b = stats[(stats.scope == "overall") & (stats.method == "UniSizeNet")].iloc[0]
        assert (
            b.completed == 40 and b.technical_failed == b.op_fail == b.op_unknown == 4
        )
        assert (
            pairs[
                (pairs.scope == "overall") & (pairs.method_b == "UniSizeNet")
            ].paired_n
            == 36
        ).all()
        rejected(p.score, rows + [rows[0]], fake, wanted, hz, ix)
        stage = root / "step3c"
        stage.mkdir()
        (root / "mixed").rename(stage / m.RUN)
        with (
            patch.object(p, "RESULTS", root),
            patch.object(p, "RUN", root),
            patch.object(p, "inputs", return_value=(rows, wanted, hz, ix)),
            patch.object(
                p,
                "history",
                return_value={k: v for k, v in fake.items() if k.startswith("S4A_")},
            ),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            p.evaluate()
            assert (
                len(pd.read_csv(root / "physical_analysis/candidate_comparison.csv"))
                == 160
            )
            assert (
                m.read_json(root / "physical_analysis/status.json")["comparison"]
                == "COMPLETE"
            )
        print("TEST ONLY: negative controls, resume, four-way matching PASS")
    return dict(
        history_verified=len(actual),
        history_max_rmse_delta_db=peak,
        historical_sources=historical.iloc[:120].source.value_counts().to_dict(),
    )


if __name__ == "__main__":
    audit()
