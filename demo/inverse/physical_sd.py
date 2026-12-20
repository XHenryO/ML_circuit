"""Read-only decoder for this run's fixed SD PSF layout. Never a Cadence entry point."""

import json
import shutil
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np


def decode(folder):
    ac, dc, op = [(folder / "psf" / f).read_bytes() for f in ("acResp.ac", "dcOp.dc", "dcOpInfo.info")]
    assert len(ac) == 714744 and len(dc) == 3676 and len(op) in (25060, 25068)
    # Sweep record + 24 complex traces. Check IDs and the signal names in order.
    assert all(n in ac[2724:3400] for n in (b"net3", b"net4", b"Vout+", b"Vout-"))

    def col(off, kind=">d"):
        return np.ndarray((1201,), dtype=kind, buffer=ac, offset=3696 + off, strides=(592,))

    assert (col(4, ">i4") == 257).all()
    v = []
    for j in range(2, 6):
        off = 16 + j * 24
        assert (col(off + 4, ">i4") == 258 + j).all()
        v.extend([col(8), col(off + 8), col(off + 16)])
    z = np.stack(v, 1)
    fields = {"dc_analysis": 1, "ac_analysis": 1}
    for key, pos in zip(
        ["i_vdd_a", "vdd_v", "vin_p_v", "vin_n_v", "vout_p_v", "vout_n_v", "vsource1_v", "vsource2_v"],
        [2688, 2740, 2768, 2796, 2828, 2860, 2888, 2916],
    ):
        fields[key] = struct.unpack_from(">d", dc, pos)[0]
    for n in ("M2", "M3", "I8", "I9"):
        pos = op.rindex(b"\0\0\0\2" + n.encode()) + 4
        if n.startswith("I"):
            fields["i_bias" + str(int(n[1]) - 7) + "_a"] = struct.unpack_from(">d", op, pos + 8)[0]
            continue
        fields[n + ".path"] = n
        fields[n + ".region"] = struct.unpack_from(">I", op, pos + 940)[0]
        for key, offset in zip(
            [
                "vgs",
                "vds",
                "vbs",
                "vgd",
                "vgb",
                "vth",
                "vdsat",
                "id",
                "gm",
                "gds",
                "gmbs",
                "cgs",
                "cgd",
                "cdb",
            ],
            [32, 40, 48, 56, 72, 80, 88, 384, 96, 104, 112, 168, 160, 208],
        ):
            fields[n + "." + key] = struct.unpack_from(">d", op, pos + offset)[0]
    return z, fields


def recover(root, folder):
    sys.path.insert(0, str(root / "script"))
    from types import ModuleType
    from unittest.mock import patch

    # Windows has no POSIX lock module. Only pure collection and OP predicates are used.
    with patch.dict(sys.modules, {"fcntl": ModuleType("fcntl")}):
        import sd_ctle_stage4b as stage
    topo = json.loads((root / "dataset/setup/stage4/SD-CTLE/stage4b/topology.json").read_text())
    controls = sorted(folder.parent.glob("S4A_*/record.json"))
    assert len(controls) >= 25
    for rec in controls:
        p = rec.parent
        ac, dc = decode(p)
        np.testing.assert_array_equal(ac, np.loadtxt(p / "ac.tsv"))
        ref = dict(line.split() for line in (p / "dc.tsv").read_text().splitlines())
        assert dc == {k: v if k.endswith(".path") else float(v) for k, v in ref.items()}, p.name
    ac, dc = decode(folder)
    with tempfile.TemporaryDirectory() as temp:
        dest = Path(temp)
        for name in ["parameters.json", "execution.json", "spectre.log", "console.log", "extraction.log"]:
            shutil.copyfile(folder / name, dest / name)
        np.savetxt(dest / "ac.tsv", ac, delimiter="\t")
        (dest / "dc.tsv").write_text("".join(f"{k}\t{v}\n" for k, v in dc.items()))
        _, mos, circuit, val, h = stage.core.collect(dest, topo)
        val["numeric_op_pass"] = stage.numeric_op_ok(val)
    assert val["ac_data_pass"] == "pass" and h is not None
    return ac, h, {"circuit_op": circuit, "validation": val, "mos_op": mos, "launch_count": 1}
