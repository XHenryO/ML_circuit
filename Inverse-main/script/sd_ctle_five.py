"""Five exploratory SD-CTLE points using an ADE-exported eight-finger netlist."""
import csv
import hashlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
SPEC = json.loads((ROOT / "sd_ctle_v03.json").read_text(encoding="utf-8"))
CFG = SPEC["config"]
GRID = np.logspace(5, 11, 1201, dtype=np.float64)
RS_VALUES = (100.0, 200.0, 298.1012658, 500.0, 800.0)
ADE_DIR = Path("/home/minlei/simulation/1-ctle/spectre/schematic/netlist")
SECTION = "01_SD_CTLE"


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cadence_env():
    env = os.environ.copy()
    for key in ("LD_LIBRARY_PATH", "LD_PRELOAD"):
        saved = env.pop("CTLE_CADENCE_" + key, None)
        if saved is not None:
            env[key] = saved
    return env


def candidate(index):
    return {
        "sample_id": "SD_%06d" % index,
        "w_finger_m": 1.61e-6, "l_m": 30e-9,
        "rl_ohm": 336.4102564, "rs_ohm": RS_VALUES[index - 1],
        "cs_f": 74.30379747e-15, "ibias_a": 1e-3,
    }


def attribute(text, key):
    found = re.search(r"(?<!\S)" + re.escape(key) + r'\s*=\s*("[^"]*"|\S+)', text)
    return found.group(1).strip('"') if found else None


def set_attribute(text, key, value):
    expression = r"(?<!\S)" + re.escape(key) + r'\s*=\s*("[^"]*"|\S+)'
    if re.search(expression, text):
        return re.sub(expression, key + "=" + str(value), text)
    return text + " " + key + "=" + str(value)


def logical_lines(source):
    text = source.read_text(encoding="utf-8").replace("\r\n", "\n")
    return re.sub(r"\\[ \t]*\n\s*", " ", text).splitlines()


def unique(items, explanation):
    if len(items) != 1:
        raise ValueError("PORT_MAPPING: expected one %s, found %d" % (explanation, len(items)))
    return items[0]


def prepare_netlist(source, topology):
    lines, elements, includes = [], [], []
    depth = 0
    for original in logical_lines(source):
        code = original.split("//", 1)[0].strip()
        if re.match(r"subckt\b", code):
            depth += 1
        if re.match(r"ends\b", code):
            depth -= 1
            lines.append(original)
            continue
        match = re.match(r'(include|ahdl_include)\s+"([^"]+)"(.*)', code)
        if match:
            path = (source.parent / os.path.expandvars(match[2])).resolve()
            if not path.is_file():
                raise ValueError("Missing include " + str(path))
            includes.append({"path": str(path), "section": attribute(match[3], "section"),
                             "sha256": digest(path)})
            original = '%s "%s"%s' % (match[1], path, match[3])
        if depth == 0:
            if re.search(r"\bsoft_bin\s*=", code):
                raise ValueError("Unsupported soft_bin setting in source netlist")
            if re.match(r"\S+\s+(?:dc|ac|info)\b", code) or code in ("end", "end;"):
                continue
            if re.match(r"\S+\s+(?:tran|noise|sweep|stb|pss|sp|pz|montecarlo)\b", code):
                raise ValueError("Export an ADE DC/AC testbench: " + code)
            if re.match(r"\S+\s+options\b", code):
                original = re.sub(r'\s+(sensfile|rawfile|checklimitdest)\s*=\s*("[^"]*"|\S+)', "",
                                  original)
            match = re.match(r"(\S+)\s+\(([^)]*)\)\s+(\S+)\s*(.*)", code)
            if match:
                name, pins, kind, properties = match.groups()
                elements.append({"name": name, "pins": pins.replace("\\", "").split(),
                                 "kind": kind, "properties": properties, "line": len(lines)})
        lines.append(original)

    ports = topology["ports"]
    aliases = topology.setdefault("port_aliases", {})
    custom = os.getenv("CTLE_PORTS_JSON")
    overrides = set()
    if custom:
        mapping = load_json(Path(custom).resolve())
        overrides = set(mapping)
        for key in ("vdd", "in_p", "in_n", "out_p", "out_n"):
            if key in mapping:
                aliases[key] = [mapping[key]]
        topology["nodes"]["ground"] = mapping.get(
            "ground", topology["nodes"]["ground"])
    ground = topology["nodes"]["ground"]

    def candidates(key, configured):
        choices = aliases.get(key, [configured])
        if not isinstance(choices, list) or not choices or any(
                not isinstance(name, str) or not name or "<" in name
                for name in choices):
            raise ValueError("PORT_MAPPING: invalid aliases for " + key)
        if configured not in choices and key not in overrides:
            choices = [configured] + choices
        return list(dict.fromkeys(choices))

    def find(kind, pins, ordered=True):
        selected = [e for e in elements if e["kind"] == kind
                    and (e["pins"] == pins if ordered else sorted(e["pins"]) == sorted(pins))]
        return unique(selected, kind + " on " + str(pins))

    parameters = {}

    def bind(element, key, possible, field):
        value = attribute(element["properties"], key)
        if value not in possible:
            raise ValueError("%s %s must reference %s, got %s" %
                             (element["name"], key, possible, value))
        parameters[value] = field

    power = unique(
        [element for element in elements
         if element["kind"] == "vsource"
         and element["pins"][1:] == [ground]
         and element["pins"][0] in candidates("vdd", topology["nodes"]["vdd"])
         and attribute(element["properties"], "dc") == "Vdd"],
        "Vdd vsource on declared supply aliases")
    supply = power["pins"][0]
    topology["nodes"]["vdd"] = supply
    bind(power, "dc", ("Vdd",), "vdd_v")
    lines[power["line"]] = set_attribute(lines[power["line"]], "mag", "0")
    topology["sources"]["supply"] = power["name"]

    for suffix in ("p", "n"):
        input_key, output_key = "in_" + suffix, "out_" + suffix
        input_source = unique(
            [element for element in elements
             if element["kind"] == "vsource"
             and element["pins"][1:] == [ground]
             and element["pins"][0] in candidates(input_key, ports[input_key])
             and attribute(element["properties"], "dc") == "Vin"],
            "Vin vsource on declared " + input_key + " aliases")
        ports[input_key] = input_source["pins"][0]
        output_load = unique(
            [element for element in elements
             if element["kind"] == "capacitor"
             and attribute(element["properties"], "c") in ("CL", "Cl")
             and any(sorted(element["pins"]) == sorted([name, ground])
                     for name in candidates(output_key, ports[output_key])
                     if name not in (supply, ground))],
            "CL capacitor on declared " + output_key + " aliases")
        ports[output_key] = next(name for name in output_load["pins"]
                                 if name != ground)
    names = list(ports.values())
    if len(set(names)) != 4 or any(name in (supply, ground) for name in names):
        raise ValueError("PORT_MAPPING: four distinct external signal ports are required")
    topology["nodes"].update(ports)
    devices = []
    for ordinal, suffix in enumerate(("p", "n"), 1):
        inp, out = ports["in_" + suffix], ports["out_" + suffix]
        mos = unique([e for e in elements if e["kind"] == CFG["mos_cell"]
                      and len(e["pins"]) == 4 and e["pins"][:2] == [out, inp]],
                     "MOS at external " + suffix + " ports")
        if attribute(mos["properties"], "nr") != "8" or attribute(mos["properties"], "multi") != "1":
            raise ValueError("Export the full 8-finger, multi=1 PCell from ADE: " + mos["name"])
        bind(mos, "wr", ("W",), "w_finger_m")
        bind(mos, "lr", ("L",), "l_m")
        drain, gate, source_node, body = mos["pins"]
        if source_node != body:
            raise ValueError("Body mapping changed; review the variant before collecting")
        topology["nodes"]["source" + str(ordinal)] = source_node
        devices.append({"name": mos["name"], "role": "amplifier",
                        "expected_region": "saturation", "d": drain, "g": gate,
                        "s": source_node, "b": body, "op_path": None})
        input_source = find("vsource", [inp, ground])
        bind(input_source, "dc", ("Vin",), "vin_cm_v")
        lines[input_source["line"]] = set_attribute(
            set_attribute(lines[input_source["line"]], "mag", "Vdc"),
            "phase", 0 if suffix == "p" else 180)
        parameters["Vdc"] = "vac_per_side_v"
        sink = find("isource", [source_node, ground])
        bind(sink, "dc", ("ibias",), "ibias_a")
        topology["sources"]["bias" + str(ordinal)] = sink["name"]
        bind(find("resistor", [supply, out], ordered=False), "r", ("RL", "Rl"), "rl_ohm")
        bind(find("capacitor", [out, ground], ordered=False), "c", ("CL", "Cl"),
             "cl_per_output_f")
    topology["devices"] = devices
    pair = [device["s"] for device in devices]
    bind(find("resistor", pair, ordered=False), "r", ("Rs",), "rs_ohm")
    bind(find("capacitor", pair, ordered=False), "c", ("CS", "Cs"), "cs_f")
    for spec in topology["parameters"]:
        spec["netlist"] = unique([key for key, value in parameters.items()
                                   if value == spec["field"]], spec["field"] + " parameter")

    expected_model = str(Path(CFG["model_include"]).resolve())
    if not includes:
        path = Path(expected_model)
        if not path.is_file():
            raise ValueError("Missing model " + expected_model)
        includes.append({"path": expected_model, "section": CFG["model_section"],
                         "sha256": digest(path)})
        lines.insert(0, 'include "%s" section=%s' % (expected_model, CFG["model_section"]))
    if not any(item["path"] == expected_model and item["section"] == CFG["model_section"]
               for item in includes):
        raise ValueError("Expected model include and section absent from ADE netlist")
    return lines, parameters, includes


def render(lines, parameter_names, point, topology):
    values = {name: format({**CFG, **point}[field], ".17g")
              for name, field in parameter_names.items()}
    result, depth = ["simulator lang=spectre"], 0
    for original in lines:
        code = original.strip()
        if code.startswith("simulator lang="):
            continue
        if re.match(r"subckt\b", code):
            depth += 1
        if depth == 0 and code.startswith("parameters "):
            for name in tuple(values):
                if attribute(code, name) is not None:
                    original = set_attribute(original, name, values.pop(name))
                    code = original
        if depth == 0 and re.match(r"\S+\s+options\b", code):
            original = re.sub(r"\s+(?:temp|tnom|reltol|vabstol|iabstol)\s*=\s*\S+",
                              "", original)
        result.append(original)
        if re.match(r"ends\b", code):
            depth -= 1
    if values:
        raise ValueError("Top-level parameters missing from ADE export: "
                         + ", ".join(values))
    mapped_nodes = list(dict.fromkeys(topology["nodes"].values()))
    mapped_sources = list(dict.fromkeys(topology["sources"].values()))
    def escaped(name):
        return re.sub(r"([!+\-])", r"\\\1", name)
    result.extend([
        "ctleOptions options temp=27 tnom=27 reltol=1e-3 vabstol=1e-6 iabstol=1e-12",
        "save " + " ".join(escaped(n) for n in mapped_nodes if n != "0")
        + " " + " ".join(name + ":p" for name in mapped_sources),
        "dcOp dc", "dcOpInfo info what=oppoint where=rawfile",
        "acResp ac start=100k stop=100G dec=200", "",
    ])
    return "\n".join(result)


def ocean_mapping(topology):
    nodes = topology["nodes"]
    sources = topology["sources"]
    return {
        "nodes": dict(zip(
            ("vdd_v", "vin_p_v", "vin_n_v", "vout_p_v", "vout_n_v",
             "vsource1_v", "vsource2_v"),
            (nodes[key] for key in
             ("vdd", "in_p", "in_n", "out_p", "out_n", "source1", "source2")))),
        "sources": dict(zip(
            ("i_vdd_a", "i_bias1_a", "i_bias2_a"),
            (sources[key] for key in ("supply", "bias1", "bias2")))),
        "devices": {device["name"]: device["name"] for device in topology["devices"]},
        "ports": [topology["ports"][key]
                  for key in ("in_p", "in_n", "out_p", "out_n")],
    }


def ocean_mapping_text(topology):
    mapping = ocean_mapping(topology)

    def skill_pairs(pairs):
        return "list(" + " ".join("list(%s %s)" % (json.dumps(k), json.dumps(v))
                                 for k, v in pairs.items()) + ")"

    return (
        "ctleNodes=" + skill_pairs(mapping["nodes"]) + "\n"
        + "ctleSources=" + skill_pairs(mapping["sources"]) + "\n"
        + "ctleDevices=" + skill_pairs(mapping["devices"]) + "\n"
        + "ctlePorts=list(" + " ".join(json.dumps(v) for v in mapping["ports"]) + ")\n"
    )


def prepare():
    for tool in ("spectre", "ocean"):
        if not shutil.which(tool):
            raise ValueError("Cadence executable unavailable: " + tool)
    default = ADE_DIR / "input.scs"
    source = Path(os.getenv("CTLE_NETLIST",
                            default if default.exists() else ADE_DIR / "netlist")).resolve()
    if not source.is_file():
        raise ValueError("ADE netlist missing: " + str(source))
    topology = load_json(ROOT / "sd_ctle_v03.json")["topology"]
    lines, parameter_names, includes = prepare_netlist(source, topology)
    rendered = [render(lines, parameter_names, candidate(index), topology)
                for index in range(1, 6)]
    output = ROOT.parent / "dataset" / "SD-CTLE"
    output.mkdir(parents=True, exist_ok=True)
    batch = Path(tempfile.mkdtemp(prefix="smoke5_v03_", dir=output))
    work = batch / "CTLE_Work"
    work.mkdir()
    shutil.copyfile(source, work / "template.scs")
    topology["template_sha256"] = digest(work / "template.scs")
    topology["native_voltage_sources"] = (
        "Primitive OP; unavailable vgd/vgb/vbd derived from same primitive vgs/vds/vbs.")
    topology["current_sign_conventions"] = (
        "Supply current negates mapped source positive-terminal current; bias sinks use their "
        "positive-terminal currents. Verify against ADE.")
    topology["geometry_status"] = "unverified"
    version = subprocess.run(["spectre", "-W"], stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, universal_newlines=True, env=cadence_env())
    config = load_json(ROOT / "sd_ctle_v03.json")["config"]
    config["provenance"] = {
        "spectre_version": version.stdout.strip() if version.returncode == 0 else None,
        "extraction_backend": "OCEAN", "resolved_model_files": includes,
        "effective_options": None,
    }
    save_json(work / "config.json", config)
    topology["config_sha256"] = digest(work / "config.json")
    save_json(work / "topology.json", topology)
    (work / "mapping.il").write_text(ocean_mapping_text(topology), encoding="utf-8")
    for index, netlist in enumerate(rendered, 1):
        point = candidate(index)
        directory = work / SECTION / point["sample_id"]
        directory.mkdir(parents=True)
        save_json(directory / "parameters.json", point)
        (directory / "input.scs").write_text(netlist, encoding="utf-8")
    return batch


def simulate(batch, index):
    directory = batch / "CTLE_Work" / SECTION / candidate(index)["sample_id"]
    began = time.monotonic()
    with (directory / "console.log").open("x", encoding="utf-8") as log:
        process = subprocess.Popen(
            ["spectre", "input.scs", "-format", "psfbin", "-raw", "psf",
             "+log", "spectre.log"], cwd=directory, stdout=log,
            stderr=subprocess.STDOUT, start_new_session=True, env=cadence_env())
        try:
            code = process.wait(timeout=CFG["timeout_s"])
            status = "completed" if code == 0 else "sim_error"
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            code, status = process.wait(), "timeout"
    save_json(directory / "execution.json",
              {"status": status, "seconds": time.monotonic() - began, "returncode": code})
    return 0 if (directory / "psf").is_dir() else 1


def derived(function, *values):
    if all(value is not None for value in values):
        return function(*values)
    return None


def extract_ac(directory):
    path = directory / "ac.tsv"
    if not path.exists():
        return None, "unknown", "AC_MISSING"
    try:
        data = np.loadtxt(path, ndmin=2)
    except ValueError:
        return None, "fail", "AC_GRID"
    if data.shape != (1201, 12) or not np.isfinite(data[:, ::3]).all():
        return None, "fail", "AC_GRID"
    if not np.all(np.diff(data[:, 0]) > 0) or not np.allclose(
            data[:, ::3], GRID[:, None], rtol=1e-8, atol=0):
        return None, "fail", "AC_GRID"
    if not np.isfinite(data).all():
        return None, "pass", "AC_NONFINITE"
    inp, inn, outp, outn = (data[:, 1::3] + 1j * data[:, 2::3]).T
    tol = dict(rtol=1e-6, atol=1e-9)
    if (not np.allclose(inp, CFG["vac_per_side_v"], **tol)
            or not np.allclose(inn, -CFG["vac_per_side_v"], **tol)):
        return None, "pass", "AC_INPUT"
    vin = inp - inn
    if (np.any(abs(vin) <= 1e-12)
            or not np.allclose(vin, 2 * CFG["vac_per_side_v"], **tol)):
        return None, "pass", "AC_INPUT"
    response = (outp - outn) / vin
    if not np.isfinite(response).all():
        return None, "pass", "AC_NONFINITE"
    return response, "pass", None


def collect(directory, topology):
    point = load_json(directory / "parameters.json")
    execution = load_json(directory / "execution.json")
    raw = {}
    if (directory / "dc.tsv").exists():
        for line in (directory / "dc.tsv").read_text(encoding="utf-8").splitlines():
            key, value = line.split("\t")
            if key.endswith(".path"):
                raw[key] = value
            elif math.isfinite(float(value)):
                raw[key] = float(value)
    circuit = {key: raw.get(key) for key in SPEC["headers"]["circuit_op"].split(",")}
    circuit["sample_id"] = point["sample_id"]
    circuit["i_vdd_a"] = derived(lambda value: -value, raw.get("i_vdd_a"))
    for result, a, b, function in (
            ("vin_cm_v", "vin_p_v", "vin_n_v", lambda x, y: (x + y) / 2),
            ("vout_cm_v", "vout_p_v", "vout_n_v", lambda x, y: (x + y) / 2),
            ("vout_diff_dc_v", "vout_p_v", "vout_n_v", lambda x, y: x - y),
            ("p_vdd_w", "vdd_v", "i_vdd_a", lambda x, y: x * y)):
        circuit[result] = derived(function, circuit[a], circuit[b])
    mos_rows = []
    region_map = topology.get("region_mapping")
    for ordinal, device in enumerate(topology["devices"], 1):
        prefix = device["name"] + "."
        side = "p" if ordinal == 1 else "n"
        row = {"sample_id": point["sample_id"], "device_name": device["name"],
               "mos_type": "nmos", "role": device["role"], "op_path": raw.get(prefix + "path"),
               "vg_v": circuit["vin_" + side + "_v"],
               "vd_v": circuit["vout_" + side + "_v"],
               "vs_v": circuit["vsource%d_v" % ordinal],
               "vb_v": circuit["vsource%d_v" % ordinal]}
        source_fields = {
            "region_raw": "region", "vgs_v": "vgs", "vds_v": "vds",
            "vbs_v": "vbs", "vgd_v": "vgd", "vgb_v": "vgb", "vbd_v": "vbd",
            "vth_v": "vth", "vdsat_v": "vdsat", "id_a": "id", "gm_s": "gm",
            "gds_s": "gds", "gmb_s": "gmbs", "cgs_f": "cgs",
            "cgd_f": "cgd", "cdb_f": "cdb"}
        row.update({key: raw.get(prefix + value) for key, value in source_fields.items()})
        region = row["region_raw"]
        region_key = (str(int(region)) if region is not None and region.is_integer()
                      else str(region))
        row["region_label"] = (region_map.get(region_key)
                               if isinstance(region_map, dict) and region is not None
                               else None)
        for a, b in (("g", "s"), ("d", "s"), ("g", "d"), ("g", "b"),
                     ("b", "s"), ("b", "d")):
            row["v%s%s_ext_v" % (a, b)] = derived(
                lambda x, y: x - y, row["v%s_v" % a], row["v%s_v" % b])
        for destination, a, b in (("vgd_v", "vgs_v", "vds_v"),
                                  ("vgb_v", "vgs_v", "vbs_v"),
                                  ("vbd_v", "vbs_v", "vds_v")):
            if row[destination] is None:
                row[destination] = derived(lambda x, y: x - y, row[a], row[b])
        row["saturation_margin_v"] = derived(
            lambda x, y: x - y, row["vds_v"], row["vdsat_v"])
        row["gm_over_id_per_v"] = (
            derived(lambda gm, current: gm / abs(current), row["gm_s"], row["id_a"])
            if row["id_a"] else None)
        row["gm_over_gds"] = (
            derived(lambda gm, gds: gm / gds, row["gm_s"], row["gds_s"])
            if (row["gds_s"] or 0) > 0 else None)
        mos_rows.append(row)

    response, grid, ac_error = extract_ac(directory)
    log_file = directory / "spectre.log"
    log = log_file.read_text(errors="replace") if log_file.exists() else ""
    console = (directory / "console.log").read_text(errors="replace")
    extraction_file = directory / "extraction.log"
    extraction_events = (extraction_file.read_text(encoding="utf-8").splitlines()
                         if extraction_file.exists() else [])
    required_op_fields = {"region", "vth", "vdsat", "vds", "id", "gm", "gds"}
    def extraction_failed(line):
        parts = line.split("\t")
        return (parts[0] in ("PSF_OPEN_ERROR", "RESULT_ENUM_ERROR",
                             "DC_RESULT_MISSING",
                             "OP_RESULT_MISSING", "AC_RESULT_MISSING",
                             "DC_EXTRACT_ERROR", "OP_EXTRACT_ERROR",
                             "AC_EXTRACT_ERROR", "OP_PATH_MISSING",
                             "BIAS_SOURCE_MISSING", "BIAS_READ_ERROR",
                             "BIAS_NONNUMERIC")
                or (parts[0] in ("OP_READ_ERROR", "OP_NONNUMERIC")
                    and len(parts) > 2 and parts[2] in required_op_fields))
    extraction_errors = [line for line in extraction_events if extraction_failed(line)]
    op_extraction_errors = [line for line in extraction_errors
                            if not line.startswith(("AC_RESULT_MISSING",
                                                    "AC_EXTRACT_ERROR"))]
    spectre_warnings = len(re.findall(r"^\s*WARNING\b", log, re.M))
    status = execution["status"]
    if status == "sim_error" and re.search(
            r"license.*(?:fail|denied|unavailable)|cannot check out", log + console, re.I):
        status = "license_error"
    dc = "pass" if raw.get("dc_analysis") else "unknown"
    ac = "pass" if raw.get("ac_analysis") else "unknown"
    if status == "completed" and (dc != "pass" or response is None):
        status = "partial"
    if status == "completed" and extraction_errors:
        status = "partial"
    validation = {
        "sample_id": point["sample_id"], "parameter_valid": "pass",
        "run_status": status, "dc_success": dc, "ac_success": ac,
        "frequency_grid_pass": grid,
        "ac_data_pass": "pass" if response is not None else "fail",
        "region_pass": "unknown", "reliability_status": "unknown",
        "body_layout_status": "unverified", "reliability_verified": "false",
        "final_valid": "false", "release_verified": "false",
        "simulation_time_s": execution["seconds"],
        "warning_count": spectre_warnings + len(extraction_events)}
    reasons = []

    def note(code, scope, measured=None, limit=None, message=None, severity="review"):
        reasons.append({"code": code, "severity": severity, "scope": scope,
                        "measured": measured, "limit": limit, "message": message or code})

    def check(field, code, entries, predicate, threshold):
        results = []
        for scope, value in entries:
            state = ("unknown" if value is None
                     else "pass" if predicate(value) else "fail")
            if state != "pass":
                note(code, scope, value, threshold)
            results.append(state)
        validation[field] = ("fail" if "fail" in results
                             else "unknown" if "unknown" in results else "pass")

    def device_values(keys):
        return [(row["device_name"] + "." + key, row.get(key))
                for row in mos_rows for key in keys.split()]

    node_values = [(key, circuit[key]) for key in
                   ("vdd_v", "vin_p_v", "vin_n_v", "vout_p_v", "vout_n_v",
                    "vsource1_v", "vsource2_v")]
    bias_values = [(key, circuit[key]) for key in ("i_bias1_a", "i_bias2_a")]
    core = device_values("region_raw vth_v vdsat_v vds_v id_a gm_s gds_s")
    check("op_data_pass", "OP_MISSING",
          core + node_values + bias_values + [("i_vdd_a", circuit["i_vdd_a"])],
          lambda _: True, "finite")
    if op_extraction_errors:
        validation["op_data_pass"] = "fail"
    region_states = []
    for row, device in zip(mos_rows, topology["devices"]):
        label = row["region_label"]
        if label is None:
            region_states.append("unknown")
            note("REGION_UNKNOWN", row["device_name"], row["region_raw"],
                 message="Region code requires verified ADE mapping")
        elif label == device["expected_region"]:
            region_states.append("pass")
        else:
            region_states.append("fail")
            note("REGION_FAIL", row["device_name"], label,
                 device["expected_region"])
    validation["region_pass"] = ("fail" if "fail" in region_states else
                                 "unknown" if "unknown" in region_states else "pass")
    check("saturation_pass", "SAT_MARGIN",
          device_values("saturation_margin_v"), lambda value: value > 0, 0)
    check("voltage_pass", "VOLTAGE_PROVISIONAL",
          device_values("vgs_v vds_v vgd_v vgb_v vgs_ext_v vds_ext_v vgd_ext_v vgb_ext_v"),
          lambda value: abs(value) <= .9, .9)
    check("body_junction_pass", "BODY_FORWARD_REVIEW",
          device_values("vbs_v vbd_v vbs_ext_v vbd_ext_v"),
          lambda value: value <= .01, .01)
    check("node_pass", "NODE_RANGE", node_values,
          lambda value: -.001 <= value <= .901, [-.001, .901])
    for key in ("vsource1_v", "vsource2_v"):
        if circuit[key] is not None and circuit[key] < 0:
            validation["node_pass"] = "fail"
            note("BIAS_HEADROOM", key, circuit[key], 0)
    tolerance = max(1e-6, .01 * point["ibias_a"])
    check("bias_pass", "BIAS_CURRENT",
          device_values("id_a") + bias_values,
          lambda value: abs(value - point["ibias_a"]) <= tolerance,
          [point["ibias_a"] - tolerance, point["ibias_a"] + tolerance])
    for scope, value in device_values("gm_s"):
        if value is None and validation["bias_pass"] != "fail":
            validation["bias_pass"] = "unknown"
        elif value is not None and value <= 0:
            validation["bias_pass"] = "fail"
            note("ID_GM", scope, value, 0)
    for scope, value in device_values("gds_s"):
        if value is not None and value < 0:
            note("GDS_REVIEW", scope, value, 0)
    check("symmetry_pass", "DC_ASYMMETRY",
          [("output", circuit["vout_diff_dc_v"]),
           ("source", derived(lambda x, y: x - y,
                              circuit["vsource1_v"], circuit["vsource2_v"]))],
          lambda value: abs(value) <= .001, .001)
    check("power_pass", "POWER_MISMATCH",
          [("i_vdd_a", circuit["i_vdd_a"])],
          lambda value: abs(value - 2 * point["ibias_a"]) <= 2 * tolerance,
          [2 * point["ibias_a"] - 2 * tolerance,
           2 * point["ibias_a"] + 2 * tolerance])
    if circuit["p_vdd_w"] is None and validation["power_pass"] != "fail":
        validation["power_pass"] = "unknown"
    elif circuit["p_vdd_w"] is not None and circuit["p_vdd_w"] <= 0:
        validation["power_pass"] = "fail"
        note("POWER", "p_vdd_w", circuit["p_vdd_w"], 0)
    if ac_error:
        note(ac_error, "ac", severity="error")
    if status not in ("completed", "partial"):
        code = {"timeout": "TIMEOUT", "license_error": "LICENSE"}.get(status, "SIM_ERROR")
        note(code, "spectre", execution["returncode"], 0, severity="error")
    if "CMI-2440" in log:
        note("MODEL_RANGE", "spectre", severity="error")
    if spectre_warnings:
        note("LOG_REVIEW", "spectre", spectre_warnings, 0)
    for event in extraction_events:
        parts = event.split("\t")
        note(parts[0], ".".join(parts[1:]) or "OCEAN",
             message=event, severity="error" if event in extraction_errors else "review")
    if dc != "pass":
        note("DC_MISSING", "dcOp")
    required = ("dc_success", "op_data_pass", "region_pass", "saturation_pass",
                "bias_pass", "node_pass", "symmetry_pass", "power_pass",
                "voltage_pass", "body_junction_pass")
    validation["dc_operating_valid"] = (
        "fail" if any(validation[key] == "fail" for key in required) else
        "pass" if all(validation[key] == "pass" for key in required) else "unknown")
    validation["final_valid"] = ("true" if
        validation["parameter_valid"] == "pass" and
        validation["dc_operating_valid"] == "pass" and
        validation["frequency_grid_pass"] == "pass" and
        validation["ac_data_pass"] == "pass" and
        validation["run_status"] == "completed" else "false")
    note("SOA_UNVERIFIED", "devices")
    note("BODY_LAYOUT_UNVERIFIED", "devices")
    validation["failure_reason"] = ";".join(dict.fromkeys(x["code"] for x in reasons))
    validation["reasons_json"] = json.dumps(reasons, separators=(",", ":"), allow_nan=False)
    return point, mos_rows, circuit, validation, response


def finish(batch):
    work = batch / "CTLE_Work"
    topology = load_json(work / "topology.json")
    staging = Path(tempfile.mkdtemp(prefix="publish_", dir=work))
    destination = staging / SECTION
    destination.mkdir()
    shutil.copyfile(work / "config.json", staging / "config.json")
    shutil.copyfile(work / "template.scs", destination / "template.scs")
    if (digest(staging / "config.json") != topology["config_sha256"]
            or digest(destination / "template.scs") != topology["template_sha256"]):
        raise ValueError("Config/template hash changed during collection")
    tables = {key: [] for key in SPEC["headers"]}
    ac_ids, responses = [], []
    for index in range(1, 6):
        sample_id = candidate(index)["sample_id"]
        point, mos, circuit, validation, response = collect(
            work / SECTION / sample_id, topology)
        if point != candidate(index) or circuit["sample_id"] != validation["sample_id"]:
            raise ValueError("Sample ID or parameter mismatch")
        expected = [(sample_id, device["name"]) for device in topology["devices"]]
        observed = [(row["sample_id"], row["device_name"]) for row in mos]
        if observed != expected:
            raise ValueError("MOS identity mismatch: " + sample_id)
        for device, row in zip(topology["devices"], mos):
            if row["op_path"]:
                if device["op_path"] not in (None, row["op_path"]):
                    raise ValueError("Inconsistent OP hierarchy")
                device["op_path"] = row["op_path"]
        for key, rows in (("parameters", [point]), ("mos_op", mos),
                          ("circuit_op", [circuit]), ("validation", [validation])):
            tables[key].extend(rows)
        if response is not None:
            ac_ids.append(sample_id)
            responses.append(response)
        print(sample_id, "Rs=%g" % point["rs_ohm"],
              validation["run_status"], "AC=" + validation["ac_data_pass"], flush=True)
    save_json(destination / "topology.json", topology)
    for key, rows in tables.items():
        with (destination / (key + ".csv")).open(
                "w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=SPEC["headers"][key].split(","))
            writer.writeheader()
            for row in rows:
                if any(isinstance(value, float) and not math.isfinite(value)
                       for value in row.values()):
                    raise ValueError("Nonfinite value in " + key)
                writer.writerow(row)
    np.save(staging / "frequency.npy", GRID, allow_pickle=False)
    array = np.asarray(responses, dtype=np.complex128).reshape(len(responses), 1201)
    np.savez_compressed(
        destination / "ac_response.npz",
        sample_ids=np.asarray(ac_ids, dtype="U9"),
        H_real=array.real, H_imag=array.imag)
    with np.load(destination / "ac_response.npz", allow_pickle=False) as archive:
        expected_ids = [row["sample_id"] for row in tables["validation"]
                        if row["ac_data_pass"] == "pass"]
        if archive["sample_ids"].tolist() != expected_ids or not np.array_equal(
                archive["H_real"] + 1j * archive["H_imag"], array):
            raise ValueError("AC membership or values mismatch")
    published = batch / "CTLE_Dataset"
    if published.exists():
        backup = Path(tempfile.mkdtemp(prefix="CTLE_Dataset_previous_", dir=str(batch)))
        backup.rmdir()
        published.rename(backup)
        try:
            staging.rename(published)
        except OSError:
            backup.rename(published)
            raise
    else:
        staging.rename(published)
    print("Valid AC: %d/5. Output: %s" % (len(ac_ids), batch), flush=True)
    return 0 if len(ac_ids) == 5 and all(
        row["run_status"] == "completed" for row in tables["validation"]) else 1


def main():
    args = sys.argv[1:]
    if args and args[0] in ("simulate", "finish"):
        batch = Path(os.environ["CTLE_BATCH"])
        return simulate(batch, int(args[1])) if args[0] == "simulate" else finish(batch)
    if args != ["prepare"]:
        raise ValueError("Usage: sd_ctle_five.py prepare|simulate N|finish")
    print(prepare(), flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, KeyError) as error:
        sys.exit("SD-CTLE: " + str(error))
