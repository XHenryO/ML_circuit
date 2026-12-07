"""CTLE-Multi-path one-variable sweep; preserves the verified v0.3 simulation/extraction pipeline."""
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
SPEC = json.loads((ROOT / "ctle_multi_path_v03.json").read_text(encoding="utf-8"))
CFG = SPEC["config"]
GRID = np.logspace(5, 11, 1201, dtype=np.float64)
# The first successful pilot MP_000001 is the reference point.
# The original ADE values include RL=900, outside the agreed pilot range.
# Use the existing successful pilot values, not the old ADE defaults.
# W, L, Ws, Ls, RL, Rs, CS, ibias, Rmul, Cmul, ibiass
BASELINE_VALUES = (1.20e-6, 30e-9, 1.00e-6, 30e-9, 300., 300.,
                   140e-15, 570e-6, 4600., 600e-15, 48e-6)
SWEEP_POINTS = 7  # override with CTLE_SWEEP_POINTS in the terminal
FIELDS = ("w_finger_m", "l_m", "ws_finger_m", "ls_m", "rl_ohm", "rs_ohm", "cs_f", "ibias_a", "rmul_ohm", "cmul_f", "ibiass_a")
ADE_DIR = Path("/home/minlei/simulation/5-ctle-multi-path/spectre/schematic/netlist")
SECTION = "03_CTLE_MULTI_PATH"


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


def build_plan(topology, count=None):
    count = int(os.getenv("CTLE_SWEEP_POINTS", str(SWEEP_POINTS))) if count is None else count
    if count < 2:
        raise ValueError("CTLE_SWEEP_POINTS must be >= 2 to include both endpoints")
    baseline = dict(zip(FIELDS, BASELINE_VALUES))
    specs = topology["parameters"]
    if tuple(spec["field"] for spec in specs) != FIELDS:
        raise ValueError("Unexpected Multi-path parameter definitions/order")
    validate_point(baseline, topology)
    samples = [dict(baseline, sample_id="MP_000001")]
    groups, levels, methods = {}, {}, {}
    for spec in specs:
        field = spec["field"]
        lo, hi = spec["min"], spec["max"]
        if "step" in spec:
            step = spec["step"]
            lo_tick, hi_tick = round(lo / step), round(hi / step)
            if count > hi_tick - lo_tick + 1:
                raise ValueError("Too many distinct geometry points for " + field)
            vals = [float(round(x) * step) for x in np.linspace(lo_tick, hi_tick, count)]
            methods[field] = "linear_on_geometry_grid"
        else:
            vals = [float(x) for x in np.geomspace(lo, hi, count)]
            methods[field] = "logarithmic"
        vals[0], vals[-1] = lo, hi
        vals = [baseline[field] if math.isclose(v, baseline[field], rel_tol=1e-12, abs_tol=0.) else v for v in vals]
        if len(vals) != count or any(a >= b for a,b in zip(vals, vals[1:])):
            raise ValueError("Non-distinct sweep points for " + field)
        levels[field] = vals
        groups[field] = []
        for value in vals:
            if value == baseline[field]:
                sample_id = samples[0]["sample_id"]
            else:
                point = dict(baseline)
                point[field] = value
                validate_point(point, topology)
                sample_id = "MP_%06d" % (len(samples) + 1)
                samples.append(dict(point, sample_id=sample_id))
            groups[field].append(sample_id)
    return {"mode": "single_parameter_v1", "points_per_parameter": count,
            "sample_count": len(samples), "baseline": baseline,
            "baseline_sample_id": samples[0]["sample_id"],
            "baseline_source": "successful five-point pilot MP_000001",
            "levels": levels, "methods": methods, "groups": groups,
            "samples": samples}


def batch_plan(batch):
    plan = load_json(batch / "CTLE_Work" / "topology.json")["sweep"]
    if plan["mode"] != "single_parameter_v1" or plan["sample_count"] != len(plan["samples"]):
        raise ValueError("Not a valid Multi-path single-parameter batch")
    return plan


def validate_point(point, topology):
    for spec in topology["parameters"]:
        v = point[spec["field"]]
        if not math.isfinite(v) or not spec["min"] <= v <= spec["max"] or v <= 0:
            raise ValueError("Parameter outside pilot range: " + spec["field"])
        if "step" in spec and not math.isclose(v / spec["step"], round(v / spec["step"]), abs_tol=1e-8):
            raise ValueError("Parameter off geometry grid: " + spec["field"])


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

    # Use actual netlist connectivity, not fixed internal node or instance names.
    ports = topology["ports"]
    custom = os.getenv("CTLE_PORTS_JSON")
    mapping = load_json(Path(custom).resolve()) if custom else {}
    all_nodes = {n for e in elements for n in e["pins"]}
    ground = mapping.get("ground", "0")
    def choose(items, label):
        return unique(items, label)
    def direct(kind, var, key):
        return [e for e in elements if e["kind"] == kind
                and attribute(e["properties"], key) == var]
    def grounded(e):
        return len(e["pins"]) == 2 and e["pins"][1] == ground
    power = choose([e for e in direct("vsource", "Vdd", "dc") if grounded(e)], "Vdd source")
    supply = power["pins"][0]
    if mapping.get("vdd", supply) != supply:
        raise ValueError("Mapped Vdd disagrees with voltage source")
    inputs = [e for e in direct("vsource", "Vin", "dc") if grounded(e)]
    if len(inputs) != 2:
        raise ValueError("Expected two grounded Vin sources; check testbench")
    input_nodes = {e["pins"][0] for e in inputs}
    loads = [e for e in elements if e["kind"] == "capacitor"
             and attribute(e["properties"], "c") in ("CL", "Cl")
             and len(e["pins"]) == 2 and ground in e["pins"]]
    if len(loads) != 2:
        raise ValueError("Expected two CL capacitors to ground")
    output_nodes = {next(n for n in e["pins"] if n != ground) for e in loads}
    def select_port(key, available, aliases):
        if key in mapping:
            if mapping[key] not in available:
                raise ValueError("Invalid port mapping %s=%s" % (key, mapping[key]))
            return mapping[key]
        return next((n for n in aliases if n in available), None)
    ports["in_p"] = select_port("in_p", input_nodes, ("inp", "Vin+", "vinp"))
    ports["in_n"] = select_port("in_n", input_nodes, ("inn", "Vin-", "vinn"))
    # Legacy input ports: use existing explicit opposite AC phase, not net number.
    if ports["in_p"] is None and ports["in_n"] is None:
        for e in inputs:
            phase = attribute(e["properties"], "phase") or "0"
            try:
                phase = float(phase) % 360
            except ValueError:
                continue
            if phase == 0 and ports["in_p"] is None:
                ports["in_p"] = e["pins"][0]
            elif phase == 180 and ports["in_n"] is None:
                ports["in_n"] = e["pins"][0]
        if not all(ports[k] for k in ("in_p", "in_n")):
            raise ValueError("Ambiguous input polarity; set CTLE_PORTS_JSON with in_p/in_n")
    for a,b in (("in_p","in_n"),("in_n","in_p")):
        if ports[a] is None and ports[b] is not None:
            ports[a] = next(iter(input_nodes - {ports[b]}))
    # Identify both mirror pairs by shared design variables, not device names.
    mos_all = [e for e in elements if e["kind"] == CFG["mos_cell"] and len(e["pins"]) == 4]
    if len(mos_all) != 4:
        raise ValueError("Expected four RF NMOS (two mirror pairs); found %d" % len(mos_all))
    for s, aliases in (("p", ("outp", "Vout+", "voutp")), ("n", ("outn", "Vout-", "voutn"))):
        key = "out_" + s
        ports[key] = select_port(key, output_nodes, aliases)
    if None in ports.values() or len(set(ports.values())) != 4:
        raise ValueError("Ambiguous external port polarity; set CTLE_PORTS_JSON")
    topology["nodes"] = dict(ports, vdd=supply, ground=ground)
    topology["sources"] = {"supply": power["name"]}
    topology["port_aliases"] = {key: [value] for key, value in ports.items()}
    topology["dc_all_nodes"] = sorted(all_nodes - {ground})
    parameters = {"Vdd":"vdd_v", "Vin":"vin_cm_v", "Vdc":"vac_per_side_v"}
    declarations = {}
    for line in lines:
        if line.strip().startswith("parameters "):
            declarations.update(dict(re.findall(r"(\w+)\s*=\s*(\S+)", line)))
    def bind(element, key, possible, field):
        val = attribute(element["properties"], key)
        if val not in possible:
            raise ValueError("%s %s must reference %s, got %s" % (element["name"], key, possible, val))
        parameters[val] = field
    def is_number(value, expected):
        try:
            return float(declarations.get(value, value)) == expected
        except (TypeError, ValueError):
            return False
    for mos in mos_all:
        nr, multi = (attribute(mos["properties"], k) for k in ("nr", "multi"))
        if not is_number(nr, 8) or not is_number(multi, 1):
            raise ValueError("Regenerate full 8-finger, multi=1 PCell netlist first: %s nr=%s multi=%s" % (mos["name"], nr, multi))
    devices = []
    topology["mirror_pairs"] = []
    for group, width, length, wf, lf in ((1,"W","L","w_finger_m","l_m"),(2,"Ws","Ls","ws_finger_m","ls_m")):
        pair = [e for e in mos_all if attribute(e["properties"],"wr") == width and attribute(e["properties"],"lr") == length]
        if len(pair) != 2:
            raise ValueError("Expected two MOS sharing %s/%s, found %d" % (width,length,len(pair)))
        # Input gate polarity is preferred; a pair can be driven by internal nodes.
        # For such pairs preserve the actual device names without assuming polarity.
        pair.sort(key=lambda e: (0 if e["pins"][1] == ports["in_p"] else 1 if e["pins"][1] == ports["in_n"] else 2, e["name"]))
        topology["mirror_pairs"].append({"group":group,"devices":[e["name"] for e in pair],"width":width,"length":length})
        for side, mos in enumerate(pair,1):
            bind(mos,"wr",(width,),wf)
            bind(mos,"lr",(length,),lf)
            d,g,s,b = mos["pins"]
            ordinal = len(devices)+1
            topology["nodes"]["source"+str(ordinal)] = s
            devices.append(dict(name=mos["name"],role="mirror_group_%d" % group,expected_region=None,d=d,g=g,s=s,b=b,op_path=None))
    topology["devices"] = devices
    lines[power["line"]] = set_attribute(lines[power["line"]], "mag", "0")
    for s in ("p","n"):
        ins = choose([e for e in inputs if e["pins"][0] == ports["in_"+s]], "input "+s)
        lines[ins["line"]] = set_attribute(set_attribute(lines[ins["line"]],"mag","Vdc"),"phase",0 if s=="p" else 180)
        # Ideal voltage sources; Spectre source resistance must not be nonzero.
        for k in ("r","rs"):
            v = attribute(ins["properties"],k)
            if v is not None and not is_number(v,0):
                raise ValueError("Nonzero/unresolved input series resistance: "+ins["name"])
    for e in loads:
        bind(e,"c",("CL","Cl"),"cl_per_output_f")
    topology["passive_elements"] = []
    for kind,key,aliases,field in (("resistor","r",("RL","Rl"),"rl_ohm"),
        ("resistor","r",("Rs",),"rs_ohm"),("capacitor","c",("CS","Cs"),"cs_f"),
        ("resistor","r",("Rmul",),"rmul_ohm"),("capacitor","c",("Cmul",),"cmul_f")):
        found = [e for e in elements if e["kind"] == kind and attribute(e["properties"],key) in aliases]
        if not found or (field=="rl_ohm" and len(found)!=2):
            raise ValueError("Missing/unexpected passive instances for " + field)
        for e in found:
            bind(e,key,aliases,field)
            topology["passive_elements"].append(dict(name=e["name"],pins=e["pins"],field=field))
    # Count the actual current sources per variable; do not reuse SD's 2*Ibias formula.
    # Support one shared or two mirrored ideal sinks per group. Preserve raw topology.
    topology["bias_sources"] = []
    for var,field in (("ibias","ibias_a"),("ibiass","ibiass_a")):
        sinks = sorted(direct("isource",var,"dc"), key=lambda e:e["name"])
        if len(sinks) not in (1,2) or any(not grounded(e) for e in sinks):
            raise ValueError("Expected one or two grounded current sinks for " + var + "; inspect actual netlist")
        parameters[var] = field
        for i,e in enumerate(sinks,1):
            key = var+str(i)
            topology["sources"][key] = e["name"]
            topology["bias_sources"].append(dict(key=key,csv_field="i_"+key+"_a",parameter=field,name=e["name"],pins=e["pins"]))
    n_uses = [{"instance":e["name"],"kind":e["kind"],"properties":e["properties"]} for e in elements if re.search(r"(?<![\w])n(?![\w])",e["properties"])]
    topology["fixed_design_variables"] = {"n":{"netlist_value":declarations.get("n"),"uses":n_uses,"role":"preserved; must resolve to 8 if used as nr"}}
    for spec in topology["parameters"]:
        spec["netlist"] = choose([key for key,value in parameters.items() if value==spec["field"]],spec["field"]+" parameter")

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
    mapped_nodes = sorted(set(topology["nodes"].values()) | set(topology["dc_all_nodes"]))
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


def prepare():
    for tool in ("spectre", "ocean"):
        if not shutil.which(tool):
            raise ValueError("Cadence executable unavailable: " + tool)
    default = ADE_DIR / "input.scs"
    source = Path(os.getenv("CTLE_NETLIST",
                            default if default.exists() else ADE_DIR / "netlist")).resolve()
    if not source.is_file():
        raise ValueError("ADE netlist missing: " + str(source))
    topology = load_json(ROOT / "ctle_multi_path_v03.json")["topology"]
    lines, parameter_names, includes = prepare_netlist(source, topology)
    plan = build_plan(topology)
    rendered = [render(lines, parameter_names, point, topology)
                for point in plan["samples"]]
    output = Path(os.getenv("CTLE_MULTI_PATH_OUTPUT", str(ROOT.parent / "dataset" / "setup" / "Multi-path"))).resolve()
    output.mkdir(parents=True, exist_ok=True)
    batch = Path(tempfile.mkdtemp(prefix="single_v03_", dir=output))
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
    topology["region_policy"] = "Raw region only; saturation margin diagnostic; subthreshold accepted for pilot; AC independent."
    topology["sweep"] = plan
    version = subprocess.run(["spectre", "-W"], stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, universal_newlines=True, env=cadence_env())
    config = load_json(ROOT / "ctle_multi_path_v03.json")["config"]
    config["pilot_n"] = plan["sample_count"]  # actual attempted sample count
    config["sweep_points_per_parameter"] = plan["points_per_parameter"]
    config["provenance"] = {
        "spectre_version": version.stdout.strip() if version.returncode == 0 else None,
        "extraction_backend": "OCEAN", "resolved_model_files": includes,
        "effective_options": None,
    }
    save_json(work / "config.json", config)
    topology["config_sha256"] = digest(work / "config.json")
    save_json(work / "topology.json", topology)
    mapping = {
        "nodes": {**dict(zip(("vdd_v", "vin_p_v", "vin_n_v", "vout_p_v", "vout_n_v"),
                      (topology["nodes"][key] for key in ("vdd", "in_p", "in_n", "out_p", "out_n")))),
                  **{"vsource%d_v" % i:topology["nodes"]["source%d" % i] for i in range(1,5)}},
        "sources": {"i_vdd_a":topology["sources"]["supply"],
                    **{e["csv_field"]:e["name"] for e in topology["bias_sources"]}},
        "devices": {device["name"]: device["name"] for device in topology["devices"]},
        "ports": [topology["ports"][key] for key in ("in_p", "in_n", "out_p", "out_n")],
    }
    for node in topology["dc_all_nodes"]:
        mapping["nodes"]["node." + node] = node
    for device in topology["devices"]:
        for terminal in ("d", "g", "s", "b"):
            node = device[terminal]
            if node != topology["nodes"]["ground"]:
                mapping["nodes"][device["name"] + ".ext_" + terminal] = node
    def skill_pairs(pairs):
        return "list(" + " ".join("list(%s %s)" % (json.dumps(k), json.dumps(v))
                                 for k, v in pairs.items()) + ")"
    (work / "mapping.il").write_text(
        "ctleSingleMode=t\nctleSweepCount=%d\nctleNodes=" % plan["sample_count"] + skill_pairs(mapping["nodes"]) + "\n"
        + "ctleSources=" + skill_pairs(mapping["sources"]) + "\n"
        + "ctleDevices=" + skill_pairs(mapping["devices"]) + "\n"
        + "ctlePorts=list(" + " ".join(json.dumps(v) for v in mapping["ports"]) + ")\n",
        encoding="utf-8")
    for point, netlist in zip(plan["samples"], rendered):
        directory = work / SECTION / point["sample_id"]
        directory.mkdir(parents=True)
        save_json(directory / "parameters.json", point)
        (directory / "input.scs").write_text(netlist, encoding="utf-8")
    return batch


def simulate(batch, index):
    plan = batch_plan(batch)
    if not 1 <= index <= plan["sample_count"]:
        raise ValueError("Sample index outside saved sweep plan")
    directory = batch / "CTLE_Work" / SECTION / plan["samples"][index - 1]["sample_id"]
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
    execution = load_json(directory / "execution.json") if (directory / "execution.json").exists() else {"status":"sim_error","seconds":None,"returncode":None}
    raw = {}
    if (directory / "dc.tsv").exists():
        for line in (directory / "dc.tsv").read_text(encoding="utf-8").splitlines():
            if "\t" not in line:
                continue
            key, value = line.split("\t", 1)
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
    for ordinal, device in enumerate(topology["devices"], 1):
        prefix = device["name"] + "."
        row = {"sample_id": point["sample_id"], "device_name": device["name"],
               "mos_type": "nmos", "role": device["role"], "op_path": raw.get(prefix + "path"),
               **{ "v"+t+"_v": 0.0 if device[t] == topology["nodes"]["ground"] else raw.get(prefix+"ext_"+t) for t in ("g","d","s","b") }}
        source_fields = {
            "region_raw": "region", "vgs_v": "vgs", "vds_v": "vds",
            "vbs_v": "vbs", "vgd_v": "vgd", "vgb_v": "vgb", "vbd_v": "vbd",
            "vth_v": "vth", "vdsat_v": "vdsat", "id_a": "id", "gm_s": "gm",
            "gds_s": "gds", "gmb_s": "gmbs", "cgs_f": "cgs",
            "cgd_f": "cgd", "cdb_f": "cdb"}
        row.update({key: raw.get(prefix + value) for key, value in source_fields.items()})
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
    console = (directory / "console.log").read_text(errors="replace") if (directory / "console.log").exists() else ""
    status = execution["status"]
    if status == "sim_error" and re.search(
            r"license.*(?:fail|denied|unavailable)|cannot check out", log + console, re.I):
        status = "license_error"
    dc = "pass" if raw.get("dc_analysis") else "unknown"
    ac = "pass" if raw.get("ac_analysis") else "unknown"
    if status == "completed" and (dc != "pass" or response is None):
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
        "warning_count": len(re.findall(r"^\s*WARNING\b", log, re.M)) if log else None}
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
                    "vsource1_v", "vsource2_v", "vsource3_v", "vsource4_v")]
    bias_values = [(e["csv_field"], circuit[e["csv_field"]]) for e in topology["bias_sources"]]
    core = device_values("region_raw vth_v vdsat_v vds_v id_a gm_s gds_s")
    check("op_data_pass", "OP_MISSING", core + node_values + bias_values + [("i_vdd_a", circuit["i_vdd_a"])], lambda _: True, "finite")
    note("REGION_UNKNOWN", "devices", message="Raw region only; no region gate")
    check("saturation_pass", "SAT_MARGIN", device_values("saturation_margin_v"), lambda value: value > 0, 0)
    check("voltage_pass", "VOLTAGE_PROVISIONAL", device_values("vgs_v vds_v vgd_v vgb_v vgs_ext_v vds_ext_v vgd_ext_v vgb_ext_v"), lambda value: abs(value) <= .9, .9)
    check("body_junction_pass", "BODY_FORWARD_REVIEW", device_values("vbs_v vbd_v vbs_ext_v vbd_ext_v"), lambda value: value <= .01, .01)
    check("node_pass", "NODE_RANGE", node_values, lambda value: -.001 <= value <= .901, [-.001,.901])
    # Current source comparison is per actual source and parameter; MOS current
    # need not equal an individual sink when paths share or redistribute current.
    errors = []
    for e in topology["bias_sources"]:
        target = point[e["parameter"]]
        tolerance = max(1e-6, .01*target)
        actual = circuit[e["csv_field"]]
        errors.append((e["csv_field"], None if actual is None else abs(actual-target)/tolerance))
    check("bias_pass", "BIAS_CURRENT", errors, lambda ratio: ratio <= 1, "absolute error / tolerance <= 1")
    # Do not gate on id/gm or saturation: subthreshold is accepted in pilot.
    for scope,value in device_values("id_a gm_s gds_s"):
        if value is not None and value <= 0:
            note("ID_GM_GDS_REVIEW",scope,value,0)
    sym = [("output", circuit["vout_diff_dc_v"])]
    for first,second in ((1,2),(3,4)):
        sym.append(("mirror_source_%d_%d" % (first,second),derived(lambda x,y:x-y,circuit["vsource%d_v" % first],circuit["vsource%d_v" % second])))
    check("symmetry_pass", "DC_ASYMMETRY", sym, lambda value: abs(value) <= .001, .001)
    expected_current = sum(point[e["parameter"]] for e in topology["bias_sources"])
    total_tolerance = sum(max(1e-6,.01*point[e["parameter"]]) for e in topology["bias_sources"])
    check("power_pass", "POWER_MISMATCH", [("i_vdd_a",circuit["i_vdd_a"])],
          lambda value: abs(value-expected_current) <= total_tolerance,
          [expected_current-total_tolerance,expected_current+total_tolerance])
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
    if validation["warning_count"]:
        note("LOG_REVIEW", "spectre", validation["warning_count"], 0)
    if dc != "pass":
        note("DC_MISSING", "dcOp")
    required = ("dc_success", "op_data_pass",
                "bias_pass", "node_pass", "symmetry_pass", "power_pass")
    validation["dc_operating_valid"] = (
        "fail" if any(validation[key] == "fail" for key in required) else "unknown" if any(validation[key] != "pass" for key in required) else "pass")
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
    plan = batch_plan(batch)
    for expected_point in plan["samples"]:
        sample_id = expected_point["sample_id"]
        point, mos, circuit, validation, response = collect(
            work / SECTION / sample_id, topology)
        if point != expected_point or circuit["sample_id"] != validation["sample_id"]:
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
        print(sample_id, "Rs=%g" % point["rs_ohm"], "Rmul=%g" % point["rmul_ohm"],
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
        sample_ids=np.asarray(ac_ids, dtype="U16"),
        H_real=array.real, H_imag=array.imag)
    with np.load(destination / "ac_response.npz", allow_pickle=False) as archive:
        expected_ids = [row["sample_id"] for row in tables["validation"]
                        if row["ac_data_pass"] == "pass"]
        if archive["sample_ids"].tolist() != expected_ids or not np.array_equal(
                archive["H_real"] + 1j * archive["H_imag"], array):
            raise ValueError("AC membership or values mismatch")
    staging.rename(batch / "CTLE_Dataset")
    print("Valid AC: %d/%d. Output: %s" % (len(ac_ids), plan["sample_count"], batch), flush=True)
    return 0 if len(ac_ids) == plan["sample_count"] and all(
        row["run_status"] == "completed" for row in tables["validation"]) else 1


def main():
    args = sys.argv[1:]
    if args and args[0] in ("simulate", "finish"):
        batch = Path(os.environ["CTLE_MULTI_PATH_SINGLE_BATCH"])
        return simulate(batch, int(args[1])) if args[0] == "simulate" else finish(batch)
    if args == ["plan"]:
        print(json.dumps(build_plan(SPEC["topology"]), indent=2, allow_nan=False))
        return 0
    if args != ["prepare"]:
        raise ValueError("Usage: ctle_multi_path_single.py plan|prepare|simulate N|finish")
    print(prepare(), flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, KeyError) as error:
        sys.exit("CTLE-Multi-path: " + str(error))
