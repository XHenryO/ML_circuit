#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CTLE-IND Stage 4 TEST only: ten global LHS samples, Python 3.6+/NumPy.
Install .py, .ocn and .json in Inverse-main/script. Run OCEAN from project root.
No formal Stage 4 sampling and no historical data writes.
"""
import csv
import errno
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


import argparse
import copy


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
OUT = PROJECT / 'dataset' / 'setup' / 'stage4' / 'test' / 'CTLE-IND'
SOURCE = PROJECT / 'dataset' / 'setup' / 'Ind' / 'stage3_lhs_v03_isyirp2s' / 'CTLE_Dataset'
SECTION = '02_CTLE_IND'
MODE = 'ind_stage4_test_global_lhs_v1'
STAGE = 'stage4_test'
COUNT = 10
ENV_BATCH = 'CTLE_IND_STAGE4_TEST_BATCH'
SETTINGS = ROOT / 'ctle_ind_stage4_test_v03.json'
FIELDS = ('w_finger_m','l_m','rl_ohm','rs_ohm','cs_f','ibias_a','ind_h')
HEADER = ['sample_id'] + list(FIELDS)
EXPECTED_RANGES = dict(zip(FIELDS, [(3e-7,2.7e-6),(30e-9,216e-9),(75.,600.),(50.,1000.),(10e-15,300e-15),(1e-4,1.5e-3),(2e-10,3.6e-9)]))
STEPS = {'w_finger_m':1e-8,'l_m':1e-9}
TEMPLATE_SHA = '93231ae9074704066ae565b6fec200a2c61418b67e03fafbf6b95676cfdd098f'
GRID = np.logspace(5, 11, 1201, dtype=np.float64)
CFG, SPEC = {}, {}
OP_CHECKS = ('parameter_valid','dc_success','op_data_pass','saturation_pass',
             'voltage_pass','bias_pass','node_pass','symmetry_pass','power_pass','body_junction_pass')
FIXED_CONFIG = {'vdd_v':.9,'vin_cm_v':.5,'vac_per_side_v':.5,'phase_plus_deg':0,
                'phase_minus_deg':180,'cl_per_output_f':40e-15,'number_of_fingers':8,
                'multiplicity':1,'temperature_c':27,'tnom_c':27,'f_start_hz':1e5,
                'f_stop_hz':1e11,'points_per_decade':200,'expected_points':1201,
                'model_section':'top_tt','mos_cell':'nmos_rf_ulvt_nw','pdk_library':'tsmcN28'}
HEADERS = {'parameters': 'sample_id,w_finger_m,l_m,rl_ohm,rs_ohm,cs_f,ibias_a', 'mos_op': 'sample_id,device_name,mos_type,role,op_path,region_raw,region_label,vg_v,vd_v,vs_v,vb_v,vgs_ext_v,vds_ext_v,vgd_ext_v,vgb_ext_v,vbs_ext_v,vbd_ext_v,vgs_v,vds_v,vgd_v,vgb_v,vbs_v,vbd_v,vth_v,vdsat_v,saturation_margin_v,id_a,gm_s,gds_s,gmb_s,cgs_f,cgd_f,cdb_f,gm_over_id_per_v,gm_over_gds', 'circuit_op': 'sample_id,vdd_v,vin_p_v,vin_n_v,vout_p_v,vout_n_v,vsource1_v,vsource2_v,vin_cm_v,vout_cm_v,vout_diff_dc_v,i_vdd_a,i_bias1_a,i_bias2_a,p_vdd_w', 'validation': 'sample_id,parameter_valid,run_status,dc_success,ac_success,op_data_pass,region_pass,saturation_pass,voltage_pass,bias_pass,node_pass,symmetry_pass,power_pass,body_junction_pass,frequency_grid_pass,ac_data_pass,dc_operating_valid,reliability_status,body_layout_status,reliability_verified,final_valid,release_verified,failure_reason,reasons_json,simulation_time_s,warning_count'}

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


def resolve_numeric(value, declarations):
    """Resolve a literal or simple parameter alias; never infer from its name."""
    seen = set()
    while value in declarations and value not in seen:
        seen.add(value)
        value = declarations[value]
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (ValueError, TypeError):
        return None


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
    mos_all = [e for e in elements if e["kind"] == CFG["mos_cell"] and len(e["pins"]) == 4]
    if len(mos_all) != 2:
        raise ValueError("CTLE-Ind adapter expects two RF NMOS; actual count=%d" % len(mos_all))
    mos_by_side = {s: choose([e for e in mos_all if e["pins"][1] == ports["in_"+s]],
                             "RF NMOS driven by in_"+s) for s in ("p","n")}
    for s, aliases in (("p", ("outp", "Vout+", "voutp")), ("n", ("outn", "Vout-", "voutn"))):
        key = "out_"+s
        ports[key] = select_port(key, output_nodes, aliases)
        if ports[key] is None and mos_by_side[s]["pins"][0] in output_nodes:
            ports[key] = mos_by_side[s]["pins"][0]
    if None in ports.values() or len(set(ports.values())) != 4:
        raise ValueError("Ambiguous external port polarity; set CTLE_PORTS_JSON with four actual port names")
    topology["nodes"] = dict(ports, vdd=supply, ground=ground)
    topology["sources"] = {"supply": power["name"]}
    topology["port_aliases"] = {key:[value] for key,value in ports.items()}
    topology["dc_all_nodes"] = sorted(all_nodes - {ground})
    parameters = {"Vdd":"vdd_v", "Vin":"vin_cm_v", "Vdc":"vac_per_side_v"}
    declarations = {}
    depth = 0
    for line in lines:
        code = line.split("//", 1)[0].strip()
        if re.match(r"subckt\b", code):
            depth += 1
        if depth == 0 and re.match(r"parameters\s+", code):
            for key, val in re.findall(r'(?<!\S)([A-Za-z_][\w]*)\s*=\s*("[^"]*"|\S+)', code):
                declarations[key] = val.strip('"')
        if re.match(r"ends\b", code):
            depth -= 1
    def bind(element, key, possible, field):
        val = attribute(element["properties"], key)
        if val not in possible:
            raise ValueError("%s %s must reference %s, got %s" % (element["name"],key,possible,val))
        parameters[val] = field
    lines[power["line"]] = set_attribute(lines[power["line"]], "mag", "0")
    devices = []
    for ordinal, s in enumerate(("p","n"),1):
        mos = mos_by_side[s]
        nr = attribute(mos["properties"], "nr")
        multi = attribute(mos["properties"], "multi")
        actual_nr = resolve_numeric(nr, declarations)
        actual_multi = resolve_numeric(multi, declarations)
        if actual_nr != CFG["number_of_fingers"] or actual_multi != CFG["multiplicity"]:
            raise ValueError("Selected netlist %s; MOS %s: nr=%s (resolved %s), multi=%s (resolved %s); expected nr=8 multi=1. Only actual MOS attributes are checked; unrelated design variables are ignored. No netlist geometry was modified." % (source, mos["name"], nr, actual_nr, multi, actual_multi))
        bind(mos,"wr",("W",),"w_finger_m")
        bind(mos,"lr",("L",),"l_m")
        d,g,source_node,body = mos["pins"]
        topology["nodes"]["source"+str(ordinal)] = source_node
        devices.append(dict(name=mos["name"],role="amplifier",expected_region=None,
                            d=d,g=g,s=source_node,b=body,op_path=None,
                            nr_expression=nr,multi_expression=multi,
                            nr=actual_nr,multi=actual_multi))
        ins = choose([e for e in inputs if e["pins"][0] == ports["in_"+s]], "input "+s)
        lines[ins["line"]] = set_attribute(set_attribute(lines[ins["line"]],"mag","Vdc"),"phase",0 if s=="p" else 180)
        sink = choose([e for e in direct("isource","ibias","dc") if e["pins"] == [source_node,ground]], "bias sink "+s)
        topology["sources"]["bias"+str(ordinal)] = sink["name"]
    topology["devices"] = devices
    for e in loads:
        bind(e,"c",("CL","Cl"),"cl_per_output_f")
    # RL may be in series with an inductor. Do not require RL directly between Vdd and drain.
    resistors = [e for e in elements if e["kind"] == "resistor" and attribute(e["properties"],"r") in ("RL","Rl")]
    if len(resistors)!=2:
        raise ValueError("Expected two RL load resistors")
    for e in resistors:
        bind(e,"r",("RL","Rl"),"rl_ohm")
    pair = sorted(d["s"] for d in devices)
    for kind,key,possible,field in (("resistor","r",("Rs",),"rs_ohm"),("capacitor","c",("CS","Cs"),"cs_f")):
        e = choose([e for e in elements if e["kind"]==kind and sorted(e["pins"])==pair and attribute(e["properties"],key) in possible], field)
        bind(e,key,possible,field)
    parameters["ibias"] = "ibias_a"
    # Do not assign a role to a parameter based on its name. Unscanned
    # declarations are preserved verbatim in the original netlist; in particular,
    # an unused n=4 has no effect on MOS nr=8 or on the five-point sweep.
    topology["parameter_declaration_policy"] = {
        "existing": sorted(set(parameters) & set(declarations)),
        "injected_in_generated_deck": sorted(set(parameters) - set(declarations)),
        "source": "Verified circuit bindings and v0.3 configuration / sample parameters",
    }
    topology["fixed_design_variables"] = {
        key: {"netlist_value": value} for key, value in declarations.items()
        if key not in parameters}
    for spec in topology["parameters"]:
        spec["netlist"] = choose([key for key,value in parameters.items() if value==spec["field"]],spec["field"]+" parameter")
    topology["inductive_elements"] = [{"name":e["name"],"pins":e["pins"],"kind":e["kind"],"properties":e["properties"]}
        for e in elements if "ind" in e["kind"].lower()]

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
    seen = set()
    for original in lines:
        # Match only the executable part, not parameter names in comments.
        body, marker, comment = original.partition("//")
        code = body.strip()
        if re.match(r"simulator\s+lang\s*=", code):
            continue
        if re.match(r"subckt\b", code):
            depth += 1
        if depth == 0 and re.match(r"parameters\s+", code):
            for name in parameter_names:
                if attribute(code, name) is not None:
                    if name in seen:
                        raise ValueError("Duplicate top-level declaration: " + name)
                    seen.add(name)
                    body = set_attribute(body, name, values.pop(name))
            original = body + marker + comment
        if depth == 0 and re.match(r"\S+\s+options\b", code):
            original = re.sub(r"\s+(?:temp|tnom|reltol|vabstol|iabstol)\s*=\s*\S+",
                              "", original)
        result.append(original)
        if re.match(r"ends\b", code):
            depth -= 1
    # ADE design() often points to the circuit fragment, with parameters
    # supplied separately by desVar(). Materialize only bound design variables
    # using the canonical sample and configuration. Never edit the source file.
    if values:
        result[1:1] = ["// CTLE: declarations supplied by dataset configuration",
                       "parameters " + " ".join(name + "=" + val
                                                for name, val in values.items())]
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
        side = "p" if ordinal == 1 else "n"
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
                    "vsource1_v", "vsource2_v")]
    bias_values = [(key, circuit[key]) for key in ("i_bias1_a", "i_bias2_a")]
    core = device_values("region_raw vth_v vdsat_v vds_v id_a gm_s gds_s")
    check("op_data_pass", "OP_MISSING",
          core + node_values + bias_values + [("i_vdd_a", circuit["i_vdd_a"])],
          lambda _: True, "finite")
    # Region-code mapping requires a local ADE comparison.
    note("REGION_UNKNOWN", "devices", message="Raw region recorded; subthreshold accepted for pilot; no region gate")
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





def close(a,b):
    return math.isclose(float(a),float(b),rel_tol=1e-10,abs_tol=0.)


def inside(x, lo, hi):
    return (x >= lo or close(x,lo)) and (x <= hi or close(x,hi))


def read_table(path):
    with path.open(newline='',encoding='utf-8-sig') as f:
        reader=csv.DictReader(f); rows=list(reader); header=reader.fieldnames
    indexed={r['sample_id']:r for r in rows}
    if len(indexed)!=len(rows):
        raise ValueError('Duplicate IDs: '+str(path))
    return header,indexed


def numeric_op_ok(v):
    return (v.get('run_status')=='completed' and
            all(v.get(k)=='pass' for k in OP_CHECKS) and
            v.get('region_pass') in ('pass','unknown') and
            'MODEL_RANGE' not in v.get('failure_reason',''))


def metrics(h):
    mag=20*np.log10(np.maximum(np.abs(h),1e-300)); i=int(np.argmax(mag))
    peak=float(mag[i]); lf=float(mag[0]); target=peak-3.
    def crossing(a,b):
        fraction=(target-mag[a])/(mag[b]-mag[a])
        return float(np.exp(np.log(GRID[a])+fraction*(np.log(GRID[b])-np.log(GRID[a]))))
    lower=upper=None
    for j in range(i-1,-1,-1):
        if mag[j]<=target:
            lower=crossing(j,j+1); break
    for j in range(i+1,len(mag)):
        if mag[j]<=target:
            upper=crossing(j-1,j); break
    return {'lf_gain_db':lf,'peak_gain_db':peak,'peaking_db':peak-lf,
            'peak_frequency_hz':float(GRID[i]),'peak_minus_3db_lower_hz':lower,
            'peak_minus_3db_upper_hz':upper,
            'peak_minus_3db_width_hz':upper-lower if lower is not None and upper is not None else None,
            'peak_minus_3db_width_decades':math.log10(upper/lower) if lower is not None and upper is not None and upper>lower else None,
            'lower_crossing_censored':lower is None,'upper_crossing_censored':upper is None,
            'peak_at_upper_edge':i==len(mag)-1,'peak_at_lower_edge':i==0}


def set_config(config,header):
    global CFG,SPEC
    for k,v in FIXED_CONFIG.items():
        actual=config.get(k)
        if (not close(actual,v) if isinstance(v,(int,float)) and actual is not None else actual!=v):
            raise ValueError('Unexpected fixed condition %s: %r (expected %r)'%(k,actual,v))
    CFG=copy.deepcopy(config)
    SPEC={'headers':dict(HEADERS,parameters=','.join(header))}


def validate_point(p,specs):
    for k,s in specs.items():
        x=float(p[k]); lo=float(s['min']); hi=float(s['max'])
        if not math.isfinite(x) or not inside(x,lo,hi):
            raise ValueError('Out of bounds %s=%g [%g,%g]'%(k,x,lo,hi))
        if s.get('step'):
            n=(x-lo)/float(s['step'])
            if abs(n-round(n))>1e-6: raise ValueError('Off geometry grid: '+k)


def bounds(specs):
    return {k:[float(s['min']),float(s['max'])] for k,s in specs.items()}


def point_key(p,fields):
    return tuple(format(float(p[k]),'.13g') for k in fields)


def write_csv(path,rows,fields):
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader()
        for r in rows:
            if any(isinstance(v,float) and not math.isfinite(v) for v in r.values()): raise ValueError('Nonfinite CSV value')
            writer.writerow(r)


def make_mapping(topo,count):
    nodes=dict(zip(('vdd_v','vin_p_v','vin_n_v','vout_p_v','vout_n_v','vsource1_v','vsource2_v'),
                   (topo['nodes'][k] for k in ('vdd','in_p','in_n','out_p','out_n','source1','source2'))))
    sources=dict(zip(('i_vdd_a','i_bias1_a','i_bias2_a'),(topo['sources'][k] for k in ('supply','bias1','bias2'))))
    devices={d['name']:d['name'] for d in topo['devices']}
    for node in topo['dc_all_nodes']: nodes['node.'+node]=node
    for d in topo['devices']:
        for t in ('d','g','s','b'):
            if d[t]!=topo['nodes']['ground']: nodes[d['name']+'.ext_'+t]=d[t]
    def pairs(m): return 'list('+' '.join('list(%s %s)'%(json.dumps(k),json.dumps(v)) for k,v in m.items())+')'
    return 'ctleSweepCount=%d\nctleNodes=%s\nctleSources=%s\nctleDevices=%s\nctlePorts=list(%s)\n'%(count,pairs(nodes),pairs(sources),pairs(devices),' '.join(json.dumps(topo['ports'][k]) for k in ('in_p','in_n','out_p','out_n')))


def bind_inductance(topo,parameter_names,original,ind):
    # The recovered five-point template kept the inductance fixed.  Bind
    # the actual original Stage 3 parameter to both physical inductors.
    spec=next(s for s in original['parameters'] if s['field']==ind)
    name=spec['netlist']
    if not isinstance(name,str) or not re.fullmatch(r'[A-Za-z_]\w*',name): raise ValueError('Unexpected inductance netlist name')
    elements=topo['inductive_elements']
    if len(elements)!=2 or any(attribute(e['properties'],'l')!=name for e in elements):
        raise ValueError('IND must be a shared l= parameter on exactly two inductors: '+str(elements))
    if name in parameter_names: raise ValueError('IND parameter already used by another circuit variable')
    parameter_names[name]=ind
    # Update metadata rather than leaving the scanned inductor in fixed vars.
    fixed=topo.get('fixed_design_variables',{}); declared=name in fixed
    fixed.pop(name,None)
    policy=topo['parameter_declaration_policy']
    dest='existing' if declared else 'injected_in_generated_deck'
    policy[dest]=sorted(set(policy[dest])|{name})
    for s in topo['parameters']:
        if s['field']==ind: s['netlist']=name
    return name




def read_settings():
    s = load_json(SETTINGS)
    if (s['stage'], s['topology'], s['sampling_source'], s['count'], s['include_in_formal_stage4']) != (STAGE,'CTLE-IND','global_lhs',COUNT,False):
        raise ValueError('This script is locked to the ten-point Stage 4 test')
    if type(s['seed']) is not int or not 0 <= s['seed'] < 2**32:
        raise ValueError('Invalid MT19937 seed')
    if set(s['parameters']) != set(FIELDS): raise ValueError('Unexpected parameter fields')
    for k in FIELDS:
        spec=s['parameters'][k]
        if not all(close(spec[t],v) for t,v in zip(('min','max'),EXPECTED_RANGES[k])):
            raise ValueError('Unexpected Stage4 test range: '+k)
        if spec['scale'] != ('linear' if k in STEPS else 'log') or spec.get('step') != STEPS.get(k):
            raise ValueError('Unexpected scale or geometry step: '+k)
    return s


def make_plan(s):
    specs=s['parameters']; rng=np.random.RandomState(s['seed']); n=COUNT
    # Exact stratification in normalized coordinates before geometry quantization.
    u=np.column_stack([(rng.permutation(n)+rng.random_sample(n))/n for k in FIELDS])
    if any(sorted(np.floor(u[:,j]*n).astype(int).tolist())!=list(range(n)) for j in range(len(FIELDS))):
        raise ValueError('LHS stratification failed')
    samples=[]; seen=set()
    for i,row in enumerate(u,1):
        p={'sample_id':'IND_TEST_%06d'%i}
        for k,x in zip(FIELDS,row):
            sp=specs[k]; lo=float(sp['min']); hi=float(sp['max'])
            if sp['scale']=='linear':
                value=lo+(hi-lo)*float(x); step=sp['step']
                value=min(hi,max(lo,lo+round((value-lo)/step)*step))
            else:
                value=math.exp(math.log(lo)+float(x)*(math.log(hi)-math.log(lo)))
            p[k]=float(value)
        validate_point(p,specs); key=point_key(p,FIELDS)
        if key in seen: raise ValueError('Duplicate quantized LHS point; stop without simulation or automatic refill')
        seen.add(key)
        samples.append({'parameters':p,'lhs_unit_coordinates':dict(zip(FIELDS,map(float,row)))})
    return {'mode':MODE,'stage':STAGE,'topology':'CTLE-IND','sampling_source':'global_lhs','count':n,
            'seed':s['seed'],'rng':'numpy.random.RandomState(MT19937)','numpy_version':np.__version__,
            'fields':list(FIELDS),'parameter_header':HEADER,'parameter_specs':specs,'duplicate_count':0,
            'duplicate_policy':'full seven-parameter tuple after geometry quantization (.13g); within test only; abort, no refill',
            'include_in_formal_stage4':False,'samples':samples,
            'metric_policy':'LF=100 kHz; global sampled maximum; first post-peak -3 dB crossing; interpolation in log frequency and dB; no performance filtering'}


def historical_source():
    # Read only the already verified configuration, topology and ADE template.
    topo=load_json(SOURCE/SECTION/'topology.json'); config=load_json(SOURCE/'config.json')
    source=SOURCE/SECTION/'template.scs'
    if topo.get('topology_id')!='ctle_ind_01' or topo.get('variant_id')!='ctle_ind_01_nf8_m1':
        raise ValueError('Wrong historical CTLE-IND topology')
    if digest(source)!=TEMPLATE_SHA or topo['template_sha256']!=TEMPLATE_SHA or digest(SOURCE/'config.json')!=topo['config_sha256']:
        raise ValueError('Historical configuration/template hash mismatch')
    set_config(config,HEADER)
    specs={sp['field']:sp for sp in topo['parameters']}
    if set(specs)!=set(FIELDS) or any(not close(specs[k]['step'],v) for k,v in STEPS.items()):
        raise ValueError('Historical parameter mapping/geometry grid differs')
    return config,topo,source


def deck_values(deck,names,p):
    expected={name:float(dict(CFG,**p)[field]) for name,field in names.items()}
    found={k:[] for k in names}; depth=0
    for line in deck.splitlines():
        code=line.split('//',1)[0].strip()
        if re.match(r'subckt\b',code): depth+=1
        if depth==0 and re.match(r'parameters\s+',code):
            for k in names:
                value=attribute(code,k)
                if value is not None: found[k].append(float(value))
        if re.match(r'ends\b',code): depth-=1
    if any(len(found[k])!=1 or found[k][0]!=v for k,v in expected.items()):
        raise ValueError('Actual rendered deck parameter mismatch: '+p['sample_id'])
    # Check the original ideal inductors and shared RL in the actual deck.
    ind=next(k for k,v in names.items() if v=='ind_h')
    rl=next(k for k,v in names.items() if v=='rl_ohm')
    inductors=[]; resistors=[]
    for line in deck.splitlines():
        m=re.match(r'^\s*(\S+)\s+\([^)]*\)\s+(inductor|resistor)\s+(.*)',line)
        if m:
            if m[2]=='inductor': inductors.append(attribute(m[3],'l'))
            elif attribute(m[3],'r')==rl: resistors.append(m[1])
    if inductors!=[ind,ind] or len(resistors)!=2:
        raise ValueError('Shared IND/RL binding failed')
    return {field:found[name][0] for name,field in names.items() if field in FIELDS}


def prepare(plan):
    if OUT.exists(): raise ValueError('Test output already exists; archive it manually before a new run: '+str(OUT))
    for tool in ('spectre','ocean'):
        if not shutil.which(tool): raise ValueError('Cadence executable unavailable: '+tool)
    config,original,source=historical_source(); topo=copy.deepcopy(original)
    specs=copy.deepcopy(original['parameters'])
    topo['parameters']=[sp for sp in specs if sp['field']!='ind_h']
    lines,names,includes=prepare_netlist(source,topo)
    topo['parameters']=specs
    bind_inductance(topo,names,original,'ind_h')
    for sp in specs:
        k=sp['field']; policy=plan['parameter_specs'][k]
        sp.update(min=policy['min'],max=policy['max'],distribution='lhs_'+policy['scale'])
        if k=='ind_h': sp['description']='Per-side ideal load inductance; Stage 4 test candidate range, in H; not PDK-qualified.'
        if unique([name for name,field in names.items() if field==k],k+' binding')!=sp['netlist']:
            raise ValueError('Original mapping differs: '+k)
    for k in ('ports','nodes','sources','response_definition'):
        if topo[k]!=original[k]: raise ValueError('Original mapping differs: '+k)
    def devmap(d): return tuple(d.get(k) for k in ('name','role','d','g','s','b','nr','multi'))
    if [devmap(d) for d in topo['devices']]!=[devmap(d) for d in original['devices']]: raise ValueError('MOS mapping differs')
    if includes!=config.get('provenance',{}).get('resolved_model_files',[]): raise ValueError('Original PDK include paths/sections/hashes differ')
    ver=subprocess.run(['spectre','-W'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,universal_newlines=True,env=cadence_env())
    if ver.returncode: raise ValueError('Spectre version check failed: '+ver.stdout)
    config.update(seed=plan['seed'],pilot_n=COUNT,stage=STAGE,topology='CTLE-IND',include_in_formal_stage4=False)
    config['provenance']={'spectre_version':ver.stdout.strip(),'extraction_backend':'OCEAN','resolved_model_files':includes,'effective_options':None}
    rendered=[]
    for row in plan['samples']:
        p=row['parameters']; deck=render(lines,names,p,topo)
        actual=deck_values(deck,names,p)
        if any(actual[k]!=p[k] for k in FIELDS): raise ValueError('Rendered values differ from manifest')
        rendered.append(deck)
    # Exclusive mkdir: a previous test (even unfinished) is never overwritten.
    OUT.parent.mkdir(parents=True,exist_ok=True); OUT.mkdir()
    work=OUT/'_work_tmp'; work.mkdir()
    shutil.copyfile(str(source),str(OUT/'template.scs'))
    topo.update(template_sha256=digest(OUT/'template.scs'),geometry_status='unverified',sweep={'mode':MODE,'count':COUNT,'seed':plan['seed']},dataset_directory='CTLE-IND')
    topo['sample_prefix']='IND_TEST'
    for d,old_d in zip(topo['devices'],original['devices']):
        d['op_path']=old_d.get('op_path')
    save_json(OUT/'config.json',config); topo['config_sha256']=digest(OUT/'config.json')
    save_json(OUT/'topology.json',topo)
    plan['source_dataset']=str(SOURCE.relative_to(PROJECT)); plan['source_template_sha256']=TEMPLATE_SHA
    plan['netlist_parameter_mapping']=names
    save_json(OUT/'sampling_plan.json',plan)
    (OUT/'mapping.il').write_text(make_mapping(topo,COUNT),encoding='utf-8')
    for row,deck in zip(plan['samples'],rendered):
        p=row['parameters']; d=work/p['sample_id']; d.mkdir()
        save_json(d/'parameters.json',p); (d/'input.scs').write_text(deck,encoding='utf-8')
    manifest={'files':{n:digest(OUT/n) for n in ('config.json','topology.json','sampling_plan.json','mapping.il','template.scs')},
              'decks':{r['parameters']['sample_id']:digest(work/r['parameters']['sample_id']/'input.scs') for r in plan['samples']}}
    save_json(work/'manifest.json',manifest)
    return OUT


def get_plan(batch,full=False):
    if batch.resolve()!=OUT.resolve(): raise ValueError('Only the fixed Stage4 test path is permitted')
    if (batch/'summary.json').exists(): raise ValueError('Already published; no overwrite: '+str(batch))
    work=batch/'_work_tmp'; manifest=load_json(work/'manifest.json')
    for name,h in manifest['files'].items():
        if digest(batch/name)!=h: raise ValueError('Frozen file changed: '+name)
    plan=load_json(batch/'sampling_plan.json'); topo=load_json(batch/'topology.json')
    if plan['mode']!=MODE or plan['count']!=COUNT or len(plan['samples'])!=COUNT or plan['include_in_formal_stage4'] is not False:
        raise ValueError('Invalid frozen plan')
    set_config(load_json(batch/'config.json'),HEADER)
    if full:
        seen=set()
        for i,row in enumerate(plan['samples'],1):
            p=row['parameters']; sid='IND_TEST_%06d'%i; d=work/sid
            if p['sample_id']!=sid or p!=load_json(d/'parameters.json') or digest(d/'input.scs')!=manifest['decks'][sid]:
                raise ValueError('Frozen sample changed: '+sid)
            validate_point(p,plan['parameter_specs']); key=point_key(p,FIELDS)
            if key in seen: raise ValueError('Repeated sample')
            seen.add(key)
            deck_values((d/'input.scs').read_text(encoding='utf-8'),plan['netlist_parameter_mapping'],p)
    return plan,topo,manifest


def simulate(batch,index):
    plan,_,manifest=get_plan(batch)
    if not 1<=index<=COUNT: raise ValueError('Invalid sample index')
    p=plan['samples'][index-1]['parameters']; sid=p['sample_id']; d=batch/'_work_tmp'/sid
    if p!=load_json(d/'parameters.json') or digest(d/'input.scs')!=manifest['decks'][sid]: raise ValueError('Frozen deck changed: '+sid)
    if (d/'execution.json').exists() or (d/'console.log').exists():
        raise ValueError('Sample was already attempted; do not rerun or overwrite: '+sid)
    began=time.monotonic(); code=None; status='sim_error'
    with (d/'console.log').open('x',encoding='utf-8') as log:
        try:
            proc=subprocess.Popen(['spectre','input.scs','-format','psfbin','-raw','psf','+log','spectre.log'],cwd=str(d),stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=cadence_env())
            try:
                code=proc.wait(timeout=CFG['timeout_s']); status='completed' if code==0 else 'sim_error'
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGKILL); code=proc.wait(); status='timeout'
        except OSError as e:
            log.write('Spectre launch error: '+str(e)+'\n')
    save_json(d/'execution.json',{'status':status,'seconds':time.monotonic()-began,'returncode':code})
    return 0 if (d/'psf').is_dir() else 1


def response_metrics(h):
    m=metrics(h); mag=20*np.log10(np.maximum(np.abs(h),1e-300))
    m['peak_location']='lower_edge' if m['peak_at_lower_edge'] else 'upper_edge' if m['peak_at_upper_edge'] else 'interior'
    m['post_peak_minus_3db_hz']=m['peak_minus_3db_upper_hz']
    m['post_peak_minus_3db_status']='peak_at_upper_edge' if m['peak_at_upper_edge'] else 'not_reached_by_100ghz' if m['upper_crossing_censored'] else 'crossing_found'
    for ghz in (10,25,40,50):
        m['gain_%dghz_db'%ghz]=float(np.interp(math.log10(ghz*1e9),np.log10(GRID),mag))
    return m


def validate_publication(data,tables,extra,ids,a,topo):
    planned=[r['sample_id'] for r in tables['parameters']]
    if len(planned)!=COUNT or len(set(planned))!=COUNT: raise ValueError('Parameter count/IDs mismatch')
    for name in ('parameters','circuit_op','validation','response_metrics','sampling_manifest'):
        _,rows=read_table(data/(name+'.csv'))
        if list(rows)!=planned: raise ValueError('CSV identity/order mismatch: '+name)
    for name in ('parameters','sampling_manifest'):
        _,rows=read_table(data/(name+'.csv'))
        for p in tables['parameters']:
            if any(float(rows[p['sample_id']][k])!=p[k] for k in FIELDS): raise ValueError('Parameter round-trip mismatch')
    with (data/'mos_op.csv').open(newline='',encoding='utf-8') as f:
        pairs=[(r['sample_id'],r['device_name']) for r in csv.DictReader(f)]
    if pairs!=[(sid,d['name']) for sid in planned for d in topo['devices']]: raise ValueError('MOS ID/device mismatch')
    freq=np.load(str(data/'frequency.npy'),allow_pickle=False)
    if not np.array_equal(freq,GRID): raise ValueError('Frequency grid round-trip mismatch')
    with np.load(str(data/'ac_response.npz'),allow_pickle=False) as z:
        if set(z.files)!={'sample_ids','H_real','H_imag'} or z['sample_ids'].tolist()!=ids or ids!=[v['sample_id'] for v in tables['validation'] if v['ac_data_pass']=='pass']:
            raise ValueError('NPZ keys or ID mismatch')
        if z['H_real'].shape!=(len(ids),1201) or z['H_imag'].shape!=(len(ids),1201) or not np.array_equal(z['H_real'],a.real) or not np.array_equal(z['H_imag'],a.imag):
            raise ValueError('NPZ response round-trip mismatch')


def preserve_diagnostic(d,root,keep_psf):
    dest=root/d.name; dest.mkdir(parents=True,exist_ok=False)
    for name in ('input.scs','parameters.json','execution.json','extraction_status.txt','console.log','spectre.log','extraction.log','ac.tsv','dc.tsv'):
        if (d/name).is_file(): shutil.copy2(str(d/name),str(dest/name))
    # Keep PSF only for failed/incomplete extraction; never for normal samples.
    if keep_psf and (d/'psf').is_dir(): shutil.copytree(str(d/'psf'),str(dest/'psf'))


# Publication and cleanup are deliberately separate when OCEAN owns the PSF.
# Also accepts the original v03 publication marker for recovery after Errno 39.
DATA_FILES = {'frequency.npy','ac_response.npz','parameters.csv','circuit_op.csv',
              'mos_op.csv','validation.csv','response_metrics.csv','sampling_manifest.csv'}
META_FILES = {'config.json','topology.json','sampling_plan.json','mapping.il','template.scs'}


def verify_published(batch):
    if batch.resolve()!=OUT.resolve(): raise ValueError('Only the fixed Stage4 test path is permitted')
    if not (batch/'summary.json').is_file():
        raise ValueError('No published summary.json; keep _work_tmp and inspect before cleanup')
    summary=load_json(batch/'summary.json')
    if (summary.get('stage')!=STAGE or summary.get('topology')!='CTLE-IND' or
            summary.get('planned_count')!=COUNT or summary.get('attempted_count')!=COUNT or
            summary.get('include_in_formal_stage4') is not False or
            summary.get('parameter_and_response_integrity_pass') is not True):
        raise ValueError('Publication marker is incomplete or not this test; no cleanup')
    for root,hashes,expected in ((batch,summary.get('metadata_file_sha256',{}),META_FILES),
                                  (batch/'data',summary.get('data_file_sha256',{}),DATA_FILES)):
        if set(hashes)!=expected: raise ValueError('Incomplete publication hash manifest')
        for name,h in hashes.items():
            f=root/name
            if not f.is_file() or f.is_symlink() or digest(f)!=h:
                raise ValueError('Published file missing or changed: '+str(f))
    planned=['IND_TEST_%06d'%i for i in range(1,COUNT+1)]
    data=batch/'data'
    for name in ('parameters','circuit_op','validation','response_metrics','sampling_manifest'):
        _,rows=read_table(data/(name+'.csv'))
        if list(rows)!=planned: raise ValueError('Published sample IDs mismatch: '+name)
    _,validation=read_table(data/'validation.csv')
    _,manifest=read_table(data/'sampling_manifest.csv')
    _,parameters=read_table(data/'parameters.csv')
    valid=[sid for sid in planned if validation[sid]['ac_data_pass']=='pass']
    if len(valid)!=summary.get('ac_valid_count') or COUNT-len(valid)!=summary.get('ac_invalid_count'):
        raise ValueError('Published AC counts mismatch')
    plan=load_json(batch/'sampling_plan.json')
    if [r['parameters']['sample_id'] for r in plan['samples']]!=planned:
        raise ValueError('Published plan IDs mismatch')
    for row in plan['samples']:
        p=row['parameters']; sid=p['sample_id']
        if any(float(parameters[sid][k])!=p[k] or float(manifest[sid][k])!=p[k] for k in FIELDS):
            raise ValueError('Published parameter mismatch: '+sid)
    topo=load_json(batch/'topology.json')
    with (data/'mos_op.csv').open(newline='',encoding='utf-8') as f:
        pairs=[(r['sample_id'],r['device_name']) for r in csv.DictReader(f)]
    if pairs!=[(sid,d['name']) for sid in planned for d in topo['devices']]:
        raise ValueError('Published MOS IDs mismatch')
    if not np.array_equal(np.load(str(data/'frequency.npy'),allow_pickle=False),GRID):
        raise ValueError('Published frequency grid mismatch')
    with np.load(str(data/'ac_response.npz'),allow_pickle=False) as z:
        if set(z.files)!={'sample_ids','H_real','H_imag'} or z['sample_ids'].tolist()!=valid:
            raise ValueError('Published NPZ IDs or keys mismatch')
        for k in ('H_real','H_imag'):
            if z[k].shape!=(len(valid),1201) or not np.isfinite(z[k]).all():
                raise ValueError('Published NPZ shape or finite check failed: '+k)
    bad=summary.get('diagnostic_sample_ids',[])
    if not isinstance(bad,list) or len(set(bad))!=len(bad) or not set(bad).issubset(planned):
        raise ValueError('Invalid diagnostic IDs')
    for sid in bad:
        d=batch/'diagnostics'/sid
        for n in ('input.scs','parameters.json','execution.json','extraction_status.txt'):
            if not (d/n).is_file(): raise ValueError('Missing published diagnostic: '+str(d/n))
        # A previous cleanup may already have removed some source files. Compare
        # all surviving diagnostic sources against their published copies.
        src=batch/'_work_tmp'/sid
        for f in src.rglob('*'):
            if f.is_file() and (f.relative_to(src).parts[0] in
                    ('input.scs','parameters.json','execution.json','extraction_status.txt','console.log','spectre.log','extraction.log','ac.tsv','dc.tsv','psf')):
                target=d/f.relative_to(src)
                # PSF is intentionally optional for extraction warnings only.
                if f.relative_to(src).parts[0]=='psf' and not (d/'psf').is_dir():
                    continue
                if not target.is_file() or digest(f)!=digest(target):
                    raise ValueError('Diagnostic copy mismatch: '+str(target))
    for name,h in summary.get('diagnostic_file_sha256',{}).items():
        f=batch/'diagnostics'/name
        if not f.is_file() or digest(f)!=h:
            raise ValueError('Published diagnostic hash mismatch: '+str(f))
    return summary


def cleanup(batch):
    summary=verify_published(batch)
    work=batch/'_work_tmp'
    if work.is_symlink(): raise ValueError('Refuse symlink work directory')
    if work.exists():
        # On HGFS a removal may transiently return ENOTEMPTY/EBUSY. Never
        # ignore permanent failures, and never touch data/ or diagnostics/.
        for attempt in range(6):
            try:
                shutil.rmtree(str(work)); break
            except OSError as error:
                if not work.exists(): break
                if error.errno not in (errno.ENOTEMPTY,errno.EBUSY,errno.ENOENT) or attempt==5:
                    raise ValueError('Published data verified; cleanup incomplete, remaining work retained. Close OCEAN and retry cleanup: '+str(error))
                time.sleep(0.5*(attempt+1))
    if work.exists(): raise ValueError('Work directory remains; retry cleanup after OCEAN exits')
    print('Published data verified; temporary work cleanup complete (or already clean).',flush=True)
    print(json.dumps(summary,indent=2,allow_nan=False),flush=True)
    return 0


def finish(batch,defer_cleanup=False):
    plan,topo,_=get_plan(batch,full=True); work=batch/'_work_tmp'
    if (batch/'data').exists() or (batch/'diagnostics').exists():
        raise ValueError('Partial publication exists; preserve work for manual recovery, do not overwrite')
    for row in plan['samples']:
        d=work/row['parameters']['sample_id']
        if not (d/'execution.json').is_file() or not (d/'extraction_status.txt').is_file():
            raise ValueError('Missing simulation/extraction state; no cleanup: '+str(d))
    stage=Path(tempfile.mkdtemp(prefix='publish_',dir=str(work))); data=stage/'data'; data.mkdir()
    tables={k:[] for k in SPEC['headers']}; ids=[]; responses=[]; extras=[]; met=[]; bad=[]; completed=0; op_good=0
    metric_fields=list(response_metrics(np.ones(len(GRID),dtype=complex)))
    for row in plan['samples']:
        sid=row['parameters']['sample_id']; d=work/sid
        p,mos,circuit,v,h=collect(d,topo)
        if p!=row['parameters'] or v['sample_id']!=sid or circuit['sample_id']!=sid: raise ValueError('Collected ID/parameter mismatch')
        if [(m['sample_id'],m['device_name']) for m in mos]!=[(sid,dev['name']) for dev in topo['devices']]: raise ValueError('MOS identity mismatch')
        extraction_state=(d/'extraction_status.txt').read_text().strip()
        log=(d/'extraction.log').read_text(errors='replace') if (d/'extraction.log').exists() else ''
        # Preserve inherited validation results; report extraction issues separately.
        # Historical extraction intentionally derives vgd/vgb when the primitive
        # does not expose them. Do not misclassify these documented fallbacks.
        log_issues=[]
        for line in log.splitlines():
            parts=line.split('\t'); kind=parts[0]
            if kind in ('OP_READ_ERROR','OP_NONNUMERIC') and len(parts)>=3 and parts[-1] in ('vgd','vgb'):
                devrow=next((m for m in mos if m['op_path']==parts[1]),None)
                if devrow is not None and devrow.get(parts[-1]+'_v') is not None: continue
            if kind in ('PSF_OPEN_ERROR','RESULT_ENUM_ERROR','DC_RESULT_MISSING','OP_RESULT_MISSING','AC_RESULT_MISSING','DC_EXTRACT_ERROR','OP_EXTRACT_ERROR','AC_EXTRACT_ERROR','OP_PATH_MISSING','OP_READ_ERROR','OP_NONNUMERIC','BIAS_READ_ERROR','BIAS_NONNUMERIC','BIAS_SOURCE_MISSING'):
                log_issues.append(line)
        extract_problem=(extraction_state!='ok' or not (d/'extraction.log').exists() or not (d/'dc.tsv').is_file() or not (d/'ac.tsv').is_file() or bool(log_issues))
        for dev,m in zip(topo['devices'],mos):
            if m['op_path'] and dev['op_path'] not in (None,m['op_path']):
                raise ValueError('OP hierarchy differs from historical mapping: '+sid)
        diagnostic=extract_problem or v['run_status']!='completed' or h is None or v['op_data_pass']!='pass'
        if diagnostic:
            bad.append(sid)
            preserve_diagnostic(d,stage/'diagnostics',keep_psf=(v['run_status']!='completed' or h is None or v['op_data_pass']!='pass' or extraction_state!='ok'))
        for k,items in (('parameters',[p]),('mos_op',mos),('circuit_op',[circuit]),('validation',[v])): tables[k].extend(items)
        if h is not None: ids.append(sid); responses.append(h)
        good=numeric_op_ok(v); op_good+=int(good); completed+=int(load_json(d/'execution.json')['status']=='completed')
        met.append(dict(sample_id=sid,ac_data_pass=v['ac_data_pass'],**(response_metrics(h) if h is not None else {})))
        extra=dict(p,topology='CTLE-IND',stage=STAGE,sampling_source='global_lhs',seed=plan['seed'],include_in_formal_stage4=False,
                   run_status=v['run_status'],spectre_status=load_json(d/'execution.json')['status'],spectre_returncode=load_json(d/'execution.json')['returncode'],
                   extraction_status=extraction_state,extraction_issue=extract_problem,ac_data_pass=v['ac_data_pass'],frequency_grid_pass=v['frequency_grid_pass'],
                   numeric_op_pass=good,dc_operating_valid=v['dc_operating_valid'],diagnostics_retained=diagnostic,
                   deck_sha256=digest(d/'input.scs'))
        extras.append(extra)
    for k,rows in tables.items(): write_csv(data/(k+'.csv'),rows,SPEC['headers'][k].split(','))
    write_csv(data/'response_metrics.csv',met,['sample_id','ac_data_pass']+metric_fields)
    write_csv(data/'sampling_manifest.csv',extras,list(extras[0]))
    np.save(str(data/'frequency.npy'),GRID,allow_pickle=False)
    a=np.asarray(responses,dtype=np.complex128).reshape(len(responses),1201)
    np.savez_compressed(str(data/'ac_response.npz'),sample_ids=np.asarray(ids,dtype='U15'),H_real=a.real,H_imag=a.imag)
    validate_publication(data,tables,extras,ids,a,topo)
    good_run=(completed==COUNT and len(ids)==COUNT and not bad)
    summary={'stage':STAGE,'topology':'CTLE-IND','sampling_source':'global_lhs','seed':plan['seed'],'include_in_formal_stage4':False,
             'planned_count':COUNT,'attempted_count':len(extras),'spectre_completed_count':completed,
             'run_status_counts':{k:sum(x['run_status']==k for x in extras) for k in sorted(set(x['run_status'] for x in extras))},
             'ac_valid_count':len(ids),'ac_invalid_count':COUNT-len(ids),'numeric_op_pass_count':op_good,'numeric_op_not_pass_count':COUNT-op_good,
             'ac_and_numeric_op_pass_count':sum(x['numeric_op_pass'] and x['ac_data_pass']=='pass' for x in extras),
             'frequency_points':1201,'parameter_duplicates':plan['duplicate_count'],'diagnostic_sample_ids':bad,
             'parameter_and_response_integrity_pass':True,'metadata_file_sha256':{n:digest(batch/n) for n in ('config.json','topology.json','sampling_plan.json','mapping.il','template.scs')},'data_file_sha256':{f.name:digest(f) for f in sorted(data.iterdir())},
             'engineering_test_pass':good_run,'performance_filter_applied':False,
             'diagnostic_file_sha256':{str(f.relative_to(stage/'diagnostics')):digest(f) for f in sorted((stage/'diagnostics').rglob('*')) if f.is_file()},
             'cleanup_policy':'Only after verified publication and OCEAN exit; run cleanup separately when OCEAN launches the batch.'}
    # Commit data + diagnostics before the summary marker, then check actual files.
    if (batch/'data').exists() or (batch/'summary.json').exists() or (batch/'diagnostics').exists(): raise ValueError('Output appeared during publication')
    data.rename(batch/'data')
    if (stage/'diagnostics').exists(): (stage/'diagnostics').rename(batch/'diagnostics')
    validate_publication(batch/'data',tables,extras,ids,a,topo)
    if any(digest(batch/'data'/n)!=h for n,h in summary['data_file_sha256'].items()): raise ValueError('Published data hash mismatch')
    # Ensure bytes are flushed before deleting recoverable work files.
    for f in (batch/'data').iterdir():
        with f.open('rb') as handle: os.fsync(handle.fileno())
    for name in ('config.json','topology.json','sampling_plan.json','mapping.il','template.scs'):
        with (batch/name).open('rb') as handle: os.fsync(handle.fileno())
    if bad:
        for f in (batch/'diagnostics').rglob('*'):
            if f.is_file():
                with f.open('rb') as handle: os.fsync(handle.fileno())
    save_json(stage/'summary.json',summary)
    with (stage/'summary.json').open('rb') as handle: os.fsync(handle.fileno())
    (stage/'summary.json').rename(batch/'summary.json')
    if load_json(batch/'summary.json')!=summary: raise ValueError('Summary verification failed')
    # Flush directory entries as well as file contents before cleanup (Linux).
    dirs=[batch/'data',batch]
    if bad:
        dirs.extend([batch/'diagnostics']+[d for d in (batch/'diagnostics').rglob('*') if d.is_dir()])
    for d in reversed(dirs):
        fd=os.open(str(d),os.O_RDONLY)
        try:
            try: os.fsync(fd)
            except OSError as error:
                # Some Linux VM shared folders do not implement directory fsync.
                # Flush via Linux sync instead; other I/O errors retain the work.
                if error.errno not in (errno.EINVAL,errno.ENOTSUP,errno.ENOSYS): raise
                os.sync()
        finally: os.close(fd)
    # If cleanup is interrupted, final data and diagnostics are already complete.
    if defer_cleanup:
        print(json.dumps(summary,indent=2,allow_nan=False),flush=True)
        print("Publication complete. After OCEAN exits, run: python3 script/ctle_ind_stage4_test.py cleanup",flush=True)
    else:
        cleanup(batch)
    return 0 if good_run else 1


def ocean_run(batch):
    get_plan(batch,full=True)
    env=cadence_env(); env.update(CTLE_IND_STAGE4_TEST_BATCH=str(batch),CTLE_PYTHON=sys.executable,CTLE_HELPER=str(Path(__file__).resolve()))
    p=subprocess.run(['ocean','-nograph','-restore',str(ROOT/'ctle_ind_stage4_test.ocn')],cwd=str(PROJECT),env=env)
    if p.returncode: raise ValueError('OCEAN stopped; work retained: '+str(batch))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('command',nargs='?',default='run',choices=('run','plan','prepare','verify','simulate','finish','cleanup'))
    ap.add_argument('index',nargs='?',type=int)
    ap.add_argument('--batch',type=Path)
    ap.add_argument('--defer-cleanup',action='store_true',help='Publish only; cleanup after OCEAN exits')
    args=ap.parse_args()
    if args.command in ('verify','simulate','finish','cleanup'):
        batch=Path(args.batch or os.getenv(ENV_BATCH) or OUT).resolve()
        if args.command=='cleanup': return cleanup(batch)
        if args.command=='verify': get_plan(batch,full=True); return 0
        if args.command=='simulate':
            if args.index is None: ap.error('simulate requires index')
            return simulate(batch,args.index)
        return finish(batch,defer_cleanup=args.defer_cleanup)
    plan=make_plan(read_settings())
    if args.command=='plan': print(json.dumps(plan,indent=2,allow_nan=False)); return 0
    batch=prepare(plan)
    if args.command=='prepare': print(str(batch),flush=True); return 0
    ocean_run(batch); return finish(batch)


if __name__=='__main__':
    try:
        sys.exit(main())
    except (ValueError,OSError,KeyError,TypeError) as error:
        sys.exit('CTLE-IND Stage4 Test: '+str(error))
