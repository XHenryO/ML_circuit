#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CTLE-IND Stage 4B: 4000 samples in eight 500-sample batches, Python 3.6+/NumPy.
Install .py, .ocn and .json in Inverse-main/script. Run OCEAN from project root.
No Stage 4A/4C or historical data writes.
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
import fcntl
import uuid
from contextlib import contextmanager
import copy


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
OUT = PROJECT / 'dataset' / 'setup' / 'stage4' / 'CTLE-IND' / 'stage4b'
SOURCE = PROJECT / 'dataset' / 'setup' / 'Ind' / 'stage3_lhs_v03_isyirp2s' / 'CTLE_Dataset'
SECTION = '02_CTLE_IND'
MODE = 'ind_stage4b_v01'
STAGE = 'stage4b'
COUNT = 4000
ENV_BATCH = 'CTLE_IND_STAGE4B_BATCH'
SETTINGS = ROOT / 'ctle_ind_stage4b_v01.json'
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
    dc_parse_error = False
    if (directory / "dc.tsv").exists():
        for line in (directory / "dc.tsv").read_text(encoding="utf-8").splitlines():
            if "\t" not in line:
                continue
            key, value = line.split("\t", 1)
            if key.endswith(".path"):
                raw[key] = value
            else:
                try:
                    number = float(value)
                    if math.isfinite(number): raw[key] = number
                    else: dc_parse_error = True
                except ValueError: dc_parse_error = True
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
    if dc_parse_error:
        validation["op_data_pass"] = "fail"
        note("DC_PARSE_ERROR", "dc", severity="error")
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
        writer=csv.DictWriter(f,fieldnames=fields,lineterminator="\n"); writer.writeheader()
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



# Stage 4B orchestration. Recovery protocol follows SD-CTLE Stage4 Test:
# execution.json -> needs_extract -> extraction_done.json -> atomic checkpoint.
BATCHES = tuple('%03d' % i for i in range(1,9))
META = ('config.json','topology.json','sampling_plan.json','template.scs','mapping.il')
DATA = ('frequency.npy','ac_response.npz','parameters.csv','circuit_op.csv','mos_op.csv','validation.csv','response_metrics.csv','sampling_manifest.csv')
METRICS = ['sample_id','ac_data_pass','lf_gain_db','peak_gain_db','peaking_db','peak_frequency_hz','peak_location','post_peak_3db_frequency_hz','post_peak_3db_status','gain_10ghz_db','gain_25ghz_db','gain_40ghz_db','gain_50ghz_db','peak_minus_3db_lower_hz','peak_minus_3db_upper_hz','peak_minus_3db_width_hz','peak_minus_3db_width_decades','lower_crossing_censored','upper_crossing_censored','peak_at_upper_edge','peak_at_lower_edge']
MANIFEST = ['sample_id','topology','stage','batch_id','sampling_group','random_seed','group_seed','sampling_method','sampling_config_version','include_in_formal_stage4','run_status','spectre_status','ac_data_pass','op_data_pass','numeric_op_pass','diagnostics_retained','diagnostics_path']+list(FIELDS)+['spectre_returncode','extraction_status','frequency_grid_pass','dc_operating_valid','deck_sha256','batch_assignment_seed','actual_group_seed','sampling_evidence_status']

def fsync_dir(p):
    fd=os.open(str(p),os.O_RDONLY)
    try:
        try: os.fsync(fd)
        except OSError as e:
            if e.errno not in (errno.EINVAL,errno.ENOTSUP,errno.ENOSYS): raise
            os.sync()
    finally: os.close(fd)

def sync_tree(p):
    for f in p.rglob('*'):
        if f.is_file():
            with f.open('rb') as h: os.fsync(h.fileno())
    for d in sorted((x for x in p.rglob('*') if x.is_dir()),key=lambda x:len(x.parts),reverse=True): fsync_dir(d)
    fsync_dir(p)

def atomic_json(p,obj):
    tmp=p.with_name('.'+p.name+'.'+uuid.uuid4().hex)
    save_json(tmp,obj)
    with tmp.open('rb') as f: os.fsync(f.fileno())
    os.replace(str(tmp),str(p)); fsync_dir(p.parent)

def hashes(p,names): return {n:digest(p/n) for n in names}
def tree_hashes(p): return {str(f.relative_to(p)):digest(f) for f in sorted(p.rglob('*')) if f.is_file()} if p.exists() else {}
def code_hashes(): return hashes(ROOT,('ctle_ind_stage4b.py','ctle_ind_stage4b.ocn','ctle_ind_stage4b_v01.json'))

def historical_keys():
    # Only parameter CSVs, never frequency arrays. Fail closed on missing known batches.
    root=PROJECT/'dataset'/'setup'/'Ind'
    required={'stage3_lhs_v03_isyirp2s':500,'stage3b_step1_v03_900xbd0z':200,
              'stage3b_step2_v03_d458xwdq':245,'stage3b_step3_v03_1b6gh469':147}
    files={}
    for name,n in required.items():
        path=root/name/'CTLE_Dataset'/SECTION/'parameters.csv'
        if not path.is_file(): raise ValueError('Required historical parameters missing: '+str(path))
        files[path]=n
    # Include any other Stage 3 or pre-Stage 4 parameter tables of this topology.
    for path in root.rglob('parameters.csv'):
        rel=path.relative_to(root).parts
        if SECTION in rel and (rel[0].startswith('stage3') or rel[0].startswith('pre_stage4')):
            files.setdefault(path,None)
    supplemental=[p for p in files if p.relative_to(root).parts[0].startswith('pre_stage4')]
    if not supplemental: raise ValueError('Missing pre_stage4 small-IND parameter table under '+str(root))
    stage_a=OUT.parent/'stage4a'; ap=stage_a/'data'/'parameters.csv'
    summary=load_json(stage_a/'summary.json')
    if (summary.get('stage')!='stage4a' or summary.get('planned_count')!=1000 or
        not summary.get('integrity_verified') or digest(ap)!=summary['data_sha256']['parameters.csv']):
        raise ValueError('Stage 4A parameters/summary verification failed')
    files[ap]=1000
    seen=set(); audit=[]; total=0; supplement_n=0
    for path,n in sorted(files.items(),key=lambda x:str(x[0])):
        rows=csv_rows(path)
        if (n is not None and len(rows)!=n) or not rows: raise ValueError('Historical row count mismatch: '+str(path))
        ids=set()
        for r in rows:
            if not r.get('sample_id') or r['sample_id'] in ids: raise ValueError('Duplicate/missing historical sample ID: '+str(path))
            ids.add(r['sample_id'])
            q={k:float(r[k]) for k in FIELDS}
            if any(not math.isfinite(v) or v<=0 for v in q.values()): raise ValueError('Invalid historical SI parameter: '+str(path))
            # Historical IND may extend to 5 nH; do not apply Stage 4B bounds to history.
            seen.add(point_key(q,FIELDS))
        if path in supplemental: supplement_n+=len(rows)
        total+=len(rows); audit.append({'path':str(path.relative_to(PROJECT)),'count':len(rows),'sha256':digest(path)})
    if supplement_n<73: raise ValueError('Incomplete pre-Stage 4 small-IND scan')
    return seen,{'sources':audit,'row_count':total,'unique_parameter_count':len(seen),'duplicate_policy':'SI units, full seven-variable tuple, 13 significant digits (Stage 4A policy)'}


def make_plan(s=None):
    s=load_json(SETTINGS) if s is None else s
    expected=[('global_lhs',2400,300),('high_frequency_extension',320,40),('high_frequency_tradeoff',560,70),('high_frequency_transition',400,50),('high_peaking',80,10),('midband_gain_tradeoff',240,30)]
    if (s['stage'],s['topology'],s['count'],s['seed'],s['include_in_formal_stage4'])!=(STAGE,'CTLE-IND',COUNT,4202,True) or [(g['name'],g['count'],g['batch_001']) for g in s['groups']]!=expected: raise ValueError('Wrong formal Stage 4B specification')
    if s['batch_assignment_seed']!=420207 or s['sampling_method']!='lhs' or s['sampling_config_version']!='v01': raise ValueError('Wrong sampling seeds/method')
    for g,(_,n,quota) in zip(s['groups'],expected):
        if any(g['batch_'+b]!=quota for b in BATCHES) or sum(g['batch_'+b] for b in BATCHES)!=n: raise ValueError('Wrong batch quota')
    if s['groups'][-1]['sampling_evidence_status']!='retrospective_only_not_independent_lhs': raise ValueError('Midband evidence status missing')
    specs=s['parameters']
    for k in FIELDS:
        sp=specs[k]
        if (sp['min'],sp['max'])!=EXPECTED_RANGES[k] or sp['scale']!=('linear' if k in STEPS else 'log') or sp.get('step')!=STEPS.get(k): raise ValueError('Unexpected parameter policy '+k)
    expected_overrides=[{}, {'rl_ohm':[75,110],'ind_h':[2e-10,3e-10]}, {'rl_ohm':[75,110],'ind_h':[3e-10,4e-10]}, {'rl_ohm':[75,110],'ind_h':[4e-10,5.5e-10]}, {'rl_ohm':[75,160],'ind_h':[2.2e-9,3.6e-9]}, {'w_finger_m':[8e-7,2.7e-6],'l_m':[30e-9,120e-9],'rl_ohm':[75,180],'ind_h':[4e-10,9e-10]}]
    if [g['overrides'] for g in s['groups']]!=expected_overrides: raise ValueError('Wrong group range')
    prior,audit=historical_keys(); seen=set(prior); batches={b:[] for b in BATCHES}; groups=[]; full_groups=[]; rng_assign=np.random.RandomState(s['batch_assignment_seed']); rejected=0; rejected_historical=0
    for j,g in enumerate(s['groups'],1):
        gs=copy.deepcopy(specs)
        for k,(lo,hi) in g['overrides'].items(): gs[k].update(min=lo,max=hi)
        base=s['seed']*100+j; n=g['count']; trials=[]
        for retry in range(100):
            seed=base+retry*1000000; trials.append(seed); rng=np.random.RandomState(seed)
            u=np.column_stack([(rng.permutation(n)+rng.random_sample(n))/n for k in FIELDS]); rows=[]; local=set(); duplicates=0
            for col in u.T:
                if sorted(np.floor(col*n).astype(int))!=list(range(n)): raise ValueError('LHS strata')
            for i,row in enumerate(u):
                p={}
                for k,x in zip(FIELDS,row):
                    sp=gs[k]; lo,hi=sp['min'],sp['max']; x=float(x)
                    if k in STEPS: v=min(hi,max(lo,lo+round((hi-lo)*x/STEPS[k])*STEPS[k]))
                    else: v=math.exp(math.log(lo)+x*(math.log(hi)-math.log(lo)))
                    p[k]=float(v)
                validate_point(p,gs); key=point_key(p,FIELDS)
                duplicates+=int(key in seen or key in local); rejected_historical+=int(key in prior); local.add(key)
                rows.append({'parameters':p,'sampling_group':g['name'],'group_seed':base,'random_seed':s['seed'],'actual_group_seed':seed,'group_lhs_index':i+1,'lhs_unit_coordinates':dict(zip(FIELDS,map(float,row))),'sampling_evidence_status':g.get('sampling_evidence_status','previous_stage_lhs')})
            if not duplicates: break
            rejected+=duplicates
        else: raise ValueError('Cannot generate unique complete group LHS')
        seen.update(local)
        full_groups.append(rows)
        groups.append(dict(g,group_seed=base,actual_group_seed=seed,attempt_seeds=trials,parameter_specs=gs))
    # Allocate only after all six full-group LHS designs have been frozen.
    for g,rows in zip(groups,full_groups):
        order=rng_assign.permutation(len(rows)); assignment={}; offset=0
        for b in BATCHES:
            quota=g['batch_'+b]
            for i in order[offset:offset+quota]: assignment[int(i)]=b
            offset+=quota
        for i,row in enumerate(rows):
            b=assignment[i]; row['batch_id']=b; batches[b].append(row)
    rows=[row for b in BATCHES for row in batches[b]]
    for i,row in enumerate(rows,1): row['parameters']=dict(sample_id='IND_4B_%06d'%i,**row['parameters'])
    if len(seen)-len(prior)!=COUNT or any(len(batches[b])!=500 for b in BATCHES): raise ValueError('Plan count/duplicate mismatch')
    return {'mode':MODE,'stage':STAGE,'topology':'CTLE-IND','count':COUNT,'seed':s['seed'],'batch_assignment_seed':s['batch_assignment_seed'],'groups':groups,'parameter_specs':specs,'rng':'numpy.random.RandomState(MT19937)','numpy_version':np.__version__,'duplicate_count_after_quantization':0,'rejected_duplicate_count':rejected,'rejected_historical_duplicate_count':rejected_historical,'historical_duplicate_count_final':0,'historical_duplicate_audit':audit,'duplicate_policy':'full 7D tuple .13g against historical Stage 3/pre-Stage 4/Stage 4A and Stage 4B; regenerate entire affected group with logged retry seed, no performance selection','include_in_formal_stage4':True,'samples':rows}

def rows_for(plan,b=None): return [r for r in plan['samples'] if b is None or r['batch_id']==b]
def cp(b): return OUT/'_checkpoints'/('batch_'+b)
def work(b): return OUT/'_work_tmp'/('batch_'+b)
def check_batch(b):
    if b not in BATCHES: raise ValueError('Batch must be 001 through 008')
    return b

def verify_plan():
    p=load_json(OUT/'sampling_plan.json'); t=load_json(OUT/'topology.json'); c=load_json(OUT/'config.json')
    if p['code_sha256']!=code_hashes(): raise ValueError('Script/config changed since prepare; preserve existing run')
    if p['metadata_sha256']!=hashes(OUT,('config.json','topology.json','template.scs','mapping.il')): raise ValueError('Frozen metadata hash mismatch')
    expected=make_plan()
    if any(p.get(k)!=v for k,v in expected.items() if k!='numpy_version'): raise ValueError('Frozen sampling plan differs')
    if set(p['input_sha256'])!={r['parameters']['sample_id'] for r in p['samples']}: raise ValueError('Deck hash index mismatch')
    set_config(c,HEADER)
    SPEC['headers']['validation']+=',numeric_op_pass'
    return p,t,c

def prepare():
    if OUT.exists(): return verify_plan()
    for tool in ('spectre','ocean'):
        if not shutil.which(tool): raise ValueError('Cadence executable unavailable: '+tool)
    p=make_plan(); config,original,source=historical_source(); topo=copy.deepcopy(original)
    specs=copy.deepcopy(original['parameters']); topo['parameters']=[sp for sp in specs if sp['field']!='ind_h']
    lines,names,includes=prepare_netlist(source,topo); topo['parameters']=specs; bind_inductance(topo,names,original,'ind_h')
    for sp in specs:
        k=sp['field']; policy=p['parameter_specs'][k]; sp.update(min=policy['min'],max=policy['max'],distribution='lhs_'+policy['scale'])
        if k=='ind_h': sp['description']='Per-side ideal inductor; Stage 4B range in H; not PDK-qualified.'
        if unique([n for n,f in names.items() if f==k],k+' binding')!=sp['netlist']: raise ValueError('Original mapping differs: '+k)
    for k in ('ports','nodes','sources','response_definition'):
        if topo[k]!=original[k]: raise ValueError('Original mapping differs: '+k)
    def dm(d): return tuple(d.get(k) for k in ('name','role','d','g','s','b','nr','multi'))
    if [dm(d) for d in topo['devices']]!=[dm(d) for d in original['devices']]: raise ValueError('MOS mapping differs')
    if includes!=config['provenance']['resolved_model_files']: raise ValueError('Original PDK include mismatch')
    ver=subprocess.run(['spectre','-W'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,universal_newlines=True,env=cadence_env())
    if ver.returncode: raise ValueError('Spectre version check failed: '+ver.stdout)
    config.update(seed=p['seed'],pilot_n=COUNT,stage=STAGE,topology='CTLE-IND',include_in_formal_stage4=True)
    config['provenance']={'spectre_version':ver.stdout.strip(),'extraction_backend':'OCEAN','resolved_model_files':includes,'effective_options':None}
    for k,v in [('reltol',.001),('vabstol_v',1e-6),('iabstol_a',1e-12),('timeout_s',120)]:
        if config[k]!=v: raise ValueError('Fixed setting mismatch '+k)
    OUT.parent.mkdir(parents=True,exist_ok=True); st=Path(tempfile.mkdtemp(prefix='.stage4b_prepare_',dir=str(OUT.parent)))
    try:
        shutil.copyfile(str(source),str(st/'template.scs'))
        topo.update(template_sha256=digest(st/'template.scs'),geometry_status='unverified',sweep={'mode':MODE,'count':COUNT,'seed':p['seed']},dataset_directory='CTLE-IND',sample_prefix='IND_4B')
        for d,o in zip(topo['devices'],original['devices']): d['op_path']=o.get('op_path')
        save_json(st/'config.json',config); topo['config_sha256']=digest(st/'config.json'); save_json(st/'topology.json',topo)
        (st/'mapping.il').write_text(make_mapping(topo,COUNT),encoding='utf-8')
        p.update(source_dataset=str(SOURCE.relative_to(PROJECT)),source_template_sha256=TEMPLATE_SHA,netlist_parameter_mapping=names,code_sha256=code_hashes(),metadata_sha256=hashes(st,('config.json','topology.json','template.scs','mapping.il')),input_sha256={})
        # Render and verify every deck now; no batch-specific re-sampling.
        for row in p['samples']:
            q=row['parameters']; deck=render(lines,names,q,topo); deck_values(deck,names,q)
            d=st/'_work_tmp'/('batch_'+row['batch_id'])/q['sample_id']; d.mkdir(parents=True)
            save_json(d/'parameters.json',q); (d/'input.scs').write_text(deck,encoding='utf-8'); p['input_sha256'][q['sample_id']]=digest(d/'input.scs')
        save_json(st/'sampling_plan.json',p); sync_tree(st)
        if OUT.exists(): raise ValueError('Output appeared during preparation')
        st.rename(OUT); fsync_dir(OUT.parent)
    except BaseException:
        # Unpublished preparation only, no simulated results.
        shutil.rmtree(str(st),ignore_errors=True); raise
    return verify_plan()

# Cache-free worker CLI: every invocation verifies hashes of frozen metadata;
# avoid regenerating 4000-point LHS for each of 12000 subprocesses.
def worker_plan():
    p=load_json(OUT/'sampling_plan.json'); t=load_json(OUT/'topology.json'); c=load_json(OUT/'config.json')
    if p['mode']!=MODE or p['count']!=COUNT or p['metadata_sha256']!=hashes(OUT,('config.json','topology.json','template.scs','mapping.il')): raise ValueError('Frozen metadata mismatch')
    if p['code_sha256']!=code_hashes(): raise ValueError('Code changed during run')
    set_config(c,HEADER); SPEC['headers']['validation']+=',numeric_op_pass'; return p,t,c

def checked(index):
    if not 1<=index<=COUNT: raise ValueError('Index outside 1..4000')
    p,t,c=worker_plan(); row=p['samples'][index-1]; q=row['parameters']; b=row['batch_id']; sid='IND_4B_%06d'%index
    if q['sample_id']!=sid: raise ValueError('Sample ID mismatch')
    d=work(b)/sid
    if load_json(d/'parameters.json')!=q or digest(d/'input.scs')!=p['input_sha256'][sid]: raise ValueError('Frozen deck or parameters changed: '+sid)
    return d,p,t,b

def linux_process_identity(pid):
    try:
        tail=Path('/proc/%d/stat'%pid).read_text().rsplit(')',1)[1].split(); return {'pid':pid,'start_ticks':tail[19],'state':tail[0]}
    except (OSError,IndexError): return None

def simulate(index):
    d,p,t,b=checked(index)
    if cp(b).exists(): raise ValueError('Already committed batch')
    if (d/'execution.json').exists():
        if not (d/'console.log').exists(): raise ValueError('Execution marker without console log')
        if not (d/'extraction_done.json').exists():
            old=[d/n for n in ('ac.tsv','dc.tsv','extraction.log') if (d/n).exists()]
            if old:
                dest=d/('previous_extraction_'+uuid.uuid4().hex); dest.mkdir()
                for f in old: f.rename(dest/f.name)
        return 0
    if (d/'running.json').exists():
        prev=load_json(d/'running.json'); now=linux_process_identity(prev['pid'])
        if now and now['start_ticks']==prev['start_ticks'] and now['state']!='Z': raise ValueError('Previous Spectre process still running; resume refused')
    if any(f.name not in ('input.scs','parameters.json') for f in d.iterdir()):
        dest=OUT/'diagnostics'/'interrupted_attempts'/(d.name+'_'+uuid.uuid4().hex); dest.mkdir(parents=True)
        for n in ('input.scs','parameters.json'): shutil.copy2(str(d/n),str(dest/n))
        for f in list(d.iterdir()):
            if f.name not in ('input.scs','parameters.json'): f.rename(dest/f.name)
        sync_tree(dest)
    began=time.monotonic()
    with (d/'console.log').open('x',encoding='utf-8') as log:
        try:
            proc=subprocess.Popen(['spectre','input.scs','-format','psfbin','-raw','psf','+log','spectre.log'],cwd=str(d),stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=cadence_env())
            try:
                identity=linux_process_identity(proc.pid)
                if identity: atomic_json(d/'running.json',identity)
                code=proc.wait(timeout=CFG['timeout_s']); status='completed' if code==0 else 'sim_error'
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGKILL); code=proc.wait(); status='timeout'
            except BaseException:
                if proc.poll() is None: os.killpg(proc.pid,signal.SIGKILL); proc.wait()
                raise
        except OSError as e: log.write(str(e)+'\n'); code,status=-1,'sim_error'
        log.flush(); os.fsync(log.fileno())
    atomic_json(d/'execution.json',{'status':status,'seconds':time.monotonic()-began,'returncode':code}); return 0

def needs_extract(index):
    d,_,_,_=checked(index)
    if not (d/'execution.json').exists(): raise ValueError('Missing execution state')
    return 0 if (d/'psf').is_dir() and not (d/'extraction_done.json').exists() else 1

def mark_extract(index,success):
    d,_,_,_=checked(index)
    if (d/'extraction_done.json').exists(): raise ValueError('Extraction already committed')
    if not success:
        with (d/'extraction.log').open('a',encoding='utf-8') as f: f.write('RESULT_ENUM_ERROR\tOCEAN extraction exception\n')
    for n in ('ac.tsv','dc.tsv','extraction.log'):
        if (d/n).is_file():
            with (d/n).open('rb') as f: os.fsync(f.fileno())
    atomic_json(d/'extraction_done.json',{'ocean_returned':bool(success)}); return 0

def response_metrics(sid,h):
    m=dict.fromkeys(METRICS); m['sample_id']=sid; m['ac_data_pass']='pass' if h is not None else 'fail'
    if h is None:
        m.update(peak_location='invalid_ac',post_peak_3db_status='invalid_ac'); return m
    mag=np.abs(h); pos=mag>0
    if not pos.any():
        m.update(peak_location='undefined_zero_response',post_peak_3db_status='undefined_zero_response'); return m
    db=np.full(len(mag),-np.inf); db[pos]=20*np.log10(mag[pos]); i=int(np.argmax(db)); peak=float(db[i]); target=peak-3.; x=np.log10(GRID)
    m.update(lf_gain_db=float(db[0]) if pos[0] else None,peak_gain_db=peak,peak_frequency_hz=float(GRID[i]),peak_location='lower_boundary' if i==0 else 'upper_boundary' if i==len(db)-1 else 'interior',peak_at_lower_edge=i==0,peak_at_upper_edge=i==len(db)-1)
    if pos[0]: m['peaking_db']=peak-float(db[0])
    def cross(a,b):
        if db[a]==target: return float(GRID[a])
        if db[b]==target: return float(GRID[b])
        if not (pos[a] and pos[b]): return None
        return float(10**(x[a]+(target-db[a])/(db[b]-db[a])*(x[b]-x[a])))
    lower=upper=None; status='peak_at_upper_boundary' if i==len(db)-1 else 'not_reached_by_100ghz'
    for j in range(i-1,-1,-1):
        if db[j]<=target: lower=cross(j,j+1); break
    for j in range(i+1,len(db)):
        if db[j]<=target:
            upper=cross(j-1,j); status='crossed' if upper is not None else 'crossing_bracket_zero_magnitude'; break
    m.update(post_peak_3db_frequency_hz=upper,post_peak_3db_status=status,peak_minus_3db_lower_hz=lower,peak_minus_3db_upper_hz=upper,lower_crossing_censored=lower is None,upper_crossing_censored=upper is None)
    if lower is not None and upper is not None:
        m.update(peak_minus_3db_width_hz=upper-lower,peak_minus_3db_width_decades=math.log10(upper/lower))
    for g in (10,25,40,50):
        f=g*1e9; j=int(np.searchsorted(GRID,f)); val=None
        if j<len(GRID) and GRID[j]==f: val=float(db[j]) if pos[j] else None
        elif 0<j<len(GRID) and pos[j-1] and pos[j]: val=float(np.interp(math.log10(f),x[j-1:j+1],db[j-1:j+1]))
        m['gain_%dghz_db'%g]=val
    return m

def text_bool(v): return 'true' if v else 'false'
def csv_rows(path):
    with path.open(newline='',encoding='utf-8') as f: return list(csv.DictReader(f))
def write_rows(path,rows,fields):
    write_csv(path,[{k:text_bool(v) if isinstance(v,(bool,np.bool_)) else v for k,v in r.items()} for r in rows],fields)

def diagnostic_copy(d,dest,keep_psf):
    dest.mkdir(parents=True)
    for n in ('input.scs','parameters.json','execution.json','extraction_done.json','console.log','spectre.log','extraction.log','ac.tsv','dc.tsv','running.json'):
        if (d/n).is_file(): shutil.copy2(str(d/n),str(dest/n))
    for x in d.glob('previous_extraction_*'):
        if x.is_dir(): shutil.copytree(str(x),str(dest/x.name))
    if keep_psf and (d/'psf').is_dir(): shutil.copytree(str(d/'psf'),str(dest/'psf'))

def validation_update(v):
    v['numeric_op_pass']=text_bool(numeric_op_ok(v))
    if v.get('body_layout_status')=='unverified': v['body_layout_status']='unknown'
    states=[v.get(k,'unknown') for k in OP_CHECKS+('region_pass',)]
    v['dc_operating_valid']='fail' if 'fail' in states or 'MODEL_RANGE' in v.get('failure_reason','') or v['run_status'] in ('sim_error','license_error','timeout') else 'unknown' if any(x!='pass' for x in states) or v['run_status']!='completed' else 'pass'
    return v

def write_dataset(data,tables,ids,resp):
    data.mkdir()
    for k in ('parameters','circuit_op','mos_op','validation'):
        write_rows(data/(k+'.csv'),tables[k],SPEC['headers'][k].split(','))
    write_rows(data/'response_metrics.csv',tables['response_metrics'],METRICS)
    write_rows(data/'sampling_manifest.csv',tables['sampling_manifest'],MANIFEST)
    np.save(str(data/'frequency.npy'),GRID,allow_pickle=False)
    a=np.asarray(resp,dtype=np.complex128).reshape(len(ids),1201)
    np.savez_compressed(str(data/'ac_response.npz'),sample_ids=np.asarray(ids,dtype=str),H_real=a.real,H_imag=a.imag)

def verify_dataset(data,plan_rows,topo,expected_hashes=None):
    if {f.name for f in data.iterdir()}!=set(DATA): raise ValueError('Unexpected dataset files')
    if expected_hashes is not None and hashes(data,DATA)!=expected_hashes: raise ValueError('Data hash mismatch: '+str(data))
    ids=[r['parameters']['sample_id'] for r in plan_rows]; rows={k:csv_rows(data/(k+'.csv')) for k in ('parameters','circuit_op','mos_op','validation','response_metrics','sampling_manifest')}
    for k in rows:
        if k!='mos_op' and [r['sample_id'] for r in rows[k]]!=ids: raise ValueError('CSV ID/order mismatch '+k)
    if [(r['sample_id'],r['device_name']) for r in rows['mos_op']]!=[(sid,d['name']) for sid in ids for d in topo['devices']]: raise ValueError('MOS identity mismatch')
    valid=[]
    for i,r in enumerate(plan_rows):
        p=r['parameters']; m=rows['sampling_manifest'][i]; v=rows['validation'][i]; met=rows['response_metrics'][i]
        for k in FIELDS:
            if float(rows['parameters'][i][k])!=p[k] or float(m[k])!=p[k]: raise ValueError('Parameter roundtrip mismatch')
        if (m['batch_id'],m['sampling_group'],m['group_seed'],m['random_seed'],m['stage'],m['topology'],m['sampling_method'],m['sampling_config_version'],m['include_in_formal_stage4'])!=(r['batch_id'],r['sampling_group'],str(r['group_seed']),str(r['random_seed']),STAGE,'CTLE-IND','lhs','v01','true'): raise ValueError('Manifest plan mismatch')
        if m['sampling_evidence_status']!=r['sampling_evidence_status']: raise ValueError('Evidence status mismatch')
        if m['actual_group_seed']!=str(r['actual_group_seed']): raise ValueError('Manifest actual group seed mismatch')
        if m['numeric_op_pass']!=text_bool(numeric_op_ok(v)) or any(m[k]!=v[k] for k in ('ac_data_pass','op_data_pass','run_status','numeric_op_pass')) or met['ac_data_pass']!=v['ac_data_pass']: raise ValueError('Validation linkage mismatch')
        if v['ac_data_pass']=='pass': valid.append(p['sample_id'])
    freq=np.load(str(data/'frequency.npy'),allow_pickle=False)
    if freq.dtype!=np.float64 or freq.shape!=(1201,) or not np.array_equal(freq,GRID): raise ValueError('Frequency grid mismatch')
    with np.load(str(data/'ac_response.npz'),allow_pickle=False) as z:
        if set(z.files)!={'sample_ids','H_real','H_imag'} or z['sample_ids'].tolist()!=valid: raise ValueError('NPZ keys/IDs mismatch')
        for k in ('H_real','H_imag'):
            if z[k].dtype!=np.float64 or z[k].shape!=(len(valid),1201) or not np.isfinite(z[k]).all(): raise ValueError('NPZ invalid '+k)
    return rows

def counts(rows):
    return {'planned_count':len(rows),'attempted_count':len(rows),'spectre_completed_count':sum(r['spectre_status']=='completed' for r in rows),'completed_count':sum(r['run_status']=='completed' for r in rows),'ac_valid_count':sum(r['ac_data_pass']=='pass' for r in rows),'ac_invalid_count':sum(r['ac_data_pass']!='pass' for r in rows),'op_data_complete_count':sum(r['op_data_pass']=='pass' for r in rows),'numeric_op_pass_count':sum(r['numeric_op_pass']=='true' for r in rows),'numeric_op_not_pass_count':sum(r['numeric_op_pass']!='true' for r in rows),'ac_and_numeric_op_pass_count':sum(r['ac_data_pass']=='pass' and r['numeric_op_pass']=='true' for r in rows),'failed_count':sum(r['run_status']!='completed' for r in rows)}
def group_counts(rows): return {g:counts([r for r in rows if r['sampling_group']==g]) for g in dict.fromkeys(r['sampling_group'] for r in rows)}

def verify_checkpoint(b,p,t):
    root=cp(b); s=load_json(root/'summary.json'); rr=rows_for(p,b)
    if s['batch_id']!=b or s['metadata_sha256']!=hashes(OUT,META): raise ValueError('Checkpoint metadata mismatch')
    rows=verify_dataset(root/'data',rr,t,s['data_sha256']); mm=rows['sampling_manifest']
    if tree_hashes(root/'diagnostics')!=s['diagnostic_sha256']: raise ValueError('Checkpoint diagnostics hash mismatch')
    if any(s[k]!=v for k,v in counts(mm).items()) or s['sampling_group_counts']!=group_counts(mm): raise ValueError('Checkpoint counts mismatch')
    for r in mm:
        if r['deck_sha256']!=p['input_sha256'][r['sample_id']]: raise ValueError('Manifest deck hash mismatch')
        if r['diagnostics_retained']=='true' and not (root/'diagnostics'/r['sample_id']/'execution.json').is_file(): raise ValueError('Missing diagnostic record')
    return s,rows

def finish(b):
    b=check_batch(b); p,t,c=verify_plan()
    if (OUT/'summary.json').exists(): verify_final(); return 0
    if cp(b).exists(): verify_checkpoint(b,p,t); print('Batch '+b+' already committed'); return 0
    rr=rows_for(p,b); parent=OUT/'_checkpoints'; parent.mkdir(exist_ok=True)
    st=Path(tempfile.mkdtemp(prefix='.batch_'+b+'_publish_',dir=str(parent)))
    tables={k:[] for k in ('parameters','mos_op','circuit_op','validation','response_metrics','sampling_manifest')}; ids=[]; resp=[]
    for row in rr:
        q=row['parameters']; sid=q['sample_id']; d=work(b)/sid
        if not (d/'execution.json').is_file() or ((d/'psf').is_dir() and not (d/'extraction_done.json').is_file()): raise ValueError('Unfinished sample '+sid)
        if q!=load_json(d/'parameters.json') or digest(d/'input.scs')!=p['input_sha256'][sid]: raise ValueError('Frozen inputs changed '+sid)
        point,mos,circuit,v,h=collect(d,t); validation_update(v)
        if point!=q or [(m['sample_id'],m['device_name']) for m in mos]!=[(sid,dev['name']) for dev in t['devices']]: raise ValueError('Collected ID mismatch')
        for dev,m in zip(t['devices'],mos):
            if m['op_path'] and dev['op_path'] not in (None,m['op_path']): raise ValueError('OP mapping differs '+sid)
        ex=load_json(d/'execution.json'); extracted=load_json(d/'extraction_done.json')['ocean_returned'] if (d/'extraction_done.json').exists() else None
        log=(d/'extraction.log').read_text(errors='replace') if (d/'extraction.log').exists() else ''
        issues=[]
        for line in log.splitlines():
            parts=line.split('\t'); kind=parts[0]
            if kind in ('OP_READ_ERROR','OP_NONNUMERIC') and len(parts)>=3 and parts[-1] in ('vgd','vgb'):
                devrow=next((m for m in mos if m['op_path']==parts[1]),None)
                if devrow is not None and devrow.get(parts[-1]+'_v') is not None: continue
            if kind in ('PSF_OPEN_ERROR','RESULT_ENUM_ERROR','DC_RESULT_MISSING','OP_RESULT_MISSING','AC_RESULT_MISSING','DC_EXTRACT_ERROR','OP_EXTRACT_ERROR','AC_EXTRACT_ERROR','OP_PATH_MISSING','OP_READ_ERROR','OP_NONNUMERIC','BIAS_READ_ERROR','BIAS_NONNUMERIC','BIAS_SOURCE_MISSING','DC_PARSE_ERROR'): issues.append(line)
        bad=extracted is not True or v['run_status']!='completed' or h is None or v['op_data_pass']!='pass' or bool(issues) or not (d/'extraction.log').is_file() or any(d.glob('previous_extraction_*'))
        if bad: diagnostic_copy(d,st/'diagnostics'/sid,keep_psf=(extracted is not True or v['run_status']!='completed' or h is None or v['op_data_pass']!='pass'))
        for k,a in [('parameters',[point]),('mos_op',mos),('circuit_op',[circuit]),('validation',[v])]: tables[k].extend(a)
        if h is not None: ids.append(sid); resp.append(h)
        tables['response_metrics'].append(response_metrics(sid,h))
        tables['sampling_manifest'].append(dict(point,topology='CTLE-IND',stage=STAGE,batch_id=b,sampling_group=row['sampling_group'],random_seed=p['seed'],group_seed=row['group_seed'],sampling_method='lhs',sampling_config_version='v01',include_in_formal_stage4=True,run_status=v['run_status'],spectre_status=ex['status'],ac_data_pass=v['ac_data_pass'],op_data_pass=v['op_data_pass'],numeric_op_pass=v['numeric_op_pass'],diagnostics_retained=bad,diagnostics_path='diagnostics/'+sid if bad else '',spectre_returncode=ex['returncode'],extraction_status='pass' if extracted is True else 'unknown' if extracted is None else 'fail',frequency_grid_pass=v['frequency_grid_pass'],dc_operating_valid=v['dc_operating_valid'],deck_sha256=p['input_sha256'][sid],batch_assignment_seed=p['batch_assignment_seed'],actual_group_seed=row['actual_group_seed'],sampling_evidence_status=row['sampling_evidence_status']))
    write_dataset(st/'data',tables,ids,resp); out=verify_dataset(st/'data',rr,t); mm=out['sampling_manifest']
    s=dict(counts(mm),batch_id=b,sampling_group_counts=group_counts(mm),data_sha256=hashes(st/'data',DATA),metadata_sha256=hashes(OUT,META),diagnostic_sha256=tree_hashes(st/'diagnostics'),integrity_verified=True)
    save_json(st/'summary.json',s); sync_tree(st)
    if cp(b).exists(): raise ValueError('Checkpoint appeared during publication')
    st.rename(cp(b)); fsync_dir(parent); verify_checkpoint(b,p,t)
    print('Batch '+b+' committed. Exit OCEAN before cleanup.',flush=True); return 0

def remove_tree_retry(path):
    if path.is_symlink(): raise ValueError('Refuse symlink cleanup')
    for attempt in range(6):
        if not path.exists(): return
        try: shutil.rmtree(str(path)); return
        except OSError as e:
            if not path.exists(): return
            if e.errno not in (errno.ENOTEMPTY,errno.EBUSY,errno.ENOENT) or attempt==5: raise ValueError('Cleanup incomplete; verified data retained; retry cleanup: '+str(e))
            time.sleep(.5*(attempt+1))

def publish_diagnostics(b,s):
    source=cp(b)/'diagnostics'; target=OUT/'diagnostics'
    if not source.exists(): return
    target.mkdir(exist_ok=True)
    for d in sorted(source.iterdir()):
        dest=target/d.name
        if not dest.exists():
            tmp=Path(tempfile.mkdtemp(prefix='.diag_',dir=str(OUT/'_checkpoints'))); shutil.copytree(str(d),str(tmp/d.name)); sync_tree(tmp/d.name); (tmp/d.name).rename(dest); fsync_dir(target); tmp.rmdir()
        if tree_hashes(dest)!=tree_hashes(d): raise ValueError('Diagnostic copy mismatch '+d.name)

def merge_final(p,t):
    summaries=[]; tables={}; ids=[]; resp=[]
    for b in BATCHES:
        summary,rows=verify_checkpoint(b,p,t); summaries.append(summary); publish_diagnostics(b,summary)
        for k,v in rows.items(): tables.setdefault(k,[]).extend(v)
    for b in BATCHES:
        with np.load(str(cp(b)/'data'/'ac_response.npz'),allow_pickle=False) as z:
            ids.extend(z['sample_ids'].tolist()); resp.extend(z['H_real']+1j*z['H_imag'])
    # If interrupted after atomic data rename but before summary, verify content
    # against all eight committed checkpoints, then publish summary without rerunning.
    st=Path(tempfile.mkdtemp(prefix='.final_publish_',dir=str(OUT/'_checkpoints')))
    # CSV rows are strings after readback; write them exactly, including blanks.
    write_dataset(st/'data',tables,ids,resp); verify_dataset(st/'data',rows_for(p),t)
    if (OUT/'data').exists():
        actual=verify_dataset(OUT/'data',rows_for(p),t)
        if actual!=tables: raise ValueError('Existing final CSV differs from checkpoint')
        with np.load(str(OUT/'data'/'ac_response.npz'),allow_pickle=False) as z:
            a=np.asarray(resp,dtype=np.complex128).reshape(len(ids),1201)
            if not np.array_equal(z['H_real'],a.real) or not np.array_equal(z['H_imag'],a.imag): raise ValueError('Existing final response differs from checkpoint')
    else:
        sync_tree(st/'data'); (st/'data').rename(OUT/'data'); fsync_dir(OUT)
    mm=tables['sampling_manifest']; summary=dict(counts(mm),topology='CTLE-IND',stage=STAGE,schema_version='0.3',include_in_formal_stage4=True,duplicate_count_after_quantization=p['duplicate_count_after_quantization'],historical_duplicate_audit=p['historical_duplicate_audit'],historical_duplicate_count_final=p['historical_duplicate_count_final'],sampling_group_counts=group_counts(mm),batch_summaries=[{k:v for k,v in s.items() if k not in ('diagnostic_sha256','data_sha256','metadata_sha256')} for s in summaries],frequency_points=1201,integrity_verified=True,cleanup_status='pending',data_sha256=hashes(OUT/'data',DATA),metadata_sha256=hashes(OUT,META),diagnostic_sha256=tree_hashes(OUT/'diagnostics'))
    atomic_json(OUT/'summary.json',summary); verify_final()

def verify_final():
    p,t,_=verify_plan(); s=load_json(OUT/'summary.json')
    if s['metadata_sha256']!=hashes(OUT,META) or s['diagnostic_sha256']!=tree_hashes(OUT/'diagnostics'): raise ValueError('Final metadata/diagnostic hash mismatch')
    rows=verify_dataset(OUT/'data',rows_for(p),t,s['data_sha256']); mm=rows['sampling_manifest']
    if any(s[k]!=v for k,v in counts(mm).items()) or s['sampling_group_counts']!=group_counts(mm) or not s['integrity_verified']: raise ValueError('Final summary count mismatch')
    expected_batches=[dict(counts([r for r in mm if r['batch_id']==b]),batch_id=b,sampling_group_counts=group_counts([r for r in mm if r['batch_id']==b]),integrity_verified=True) for b in BATCHES]
    if s['batch_summaries']!=expected_batches: raise ValueError('Final batch summary mismatch')
    for r in mm:
        if r['deck_sha256']!=p['input_sha256'][r['sample_id']]: raise ValueError('Final deck hash mismatch')
        if r['diagnostics_retained']=='true' and not (OUT/r['diagnostics_path']/'execution.json').is_file(): raise ValueError('Final diagnostic missing')
    return s

def cleanup(b=None):
    p,t,_=verify_plan()
    if (OUT/'summary.json').exists():
        s=verify_final()
        try:
            remove_tree_retry(OUT/'_work_tmp'); remove_tree_retry(OUT/'_checkpoints')
        except (ValueError,OSError):
            s['cleanup_status']='incomplete'; atomic_json(OUT/'summary.json',s); raise
        s['cleanup_status']='complete'; atomic_json(OUT/'summary.json',s); print('Final dataset verified; cleanup complete'); return 0
    bs=[check_batch(b)] if b else list(BATCHES)
    for bb in bs:
        if not cp(bb).exists():
            if b: raise ValueError('No committed checkpoint for '+bb)
            continue
        s,_=verify_checkpoint(bb,p,t); publish_diagnostics(bb,s); remove_tree_retry(work(bb))
        print('Batch '+bb+' checkpoint verified; cleanup complete',flush=True)
    if all(cp(bb).exists() and not work(bb).exists() for bb in BATCHES):
        merge_final(p,t); return cleanup()
    return 0

def finalize():
    if not OUT.exists(): raise ValueError('Stage 4B not prepared')
    if (OUT/'summary.json').exists(): return cleanup()
    if not all(cp(b).exists() for b in BATCHES): raise ValueError('All eight checkpoints must be committed before finalize')
    return cleanup()

def lock_path():
    d=Path(tempfile.gettempdir())/('ctle_stage4_locks_%d'%os.getuid()); d.mkdir(mode=0o700,exist_ok=True)
    if d.is_symlink() or d.stat().st_uid!=os.getuid() or d.stat().st_mode&0o077: raise ValueError('Unsafe local lock directory')
    return d/(hashlib.sha256(str(OUT.resolve()).encode('utf-8')).hexdigest()+'.lock')
@contextmanager
def locked():
    with lock_path().open('a+') as f:
        try: fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as e:
            if e.errno in (errno.EACCES,errno.EAGAIN): raise ValueError('OCEAN or another operation still holds the stage lock')
            raise
        yield

def guard():
    with locked():
        print('READY',flush=True); sys.stdin.readline()
    return 0

def prepare_batch(b):
    check_batch(b); p,t,c=prepare()
    if (OUT/'summary.json').exists(): verify_final(); print(str(OUT)); print('0'); return 0
    if cp(b).exists(): verify_checkpoint(b,p,t); print(str(OUT)); print('0'); return 0
    for prev in BATCHES[:BATCHES.index(b)]:
        if not cp(prev).exists() or work(prev).exists(): raise ValueError('Finish and cleanup Batch '+prev+' first')
        verify_checkpoint(prev,p,t)
    for item in c['provenance']['resolved_model_files']:
        if digest(Path(item['path']))!=item['sha256']: raise ValueError('PDK model changed since prepare')
    for row in rows_for(p,b):
        q=row['parameters']; d=work(b)/q['sample_id']
        if load_json(d/'parameters.json')!=q or digest(d/'input.scs')!=p['input_sha256'][q['sample_id']]: raise ValueError('Frozen deck mismatch')
    print(str(OUT)); print(str(1+500*BATCHES.index(b))); return 0

def status():
    if not OUT.exists(): print('Not prepared'); return 0
    p,t,_=verify_plan()
    if (OUT/'summary.json').exists(): print(json.dumps(verify_final(),indent=2)); return 0
    result={}
    for b in BATCHES:
        if cp(b).exists():
            s,_=verify_checkpoint(b,p,t); result[b]=dict(s,work_present=work(b).exists())
        else:
            ds=[work(b)/r['parameters']['sample_id'] for r in rows_for(p,b)]; result[b]={'planned_count':len(ds),'execution_committed':sum((d/'execution.json').is_file() for d in ds),'extraction_committed':sum((d/'extraction_done.json').is_file() for d in ds),'checkpoint_committed':False}
    print(json.dumps(result,indent=2)); return 0

def run():
    for b in BATCHES:
        with locked():
            if (OUT/'summary.json').exists(): return cleanup()
            if cp(b).exists(): cleanup(b); continue
        env=cadence_env(); env.update(CTLE_IND_STAGE4B_BATCH=b,CTLE_PYTHON=sys.executable)
        result=subprocess.run(['ocean','-nograph','-restore','script/ctle_ind_stage4b.ocn'],cwd=str(PROJECT),env=env)
        if result.returncode: raise ValueError('OCEAN stopped in batch '+b+'; rerun run to resume')
        with locked(): cleanup(b)
    return 0

def main():
    a=sys.argv[1:]
    if a==['plan']: print(json.dumps(make_plan(),indent=2)); return 0
    if a==['guard']: return guard()
    if a==['run']: return run()
    if a==['status']: return status()
    if a==['finalize']:
        with locked(): return finalize()
    if a==['verify']:
        with locked(): print(json.dumps(verify_final(),indent=2)); return 0
    if a and a[0]=='cleanup' and len(a)<=2:
        with locked(): return cleanup(a[1] if len(a)==2 else None)
    # OCEAN worker commands: its guard owns the lock, as in SD-CTLE.
    if len(a)==2 and a[0]=='prepare': return prepare_batch(a[1])
    if len(a)==2 and a[0]=='simulate': return simulate(int(a[1]))
    if len(a)==2 and a[0]=='needs_extract': return needs_extract(int(a[1]))
    if len(a)==3 and a[0]=='mark_extract' and a[2] in ('0','1'): return mark_extract(int(a[1]),a[2]=='1')
    if len(a)==2 and a[0]=='finish': return finish(a[1])
    raise ValueError('Usage: plan | run | status | verify | finalize | cleanup [001..008] (worker commands owned by OCEAN)')

if __name__=='__main__':
    try: sys.exit(main())
    except (ValueError,OSError,KeyError,RuntimeError) as e:
        print('CTLE-IND Stage4B: '+str(e),file=sys.stderr); sys.exit(2)
