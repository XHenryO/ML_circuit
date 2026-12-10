#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Ind-CTLE pre-Stage4 small-inductance boundary scan: exactly 73 points.
Standalone adaptation of the executed Stage3B Python/OCEAN template.
Install both files in Inverse-main/script; source datasets are read-only.
  ocean -nograph -restore script/ctle_ind_pre_stage4.ocn
  python3 script/ctle_ind_pre_stage4.py plan
  python3 script/ctle_ind_pre_stage4.py resume --batch PATH
Python 3.6+ / NumPy / existing Cadence Spectre and OCEAN.
"""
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


import argparse
import copy
import itertools

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
OUT = PROJECT / 'dataset' / 'setup' / 'Ind'
DEFAULT_STAGE3 = OUT / 'stage3_lhs_v03_isyirp2s' / 'CTLE_Dataset'
SECTION = '02_CTLE_IND'
MODE = 'ind_pre_stage4_small_ind_v1'
HISTORY_MODE = 'ind_stage3b_v1'
HISTORY_BATCHES = ('stage3_lhs_v03_isyirp2s', 'stage3b_step1_v03_900xbd0z',
                   'stage3b_step2_v03_d458xwdq', 'stage3b_step3_v03_1b6gh469')
HISTORY_COUNTS = (500, 200, 245, 147)
REFERENCE_SOURCES = (('A', 0, 'IND_000481'), ('B', 2, 'IND_000050'),
                     ('C', 2, 'IND_000099'))
GRID = np.logspace(5, 11, 1201, dtype=np.float64)
CFG, SPEC = {}, {}
BASE_FIELDS = ('w_finger_m', 'l_m', 'rl_ohm', 'rs_ohm', 'cs_f', 'ibias_a')
EXPECTED = dict(zip(BASE_FIELDS, [(3e-7,2.7e-6),(30e-9,216e-9),(100.,600.),
                                  (50.,1000.),(10e-15,300e-15),(1e-4,1.5e-3)]))
RL_GRID = (75.,100.,125.,160.)
IND_GRID = (2e-10,3e-10,4e-10,5e-10,7.5e-10,1e-9)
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





def dataset_path(path):
    path = Path(path).expanduser().resolve()
    return path / 'CTLE_Dataset' if (path / 'CTLE_Dataset').is_dir() else path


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


def inspect_dataset(path, original=False):
    path=dataset_path(path); sec=path/SECTION
    config=load_json(path/'config.json'); topo=load_json(sec/'topology.json')
    if topo.get('topology_id')!='ctle_ind_01' or topo.get('variant_id')!='ctle_ind_01_nf8_m1':
        raise ValueError('Not the original nf8 Ind topology: '+str(path))
    for f,k in ((path/'config.json','config_sha256'),(sec/'template.scs','template_sha256')):
        if digest(f)!=topo[k]: raise ValueError('Hash mismatch: '+str(f))
    header,ps=read_table(sec/'parameters.csv'); _,vs=read_table(sec/'validation.csv')
    specs={s['field']:s for s in topo['parameters']}
    extras=set(specs)-set(BASE_FIELDS)
    if len(extras)!=1 or not set(BASE_FIELDS).issubset(specs):
        raise ValueError('Expected exactly seven topology variables, including IND')
    ind=next(iter(extras))
    if set(header)!=set(specs)|{'sample_id'} or len(header)!=8:
        raise ValueError('Parameter CSV and seven topology variables disagree')
    set_config(config,header)
    if set(ps)!=set(vs) or (original and len(ps)!=500):
        raise ValueError('Expected matching parameter/validation IDs and original 500 samples')
    expected=dict(EXPECTED); expected[ind]=(0.5e-9,3.6e-9)
    if original:
        for k,(lo,hi) in expected.items():
            if not close(specs[k]['min'],lo) or not close(specs[k]['max'],hi):
                raise ValueError('Original bounds disagree: '+k)
        for k,step in (('w_finger_m',1e-8),('l_m',1e-9)):
            if not close(specs[k]['step'],step): raise ValueError('Geometry step changed: '+k)
    f=np.load(str(path/'frequency.npy'),allow_pickle=False)
    if f.shape!=GRID.shape or not np.allclose(f,GRID,rtol=1e-8,atol=0):
        raise ValueError('AC frequency grid mismatch')
    with np.load(str(sec/'ac_response.npz'),allow_pickle=False) as a:
        ids=[str(s) for s in a['sample_ids'].tolist()]
        h=a['H_real']+1j*a['H_imag']
    if len(ids)!=len(set(ids)) or set(ids)!={s for s,v in vs.items() if v['ac_data_pass']=='pass'} or h.shape!=(len(ids),len(GRID)) or not np.isfinite(h).all():
        raise ValueError('AC sample IDs or values mismatch')
    m={sid:metrics(y) for sid,y in zip(ids,h)}
    fields=tuple(k for k in header if k!='sample_id'); rows=[]
    for sid,p in ps.items():
        point={k:float(p[k]) for k in fields}; validate_point(point,specs)
        if any(k not in vs[sid] for k in OP_CHECKS): raise ValueError('Missing original OP validation column')
        rows.append({'source_id':str(path)+'::'+sid,'sample_id':sid,'parameters':point,
                     'numeric_op_pass':numeric_op_ok(vs[sid]),'metrics':m.get(sid),
                     'validation':vs[sid], 'raw_parameters':dict(p)})
    return {'path':path,'config':config,'topology':topo,'fields':fields,'ind':ind,'specs':specs,'rows':rows,'header':header}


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


def load_history():
    history=[]
    for i,(name,count) in enumerate(zip(HISTORY_BATCHES,HISTORY_COUNTS)):
        d=inspect_dataset(OUT/name,original=(i==0))
        if len(d['rows'])!=count:
            raise ValueError('Historical sample count mismatch: '+name)
        sweep=d['topology']['sweep']
        if i==0:
            if sweep.get('mode')!='joint_lhs_v1' or sweep.get('count')!=count:
                raise ValueError('Incorrect Stage3A batch')
        elif sweep.get('mode')!=HISTORY_MODE or sweep.get('step')!=i or sweep.get('count')!=count:
            raise ValueError('Incorrect Stage3B batch: '+name)
        if i:
            old=history[0]
            if d['fields']!=old['fields'] or d['ind']!=old['ind'] or d['topology']['template_sha256']!=old['topology']['template_sha256']:
                raise ValueError('Historical schema or topology mismatch: '+name)
            for k,v in old['config'].items():
                if k not in ('seed','pilot_n','provenance') and d['config'].get(k)!=v:
                    raise ValueError('Historical config mismatch: '+name+' '+k)
            for k in ('ports','nodes','sources','response_definition'):
                if d['topology'][k]!=old['topology'][k]:
                    raise ValueError('Historical mapping mismatch: '+name+' '+k)
            if d['config'].get('provenance',{}).get('resolved_model_files')!=old['config'].get('provenance',{}).get('resolved_model_files'):
                raise ValueError('Historical PDK model mismatch: '+name)
        history.append(d)
    return history


def make_plan(history):
    old=history[0]; fields=old['fields']; ind=old['ind']
    original=bounds(old['specs'])
    # Use the latest confirmed historical envelope (Step 2 and Step 3).
    # In particular, RL=75 and IND max=5nH were already tested; do not
    # restore the narrower Stage3A bounds or change any other boundary.
    specs=copy.deepcopy(history[2]['specs']); historical=bounds(specs)
    if historical!=bounds(history[3]['specs']):
        raise ValueError('Stage3B Step2/Step3 range mismatch')
    expected=copy.deepcopy(original); expected['rl_ohm'][0]=75.; expected[ind][1]=5e-9
    if any(not all(close(a,b) for a,b in zip(historical[k],expected[k])) for k in fields):
        raise ValueError('Unexpected historical parameter boundaries')
    specs[ind]['min']=2e-10
    prior={}; old_keys=set(); rows=[]; refs=[]; seen=set()
    for i,d in enumerate(history):
        for r in d['rows']:
            key=point_key(r['parameters'],fields)
            prior.setdefault(key,[]).append(HISTORY_BATCHES[i]+'::'+r['sample_id'])
            if i==0: old_keys.add(key)
    for label,i,sid in REFERENCE_SOURCES:
        d=history[i]
        matches=[r for r in d['rows'] if r['sample_id']==sid]
        if len(matches)!=1: raise ValueError('Missing/ambiguous reference '+label)
        r=matches[0]; v=r['validation']; m=r['metrics']
        if (m is None or v.get('ac_data_pass')!='pass' or v.get('ac_success')!='pass'
                or v.get('frequency_grid_pass')!='pass' or not r['numeric_op_pass']):
            raise ValueError('Reference AC or provisional numerical OP failed: '+label+' '+sid)
        if m['peak_at_upper_edge'] or m['peak_at_lower_edge']:
            raise ValueError('Reference peak is at frequency boundary: '+label)
        validate_point(r['parameters'],specs)
        refs.append(dict(label=label,reference_id=HISTORY_BATCHES[i]+'::'+sid,
                         source_batch=HISTORY_BATCHES[i],sample_id=sid,
                         source_parameters_csv=str(d['path']/SECTION/'parameters.csv'),
                         raw_parameters=r['raw_parameters'],parameters=r['parameters'],
                         metrics=m,numeric_op_pass=r['numeric_op_pass'],validation=v))
    def add(ref,p,origin):
        validate_point(p,specs)
        for k in fields:
            if k not in ('rl_ohm',ind) and p[k]!=ref['parameters'][k]:
                raise ValueError('Unexpected non-swept parameter change: '+k)
        key=point_key(p,fields); refkey=point_key(ref['parameters'],fields)
        if key in seen: raise ValueError('Unexpected duplicate inside 73-point plan')
        seen.add(key)
        is_ref=(key==refkey); small=p[ind]<historical[ind][0] and not close(p[ind],historical[ind][0])
        overlaps=prior.get(key,[])
        control=not small or bool(overlaps) or is_ref
        rows.append({'parameters':dict(p,sample_id='IND_%06d'%(len(rows)+1)),
                     'group':'reference_'+ref['label'], 'reference_id':ref['reference_id'],
                     'reference_label':ref['label'],'origin':origin,
                     'boundary_class':'small_ind_exploration' if small else 'historical_range_control',
                     'is_reference_reproduction':is_ref,'is_control':control,
                     'overlaps_original_stage3':key in old_keys,'overlaps_prior_dataset':bool(overlaps),
                     'historical_matches':';'.join(overlaps),
                     'new_training_candidate':not control,
                     'ideal_vout_cm_v':.9-p['rl_ohm']*p['ibias_a']})
    for ref in refs:
        for rl,lv in itertools.product(RL_GRID,IND_GRID):
            p=dict(ref['parameters']); p.update({'rl_ohm':rl,ind:lv})
            # Original B/C coordinates are exactly on the requested grid.
            if point_key(p,fields)==point_key(ref['parameters'],fields):
                p=dict(ref['parameters'])
            add(ref,p,'rl_ind_grid')
    if any(sum(row['is_reference_reproduction'] and row['reference_label']==ref['label'] for row in rows)!=int(ref['label']!='A') for ref in refs):
        raise ValueError('Reference A/B/C grid membership differs from specification')
    add(refs[0],dict(refs[0]['parameters']),'extra_reference_A')
    if len(rows)!=73 or sum(r['is_reference_reproduction'] for r in rows)!=3 or sum(r['boundary_class']=='small_ind_exploration' for r in rows)!=36:
        raise ValueError('73-point plan count or reference reproduction mismatch')
    return {'mode':MODE,'step':1,'seed':old['config']['seed'],'count':len(rows),
            'fields':list(fields),'parameter_header':list(old['header']),'ind_field':ind,
            'original_dataset':str(old['path']),'original_template_sha256':old['topology']['template_sha256'],
            'original_ranges':original,'historical_ranges':historical,'experimental_ranges':bounds(specs),
            'historical_datasets':[str(d['path']) for d in history],
            'rl_grid_ohm':list(RL_GRID),'ind_grid_h':list(IND_GRID),'references':refs,
            'reference_op_checks':list(OP_CHECKS),
            'op_policy':'Same provisional numerical OP checks as Stage3B; region unknown allowed, no sample rejection after simulation.',
            'boundary_policy':'Only IND minimum 0.2 nH is exploratory. Not a Stage4 range decision. All historical-range points and historical duplicates are controls; training candidates require separate review.',
            'original_summary':summarize(old['rows']),
            'history_summary':summarize([r for d in history for r in d['rows']]),
            'planned_controls':sum(r['is_control'] for r in rows),
            'planned_new_training_candidates':sum(r['new_training_candidate'] for r in rows),
            'planned_historical_duplicates':sum(r['overlaps_prior_dataset'] for r in rows),
            'samples':rows}


def summarize(rows):
    ac=[r for r in rows if r['metrics'] is not None]; good=[r for r in rows if r['numeric_op_pass']]
    high=[r for r in ac if r['metrics']['peaking_db']>=3.]; both=[r for r in high if r['numeric_op_pass']]
    return {'attempted':len(rows),'ac_valid':len(ac),'numeric_op_pass':len(good),
            'peaking_ge_3db':len(high),'peaking_ge_3db_and_numeric_op_pass':len(both),
            'high_peak_fraction_of_attempts':len(high)/float(len(rows)) if rows else None,
            'high_peak_op_fraction_of_attempts':len(both)/float(len(rows)) if rows else None,
            'median_peaking_db':float(np.median([r['metrics']['peaking_db'] for r in ac])) if ac else None}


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


def prepare(old,plan):
    for tool in ('spectre','ocean'):
        if not shutil.which(tool): raise ValueError('Cadence executable unavailable: '+tool)
    set_config(old['config'],old['header'])
    source=Path(os.getenv('CTLE_NETLIST',str(old['path']/SECTION/'template.scs'))).resolve()
    if digest(source)!=plan['original_template_sha256']: raise ValueError('Source netlist differs from original Stage 3 template')
    old_topo=old['topology']; topo=copy.deepcopy(old_topo); ind=old['ind']
    # Remove the seventh specification only while invoking the original
    # six-variable pilot parser, then add the verified inductive binding.
    specs=copy.deepcopy(old_topo['parameters']); topo['parameters']=[copy.deepcopy(s) for s in specs if s['field']!=ind]
    lines,names,includes=prepare_netlist(source,topo)
    topo['parameters']=specs
    ind_name=bind_inductance(topo,names,old_topo,ind)
    for s in topo['parameters']:
        k=s['field']; s['min'],s['max']=plan['experimental_ranges'][k]
        actual=unique([name for name,field in names.items() if field==k],k+' binding')
        if actual!=s['netlist']: raise ValueError('Original netlist parameter binding differs: '+k)
    for k in ('ports','nodes','sources','response_definition'):
        if topo[k]!=old_topo[k]: raise ValueError('Original topology mapping differs: '+k)
    def devmap(d): return tuple(d.get(k) for k in ('name','role','d','g','s','b','nr','multi'))
    if [devmap(d) for d in topo['devices']]!=[devmap(d) for d in old_topo['devices']]: raise ValueError('Original MOS mapping differs')
    if includes!=old['config'].get('provenance',{}).get('resolved_model_files',[]):
        raise ValueError('Original PDK include paths/sections/hashes differ')
    config=copy.deepcopy(old['config']); config.update(seed=plan['seed'],pilot_n=plan['count'])
    ver=subprocess.run(['spectre','-W'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,universal_newlines=True,env=cadence_env())
    if ver.returncode: raise ValueError('Spectre version check failed: '+ver.stdout)
    config['provenance']={'spectre_version':ver.stdout.strip(),'extraction_backend':'OCEAN','resolved_model_files':includes,'effective_options':None}
    # Render every point before creating an output batch. Validate that the
    # IND top-level declaration is present exactly once and matches the point.
    rendered=[]
    for row in plan['samples']:
        p=row['parameters']; deck=render(lines,names,p,topo)
        actual=[]; depth=0
        for line in deck.splitlines():
            code=line.split('//',1)[0].strip()
            if re.match(r'subckt\b',code): depth+=1
            if depth==0 and re.match(r'parameters\s+',code):
                value=attribute(code,ind_name)
                if value is not None: actual.append(float(value))
            if re.match(r'ends\b',code): depth-=1
        if len(actual)!=1 or not close(actual[0],p[ind]): raise ValueError('Rendered IND declaration mismatch')
        rendered.append(deck)
    output=Path(os.getenv('CTLE_IND_OUTPUT',str(OUT))).resolve(); output.mkdir(parents=True,exist_ok=True)
    batch=Path(tempfile.mkdtemp(prefix='pre_stage4_small_ind_v03_',dir=str(output)))
    work=batch/'CTLE_Work'; work.mkdir()
    shutil.copyfile(str(source),str(work/'template.scs'))
    topo['template_sha256']=digest(work/'template.scs'); topo['geometry_status']='unverified'
    topo['sweep']={'mode':MODE,'step':plan['step'],'count':plan['count']}
    for d in topo['devices']: d['op_path']=None
    save_json(work/'config.json',config); topo['config_sha256']=digest(work/'config.json')
    save_json(work/'topology.json',topo); save_json(work/'sweep_plan.json',plan)
    (work/'mapping.il').write_text(make_mapping(topo,plan['count']),encoding='utf-8')
    for row,deck in zip(plan['samples'],rendered):
        p=row['parameters']; d=work/SECTION/p['sample_id']; d.mkdir(parents=True)
        save_json(d/'parameters.json',p); (d/'input.scs').write_text(deck,encoding='utf-8')
    # Frozen plan and deck hashes detect accidental edits before resume.
    manifest={'plan_sha256':digest(work/'sweep_plan.json'),'mapping_sha256':digest(work/'mapping.il'),
              'topology_sha256':digest(work/'topology.json'), 'decks':{r['parameters']['sample_id']:digest(work/SECTION/r['parameters']['sample_id']/'input.scs') for r in plan['samples']}}
    save_json(work/'manifest.json',manifest)
    return batch


def get_plan(batch,full=False):
    work=batch/'CTLE_Work'; manifest=load_json(work/'manifest.json')
    for name,k in (('sweep_plan.json','plan_sha256'),('mapping.il','mapping_sha256'),('topology.json','topology_sha256')):
        if digest(work/name)!=manifest[k]: raise ValueError('Frozen work file changed: '+name)
    plan=load_json(work/'sweep_plan.json'); topo=load_json(work/'topology.json'); config=load_json(work/'config.json')
    if plan['mode']!=MODE or plan['count']!=len(plan['samples']) or plan['step']!=1 or plan['count']!=73: raise ValueError('Invalid frozen plan')
    if digest(work/'config.json')!=topo['config_sha256'] or digest(work/'template.scs')!=topo['template_sha256']: raise ValueError('Work config/template changed')
    set_config(config,plan['parameter_header'])
    if full:
        specs={s['field']:s for s in topo['parameters']}; seen=set()
        for i,r in enumerate(plan['samples'],1):
            p=r['parameters']; sid='IND_%06d'%i; d=work/SECTION/sid
            if p['sample_id']!=sid or p!=load_json(d/'parameters.json') or digest(d/'input.scs')!=manifest['decks'][sid]: raise ValueError('Prepared sample changed: '+sid)
            validate_point(p,specs); key=point_key(p,plan['fields'])
            if key in seen: raise ValueError('Repeated sample')
            seen.add(key)
    return plan,topo,manifest


def simulate(batch,index):
    plan,_,manifest=get_plan(batch)
    if not 1<=index<=plan['count']: raise ValueError('Invalid sample index')
    p=plan['samples'][index-1]['parameters']; sid=p['sample_id']; d=batch/'CTLE_Work'/SECTION/sid
    if p!=load_json(d/'parameters.json') or digest(d/'input.scs')!=manifest['decks'][sid]: raise ValueError('Prepared sample changed: '+sid)
    if (d/'execution.json').is_file(): return 0 if (d/'psf').is_dir() else 1
    if (d/'console.log').exists(): raise ValueError('Interrupted Spectre attempt; inspect or archive its partial outputs before resume: '+str(d))
    began=time.monotonic()
    with (d/'console.log').open('x',encoding='utf-8') as log:
        proc=subprocess.Popen(['spectre','input.scs','-format','psfbin','-raw','psf','+log','spectre.log'],cwd=str(d),stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=cadence_env())
        try:
            code=proc.wait(timeout=CFG['timeout_s']); status='completed' if code==0 else 'sim_error'
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid,signal.SIGKILL); code=proc.wait(); status='timeout'
    save_json(d/'execution.json',{'status':status,'seconds':time.monotonic()-began,'returncode':code})
    return 0 if (d/'psf').is_dir() else 1




def ocean_run(batch):
    get_plan(batch,full=True)
    driver=ROOT/'ctle_ind_pre_stage4.ocn'
    if not driver.is_file(): raise ValueError('Missing OCEAN companion: '+str(driver))
    env=cadence_env(); env.update(CTLE_IND_PRE_STAGE4_BATCH=str(batch.resolve()),CTLE_PYTHON=sys.executable,CTLE_HELPER=str(Path(__file__).resolve()))
    result=subprocess.run(['ocean','-nograph','-restore',str(driver)],cwd=str(PROJECT),env=env)
    if result.returncode: raise ValueError('OCEAN stopped; inspect batch, then resume: '+str(batch))


def finish(batch):
    plan,topo,_=get_plan(batch,full=True); work=batch/'CTLE_Work'
    dest=batch/'CTLE_Dataset'
    if dest.exists(): raise ValueError('Dataset already published; never overwrite: '+str(dest))
    for row in plan['samples']:
        d=work/SECTION/row['parameters']['sample_id']
        if not (d/'execution.json').is_file(): raise ValueError('Missing execution.json (simulation not completed): '+str(d))
    staging=Path(tempfile.mkdtemp(prefix='publish_',dir=str(work))); sec=staging/SECTION; sec.mkdir()
    shutil.copyfile(str(work/'config.json'),str(staging/'config.json')); shutil.copyfile(str(work/'template.scs'),str(sec/'template.scs'))
    tables={k:[] for k in SPEC['headers']}; responses=[]; ids=[]; records=[]; extras=[]
    for row in plan['samples']:
        sid=row['parameters']['sample_id']; p,mos,circuit,v,h=collect(work/SECTION/sid,topo)
        if p!=row['parameters'] or v['sample_id']!=sid or circuit['sample_id']!=sid: raise ValueError('Collected parameter/ID mismatch: '+sid)
        if [(m['sample_id'],m['device_name']) for m in mos]!=[(sid,d['name']) for d in topo['devices']]: raise ValueError('MOS identity mismatch')
        for d,m in zip(topo['devices'],mos):
            if m['op_path']:
                if d['op_path'] not in (None,m['op_path']): raise ValueError('Inconsistent OP hierarchy')
                d['op_path']=m['op_path']
        for k,items in (('parameters',[p]),('mos_op',mos),('circuit_op',[circuit]),('validation',[v])): tables[k].extend(items)
        m=metrics(h) if h is not None else None
        if h is not None: ids.append(sid); responses.append(h)
        good=numeric_op_ok(v); records.append({'metrics':m,'numeric_op_pass':good,'group':row['group'],'boundary_class':row['boundary_class'],'reference_id':row['reference_id'],'is_control':row['is_control'],'new_training_candidate':row['new_training_candidate'],'overlaps_prior_dataset':row['overlaps_prior_dataset']})
        extra={k:val for k,val in row.items() if k!='parameters'}; extra.update(p)
        extra.update(m or {}); extra.update(new_training_candidate_ac_op_pass=bool(row['new_training_candidate'] and h is not None and good),numeric_op_pass=good,region_pass=v['region_pass'],dc_operating_valid=v['dc_operating_valid'],run_status=v['run_status'],ac_data_pass=v['ac_data_pass'],final_valid=v['final_valid'],peaking_ge_3db=m['peaking_db']>=3. if m is not None else None)
        extras.append(extra)
    save_json(sec/'topology.json',topo)
    for k,rows in tables.items(): write_csv(sec/(k+'.csv'),rows,SPEC['headers'][k].split(','))
    np.save(str(staging/'frequency.npy'),GRID,allow_pickle=False)
    a=np.asarray(responses,dtype=np.complex128).reshape(len(responses),len(GRID))
    np.savez_compressed(str(sec/'ac_response.npz'),sample_ids=np.asarray(ids,dtype='U10'),H_real=a.real,H_imag=a.imag,
                        magnitude_db=20*np.log10(np.maximum(np.abs(a),1e-300)),phase_deg=np.angle(a,deg=True))
    with np.load(str(sec/'ac_response.npz'),allow_pickle=False) as z:
        if z['sample_ids'].tolist()!=[v['sample_id'] for v in tables['validation'] if v['ac_data_pass']=='pass'] or not np.array_equal(z['H_real']+1j*z['H_imag'],a): raise ValueError('AC membership/value mismatch')
    meta=['sample_id','group','reference_id','reference_label','origin','boundary_class','is_reference_reproduction','is_control','overlaps_original_stage3','overlaps_prior_dataset','historical_matches','new_training_candidate','ideal_vout_cm_v']
    metric_names=list(metrics(np.ones(len(GRID),dtype=complex)))
    fields=meta+plan['fields']+metric_names+['new_training_candidate_ac_op_pass','numeric_op_pass','region_pass','dc_operating_valid','run_status','ac_data_pass','final_valid','peaking_ge_3db']
    write_csv(sec/'pre_stage4_metrics.csv',extras,fields)
    write_csv(sec/'pre_stage4_sample_groups.csv',[{k:r[k] for k in meta} for r in extras],meta)
    save_json(staging/'pre_stage4_plan.json',plan)
    summary={'original_stage3':plan['original_summary'],'historical_all':plan['history_summary'],'new_all':summarize(records),
             'controls':summarize([r for r in records if r['is_control']]),
             'historical_duplicates':summarize([r for r in records if r['overlaps_prior_dataset']]),
             'new_training_candidates':summarize([r for r in records if r['new_training_candidate']])}
    for field in ('group','boundary_class','reference_id'):
        for value in sorted(set(r[field] for r in records if r[field] is not None)):
            summary[field+':'+str(value)]=summarize([r for r in records if r[field]==value])
    save_json(staging/'pre_stage4_summary.json',summary)
    if dest.exists(): raise ValueError('Output appeared during publication; do not overwrite')
    staging.rename(dest)
    print(json.dumps(summary,indent=2,allow_nan=False),flush=True); print('Published '+str(dest),flush=True)
    return 0 if len(ids)==plan['count'] and all(v['run_status']=='completed' for v in tables['validation']) else 1


def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command',nargs='?',default='run',choices=('run','plan','prepare','simulate','finish','resume','verify'))
    ap.add_argument('index',nargs='?',type=int,help=argparse.SUPPRESS)
    ap.add_argument('--batch',type=Path,help='Existing batch for simulate/finish/resume')
    args=ap.parse_args()
    if args.command in ('simulate','finish','resume','verify'):
        path=args.batch or os.getenv('CTLE_IND_PRE_STAGE4_BATCH')
        if not path: ap.error('--batch required')
        batch=Path(path).resolve()
        if args.command=='verify':
            get_plan(batch,full=True); return 0
        if args.command=='simulate':
            if args.index is None: ap.error('simulate requires sample index')
            return simulate(batch,args.index)
        if args.command=='resume':
            if (batch/'CTLE_Dataset').exists(): raise ValueError('Already published: '+str(batch))
            ocean_run(batch)
        return finish(batch)
    history=load_history(); old=history[0]; plan=make_plan(history)
    if args.command=='plan':
        print(json.dumps({k:v for k,v in plan.items() if k!='samples'},indent=2,allow_nan=False)); return 0
    batch=prepare(old,plan)
    if args.command=='prepare':
        print(str(batch),flush=True); return 0
    print('Prepared '+str(batch),flush=True)
    ocean_run(batch); return finish(batch)


if __name__=='__main__':
    try:
        sys.exit(main())
    except (ValueError,OSError,KeyError,TypeError) as error:
        sys.exit('CTLE-Ind pre-Stage4: '+str(error))
