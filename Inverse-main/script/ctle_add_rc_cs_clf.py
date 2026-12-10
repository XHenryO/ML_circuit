"""CTLE-Add-RC pre-Stage-4 Cs x CLF controlled grid; v0.3 DC/AC pipeline."""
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
SPEC = json.loads((ROOT / "ctle_add_rc_cs_clf_v03.json").read_text(encoding="utf-8"))
CFG = SPEC["config"]
GRID = np.logspace(5, 11, 1201, dtype=np.float64)
# All parameter values use SI; retain the original v0.3 simulator pipeline.
def same(a, b):
    return math.isclose(a, b, rel_tol=1e-12, abs_tol=0.0)


def reference_source(ref):
    batch = ref['batch']
    explicit = os.getenv(ref['env'])
    root = Path(explicit).expanduser().resolve() if explicit else ROOT.parent / 'dataset' / 'setup' / 'add_rc' / batch
    for p in (root, root / SECTION, root / 'CTLE_Dataset' / SECTION):
        if p.name != SECTION or p.parent.name != 'CTLE_Dataset' or p.parent.parent.name != batch:
            continue
        if all((p / n).is_file() for n in ('parameters.csv', 'validation.csv', 'ac_response.npz')) and all((p.parent / n).is_file() for n in ('frequency.npy', 'config.json')):
            return p.resolve()
    raise ValueError('Exact reference batch not found or incomplete: %s. Set %s to its actual path (preserve batch name).' % (batch, ref['env']))


def read_unique_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    result = {row['sample_id']: row for row in rows}
    if len(result) != len(rows):
        raise ValueError('Duplicate sample IDs in ' + str(path))
    return result


def original_bounds():
    return {p['field']: (float(p['min']), float(p['max']))
            for p in SPEC['topology']['parameters']}


def check_point(point, bounds):
    for p in SPEC['topology']['parameters']:
        k = p['field']
        v = point[k]
        lo, hi = bounds[k]
        if not (math.isfinite(v) and (v >= lo or same(v, lo)) and (v <= hi or same(v, hi))):
            raise ValueError('Parameter outside experiment bounds: %s=%g [%g,%g]' % (k, v, lo, hi))
        if 'step' in p:
            origin, step = float(p['min']), float(p['step'])
            if not same(v, origin + round((v-origin)/step)*step):
                raise ValueError('Geometry off grid: %s=%g' % (k, v))


def choose_references(fields, bounds):
    selected = []
    fixed = ('pdk_library','mos_cell','model_include','model_section','corner','temperature_c',
             'tnom_c','vdd_v','vin_cm_v','vac_per_side_v','phase_plus_deg','phase_minus_deg',
             'source_resistance_per_side_ohm','cl_per_output_f','output_external_resistance_ohm',
             'number_of_fingers','multiplicity','f_start_hz','f_stop_hz','ac_sweep',
             'points_per_decade','expected_points','reltol','vabstol_v','iabstol_a','validation_rules')
    for ref in CFG['references']:
        source = reference_source(ref)
        sid = ref['sample_id']
        parameters = read_unique_csv(source / 'parameters.csv')
        validation = read_unique_csv(source / 'validation.csv')
        if len(parameters) != ref['batch_count'] or set(parameters) != set(validation):
            raise ValueError('Incomplete or mismatched reference batch: ' + ref['batch'])
        old = load_json(source.parent / 'config.json')
        for key in fixed:
            if old.get(key) != CFG[key]:
                raise ValueError('Reference fixed configuration mismatch: %s %s' % (ref['batch'], key))
        if sid not in parameters:
            raise ValueError('Missing exact reference: %s/%s' % (ref['batch'], sid))
        v = validation[sid]
        for key in ('parameter_valid','ac_data_pass','dc_operating_valid'):
            if v[key] != 'pass':
                raise ValueError('Reference failed %s: %s/%s' % (key, ref['batch'], sid))
        freq = np.load(str(source.parent / 'frequency.npy'), allow_pickle=False)
        if freq.shape != GRID.shape or not np.allclose(freq, GRID, rtol=1e-8, atol=0):
            raise ValueError('Reference frequency grid mismatch: ' + ref['batch'])
        with np.load(str(source / 'ac_response.npz'), allow_pickle=False) as data:
            ids = data['sample_ids'].tolist()
            hr, hi = data['H_real'], data['H_imag']
            if (len(ids) != len(set(ids)) or hr.shape != (len(ids), len(GRID)) or hi.shape != hr.shape
                    or set(ids) != {k for k, row in validation.items() if row['ac_data_pass'] == 'pass'}):
                raise ValueError('Reference AC membership or dimensions mismatch: ' + ref['batch'])
            i = ids.index(sid)
            mag = np.hypot(hr[i], hi[i])
            if not np.isfinite(mag).all() or mag[0] <= 0:
                raise ValueError('Invalid reference AC: ' + sid)
            peak_index = int(np.argmax(mag))
            peak = float(20*np.log10(mag[peak_index]/mag[0]))
            peak_frequency = float(freq[peak_index]/1e9)
            peak_gain = float(20*np.log10(mag[peak_index]))
        # Read full precision directly from the source CSV, never use rounded report values.
        raw = {key: parameters[sid][key] for key in fields}
        point = {key: float(raw[key]) for key in fields}
        check_point(point, bounds)
        # Pin the exact verified source row; fail rather than silently substitute another circuit.
        if point != {k: float(x) for k, x in ref['verified_parameters'].items()}:
            raise ValueError('Reference parameters differ from verified GitHub row: ' + sid)
        observed = (peak_frequency, peak, peak_gain)
        expected = (ref['peak_frequency_ghz'],ref['peaking_db'],ref['peak_gain_db'])
        # The report is rounded to 0.001; this check allows 0.002 for roundoff only.
        if any(abs(a-b)>0.002 for a,b in zip(observed,expected)):
            raise ValueError('Reference AC metrics differ from report: %s observed=%r expected=%r' % (sid, observed, expected))
        selected.append(dict(reference_label=ref['label'], source_batch=ref['batch'],
                             source_sample_id=sid, source_directory=str(source),
                             source_config_checked=True, source_peaking_db=peak,
                             source_peak_frequency_ghz=peak_frequency,source_peak_gain_db=peak_gain,
                             source_dc_operating_valid=v['dc_operating_valid'],source_ac_data_pass=v['ac_data_pass'],
                             source_reliability_status=v['reliability_status'],
                             source_final_valid=v['final_valid'],parameters=point,parameters_csv_raw=raw,
                             source_sha256={n:digest(source/n) for n in ('parameters.csv','validation.csv','ac_response.npz')},
                             source_frequency_sha256=digest(source.parent/'frequency.npy'),
                             source_config_sha256=digest(source.parent/'config.json')))
    return selected


def make_plan():
    fields = [p['field'] for p in SPEC['topology']['parameters']]
    bounds = original_bounds()
    if len(set(fields)) != 8 or CFG['number_of_fingers'] != 8 or CFG['multiplicity'] != 1:
        raise ValueError('Expected eight design variables, nr=8, multi=1')
    refs = choose_references(fields, bounds)
    if [(r['reference_label'],r['source_batch'],r['source_sample_id']) for r in refs] != [
        ('A','lhs500_v03_urc2h5t2','ARC_000476'),('B','stage3b592_v03_3bb9c0ku','ARC_000198')]:
        raise ValueError('Unexpected reference identities')
    axes = CFG['grids']['cs_clf_grid']
    cs, clf = axes['cs_f'],axes['clf_f']
    if cs != [20e-15,40e-15,75e-15,110e-15,150e-15] or clf != [10e-15,20e-15,40e-15,80e-15,120e-15]:
        raise ValueError('Unexpected scan grid; only the specified 5 x 5 grid is permitted')
    allowed = dict(bounds, clf_f=(10e-15,120e-15))
    points, manifest = [], []
    def add(ref, values, control):
        check_point(values, allowed)
        if any(values[k] != ref['parameters'][k] for k in fields if k not in ('cs_f','clf_f')):
            raise ValueError('Non-scanned parameter changed')
        if control and values != ref['parameters']:
            raise ValueError('Control differs from source parameters')
        sid = 'ARC_%06d' % (len(points)+1)
        outside = [k for k in fields if not (bounds[k][0] <= values[k] <= bounds[k][1] or same(values[k],bounds[k][0]) or same(values[k],bounds[k][1]))]
        points.append(dict(values, sample_id=sid))
        manifest.append(dict(sample_id=sid,scan_step='reference_replay' if control else 'cs_clf_grid',
                             scan_group=ref['reference_label'],reference_batch=ref['source_batch'],
                             reference_sample_id=ref['source_sample_id'],reference_peaking_db=ref['source_peaking_db'],
                             reference_peak_frequency_ghz=ref['source_peak_frequency_ghz'],
                             reference_peak_gain_db=ref['source_peak_gain_db'],
                             is_reference_control=control,axis1='cs_f',axis1_value_si=values['cs_f'],
                             axis2='clf_f',axis2_value_si=values['clf_f'],outside_original_bounds=';'.join(outside)))
    # Controls first, then two full-factorial grids; never deduplicate the planned trials.
    for ref in refs:
        add(ref,dict(ref['parameters']),True)
    for ref in refs:
        for a in cs:
            for b in clf:
                add(ref,dict(ref['parameters'],cs_f=a,clf_f=b),False)
    if len(points)!=52 or sum(row['is_reference_control'] for row in manifest)!=2 or sum(row['outside_original_bounds']=='clf_f' for row in manifest)!=20:
        raise ValueError('Unexpected scan size or boundary labels')
    return dict(mode='cs_clf_pre_stage4_v1',count=len(points),field_order=fields,
                baseline=CFG['baseline'],baseline_injected=False,original_bounds_si=bounds,
                grids_si=CFG['grids'],pre_screening='Historical reference AC and provisional OP pass; no filtering of new samples',
                source_directory={r['reference_label']:r['source_directory'] for r in refs},source_config_checked=True,
                references=refs,samples=points,manifest=manifest)


PLAN = None
PILOT = None

# Exact design() path from the supplied ADE OCEAN export. Do not guess from
# other files in the directory (input.scs can be a stale simulation deck).
ADE_NETLIST = Path("/home/minlei/simulation/4-ctle-add-RC/spectre/schematic/netlist/netlist")
SECTION = "04_CTLE_ADD_RC"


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
    return dict(PILOT[index - 1])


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


def select_netlist():
    source = Path(os.getenv("CTLE_NETLIST", str(ADE_NETLIST))).expanduser().resolve()
    if not source.is_file():
        raise ValueError("ADE design netlist missing: %s; no automatic fallback to input.scs" % source)
    return source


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
        raise ValueError("CTLE-Add-RC adapter expects two RF NMOS; actual count=%d" % len(mos_all))
    # Additional RC may lie between the external input and MOS gate. Prefer
    # direct gate connectivity; otherwise use explicit output polarity + drain.
    mos_by_side = {}
    for side, aliases in (("p", ("outp", "Vout+", "voutp")), ("n", ("outn", "Vout-", "voutn"))):
        direct_gate = [e for e in mos_all if e["pins"][1] == ports["in_"+side]]
        output = select_port("out_"+side, output_nodes, aliases)
        drain = [e for e in mos_all if e["pins"][0] == output] if output else []
        mos_by_side[side] = choose(direct_gate if len(direct_gate)==1 else drain,
                                   "MOS side " + side + " (gate or mapped drain)")
    if mos_by_side["p"]["name"] == mos_by_side["n"]["name"]:
        raise ValueError("Ambiguous MOS side assignment")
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
    # Bind real device attributes, irrespective of internal node names and RC
    # connection order. Symmetric branches sharing one design variable are OK.
    for kind, key, possible, field in (
        ("resistor", "r", ("RL", "Rl"), "rl_ohm"),
        ("resistor", "r", ("Rs", "RS"), "rs_ohm"),
        ("capacitor", "c", ("CS", "Cs"), "cs_f"),
        ("resistor", "r", ("RLF", "Rlf"), "rlf_ohm"),
        ("capacitor", "c", ("CLF", "Clf"), "clf_f")):
        matches = [e for e in elements if e["kind"] == kind and
                   attribute(e["properties"], key) in possible]
        if not matches:
            raise ValueError("No device bound to %s; inspect actual ADE netlist" % field)
        for e in matches:
            bind(e, key, possible, field)
    parameters["ibias"] = "ibias_a"
    # Preserve the exported n=4 only if it is actually used, never use it to
    # silently change nr. Geometry above must independently resolve to 8/1.
    if "n" not in declarations and any(re.search(r"(?<![\w.])n(?![\w.])", e["properties"]) for e in elements):
        parameters["n"] = "exported_n"
    topology["additional_rc_elements"] = [dict(name=e["name"], pins=e["pins"], kind=e["kind"], properties=e["properties"])
        for e in elements if attribute(e["properties"], "r") in ("RLF", "Rlf") or attribute(e["properties"], "c") in ("CLF", "Clf")]
    topology["circuit_op_extra_fields"] = ["node." + n for n in topology["dc_all_nodes"]]
    # Do not assign a role to a parameter based on its name. Unscanned
    # declarations are preserved verbatim in the original netlist; in particular,
    # an unused n=4 has no effect on MOS nr=8 or on the LHS joint sweep.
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


def prepare():
    for tool in ("spectre", "ocean"):
        if not shutil.which(tool):
            raise ValueError("Cadence executable unavailable: " + tool)
    source = select_netlist()
    topology = load_json(ROOT / "ctle_add_rc_cs_clf_v03.json")["topology"]
    lines, parameter_names, includes = prepare_netlist(source, topology)
    rendered = [render(lines, parameter_names, candidate(index), topology)
                for index in range(1, len(PILOT)+1)]
    output = Path(os.getenv("CTLE_ADD_RC_OUTPUT", str(ROOT.parent / "dataset" / "setup" / "add_rc"))).resolve()
    output.mkdir(parents=True, exist_ok=True)
    batch = Path(tempfile.mkdtemp(prefix="cs_clf%d_v03_" % len(PILOT), dir=output))
    work = batch / "CTLE_Work"
    work.mkdir()
    shutil.copyfile(source, work / "template.scs")
    topology["template_sha256"] = digest(work / "template.scs")
    topology["source_netlist"] = str(source)
    topology["native_voltage_sources"] = (
        "Primitive OP; unavailable vgd/vgb/vbd derived from same primitive vgs/vds/vbs.")
    topology["current_sign_conventions"] = (
        "Supply current negates mapped source positive-terminal current; bias sinks use their "
        "positive-terminal currents. Verify against ADE.")
    topology["geometry_status"] = "unverified"
    topology["region_policy"] = "Raw region only; saturation margin diagnostic; subthreshold accepted for pilot; AC independent."
    topology["sweep"] = PLAN
    save_json(work / "scan_plan.json", PLAN)
    version = subprocess.run(["spectre", "-W"], stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, universal_newlines=True, env=cadence_env())
    config = load_json(ROOT / "ctle_add_rc_cs_clf_v03.json")["config"]
    config["provenance"] = {
        "spectre_version": version.stdout.strip() if version.returncode == 0 else None,
        "extraction_backend": "OCEAN", "resolved_model_files": includes,
        "effective_options": None,
    }
    save_json(work / "config.json", config)
    topology["config_sha256"] = digest(work / "config.json")
    save_json(work / "topology.json", topology)
    mapping = {
        "nodes": dict(zip(("vdd_v", "vin_p_v", "vin_n_v", "vout_p_v", "vout_n_v",
                           "vsource1_v", "vsource2_v"),
                          (topology["nodes"][key] for key in
                           ("vdd", "in_p", "in_n", "out_p", "out_n", "source1", "source2")))),
        "sources": dict(zip(("i_vdd_a", "i_bias1_a", "i_bias2_a"),
                            (topology["sources"][key] for key in
                             ("supply", "bias1", "bias2")))),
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
        ("ctleSweepCount=%d\nctleSweepMode=\"cs_clf_pre_stage4_v1\"\nctleNodes=" % len(PILOT)) + skill_pairs(mapping["nodes"]) + "\n"
        + "ctleSources=" + skill_pairs(mapping["sources"]) + "\n"
        + "ctleDevices=" + skill_pairs(mapping["devices"]) + "\n"
        + "ctlePorts=list(" + " ".join(json.dumps(v) for v in mapping["ports"]) + ")\n",
        encoding="utf-8")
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
    circuit.update({key: raw.get(key) for key in topology.get("circuit_op_extra_fields", [])})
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
    node_values.extend((key, circuit[key]) for key in topology.get("circuit_op_extra_fields", []))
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
    for index in range(1, len(PILOT)+1):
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
        print(sample_id, "CS=%g CLF=%g" % (point["cs_f"], point["clf_f"]),
              validation["run_status"], "AC=" + validation["ac_data_pass"], flush=True)
    save_json(destination / "topology.json", topology)
    for key, rows in tables.items():
        with (destination / (key + ".csv")).open(
                "w", newline="", encoding="utf-8") as stream:
            fields = SPEC["headers"][key].split(",")
            if key == "circuit_op":
                fields += topology.get("circuit_op_extra_fields", [])
            writer = csv.DictWriter(stream, fieldnames=fields)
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
        sample_ids=np.asarray(ac_ids, dtype="U10"),
        H_real=array.real, H_imag=array.imag)
    with np.load(destination / "ac_response.npz", allow_pickle=False) as archive:
        expected_ids = [row["sample_id"] for row in tables["validation"]
                        if row["ac_data_pass"] == "pass"]
        if archive["sample_ids"].tolist() != expected_ids or not np.array_equal(
                archive["H_real"] + 1j * archive["H_imag"], array):
            raise ValueError("AC membership or values mismatch")
    # Keep original v0.3 CSV/NPZ schema; join experiment metadata by sample_id.
    with (destination / "scan_manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(PLAN["manifest"][0]))
        writer.writeheader()
        writer.writerows(PLAN["manifest"])
    save_json(destination / "reference_circuits.json", PLAN["references"])
    staging.rename(batch / "CTLE_Dataset")
    print("Valid AC: %d/%d. Output: %s" % (len(ac_ids), len(PILOT), batch), flush=True)
    return 0 if len(ac_ids) == len(PILOT) and all(
        row["run_status"] == "completed" for row in tables["validation"]) else 1


def main():
    global PLAN, PILOT
    args = sys.argv[1:]
    if args in (["plan"], ["prepare"]):
        PLAN = make_plan()
        PILOT = PLAN["samples"]
        if args == ["plan"]:
            # Compact preview, not raw parameter rows.
            counts = {}
            for row in PLAN["manifest"]:
                step = row["scan_step"]
                counts[step] = counts.get(step, 0) + 1
            print(json.dumps({"count": PLAN["count"], "counts": counts,
                              "source_directory": PLAN["source_directory"],
                              "source_config_checked": PLAN["source_config_checked"],
                              "references": PLAN["references"]}, indent=2, allow_nan=False))
            return 0
        print(prepare(), flush=True)
        return 0
    if args and args[0] in ("simulate", "finish"):
        batch = Path(os.environ["CTLE_ADD_RC_CS_CLF_BATCH"])
        work = batch / "CTLE_Work"
        saved = load_json(work / "topology.json")
        PLAN = load_json(work / "scan_plan.json")
        PILOT = PLAN["samples"]
        if saved.get("sweep") != PLAN or PLAN["mode"] != "cs_clf_pre_stage4_v1":
            raise ValueError("Batch scan plan differs from persisted topology")
        if PLAN["count"] != 52 or len(PILOT) != 52 or len(PLAN["manifest"]) != 52:
            raise ValueError("Batch plan length mismatch")
        current = dict(CFG)
        persisted = load_json(work / "config.json")
        current.pop("provenance", None)
        persisted.pop("provenance", None)
        if current != persisted:
            raise ValueError("Batch fixed configuration differs from current configuration")
        if args[0] == "simulate" and len(args) == 2:
            index = int(args[1])
            if not 1 <= index <= len(PILOT):
                raise ValueError("Sample index out of range")
            return simulate(batch, index)
        if args == ["finish"]:
            return finish(batch)
    raise ValueError("Usage: ctle_add_rc_cs_clf.py plan|prepare|simulate N|finish")


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, KeyError) as error:
        sys.exit("CTLE-Add-RC: " + str(error))
