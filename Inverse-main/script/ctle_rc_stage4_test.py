"""CTLE-RC Stage 4 Test: ten global LHS samples; v0.3 DC/AC pipeline."""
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


ROOT = Path(__file__).resolve().parent
SPEC = json.loads((ROOT / "ctle_rc_stage4_test_v03.json").read_text(encoding="utf-8"))
CFG = SPEC["config"]
GRID = np.logspace(5, 11, 1201, dtype=np.float64)
# All parameter values use SI; retain the original v0.3 simulator pipeline.
def same(a, b):
    return math.isclose(a, b, rel_tol=1e-12, abs_tol=0.0)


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


def make_plan():
    fields = [p['field'] for p in SPEC['topology']['parameters']]
    bounds = original_bounds()
    expected = {'w_finger_m':(3e-7,2.7e-6),'l_m':(30e-9,216e-9),
                'rl_ohm':(100,600),'rs_ohm':(50,2000),'cs_f':(10e-15,600e-15),
                'ibias_a':(100e-6,1500e-6),'rlf_ohm':(250,1000),'clf_f':(10e-15,80e-15)}
    if fields != list(expected) or any(not same(a,b) for k in fields for a,b in zip(bounds[k],expected[k])):
        raise ValueError('Unexpected parameter ranges or order')
    if CFG['sample_count'] != 10 or CFG['number_of_fingers'] != 8 or CFG['multiplicity'] != 1:
        raise ValueError('Test requires exactly ten samples, nr=8, multi=1')
    fixed = dict(vdd_v=.9, vin_cm_v=.5, vac_per_side_v=.5, phase_plus_deg=0,
                 phase_minus_deg=180, cl_per_output_f=40e-15, temperature_c=27,
                 tnom_c=27, f_start_hz=1e5, f_stop_hz=1e11, points_per_decade=200,
                 expected_points=1201, corner='TT', model_section='top_tt',
                 mos_cell='nmos_rf_ulvt_nw', pdk_library='tsmcN28', ac_sweep='log')
    if any(CFG[k] != v for k,v in fixed.items()) or CFG['include_in_formal_stage4'] is not False:
        raise ValueError('Fixed test configuration changed')
    if type(CFG['seed']) is not int or not 0 <= CFG['seed'] < 2**32:
        raise ValueError('Invalid LHS seed')
    rng = np.random.RandomState(CFG['seed'])
    n = 10
    strata = np.column_stack([rng.permutation(n) for _ in fields])
    points, manifest, seen = [], [], set()
    for i in range(n):
        # Re-jitter only within the same strata if full-vector quantization collides.
        for attempt in range(128):
            u = (strata[i] + rng.random_sample(len(fields))) / float(n)
            values = {}
            for j,p in enumerate(SPEC['topology']['parameters']):
                k = p['field']; lo,hi = bounds[k]
                if j < 2:
                    if p['sampling_scale'] != 'linear' or p['step'] != (1e-8 if j==0 else 1e-9):
                        raise ValueError('Geometry sampling scale/step mismatch')
                    v = lo + float(u[j])*(hi-lo)
                    v = lo + round((v-lo)/p['step'])*p['step']
                else:
                    if p['sampling_scale'] != 'log':
                        raise ValueError('Expected logarithmic sampling for '+k)
                    v = math.exp(math.log(lo)+float(u[j])*(math.log(hi)-math.log(lo)))
                values[k] = float(min(hi,max(lo,v)))
            check_point(values,bounds)
            key = tuple(values[k] for k in fields)
            if key not in seen:
                seen.add(key)
                break
        else:
            raise ValueError('Duplicate after quantization; no additional simulations scheduled')
        sid = 'ARC_TEST_%06d' % (i+1)
        points.append(dict(values,sample_id=sid))
        manifest.append(dict(sample_id=sid, topology='CTLE-RC', stage='stage4_test',
                             sampling_source='global_lhs', random_seed=CFG['seed'], **values))
    return dict(mode='stage4_test_global_lhs_v1',count=n,field_order=fields,
                bounds_si=bounds,seed=CFG['seed'],strata=strata.tolist(),
                baseline_injected=False,include_in_formal_stage4=False,
                duplicate_count_after_quantization=n-len(seen),samples=points,manifest=manifest)


PLAN = None
PILOT = None
ADE_NETLIST = Path("/home/minlei/simulation/4-ctle-add-RC/spectre/schematic/netlist/netlist")
BATCH = ROOT.parent / 'dataset' / 'setup' / 'stage4' / 'test' / 'CTLE-RC'
MODE = 'stage4_test_global_lhs_v1'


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
    topology["design_parameter_bindings"] = []
    def bind(element, key, possible, field):
        val = attribute(element["properties"], key)
        if val not in possible:
            raise ValueError("%s %s must reference %s, got %s" % (element["name"],key,possible,val))
        parameters[val] = field
        topology["design_parameter_bindings"].append(dict(instance=element["name"], pins=element["pins"], kind=element["kind"], attribute=key, symbol=val, field=field))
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
    for ordinal in (1,2):
        e = choose([e for e in elements if e["name"] == topology["sources"]["bias"+str(ordinal)]], "bias binding")
        bind(e,"dc",("ibias",),"ibias_a")
    # Preserve the exported n=4 only if it is actually used, never use it to
    # silently change nr. Geometry above must independently resolve to 8/1.
    if "n" not in declarations and any(re.search(r"(?<![\w.])n(?![\w.])", e["properties"]) for e in elements):
        parameters["n"] = "exported_n"
    # Pin the known series additional RC path across the source-degeneration
    # nodes, in parallel with the existing Rs and Cs. Do not alter connectivity.
    source_pair = {topology['nodes']['source1'],topology['nodes']['source2']}
    by_field = {field:[b for b in topology['design_parameter_bindings'] if b['field']==field]
                for field in ('rs_ohm','cs_f','rlf_ohm','clf_f')}
    for field in by_field:
        if len(by_field[field]) != 1 or len(by_field[field][0]['pins']) != 2:
            raise ValueError('Unexpected CTLE-RC element count: '+field)
    for field in ('rs_ohm','cs_f'):
        if set(by_field[field][0]['pins']) != source_pair:
            raise ValueError('Source degeneration connectivity mismatch: '+field)
    r_pins=set(by_field['rlf_ohm'][0]['pins']); c_pins=set(by_field['clf_f'][0]['pins'])
    common=r_pins & c_pins
    if len(common)!=1 or common & source_pair or (r_pins ^ c_pins)!=source_pair:
        raise ValueError('RLF/CLF must form the original series path between source nodes')
    internal=next(iter(common))
    if len([e for e in elements if internal in e['pins']])!=2:
        raise ValueError('Unexpected additional connection at RC branch internal node')
    topology['additional_rc_connectivity_verified']=True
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
    if BATCH.exists() or BATCH.is_symlink():
        raise ValueError("Output exists; archive it manually before a fresh run: " + str(BATCH))
    for tool in ("spectre", "ocean"):
        if not shutil.which(tool):
            raise ValueError("Cadence executable unavailable: " + tool)
    source = select_netlist()
    topology = load_json(ROOT / "ctle_rc_stage4_test_v03.json")["topology"]
    lines, parameter_names, includes = prepare_netlist(source, topology)
    rendered = [render(lines, parameter_names, candidate(index), topology)
                for index in range(1, len(PILOT)+1)]
    batch = BATCH
    batch.parent.mkdir(parents=True, exist_ok=True)
    batch.mkdir()  # Atomic refusal if any previous result/work exists.
    work = batch / '_work_tmp'
    work.mkdir()
    shutil.copyfile(source, batch / "template.scs")
    topology["template_sha256"] = digest(batch / "template.scs")
    topology["source_netlist"] = str(source)
    topology["native_voltage_sources"] = (
        "Primitive OP; unavailable vgd/vgb/vbd derived from same primitive vgs/vds/vbs.")
    topology["current_sign_conventions"] = (
        "Supply current negates mapped source positive-terminal current; bias sinks use their "
        "positive-terminal currents. Verify against ADE.")
    topology["geometry_status"] = "unverified"
    topology["region_policy"] = "Raw region only; saturation margin diagnostic; subthreshold accepted for pilot; AC independent."
    topology["sampling_mode"] = MODE
    save_json(batch / "sampling_plan.json", PLAN)
    topology["sampling_plan_sha256"] = digest(batch / "sampling_plan.json")
    topology["parameter_symbols"] = parameter_names
    version = subprocess.run(["spectre", "-W"], stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, universal_newlines=True, env=cadence_env())
    config = load_json(ROOT / "ctle_rc_stage4_test_v03.json")["config"]
    config["provenance"] = {
        "spectre_version": version.stdout.strip() if version.returncode == 0 else None,
        "extraction_backend": "OCEAN", "resolved_model_files": includes,
        "effective_options": None,
    }
    save_json(batch / "config.json", config)
    topology["config_sha256"] = digest(batch / "config.json")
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
    (batch / "mapping.il").write_text(
        ("ctleSweepCount=%d\nctleSweepMode=\"stage4_test_global_lhs_v1\"\nctleNodes=" % len(PILOT)) + skill_pairs(mapping["nodes"]) + "\n"
        + "ctleSources=" + skill_pairs(mapping["sources"]) + "\n"
        + "ctleDevices=" + skill_pairs(mapping["devices"]) + "\n"
        + "ctlePorts=list(" + " ".join(json.dumps(v) for v in mapping["ports"]) + ")\n",
        encoding="utf-8")
    topology["mapping_sha256"] = digest(batch / "mapping.il")
    topology["input_sha256_by_sample"] = {}
    for index, netlist in enumerate(rendered, 1):
        point = candidate(index)
        directory = work / point["sample_id"]
        directory.mkdir(parents=True)
        save_json(directory / "parameters.json", point)
        (directory / "input.scs").write_text(netlist, encoding="utf-8")
        verify_deck(directory / "input.scs", point, topology)
        topology["input_sha256_by_sample"][point["sample_id"]] = digest(directory / "input.scs")
    save_json(batch / "topology.json", topology)
    return batch


def simulate(batch, index):
    directory = batch / "_work_tmp" / candidate(index)["sample_id"]
    verify_sample(batch, index)
    began = time.monotonic()
    with (directory / "console.log").open("x", encoding="utf-8") as log:
        try:
            process = subprocess.Popen(
            ["spectre", "input.scs", "-format", "psfbin", "-raw", "psf",
             "+log", "spectre.log"], cwd=directory, stdout=log,
                stderr=subprocess.STDOUT, start_new_session=True, env=cadence_env())
        except OSError as exc:
            log.write(str(exc)+"\n")
            save_json(directory / "execution.json", {"status":"sim_error","seconds":time.monotonic()-began,"returncode":None})
            return 1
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
    malformed_dc = False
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
                    if math.isfinite(number):
                        raw[key] = number
                    else:
                        malformed_dc = True
                except ValueError:
                    malformed_dc = True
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
    if malformed_dc:
        validation["op_data_pass"] = "fail"
        note("DC_TSV_MALFORMED", "dcOp", severity="error")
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


# Verify every bound declaration and component instance in the actual input deck.
def verify_deck(path, point, topology):
    declarations, elements, depth = {}, {}, 0
    symbols = topology['parameter_symbols']
    for line in logical_lines(path):
        code = line.split('//',1)[0].strip()
        if re.match(r'subckt\b',code):
            depth += 1
        if depth == 0:
            if re.match(r'parameters\s+',code):
                for name in symbols:
                    val = attribute(code,name)
                    if val is not None:
                        if name in declarations:
                            raise ValueError('Duplicate parameter in executed deck: '+name)
                        declarations[name] = val
            match = re.match(r'(\S+)\s+\(([^)]*)\)\s+(\S+)\s*(.*)',code)
            if match:
                name,pins,kind,props = match.groups()
                if name in elements:
                    raise ValueError('Duplicate instance: '+name)
                elements[name] = (pins.replace('\\','').split(),kind,props)
        if re.match(r'ends\b',code):
            depth -= 1
    for symbol,field in symbols.items():
        expected = dict(CFG,**point)[field]
        if symbol not in declarations or float(declarations[symbol]) != float(expected):
            raise ValueError('Executed deck declaration mismatch: '+symbol)
    fields = set()
    for binding in topology['design_parameter_bindings']:
        pins,kind,props = elements[binding['instance']]
        if (pins != binding['pins'] or kind != binding['kind'] or
                attribute(props,binding['attribute']) != binding['symbol'] or
                symbols[binding['symbol']] != binding['field']):
            raise ValueError('Executed deck device mapping mismatch: '+binding['instance'])
        fields.add(binding['field'])
    if not set(PLAN['field_order']).issubset(fields):
        raise ValueError('Missing mapped design variable')


def verify_sample(batch,index,topology=None):
    topology = topology or load_json(batch/'topology.json')
    point = candidate(index)
    directory = batch/'_work_tmp'/point['sample_id']
    if load_json(directory/'parameters.json') != point:
        raise ValueError('Plan/parameters JSON mismatch: '+point['sample_id'])
    if digest(directory/'input.scs') != topology['input_sha256_by_sample'][point['sample_id']]:
        raise ValueError('Input deck changed: '+point['sample_id'])
    verify_deck(directory/'input.scs',point,topology)


def mark_extraction(batch,index,status):
    directory = batch/'_work_tmp'/candidate(index)['sample_id']
    path = directory/'extraction_status.json'
    if path.exists():
        raise ValueError('Extraction status already exists')
    save_json(path,{'status':status})
    return 0


METRIC_FIELDS = ['sample_id','ac_data_pass','peaking_db','peak_frequency_hz','peak_location',
                 'lf_gain_db','peak_gain_db','post_peak_3db_frequency_hz','post_peak_3db_status',
                 'peak_boundary_status','gain_10ghz_db','gain_25ghz_db','gain_40ghz_db','gain_50ghz_db','metrics_status']


def db(value):
    return float(20*math.log10(value)) if value > 0 else None


def gain_at(mag,frequency):
    j = int(np.searchsorted(GRID,frequency))
    if j == 0 or j == len(GRID) or GRID[j] == frequency:
        return db(mag[min(j,len(GRID)-1)])
    i = j-1
    frac = math.log(frequency/GRID[i])/math.log(GRID[j]/GRID[i])
    a,b = db(mag[i]),db(mag[j])
    if a is None or b is None:
        return db(mag[i]+frac*(mag[j]-mag[i]))
    return a+frac*(b-a)


def response_metrics(sample_id,response):
    row = dict.fromkeys(METRIC_FIELDS)
    row.update(sample_id=sample_id,ac_data_pass='fail' if response is None else 'pass',
               metrics_status='ac_invalid' if response is None else 'ok')
    if response is None:
        row['post_peak_3db_status']='ac_invalid'
        return row
    mag = np.abs(response)
    if not np.isfinite(mag).all():
        row['metrics_status']='magnitude_nonfinite'
        return row
    k = int(np.argmax(mag))
    lf,peak = db(mag[0]),db(mag[k])
    loc = 'lower_boundary' if k==0 else 'upper_boundary' if k==len(GRID)-1 else 'interior'
    row.update(peak_frequency_hz=float(GRID[k]),peak_location=loc,peak_boundary_status=loc,
               lf_gain_db=lf,peak_gain_db=peak,peaking_db=peak-lf if peak is not None and lf is not None else None)
    if lf is None or peak is None:
        row['metrics_status']='zero_lf_or_peak_gain'
    for f in (10,25,40,50):
        row['gain_%dghz_db'%f]=gain_at(mag,f*1e9)
    if peak is None:
        row['post_peak_3db_status']='undefined_zero_peak'
    elif k == len(GRID)-1:
        row['post_peak_3db_status']='peak_at_upper_boundary'
    else:
        target = mag[k]*10**(-3/20)
        row['post_peak_3db_status']='not_reached_before_upper_boundary'
        for j in range(k+1,len(GRID)):
            if mag[j] <= target:
                i=j-1
                a,b=db(mag[i]),db(mag[j])
                frac=((peak-3-a)/(b-a) if a is not None and b is not None
                      else (target-mag[i])/(mag[j]-mag[i]))
                row['post_peak_3db_frequency_hz']=float(GRID[i]*math.exp(frac*math.log(GRID[j]/GRID[i])))
                row['post_peak_3db_status']='crossed_at_upper_boundary' if j==len(GRID)-1 and mag[j]==target else 'crossed'
                break
    return row


def write_csv(path,fields,rows):
    with path.open('x',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        for row in rows:
            if any(isinstance(v,float) and not math.isfinite(v) for v in row.values()):
                raise ValueError('Nonfinite CSV value: '+str(path))
            writer.writerow(row)
        stream.flush()
        os.fsync(stream.fileno())


def read_csv(path):
    with path.open(newline='',encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def sync_file(path):
    with path.open('rb') as stream:
        os.fsync(stream.fileno())


def sync_dir(path):
    fd=os.open(str(path),os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def verify_published(data,tables,metrics,manifest,topology,array):
    ids=[p['sample_id'] for p in PILOT]
    for key,rows in list(tables.items())+[('response_metrics',metrics),('sampling_manifest',manifest)]:
        loaded=read_csv(data/(key+'.csv'))
        if len(loaded)!=len(rows):
            raise ValueError('CSV row count mismatch: '+key)
        # Compare full serialized rows including empty fields and exact SI floats.
        if any(saved != {k:('' if v is None else str(v)) for k,v in row.items()}
               for saved,row in zip(loaded,rows)):
            # Some rows omit optional fields; compare against complete CSV header.
            for saved,row in zip(loaded,rows):
                if saved != {k:('' if row.get(k) is None else str(row[k])) for k in saved}:
                    raise ValueError('CSV content mismatch: '+key)
        expected=[r['sample_id'] for r in rows]
        if [r['sample_id'] for r in loaded]!=expected:
            raise ValueError('CSV ID mismatch: '+key)
        if key!='mos_op' and expected!=ids:
            raise ValueError('Planned ID mismatch: '+key)
    expected_mos=[(sid,d['name']) for sid in ids for d in topology['devices']]
    if [(r['sample_id'],r['device_name']) for r in tables['mos_op']]!=expected_mos:
        raise ValueError('MOS identity mismatch')
    if not np.array_equal(np.load(str(data/'frequency.npy'),allow_pickle=False),GRID):
        raise ValueError('Saved frequency mismatch')
    with np.load(str(data/'ac_response.npz'),allow_pickle=False) as archive:
        expected=[r['sample_id'] for r in tables['validation'] if r['ac_data_pass']=='pass']
        if (set(archive.files)!={'sample_ids','H_real','H_imag'} or archive['sample_ids'].tolist()!=expected or
                archive['H_real'].shape!=(len(expected),1201) or archive['H_imag'].shape!=(len(expected),1201) or
                not np.array_equal(archive['H_real'],array.real) or not np.array_equal(archive['H_imag'],array.imag)):
            raise ValueError('AC membership/shape/value mismatch')


def finish(batch):
    work=batch/'_work_tmp'
    topology=load_json(batch/'topology.json')
    if (batch/'data').exists() or (batch/'summary.json').exists():
        raise ValueError('Publication exists; refusing to overwrite')
    tables={key:[] for key in SPEC['headers']}
    ac_ids,responses,metrics,manifest,diagnostic_ids=[],[],[],[],[]
    completed_count,attempted_count,sim_completed_count=0,0,0
    for index in range(1,len(PILOT)+1):
        point=candidate(index); sid=point['sample_id']; directory=work/sid
        verify_sample(batch,index,topology)
        point,mos,circuit,validation,response=collect(directory,topology)
        if point!=candidate(index) or circuit['sample_id']!=sid or validation['sample_id']!=sid:
            raise ValueError('Sample identity mismatch')
        if [(r['sample_id'],r['device_name']) for r in mos]!=[(sid,d['name']) for d in topology['devices']]:
            raise ValueError('MOS identity mismatch')
        for device,row in zip(topology['devices'],mos):
            if row['op_path']:
                if device['op_path'] not in (None,row['op_path']):
                    raise ValueError('Inconsistent OP hierarchy')
                device['op_path']=row['op_path']
        execution=load_json(directory/'execution.json') if (directory/'execution.json').exists() else {'status':'not_recorded'}
        extraction=load_json(directory/'extraction_status.json')['status'] if (directory/'extraction_status.json').exists() else 'not_recorded'
        extraction_log=(directory/'extraction.log').read_text(errors='replace') if (directory/'extraction.log').exists() else ''
        # Missing/raw-data errors retain diagnostics; OP physical noncompliance does not discard AC.
        log_error=bool(re.search(r'(?m)^(?:PSF_OPEN_ERROR|RESULT_ENUM_ERROR|DC_RESULT_MISSING|OP_RESULT_MISSING|AC_RESULT_MISSING|DC_EXTRACT_ERROR|OP_EXTRACT_ERROR|AC_EXTRACT_ERROR|OP_PATH_MISSING|OP_READ_ERROR|OP_NONNUMERIC|BIAS_NONNUMERIC|BIAS_READ_ERROR|BIAS_SOURCE_MISSING)\b',extraction_log))
        fatal_log_error=bool(re.search(r'(?m)^(?:PSF_OPEN_ERROR|RESULT_ENUM_ERROR|DC_RESULT_MISSING|OP_RESULT_MISSING|AC_RESULT_MISSING|DC_EXTRACT_ERROR|OP_EXTRACT_ERROR|AC_EXTRACT_ERROR|OP_PATH_MISSING|BIAS_NONNUMERIC|BIAS_READ_ERROR|BIAS_SOURCE_MISSING)\b',extraction_log))
        extraction_ok=(extraction=='returned' and (directory/'extraction.log').is_file() and not fatal_log_error and
                       validation['dc_success']=='pass' and validation['ac_success']=='pass' and
                       validation['op_data_pass']=='pass' and response is not None)
        complete=execution['status']=='completed' and validation['run_status']=='completed' and extraction_ok
        attempted_count+=int(execution['status']!='not_recorded')
        sim_completed_count+=int(execution['status']=='completed')
        completed_count+=int(complete)
        if not complete or log_error:
            diagnostic_ids.append(sid)
        for key,rows in (('parameters',[point]),('mos_op',mos),('circuit_op',[circuit]),('validation',[validation])):
            tables[key].extend(rows)
        if response is not None:
            ac_ids.append(sid); responses.append(response)
        metrics.append(response_metrics(sid,response))
        manifest.append(dict(PLAN['manifest'][index-1],simulation_status=execution['status'],
                             run_status=validation['run_status'],extraction_status='pass' if extraction_ok else 'fail',
                             ac_data_pass=validation['ac_data_pass'],dc_operating_valid=validation['dc_operating_valid'],
                             saturation_pass=validation['saturation_pass'],voltage_pass=validation['voltage_pass'],
                             body_junction_pass=validation['body_junction_pass'],completed=complete,
                             parameter_mapping_pass='pass',input_sha256=topology['input_sha256_by_sample'][sid],
                             diagnostics_retained=sid in diagnostic_ids))
        print(sid,validation['run_status'],'AC='+validation['ac_data_pass'],'OP='+validation['dc_operating_valid'],flush=True)
    staging=Path(tempfile.mkdtemp(prefix='publish_',dir=str(work)))
    for key,rows in tables.items():
        fields=SPEC['headers'][key].split(',')
        if key=='circuit_op':
            fields+=topology.get('circuit_op_extra_fields',[])
        write_csv(staging/(key+'.csv'),fields,rows)
    write_csv(staging/'response_metrics.csv',METRIC_FIELDS,metrics)
    write_csv(staging/'sampling_manifest.csv',list(manifest[0]),manifest)
    np.save(str(staging/'frequency.npy'),GRID,allow_pickle=False)
    array=np.asarray(responses,dtype=np.complex128).reshape(len(responses),1201)
    np.savez_compressed(str(staging/'ac_response.npz'),sample_ids=np.asarray(ac_ids,dtype='U15'),H_real=array.real,H_imag=array.imag)
    verify_published(staging,tables,metrics,manifest,topology,array)
    for file in staging.iterdir():
        sync_file(file)
    sync_dir(staging)
    # Copy diagnostics before publishing; never delete raw inputs if a copy or write fails.
    if diagnostic_ids:
        diag=batch/'diagnostics'; diag.mkdir()
        for sid in diagnostic_ids:
            shutil.copytree(str(work/sid),str(diag/sid))
            for dirpath,dirs,files in os.walk(str(diag/sid),topdown=False):
                for name in files:
                    sync_file(Path(dirpath)/name)
                sync_dir(Path(dirpath))
        sync_dir(diag)
    diagnostic_hashes={}
    for sid in diagnostic_ids:
        original=work/sid; copied=batch/'diagnostics'/sid
        originals=directory_hashes(original)
        copies=directory_hashes(copied)
        if originals!=copies:
            raise ValueError('Diagnostic copy mismatch: '+sid)
        diagnostic_hashes[sid]=copies
    save_json(work/'topology_final.json',topology)
    sync_file(work/'topology_final.json')
    os.replace(str(work/'topology_final.json'),str(batch/'topology.json'))
    staging.rename(batch/'data')
    verify_published(batch/'data',tables,metrics,manifest,topology,array)
    data_hashes={p.name:digest(p) for p in sorted((batch/'data').iterdir())}
    op=sum(r['parameter_valid']=='pass' and r['dc_operating_valid']=='pass' for r in tables['validation'])
    strict_op=sum(all(r[k]=='pass' for k in ('parameter_valid','dc_operating_valid','saturation_pass','voltage_pass','body_junction_pass')) for r in tables['validation'])
    summary=dict(topology='CTLE-RC',stage='stage4_test',sampling_source='global_lhs',random_seed=CFG['seed'],
                 include_in_formal_stage4=False,planned_count=len(PILOT),attempted_count=attempted_count,
                 spectre_completed_count=sim_completed_count,completed_count=completed_count,
                 ac_valid_count=len(ac_ids),provisional_op_pass_count=op,strict_provisional_op_pass_count=strict_op,
                 ac_and_provisional_op_pass_count=sum(r['ac_data_pass']=='pass' and r['dc_operating_valid']=='pass' and r['parameter_valid']=='pass' for r in tables['validation']),
                 failed_count=len(PILOT)-completed_count,ac_invalid_count=len(PILOT)-len(ac_ids),
                 op_not_pass_count=len(PILOT)-op,duplicate_count_after_quantization=PLAN['duplicate_count_after_quantization'],
                 diagnostics_sample_ids=diagnostic_ids,diagnostics_sha256=diagnostic_hashes,integrity_verified=True,data_sha256=data_hashes,
                 provisional_op_definition=CFG['provisional_op_definition'],
                 strict_provisional_op_definition='provisional OP plus saturation_pass, voltage_pass, body_junction_pass',
                 completed_definition='Spectre completed and AC/DC/OP extraction complete; physical OP noncompliance is not simulation failure',
                 cleanup_status='pending')
    save_json(work/'summary_pending.json',summary); sync_file(work/'summary_pending.json')
    os.replace(str(work/'summary_pending.json'),str(batch/'summary.json')); sync_dir(batch)
    for name in ('config.json','topology.json','sampling_plan.json','template.scs','mapping.il'):
        sync_file(batch/name)
    sync_dir(batch)
    if load_json(batch/'summary.json')!=summary:
        raise ValueError('Summary readback failed')
    # OCEAN may still hold PSF handles: do not remove any working files here.
    print(json.dumps(summary,indent=2,allow_nan=False),flush=True)
    print('Publication verified. After OCEAN exits, run: python3 script/ctle_rc_stage4_test.py cleanup',flush=True)
    return 0 if completed_count==len(PILOT) else 1


def directory_hashes(directory):
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError('Invalid directory: '+str(directory))
    result={}
    for path in directory.rglob('*'):
        if path.is_symlink():
            raise ValueError('Unexpected symlink: '+str(path))
        if path.is_file():
            result[str(path.relative_to(directory))]=digest(path)
    return result


def verify_cleanup_publication(batch, summary):
    """Check published files, IDs and diagnostics without accessing Spectre or PSF."""
    if batch.is_symlink() or batch.resolve()!=BATCH.absolute() or not batch.is_dir():
        raise ValueError('Invalid fixed CTLE-RC output directory')
    if (summary.get('topology'),summary.get('stage'),summary.get('include_in_formal_stage4'),summary.get('planned_count')) != ('CTLE-RC','stage4_test',False,10) or summary.get('integrity_verified') is not True:
        raise ValueError('No integrity-verified CTLE-RC test publication; work retained')
    for name in ('config.json','topology.json','sampling_plan.json','template.scs','mapping.il','summary.json'):
        path=batch/name
        if path.is_symlink() or not path.is_file():
            raise ValueError('Missing/unsafe publication file: '+name)
    topology=load_json(batch/'topology.json')
    for filename,key in (('config.json','config_sha256'),('template.scs','template_sha256'),('mapping.il','mapping_sha256'),('sampling_plan.json','sampling_plan_sha256')):
        if digest(batch/filename)!=topology[key]:
            raise ValueError('Persisted configuration changed: '+filename)
    plan=load_json(batch/'sampling_plan.json')
    ids=[p['sample_id'] for p in plan['samples']]
    if ids!=['ARC_TEST_%06d'%i for i in range(1,11)] or plan['count']!=10:
        raise ValueError('Invalid saved sample plan')
    data=batch/'data'
    expected={'frequency.npy','ac_response.npz','parameters.csv','circuit_op.csv','mos_op.csv','validation.csv','response_metrics.csv','sampling_manifest.csv'}
    hashes=summary.get('data_sha256',{})
    if data.is_symlink() or not data.is_dir() or set(hashes)!=expected or {p.name for p in data.iterdir()}!=expected:
        raise ValueError('Missing or unexpected published data files; work retained')
    for name in expected:
        path=data/name
        if path.is_symlink() or not path.is_file() or digest(path)!=hashes[name]:
            raise ValueError('Data SHA-256 mismatch: '+name+'; work retained')
    for name in ('parameters','circuit_op','validation','response_metrics','sampling_manifest'):
        if [row['sample_id'] for row in read_csv(data/(name+'.csv'))]!=ids:
            raise ValueError('Published ID mismatch: '+name)
    mos=read_csv(data/'mos_op.csv')
    if [(r['sample_id'],r['device_name']) for r in mos]!=[(sid,d['name']) for sid in ids for d in topology['devices']]:
        raise ValueError('Published MOS ID mismatch')
    validation=read_csv(data/'validation.csv')
    ac_ids=[r['sample_id'] for r in validation if r['ac_data_pass']=='pass']
    if len(ac_ids)!=summary['ac_valid_count'] or not np.array_equal(np.load(str(data/'frequency.npy'),allow_pickle=False),GRID):
        raise ValueError('Published AC count/frequency mismatch')
    with np.load(str(data/'ac_response.npz'),allow_pickle=False) as archive:
        if set(archive.files)!={'sample_ids','H_real','H_imag'} or archive['sample_ids'].tolist()!=ac_ids:
            raise ValueError('Published AC IDs mismatch')
        for name in ('H_real','H_imag'):
            if archive[name].shape!=(len(ac_ids),1201) or not np.isfinite(archive[name]).all():
                raise ValueError('Published AC array mismatch: '+name)
    diagnostic_ids=summary['diagnostics_sample_ids']
    if len(set(diagnostic_ids))!=len(diagnostic_ids) or not set(diagnostic_ids).issubset(ids):
        raise ValueError('Invalid diagnostic IDs')
    diag=batch/'diagnostics'
    work=batch/'_work_tmp'
    if work.is_symlink() or diag.is_symlink():
        raise ValueError('Unsafe working/diagnostic directory')
    recorded=summary.get('diagnostics_sha256')
    if recorded is not None and set(recorded)!=set(diagnostic_ids):
        raise ValueError('Diagnostic checksum IDs mismatch')
    for sid in diagnostic_ids:
        copies=directory_hashes(diag/sid)
        if recorded is not None:
            if copies!=recorded[sid]:
                raise ValueError('Diagnostic checksum mismatch: '+sid)
        else:
            # Legacy summaries lack diagnostic hashes. Only accept complete original
            # comparison; do not certify a potentially partial copy by guessing.
            original=work/sid
            if not original.is_dir() or directory_hashes(original)!=copies:
                raise ValueError('Legacy diagnostic copy cannot be fully verified: '+sid+'; work retained')
    return hashes


def remove_work_with_retry(work):
    retryable={errno.ENOTEMPTY,errno.EBUSY,errno.ENOENT,errno.EAGAIN,errno.ESTALE}
    for attempt in range(6):
        if work.is_symlink():
            raise ValueError('Refusing to remove symlink: '+str(work))
        if not work.exists():
            return
        try:
            shutil.rmtree(str(work))
            if not work.exists():
                return
            raise OSError(errno.ENOTEMPTY,'Directory still present',str(work))
        except OSError as exc:
            if not work.exists() and not work.is_symlink():
                return
            if exc.errno not in retryable or attempt==5:
                raise
            print('Cleanup retry %d/5: %s' % (attempt+1,exc),flush=True)
            time.sleep(min(.5*2**attempt,4.0))


def update_summary(batch,summary):
    # Atomic summary replacement only; research files are never rewritten.
    fd,name=tempfile.mkstemp(prefix='.summary_cleanup_',suffix='.tmp',dir=str(batch))
    os.close(fd)
    tmp=Path(name)
    try:
        save_json(tmp,summary); sync_file(tmp)
        os.replace(str(tmp),str(batch/'summary.json')); sync_dir(batch)
        if load_json(batch/'summary.json')!=summary:
            raise ValueError('Summary readback failed')
    finally:
        if tmp.exists():
            tmp.unlink()


def cleanup(batch):
    if not (batch/'summary.json').is_file():
        raise ValueError('No published summary; do not clean unfinished work')
    summary=load_json(batch/'summary.json')
    # Deliberately independent of the current config/seed and OCEAN environment.
    verify_cleanup_publication(batch,summary)
    work=batch/'_work_tmp'
    if 'diagnostics_sha256' not in summary:
        summary['diagnostics_sha256']={sid:directory_hashes(batch/'diagnostics'/sid) for sid in summary['diagnostics_sample_ids']}
        update_summary(batch,summary)
    try:
        remove_work_with_retry(work)
        verify_cleanup_publication(batch,summary)
        summary['cleanup_status']='complete'
        summary.pop('cleanup_error',None)
    except (OSError,ValueError,KeyError) as exc:
        summary['cleanup_status']='failed'
        summary['cleanup_error']=str(exc)
    update_summary(batch,summary)
    print(json.dumps(summary,indent=2,allow_nan=False),flush=True)
    return 0 if summary['cleanup_status']=='complete' else 1


def main():
    global PLAN,PILOT
    args=sys.argv[1:]
    if args==['cleanup']:
        return cleanup(BATCH)
    if args in (['plan'],['prepare']):
        PLAN=make_plan(); PILOT=PLAN['samples']
        if args==['plan']:
            print(json.dumps(PLAN,indent=2,allow_nan=False)); return 0
        print(prepare(),flush=True); return 0
    if args and args[0] in ('simulate','finish','record-extraction'):
        batch=Path(os.environ['CTLE_RC_STAGE4_TEST_BATCH']).resolve()
        if batch!=BATCH.resolve() or not batch.is_dir() or (batch/'data').exists() or (batch/'summary.json').exists():
            raise ValueError('Invalid or already published test batch')
        topology=load_json(batch/'topology.json')
        for filename,key in (('config.json','config_sha256'),('template.scs','template_sha256'),('mapping.il','mapping_sha256'),('sampling_plan.json','sampling_plan_sha256')):
            if digest(batch/filename)!=topology[key]:
                raise ValueError('Persisted configuration changed: '+filename)
        PLAN=load_json(batch/'sampling_plan.json'); PILOT=PLAN['samples']
        if PLAN!=json.loads(json.dumps(make_plan())) or topology['sampling_mode']!=MODE:
            raise ValueError('Saved plan differs from deterministic test plan')
        current=dict(CFG); persisted=load_json(batch/'config.json')
        current.pop('provenance',None); persisted.pop('provenance',None)
        if current!=persisted:
            raise ValueError('Fixed configuration changed')
        if args==['finish']:
            return finish(batch)
        if len(args)>=2:
            index=int(args[1])
            if not 1<=index<=len(PILOT):
                raise ValueError('Sample index out of range')
            if args[0]=='simulate' and len(args)==2:
                return simulate(batch,index)
            if args[0]=='record-extraction' and len(args)==3 and args[2] in ('returned','error','skipped'):
                return mark_extraction(batch,index,args[2])
    raise ValueError('Usage: ctle_rc_stage4_test.py plan|prepare|simulate N|record-extraction N STATUS|finish|cleanup')


if __name__=='__main__':
    try:
        sys.exit(main())
    except (ValueError,OSError,KeyError) as error:
        sys.exit('CTLE-RC Stage 4 Test: '+str(error))
