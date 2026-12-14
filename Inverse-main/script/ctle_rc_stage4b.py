"""CTLE-RC Stage 4B: locked 4000 samples; v0.3 DC/AC pipeline."""
import csv
import io
import fcntl
import uuid
import traceback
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
SPEC = json.loads((ROOT / "ctle_rc_stage4b_v01.json").read_text(encoding="utf-8"))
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



def parameter_key(point, fields):
    # Conservative numeric equality across decimal/float serialization. Comparison only.
    values=[float(point[k]) for k in fields]
    if not all(math.isfinite(v) and v>0 for v in values):
        raise ValueError('Invalid historical or planned parameter vector')
    return tuple(format(v,'.15g') for v in values)


def load_history(fields):
    # Read exact source bytes once, so the hash and parsed rows describe the same snapshot.
    # Historical CSVs may legitimately have CRLF; only new outputs require LF.
    seen=set(); records=[]
    for source in CFG['history_sources']:
        path=ROOT.parent/source['path']
        if not path.is_file():
            raise ValueError('Required historical parameters missing: '+str(path)+'; restore from repository before planning')
        raw=path.read_bytes(); reader=csv.DictReader(io.StringIO(raw.decode('utf-8-sig'),newline=''))
        if reader.fieldnames!=['sample_id']+fields:
            raise ValueError('Historical parameter header/units mismatch: '+str(path))
        rows=list(reader); ids=[r['sample_id'] for r in rows]
        expected_ids=[source['prefix']+'%06d'%i for i in range(1,source['count']+1)]
        if len(rows)!=source['count'] or len(set(ids))!=len(ids) or (source['stage']=='stage4a' and set(ids)!=set(expected_ids)) or any(not re.fullmatch(re.escape(source['prefix'])+r'\d{6}',sid) for sid in ids):
            raise ValueError('Historical sample count or ID mismatch: '+str(path))
        keys={parameter_key(r,fields) for r in rows}; seen.update(keys)
        records.append(dict(path=source['path'],stage=source['stage'],rows=len(rows),unique_parameter_keys=len(keys),sha256=hashlib.sha256(raw).hexdigest()))
    return seen,dict(sources=records,rows=sum(r['rows'] for r in records),unique_parameter_keys=len(seen),comparison=CFG['duplicate_key_policy'])


def make_plan():
    fields=[p['field'] for p in SPEC['topology']['parameters']]
    fixed=dict(seed=4203,sample_count=4000,batch_size=500,batch_count=8,batch_assignment_seed=420300,
               number_of_fingers=8,multiplicity=1,vdd_v=.9,vin_cm_v=.5,vac_per_side_v=.5,
               phase_plus_deg=0,phase_minus_deg=180,cl_per_output_f=40e-15,
               temperature_c=27,tnom_c=27,f_start_hz=1e5,f_stop_hz=1e11,points_per_decade=200,
               expected_points=1201,corner='TT',model_section='top_tt',mos_cell='nmos_rf_ulvt_nw',
               pdk_library='tsmcN28',ac_sweep='log',reltol=1e-3,vabstol_v=1e-6,iabstol_a=1e-12,
               timeout_s=120,include_in_formal_stage4=True)
    if any(CFG[k]!=v for k,v in fixed.items()): raise ValueError('Fixed configuration changed')
    expected=[('global_lhs', 2100), ('moderate_peaking', 700), ('high_frequency', 300), ('dual_objective', 300), ('high_peaking', 400), ('low_rlf', 80), ('low_clf', 60), ('high_clf', 60)]
    if [(g['name'],g['count']) for g in SPEC['groups']]!=expected: raise ValueError('Group counts/order changed')
    historical,history_report=load_history(fields)
    seen=set(); batch_rows=[[] for _ in BATCH_NUMBERS]; details={}; global_bounds=original_bounds()
    rejected_history=0; rejected_internal=0
    expected_allocations=[[263, 263, 263, 263, 262, 262, 262, 262], [87, 87, 87, 87, 88, 88, 88, 88], [38, 38, 38, 38, 37, 37, 37, 37], [37, 37, 37, 37, 38, 38, 38, 38], [50, 50, 50, 50, 50, 50, 50, 50], [10, 10, 10, 10, 10, 10, 10, 10], [8, 8, 8, 8, 7, 7, 7, 7], [7, 7, 7, 7, 8, 8, 8, 8]]
    if [g['batch_counts'] for g in SPEC['groups']]!=expected_allocations: raise ValueError('Batch allocations changed')
    split_rng=np.random.RandomState(CFG['batch_assignment_seed'])
    for ordinal,group in enumerate(SPEC['groups'],1):
        n=group['count']; name=group['name']; seed=100*CFG['seed']+ordinal
        bounds=group['bounds_si']; rng=np.random.RandomState(seed)
        if set(bounds)!=set(fields): raise ValueError('Invalid group fields')
        for field,(lo,hi) in bounds.items():
            a,b=global_bounds[field]
            if name=='low_rlf' and field=='rlf_ohm': a=125
            if name=='high_clf' and field=='clf_f': b=120e-15
            if not (lo>=a or same(lo,a)) or not (hi<=b or same(hi,b)) or lo>=hi: raise ValueError('Unauthorized group boundary')
        strata=np.column_stack([rng.permutation(n) for _ in fields]); rows=[]
        for i in range(n):
            for attempt in range(128):
                u=(strata[i]+rng.random_sample(len(fields)))/float(n); values={}
                for j,p in enumerate(SPEC['topology']['parameters']):
                    k=p['field']; lo,hi=bounds[k]
                    if j<2:
                        step=p['step']; origin=p['min']; v=lo+float(u[j])*(hi-lo)
                        v=origin+round((v-origin)/step)*step
                    else: v=math.exp(math.log(lo)+float(u[j])*(math.log(hi)-math.log(lo)))
                    values[k]=float(min(hi,max(lo,v)))
                check_point(values,bounds)
                key=parameter_key(values,fields)
                if key in historical:
                    rejected_history+=1; continue
                if key in seen:
                    rejected_internal+=1; continue
                seen.add(key); break
            else: raise ValueError('Duplicate LHS vector; plan refused')
            outside=[k for k in fields if (values[k]<global_bounds[k][0] and not same(values[k],global_bounds[k][0])) or (values[k]>global_bounds[k][1] and not same(values[k],global_bounds[k][1]))]
            rows.append((values,dict(sampling_group=name,group_seed=seed,group_row=i+1,lhs_strata=strata[i].tolist(),outside_global_bounds=';'.join(outside),exploratory_group=name in ('low_rlf','high_clf'))))
        perm=split_rng.permutation(n).tolist()
        details[name]=dict(count=n,group_seed=seed,bounds_si=bounds,batch_counts=group['batch_counts'],batch_assignment_permutation=perm,strata=strata.tolist())
        offset=0
        for b,quota in enumerate(group['batch_counts']):
            batch_rows[b].extend(rows[i] for i in perm[offset:offset+quota]); offset+=quota
        if offset!=n: raise ValueError('Group allocation mismatch')
    points=[]; manifest=[]
    for b,rows in enumerate(batch_rows,1):
        if len(rows)!=500: raise ValueError('Batch count mismatch')
        for values,extra in rows:
            sid='ARC_4B_%06d'%(len(points)+1); points.append(dict(values,sample_id=sid))
            manifest.append(dict(sample_id=sid,topology='CTLE-RC',stage='stage4b',batch_id='batch_%03d'%b,random_seed=CFG['seed'],batch_assignment_seed=CFG['batch_assignment_seed'],sampling_method='lhs',sampling_config_version='v01',include_in_formal_stage4=True,**extra,**values))
    return dict(mode='stage4b_group_lhs_v01',count=4000,field_order=fields,seed=CFG['seed'],batch_assignment_seed=CFG['batch_assignment_seed'],bounds_si=global_bounds,groups=details,include_in_formal_stage4=True,duplicate_count_after_quantization=4000-len(seen),history_check=history_report,history_duplicates_rejected=rejected_history,internal_duplicates_rejected=rejected_internal,duplicate_count_against_history=0,samples=points,manifest=manifest)

PLAN = None
PILOT = None
ADE_NETLIST = Path("/home/minlei/simulation/4-ctle-add-RC/spectre/schematic/netlist/netlist")
BATCH = ROOT.parent / 'dataset' / 'setup' / 'stage4' / 'CTLE-RC' / 'stage4b'
MODE = 'stage4b_group_lhs_v01'
BATCH_NUMBERS = tuple(range(1,9))
TOTAL = 4000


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


def initialize():
    if BATCH.exists() or BATCH.is_symlink():
        raise ValueError("Output exists; archive it manually before a fresh run: " + str(BATCH))
    for tool in ("spectre", "ocean"):
        if not shutil.which(tool):
            raise ValueError("Cadence executable unavailable: " + tool)
    source = select_netlist()
    topology = load_json(ROOT / "ctle_rc_stage4b_v01.json")["topology"]
    lines, parameter_names, includes = prepare_netlist(source, topology)
    rendered = [render(lines, parameter_names, candidate(index), topology)
                for index in range(1, len(PILOT)+1)]
    BATCH.parent.mkdir(parents=True, exist_ok=True)
    batch = Path(tempfile.mkdtemp(prefix=".stage4b_init_",dir=str(BATCH.parent)))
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
                             stderr=subprocess.STDOUT, universal_newlines=True, env=cadence_env(), timeout=CFG["timeout_s"])
    config = load_json(ROOT / "ctle_rc_stage4b_v01.json")["config"]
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
        ("ctleSweepCount=%d\nctleSweepMode=\"stage4b_group_lhs_v01\"\nctleNodes=" % len(PILOT)) + skill_pairs(mapping["nodes"]) + "\n"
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
        sync_file(directory/"input.scs"); sync_file(directory/"parameters.json"); sync_dir(directory)
    save_json(batch / "topology.json", topology)
    (batch / "_checkpoints").mkdir()
    for path in batch.iterdir():
        if path.is_file(): sync_file(path)
    sync_dir(work); sync_dir(batch)
    if BATCH.exists(): raise ValueError("Output already exists")
    batch.rename(BATCH); sync_dir(BATCH.parent)
    return BATCH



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



def write_csv(path,fields,rows):
    with path.open('x',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,lineterminator='\n')
        writer.writeheader()
        for row in rows:
            if any(isinstance(v,float) and not math.isfinite(v) for v in row.values()):
                raise ValueError('Nonfinite CSV value: '+str(path))
            if any(isinstance(v,str) and '\r' in v for v in row.values()): raise ValueError('CR character in CSV field: '+str(path))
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



# Stage 4B orchestration: no change to circuit rendering, OCEAN extraction, or AC/OP tolerances.
META=('config.json','topology.json','sampling_plan.json','template.scs','mapping.il')
DATA=('frequency.npy','ac_response.npz','parameters.csv','circuit_op.csv','mos_op.csv','validation.csv','response_metrics.csv','sampling_manifest.csv')
NUMERIC=('parameter_valid','dc_success','op_data_pass','saturation_pass','voltage_pass','bias_pass','node_pass','symmetry_pass','power_pass','body_junction_pass')
METRIC_FIELDS='sample_id,ac_data_pass,lf_gain_db,peak_gain_db,peaking_db,peak_frequency_hz,peak_location,post_peak_3db_frequency_hz,post_peak_3db_status,gain_10ghz_db,gain_25ghz_db,gain_40ghz_db,gain_50ghz_db'.split(',')
MANIFEST_FIELDS='sample_id,topology,stage,batch_id,sampling_group,random_seed,group_seed,sampling_method,sampling_config_version,include_in_formal_stage4,run_status,spectre_status,ac_data_pass,op_data_pass,numeric_op_pass,diagnostics_retained,diagnostics_path,batch_assignment_seed,group_row,lhs_strata,outside_global_bounds,exploratory_group'.split(',')+[p['field'] for p in SPEC['topology']['parameters']]+['extraction_status','completed','parameter_mapping_pass','input_sha256','dc_operating_valid','region_pass','saturation_pass','voltage_pass','body_junction_pass']
FATAL=r'(?m)^(?:PSF_OPEN_ERROR|RESULT_ENUM_ERROR|DC_RESULT_MISSING|OP_RESULT_MISSING|AC_RESULT_MISSING|DC_EXTRACT_ERROR|OP_EXTRACT_ERROR|AC_EXTRACT_ERROR|OP_PATH_MISSING|BIAS_NONNUMERIC|BIAS_READ_ERROR|BIAS_SOURCE_MISSING)\b'
REVIEW=FATAL.replace('BIAS_NONNUMERIC','OP_READ_ERROR|OP_NONNUMERIC|BIAS_NONNUMERIC')

def atomic_json(path,value):
    tmp=path.with_name('.'+path.name+'.'+uuid.uuid4().hex+'.tmp')
    save_json(tmp,value); sync_file(tmp); os.replace(str(tmp),str(path)); sync_dir(path.parent)

def hashes(directory,names):
    result={}
    for name in names:
        p=directory/name
        if p.is_symlink() or not p.is_file(): raise ValueError('Missing/unsafe file: '+str(p))
        result[name]=digest(p)
    return result

def verify_locked_plan(plan):
    fields=[p['field'] for p in SPEC['topology']['parameters']]
    if plan.get('mode')!=MODE or plan.get('count')!=TOTAL or plan.get('field_order')!=fields or len(plan['samples'])!=TOTAL or len(plan['manifest'])!=TOTAL or plan.get('duplicate_count_after_quantization')!=0 or plan.get('duplicate_count_against_history')!=0 or plan.get('seed')!=CFG['seed'] or plan.get('batch_assignment_seed')!=CFG['batch_assignment_seed']:
        raise ValueError('Invalid locked plan identity')
    sources=plan['history_check']['sources']
    if [(x['path'],x['rows']) for x in sources]!=[(x['path'],x['count']) for x in CFG['history_sources']]: raise ValueError('Locked history coverage mismatch')
    groups={g['name']:g for g in SPEC['groups']}; seen=set(); group_rows={k:set() for k in groups}; counts_by_batch={}
    for i,(point,m) in enumerate(zip(plan['samples'],plan['manifest']),1):
        name=m['sampling_group']; group=groups[name]; b=(i-1)//500+1; sid='ARC_4B_%06d'%i
        if point['sample_id']!=sid or m['sample_id']!=sid or m['batch_id']!=batch_name(b) or m['stage']!='stage4b' or m['topology']!='CTLE-RC' or m['include_in_formal_stage4'] is not True or m['random_seed']!=CFG['seed'] or m['group_seed']!=100*CFG['seed']+list(groups).index(name)+1 or m['batch_assignment_seed']!=CFG['batch_assignment_seed']:
            raise ValueError('Locked sample identity mismatch '+sid)
        check_point(point,group['bounds_si'])
        if any(point[k]!=m[k] for k in fields): raise ValueError('Locked manifest parameter mismatch '+sid)
        key=parameter_key(point,fields)
        if key in seen or m['group_row'] in group_rows[name]: raise ValueError('Duplicate locked sample')
        seen.add(key); group_rows[name].add(m['group_row']); counts_by_batch[b,name]=counts_by_batch.get((b,name),0)+1
    for name,group in groups.items():
        if group_rows[name]!=set(range(1,group['count']+1)) or [counts_by_batch.get((b,name),0) for b in BATCH_NUMBERS]!=group['batch_counts']:
            raise ValueError('Locked group allocation mismatch '+name)


def checked_root(regenerate=True):
    global PLAN,PILOT
    if BATCH.is_symlink() or not BATCH.is_dir(): raise ValueError('No safe stage4b root')
    topology=load_json(BATCH/'topology.json'); PLAN=load_json(BATCH/'sampling_plan.json'); PILOT=PLAN['samples']
    for filename,key in (('config.json','config_sha256'),('template.scs','template_sha256'),('mapping.il','mapping_sha256'),('sampling_plan.json','sampling_plan_sha256')):
        if digest(BATCH/filename)!=topology[key]: raise ValueError('Frozen metadata changed: '+filename)
    if topology['sampling_mode']!=MODE: raise ValueError('Plan differs from locked plan')
    if regenerate: verify_locked_plan(PLAN)
    current=dict(CFG); saved=load_json(BATCH/'config.json'); current.pop('provenance',None); saved.pop('provenance',None)
    if current!=saved: raise ValueError('Frozen configuration changed')
    return topology

def batch_indices(b):
    if b not in BATCH_NUMBERS: raise ValueError('Batch must be 1 through 8')
    return range((b-1)*500+1,b*500+1)

def batch_name(b): return 'batch_%03d'%b

def checkpoint(b): return BATCH/'_checkpoints'/batch_name(b)

def sample_dir(index): return BATCH/'_work_tmp'/candidate(index)['sample_id']

def proc_identity(pid):
    try:
        raw=Path('/proc/%d/stat'%pid).read_text(); parts=raw[raw.rfind(')')+2:].split()
        if parts[0]=='Z': return None
        return str(pid)+':'+parts[19]
    except (OSError,IndexError): return None

def active_marker(path):
    if not path.exists(): return False
    info=load_json(path)
    return bool(info.get('identity') and proc_identity(info['pid'])==info['identity'])

def mark_process(path,pid): atomic_json(path,{'pid':pid,'identity':proc_identity(pid)})

def assert_quiescent():
    if active_marker(BATCH/'_work_tmp'/'ocean_process.json'): raise ValueError('Previous OCEAN still active; wait for it to exit')
    for name in ('helper_process.json','spectre_process.json'):
        for p in (BATCH/'_work_tmp').glob('*/'+name):
            if active_marker(p): raise ValueError('Previous process still active: '+str(p))

def prepare_batch(b):
    if (BATCH/'data').exists() or checkpoint(b).exists(): raise ValueError('Batch already committed; no simulation allowed')
    if b>1:
        if verify_checkpoint(b-1)['cleanup_status']!='complete': raise ValueError('Previous batch cleanup not complete')
    for item in load_json(BATCH/'config.json')['provenance']['resolved_model_files']:
        if digest(Path(item['path']))!=item['sha256']: raise ValueError('Model include changed: '+item['path'])
    for i in batch_indices(b):
        verify_sample(BATCH,i)
    print(str(BATCH),flush=True)

def finish_execution(directory,status,seconds,code):
    atomic_json(directory/'execution.json',dict(status=status,seconds=seconds,returncode=code))

def recover_execution(directory):
    if (directory/'execution.json').exists(): return
    if active_marker(directory/'helper_process.json') or active_marker(directory/'spectre_process.json'):
        raise ValueError('Active sample process: '+str(directory))
    if not ((directory/'console.log').exists() or (directory/'spectre_process.json').exists() or (directory/'psf').exists() or (directory/'simulation_started.json').exists()): return
    log=(directory/'spectre.log').read_text(errors='replace') if (directory/'spectre.log').exists() else ''
    # Only a documented successful terminal log plus PSF certifies recovered success.
    ok=bool(re.search(r'spectre\s+completes\s+with\s+0\s+errors\b',log,re.I)) and (directory/'psf').is_dir()
    finish_execution(directory,'completed' if ok else 'interrupted',None,0 if ok else None)
    print('Recovered execution state: '+str(directory),flush=True)

def simulate(batch,index):
    directory=sample_dir(index); verify_sample(batch,index)
    recover_execution(directory)
    if (directory/'execution.json').exists(): return
    mark_process(directory/'helper_process.json',os.getpid())
    began=time.monotonic()
    atomic_json(directory/'simulation_started.json',{'started_unix_s':time.time()})
    with (directory/'console.log').open('x',encoding='utf-8') as log:
        try:
            process=subprocess.Popen(['spectre','input.scs','-format','psfbin','-raw','psf','+log','spectre.log'],cwd=directory,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=cadence_env())
        except OSError as exc:
            log.write(str(exc)+'\n'); finish_execution(directory,'sim_error',time.monotonic()-began,None); return
        mark_process(directory/'spectre_process.json',process.pid)
        try:
            code=process.wait(timeout=CFG['timeout_s']); status='completed' if code==0 else 'sim_error'
        except subprocess.TimeoutExpired:
            try: os.killpg(process.pid,signal.SIGKILL)
            except ProcessLookupError: pass
            code,status=process.wait(),'timeout'
        finish_execution(directory,status,time.monotonic()-began,code)

def mark_extraction(batch,index,status):
    directory=sample_dir(index); path=directory/'extraction_status.json'
    if path.exists(): raise ValueError('Extraction status already recorded')
    if status not in ('returned','error','skipped'): raise ValueError('Invalid extraction state')
    for name in ('ac.tsv','dc.tsv','extraction.log'):
        if (directory/name).is_file(): sync_file(directory/name)
    atomic_json(path,{'status':status,'file_hashes':hashes(directory,[name for name in ('ac.tsv','dc.tsv','extraction.log') if (directory/name).is_file()])})

def verify_extraction(directory):
    state=load_json(directory/'extraction_status.json'); actual=hashes(directory,[name for name in ('ac.tsv','dc.tsv','extraction.log') if (directory/name).is_file()])
    if actual!=state['file_hashes']: raise ValueError('Extracted files changed: '+str(directory))
    return state['status']

def next_sample(index):
    directory=sample_dir(index); verify_sample(BATCH,index)
    if (directory/'extraction_status.json').exists():
        verify_extraction(directory); return 2  # already extracted, do not simulate
    simulate(BATCH,index)
    if not (directory/'psf').is_dir():
        mark_extraction(BATCH,index,'skipped'); return 2
    # Interrupted extraction may leave partial TSV/log. Preserve them before repeating extraction, never Spectre.
    old=[directory/name for name in ('ac.tsv','dc.tsv','extraction.log') if (directory/name).exists()]
    if old:
        saved=directory/('interrupted_extraction_'+uuid.uuid4().hex); saved.mkdir()
        for path in old: path.rename(saved/path.name)
    return 0

def apply_numeric(validation):
    model='MODEL_RANGE' in validation.get('failure_reason','')
    numeric=validation['run_status']=='completed' and all(validation[k]=='pass' for k in NUMERIC) and validation['region_pass'] in ('pass','unknown') and not model
    validation['numeric_op_pass']='pass' if numeric else 'fail'
    states=[validation[k] for k in NUMERIC]+[validation['region_pass']]
    validation['dc_operating_valid']='fail' if model or 'fail' in states else 'unknown' if any(x!='pass' for x in states) else 'pass'
    return validation

def db(value): return float(20*math.log10(value)) if value>0 else None

def gain_at(mag,f):
    j=int(np.searchsorted(GRID,f))
    if j==0 or j==len(GRID) or GRID[j]==f: return db(mag[min(j,len(GRID)-1)])
    i=j-1; a,b=db(mag[i]),db(mag[j])
    if a is None or b is None: return None
    return a+(b-a)*math.log(f/GRID[i])/math.log(GRID[j]/GRID[i])

def response_metrics(sid,response):
    row=dict.fromkeys(METRIC_FIELDS); row.update(sample_id=sid,ac_data_pass='fail' if response is None else 'pass')
    if response is None:
        row.update(peak_location='invalid_ac',post_peak_3db_status='invalid_ac'); return row
    mag=np.abs(response)
    if not np.isfinite(mag).all(): raise ValueError('Magnitude overflow; raw H preserved in work')
    k=int(np.argmax(mag)); lf,peak=db(mag[0]),db(mag[k]); row['lf_gain_db']=lf
    if peak is None:
        row.update(peak_location='undefined_zero_response',post_peak_3db_status='undefined_zero_response'); return row
    loc='lower_boundary' if k==0 else 'upper_boundary' if k==len(GRID)-1 else 'interior'
    row.update(peak_gain_db=peak,peaking_db=None if lf is None else peak-lf,peak_frequency_hz=float(GRID[k]),peak_location=loc)
    for f in (10,25,40,50): row['gain_%dghz_db'%f]=gain_at(mag,f*1e9)
    if k==len(GRID)-1: row['post_peak_3db_status']='peak_at_upper_boundary'; return row
    row['post_peak_3db_status']='not_reached_by_100ghz'; target=mag[k]*10**(-3/20)
    for j in range(k+1,len(GRID)):
        if mag[j]<=target:
            i=j-1; a,b=db(mag[i]),db(mag[j])
            if a is None or b is None: row['post_peak_3db_status']='crossing_bracket_zero_magnitude'; break
            frac=(peak-3-a)/(b-a)
            row.update(post_peak_3db_frequency_hz=float(GRID[i]*math.exp(frac*math.log(GRID[j]/GRID[i]))),post_peak_3db_status='crossed'); break
    return row

def diagnostic_copy(directory,sid):
    parent=BATCH/'diagnostics'; parent.mkdir(exist_ok=True)
    if parent.is_symlink(): raise ValueError('Unsafe diagnostics')
    dst=parent/sid; original=directory_hashes(directory)
    if dst.exists():
        if directory_hashes(dst)!=original: raise ValueError('Existing diagnostic differs: '+sid)
    else:
        tmp=BATCH/'_checkpoints'/('.diagnostic_'+sid+'_'+uuid.uuid4().hex)
        shutil.copytree(str(directory),str(tmp))
        if directory_hashes(tmp)!=original: raise ValueError('Diagnostic copy mismatch: '+sid)
        for root,dirs,files in os.walk(str(tmp),topdown=False):
            for f in files: sync_file(Path(root)/f)
            sync_dir(Path(root))
        tmp.rename(dst); sync_dir(parent)
    return original

def headers(topology):
    h={k:v.split(',') for k,v in SPEC['headers'].items()}; h['circuit_op']+=topology.get('circuit_op_extra_fields',[])
    h.update(response_metrics=METRIC_FIELDS,sampling_manifest=MANIFEST_FIELDS); return h

def serialize(row): return {k:('' if v is None else str(v)) for k,v in row.items()}

def write_dataset(data,tables,ac_ids,array,topology):
    data.mkdir(); h=headers(topology)
    for name,rows in tables.items(): write_csv(data/(name+'.csv'),h[name],rows)
    np.save(str(data/'frequency.npy'),GRID,allow_pickle=False)
    np.savez_compressed(str(data/'ac_response.npz'),sample_ids=np.asarray(ac_ids,dtype=str),H_real=np.asarray(array.real,dtype=np.float64),H_imag=np.asarray(array.imag,dtype=np.float64))
    for file in data.iterdir(): sync_file(file)
    sync_dir(data)
    for name,rows in tables.items():
        expected=[{k:serialize(r).get(k,'') for k in h[name]} for r in rows]
        if read_csv(data/(name+'.csv'))!=expected: raise ValueError('CSV readback mismatch: '+name)
    with np.load(str(data/'ac_response.npz'),allow_pickle=False) as z:
        if not np.array_equal(z['H_real'],array.real) or not np.array_equal(z['H_imag'],array.imag): raise ValueError('NPZ readback mismatch')

def counts(manifest):
    n=len(manifest); ac=sum(r['ac_data_pass']=='pass' for r in manifest); op=sum(r['numeric_op_pass']=='pass' for r in manifest); done=sum(r['completed']=='true' for r in manifest)
    return dict(planned_count=n,attempted_count=sum(r['spectre_status']!='not_recorded' for r in manifest),spectre_completed_count=sum(r['spectre_status']=='completed' for r in manifest),completed_count=done,ac_valid_count=ac,ac_invalid_count=n-ac,op_data_complete_count=sum(r['op_data_pass']=='pass' for r in manifest),numeric_op_pass_count=op,numeric_op_not_pass_count=n-op,ac_and_numeric_op_pass_count=sum(r['ac_data_pass']=='pass' and r['numeric_op_pass']=='pass' for r in manifest),failed_count=n-done)

def group_counts(manifest):
    return {g['name']:counts([r for r in manifest if r['sampling_group']==g['name']]) for g in SPEC['groups']}

def verify_dataset(data,summary,indices,topology):
    if data.is_symlink() or set(p.name for p in data.iterdir())!=set(DATA) or hashes(data,DATA)!=summary['data_sha256']: raise ValueError('Data files/hash mismatch: '+str(data))
    if hashes(BATCH,META)!=summary['metadata_sha256']: raise ValueError('Metadata hash mismatch')
    h=headers(topology); tables={k:read_csv(data/(k+'.csv')) for k in h}
    for k in h:
        if b'\r' in (data/(k+'.csv')).read_bytes(): raise ValueError('Non-LF CSV bytes: '+k)
        with (data/(k+'.csv')).open(newline='',encoding='utf-8') as f:
            if next(csv.reader(f))!=h[k]: raise ValueError('CSV header mismatch '+k)
    ids=[candidate(i)['sample_id'] for i in indices]
    for k,rows in tables.items():
        if k=='mos_op':
            if [(r['sample_id'],r['device_name']) for r in rows]!=[(sid,d['name']) for sid in ids for d in topology['devices']]: raise ValueError('MOS ID mismatch')
        elif [r['sample_id'] for r in rows]!=ids: raise ValueError('CSV IDs mismatch '+k)
    for i,pr,v,m,metric in zip(indices,tables['parameters'],tables['validation'],tables['sampling_manifest'],tables['response_metrics']):
        point=candidate(i); plan=PLAN['manifest'][i-1]
        for key in PLAN['field_order']:
            if float(pr[key])!=point[key] or float(m[key])!=point[key]: raise ValueError('Parameter mismatch '+key)
        for key,val in plan.items():
            if key in PLAN['field_order']: continue
            expected=json.dumps(val,separators=(',',':')) if key=='lhs_strata' or isinstance(val,bool) else str(val)
            if m[key]!=expected: raise ValueError('Manifest/plan mismatch '+key)
        if m['input_sha256']!=topology['input_sha256_by_sample'][point['sample_id']] or m['parameter_mapping_pass']!='pass': raise ValueError('Input mapping mismatch')
        expected=apply_numeric(dict(v))
        if v['numeric_op_pass']!=expected['numeric_op_pass'] or v['dc_operating_valid']!=expected['dc_operating_valid']: raise ValueError('OP definition mismatch')
        for key in ('run_status','ac_data_pass','op_data_pass','numeric_op_pass','dc_operating_valid','region_pass'):
            if m[key]!=v[key]: raise ValueError('Manifest/validation mismatch '+key)
        if metric['ac_data_pass']!=v['ac_data_pass']: raise ValueError('Metrics status mismatch')
    manifest=tables['sampling_manifest']; ac_ids=[r['sample_id'] for r in tables['validation'] if r['ac_data_pass']=='pass']
    frequency=np.load(str(data/'frequency.npy'),allow_pickle=False)
    if frequency.dtype!=np.float64 or frequency.shape!=(1201,) or not np.array_equal(frequency,GRID): raise ValueError('Frequency mismatch')
    with np.load(str(data/'ac_response.npz'),allow_pickle=False) as z:
        if set(z.files)!={'sample_ids','H_real','H_imag'} or z['sample_ids'].tolist()!=ac_ids: raise ValueError('NPZ IDs mismatch')
        for name in ('H_real','H_imag'):
            if z[name].dtype!=np.float64 or z[name].shape!=(len(ac_ids),1201) or not np.isfinite(z[name]).all(): raise ValueError('NPZ data mismatch '+name)
        # Recompute metrics from persisted complex response, including zero/invalid cases.
        lookup={sid:j for j,sid in enumerate(ac_ids)}; real=z['H_real']; imag=z['H_imag']
        for row in tables['response_metrics']:
            sid=row['sample_id']; j=lookup.get(sid); H=None if j is None else real[j]+1j*imag[j]
            expected=serialize(response_metrics(sid,H))
            for k,value in expected.items():
                if row[k]==value: continue
                try:
                    if math.isclose(float(row[k]),float(value),rel_tol=1e-12,abs_tol=1e-12): continue
                except ValueError: pass
                raise ValueError('Response metrics mismatch: '+sid+' '+k)
    if any(summary.get(k)!=v for k,v in counts(manifest).items()) or summary['sampling_group_counts']!=group_counts(manifest): raise ValueError('Summary counts mismatch')
    if summary.get('integrity_verified') is not True or summary.get('frequency_points')!=1201 or summary.get('duplicate_count_after_quantization')!=0 or summary.get('include_in_formal_stage4') is not True or summary.get('stage')!='stage4b' or summary.get('topology')!='CTLE-RC': raise ValueError('Summary identity mismatch')
    for key in ('history_check','duplicate_count_against_history','history_duplicates_rejected','internal_duplicates_rejected'):
        if summary.get(key)!=PLAN[key]: raise ValueError('History audit summary mismatch: '+key)
    # OP hierarchy must be consistent wherever an actual path was extracted.
    for device in topology['devices']:
        paths={r['op_path'] for r in tables['mos_op'] if r['device_name']==device['name'] and r['op_path']}
        if len(paths)>1: raise ValueError('Inconsistent OP hierarchy: '+device['name'])
    diag_ids=[r['sample_id'] for r in manifest if r['diagnostics_retained']=='true']
    if set(diag_ids)!=set(summary['diagnostics_sha256']): raise ValueError('Diagnostics manifest mismatch')
    for r in manifest:
        expected_path='diagnostics/'+r['sample_id'] if r['sample_id'] in diag_ids else ''
        if r['diagnostics_path']!=expected_path: raise ValueError('Diagnostic path mismatch')
    for sid,expected in summary['diagnostics_sha256'].items():
        if directory_hashes(BATCH/'diagnostics'/sid)!=expected: raise ValueError('Diagnostic data changed '+sid)
    return tables

def make_summary(data,manifest,diagnostics,extra=None):
    summary=dict(topology='CTLE-RC',stage='stage4b',schema_version='stage4b_v01',include_in_formal_stage4=True,duplicate_count_after_quantization=PLAN['duplicate_count_after_quantization'],frequency_points=1201,integrity_verified=True,cleanup_status='pending',data_sha256=hashes(data,DATA),metadata_sha256=hashes(BATCH,META),diagnostics_sha256=diagnostics,sampling_group_counts=group_counts(manifest),numeric_op_definition=CFG['numeric_op_definition'],history_check=PLAN['history_check'],duplicate_count_against_history=PLAN['duplicate_count_against_history'],history_duplicates_rejected=PLAN['history_duplicates_rejected'],internal_duplicates_rejected=PLAN['internal_duplicates_rejected'],**counts(manifest))
    if extra: summary.update(extra)
    return summary

def finish_batch(b,topology):
    cp=checkpoint(b)
    if cp.exists(): verify_checkpoint(b,topology); return
    if (BATCH/'data').exists(): raise ValueError('Final data already published')
    h=headers(topology); tables={k:[] for k in h}; ac_ids=[]; responses=[]; diagnostic_hashes={}
    for i in batch_indices(b):
        directory=sample_dir(i); verify_sample(BATCH,i,topology)
        if not (directory/'execution.json').is_file() or not (directory/'extraction_status.json').is_file(): raise ValueError('Sample not terminal: '+str(directory))
        execution=load_json(directory/'execution.json'); extraction=verify_extraction(directory)
        point,mos,circuit,v,response=collect(directory,topology); sid=point['sample_id']
        elog=(directory/'extraction.log').read_text(errors='replace') if (directory/'extraction.log').exists() else ''
        extraction_ok=extraction=='returned' and (directory/'extraction.log').is_file() and not re.search(FATAL,elog) and v['dc_success']=='pass' and v['ac_success']=='pass' and v['op_data_pass']=='pass' and response is not None
        complete=execution['status']=='completed' and v['run_status']=='completed' and extraction_ok
        if v['run_status']=='completed' and not complete: v['run_status']='partial'
        apply_numeric(v)
        retain=not complete or bool(re.search(REVIEW,elog)) or 'MODEL_RANGE' in v['failure_reason'].split(';') or any(directory.glob('interrupted_extraction_*'))
        if retain: diagnostic_hashes[sid]=diagnostic_copy(directory,sid)
        if response is not None: ac_ids.append(sid); responses.append(response)
        m=dict(PLAN['manifest'][i-1]); m['lhs_strata']=json.dumps(m['lhs_strata'],separators=(',',':'))
        for key in ('include_in_formal_stage4','exploratory_group'): m[key]=str(m[key]).lower()
        m.update(run_status=v['run_status'],spectre_status=execution['status'],ac_data_pass=v['ac_data_pass'],op_data_pass=v['op_data_pass'],numeric_op_pass=v['numeric_op_pass'],diagnostics_retained=str(bool(retain)).lower(),diagnostics_path='diagnostics/'+sid if retain else '',extraction_status='pass' if extraction_ok else 'fail',completed=str(bool(complete)).lower(),parameter_mapping_pass='pass',input_sha256=topology['input_sha256_by_sample'][sid],**{k:v[k] for k in ('dc_operating_valid','region_pass','saturation_pass','voltage_pass','body_junction_pass')})
        for key,rows in [('parameters',[point]),('mos_op',mos),('circuit_op',[circuit]),('validation',[v]),('response_metrics',[response_metrics(sid,response)]),('sampling_manifest',[m])]: tables[key].extend(rows)
        print(sid,v['run_status'],'AC='+v['ac_data_pass'],'numeric_OP='+v['numeric_op_pass'],flush=True)
    staging=Path(tempfile.mkdtemp(prefix='.'+batch_name(b)+'_pending_',dir=str(cp.parent)))
    data=staging/'data'; array=np.asarray(responses,dtype=np.complex128).reshape(len(ac_ids),1201)
    write_dataset(data,tables,ac_ids,array,topology)
    summary=make_summary(data,tables['sampling_manifest'],diagnostic_hashes,dict(batch_id=batch_name(b)))
    save_json(staging/'summary.json',summary); sync_file(staging/'summary.json'); sync_dir(staging)
    verify_dataset(data,summary,batch_indices(b),topology)
    staging.rename(cp); sync_dir(cp.parent); verify_checkpoint(b,topology)
    print('Checkpoint committed: '+batch_name(b)+'; cleanup only after OCEAN exits.',flush=True)

def verify_checkpoint(b,topology=None):
    cp=checkpoint(b); topology=topology or load_json(BATCH/'topology.json')
    if cp.is_symlink() or not cp.is_dir(): raise ValueError('Missing checkpoint '+batch_name(b))
    summary=load_json(cp/'summary.json')
    if summary.get('batch_id')!=batch_name(b): raise ValueError('Wrong checkpoint identity')
    verify_dataset(cp/'data',summary,batch_indices(b),topology); return summary

def cleanup_checkpoint(b):
    cp=checkpoint(b); summary=verify_checkpoint(b); assert_quiescent()
    try:
        for i in batch_indices(b): remove_work_with_retry(sample_dir(i))
        verify_checkpoint(b); summary['cleanup_status']='complete'; summary.pop('cleanup_error',None)
    except (OSError,ValueError) as e:
        summary['cleanup_status']='failed'; summary['cleanup_error']=str(e)
    atomic_json(cp/'summary.json',summary)
    if summary['cleanup_status']!='complete': raise ValueError('Checkpoint preserved; cleanup failed: '+summary['cleanup_error'])
    print(batch_name(b)+' cleanup complete',flush=True)

def verify_final():
    topology=load_json(BATCH/'topology.json'); summary=load_json(BATCH/'summary.json')
    verify_dataset(BATCH/'data',summary,range(1,TOTAL+1),topology)
    batches=summary.get('batch_summaries',[])
    if [x.get('batch_id') for x in batches]!=[batch_name(b) for b in BATCH_NUMBERS]: raise ValueError('Missing batch summaries')
    manifest=read_csv(BATCH/'data'/'sampling_manifest.csv')
    for b,part in zip(BATCH_NUMBERS,batches):
        rows=[r for r in manifest if r['batch_id']==batch_name(b)]
        if any(part.get(k)!=v for k,v in counts(rows).items()) or part.get('sampling_group_counts')!=group_counts(rows) or part.get('cleanup_status')!='complete': raise ValueError('Batch summary mismatch')
    return summary

def merge():
    topology=load_json(BATCH/'topology.json'); assert_quiescent()
    if (BATCH/'summary.json').exists(): return verify_final()
    pending=BATCH/'_checkpoints'/'final_pending'; data=BATCH/'data'
    if pending.exists():
        summary=load_json(pending/'summary.json'); source=data if data.exists() else pending/'data'
        verify_dataset(source,summary,range(1,TOTAL+1),topology)
        if not data.exists(): source.rename(data); sync_dir(BATCH)
        atomic_json(BATCH/'summary.json',summary); return verify_final()
    if data.exists(): raise ValueError('Final data exists without verified pending summary; no overwrite')
    summaries=[verify_checkpoint(b,topology) for b in BATCH_NUMBERS]
    if any(s['cleanup_status']!='complete' for s in summaries): raise ValueError('Clean committed batches before merge')
    tables={k:[] for k in headers(topology)}; ac_ids=[]; real=[]; imag=[]; diagnostics={}
    for b,s in zip(BATCH_NUMBERS,summaries):
        cpdata=checkpoint(b)/'data'; part=verify_dataset(cpdata,s,batch_indices(b),topology)
        for k in tables: tables[k].extend(part[k])
        with np.load(str(cpdata/'ac_response.npz'),allow_pickle=False) as z:
            ac_ids.extend(z['sample_ids'].tolist()); real.append(z['H_real']); imag.append(z['H_imag'])
        diagnostics.update(s['diagnostics_sha256'])
    staging=Path(tempfile.mkdtemp(prefix='.final_pending_',dir=str(pending.parent)))
    # Construct complex matrix without altering real or imaginary component values.
    array=np.empty((len(ac_ids),1201),dtype=np.complex128); array.real=np.concatenate(real); array.imag=np.concatenate(imag)
    write_dataset(staging/'data',tables,ac_ids,array,topology)
    summary=make_summary(staging/'data',tables['sampling_manifest'],diagnostics,dict(batch_summaries=summaries))
    save_json(staging/'summary.json',summary); sync_file(staging/'summary.json'); sync_dir(staging)
    verify_dataset(staging/'data',summary,range(1,TOTAL+1),topology); staging.rename(pending); sync_dir(pending.parent)
    return merge()

def cleanup_final():
    summary=verify_final(); assert_quiescent()
    try:
        remove_work_with_retry(BATCH/'_work_tmp'); remove_work_with_retry(BATCH/'_checkpoints')
        verify_final(); summary['cleanup_status']='complete'; summary.pop('cleanup_error',None)
    except (OSError,ValueError) as exc:
        summary['cleanup_status']='failed'; summary['cleanup_error']=str(exc)
    atomic_json(BATCH/'summary.json',summary)
    print(json.dumps(summary,indent=2),flush=True)
    if summary['cleanup_status']!='complete': raise ValueError('Final cleanup failed; published data retained')

def cleanup():
    checked_root(); assert_quiescent()
    if (BATCH/'summary.json').exists(): cleanup_final(); return
    if (BATCH/'_checkpoints'/'final_pending').exists(): merge(); cleanup_final(); return
    found=False
    for b in BATCH_NUMBERS:
        if checkpoint(b).exists(): cleanup_checkpoint(b); found=True
    if not found: raise ValueError('No committed checkpoint; raw data retained')
    if all(checkpoint(b).exists() for b in BATCH_NUMBERS): merge(); cleanup_final()

def finalize():
    checked_root(); assert_quiescent()
    if (BATCH/'summary.json').exists() or (BATCH/'_checkpoints'/'final_pending').exists():
        cleanup(); return
    missing=[batch_name(b) for b in BATCH_NUMBERS if not checkpoint(b).exists()]
    if missing: raise ValueError('Cannot finalize; missing checkpoints: '+', '.join(missing))
    for b in BATCH_NUMBERS: cleanup_checkpoint(b)
    merge(); cleanup_final()


def lock_file():
    # Local Linux filesystem lock avoids HGFS flock semantics; same project/VM only.
    key=hashlib.sha256(str(BATCH.absolute()).encode()).hexdigest()[:24]
    return Path('/tmp')/('ctle_rc_stage4b_'+key+'.lock')

def run(resume,fd):
    global PLAN,PILOT
    if resume:
        checked_root(); assert_quiescent()
    else:
        if BATCH.exists() or BATCH.is_symlink(): raise ValueError('Output exists; use resume or verify')
        PLAN=make_plan(); verify_locked_plan(PLAN); PILOT=PLAN['samples']
        initialize(); checked_root()
    if (BATCH/'summary.json').exists() or (BATCH/'_checkpoints'/'final_pending').exists():
        cleanup(); return
    for b in BATCH_NUMBERS:
        if not checkpoint(b).exists():
            env=cadence_env(); env.update(CTLE_RC_4B_BATCH=str(b),CTLE_RC_4B_OWNER=str(os.getpid()),CTLE_RC_4B_OWNER_ID=proc_identity(os.getpid()),CTLE_RC_4B_TOPOLOGY_SHA=digest(BATCH/'topology.json'))
            proc=subprocess.Popen(['ocean','-nograph','-restore',str(ROOT/'ctle_rc_stage4b.ocn')],cwd=str(ROOT.parent),env=env,pass_fds=(fd,),start_new_session=True)
            mark_process(BATCH/'_work_tmp'/'ocean_process.json',proc.pid)
            try: code=proc.wait()
            except KeyboardInterrupt:
                print('Interrupted. OCEAN may still be active; resume refuses while active.',flush=True); raise
            if code!=0: raise ValueError('OCEAN failed in '+batch_name(b)+'; resume preserves work')
        verify_checkpoint(b); cleanup_checkpoint(b)
    merge(); cleanup_final()

def internal(args):
    owner=int(os.environ['CTLE_RC_4B_OWNER'])
    if proc_identity(owner)!=os.environ['CTLE_RC_4B_OWNER_ID']: raise ValueError('No active Stage 4B driver')
    b=int(os.environ['CTLE_RC_4B_BATCH']); topology=checked_root(False)
    if digest(BATCH/'topology.json')!=os.environ['CTLE_RC_4B_TOPOLOGY_SHA']: raise ValueError('Frozen topology changed during run')
    if checkpoint(b).exists(): raise ValueError('Committed batch: simulation refused')
    if args==['prepare']: prepare_batch(b); return 0
    if args==['finish']: finish_batch(b,topology); return 0
    if len(args)>=2:
        i=int(args[1]);
        if i not in batch_indices(b): raise ValueError('Index outside active batch')
        if args[0]=='next' and len(args)==2: return next_sample(i)
        if args[0]=='record-extraction' and len(args)==3: mark_extraction(BATCH,i,args[2]); return 0
    raise ValueError('Invalid internal command')

def main():
    args=sys.argv[1:]
    if args==['plan']: print(json.dumps(make_plan(),indent=2)); return 0
    if args and args[0] in ('prepare','finish','next','record-extraction'): return internal(args)
    if args not in (['run'],['resume'],['cleanup'],['finalize'],['verify'],['status']): raise ValueError('Usage: plan | run | resume | cleanup | finalize | verify | status')
    with lock_file().open('a+') as lock:
        try: fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError: raise ValueError('Stage 4B already running; lock busy')
        if args==['run']: run(False,lock.fileno())
        elif args==['resume']: run(True,lock.fileno())
        elif args==['cleanup']: cleanup()
        elif args==['finalize']: finalize()
        elif args==['verify']:
            checked_root(); summary=verify_final(); print(json.dumps(summary,indent=2)); print('Final verification passed')
        else:
            checked_root(); print(json.dumps({'final_summary':load_json(BATCH/'summary.json') if (BATCH/'summary.json').exists() else None,'checkpoints':{batch_name(b):verify_checkpoint(b) for b in BATCH_NUMBERS if checkpoint(b).exists()}},indent=2))
    return 0

if __name__=='__main__':
    try: sys.exit(main())
    except (ValueError,OSError,KeyError,RuntimeError) as e:
        print('CTLE-RC Stage 4B: '+str(e),file=sys.stderr,flush=True); sys.exit(1)
