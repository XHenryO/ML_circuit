"""Read-only engineering audit of Stage 4C publications and derivative evidence."""
import argparse
import csv
import hashlib
import importlib
import json
import math
import os
import re
import subprocess
import sys
import types
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


TOPOLOGIES = dict(zip(
    ('SD-CTLE', 'CTLE-IND', 'CTLE-RC', 'CTLE-Path'),
    ('sd_ctle', 'ctle_ind', 'ctle_rc', 'ctle_path')))
TABLES = ('parameters', 'circuit_op', 'mos_op', 'validation',
          'response_metrics', 'sampling_manifest')
DATA = ('frequency.npy', 'ac_response.npz') + tuple(t + '.csv' for t in TABLES)
META = ('config.json', 'topology.json', 'sampling_plan.json', 'template.scs', 'mapping.il')
TRACE = ('split', 'frozen_uid', 'actual_uid', 'frozen_candidate_id', 'attempt_number')
RULES = 'parameter_valid dc_success op_data_pass saturation_pass voltage_pass bias_pass node_pass symmetry_pass power_pass body_junction_pass'.split()
SIZES = {'development': 4500, 'blind': 500}
GRID = np.logspace(5, 11, 1201)
ID_RE = re.compile(rb'(?:SD|IND|RC|PATH)_4C_[BR]_[A-Za-z0-9_]+')
FATAL = re.compile(r'\b(?:MODEL_RANGE|CMI-2440)\b', re.I)
TECH_LOG = re.compile(r'(?m)^(?:PSF_OPEN_ERROR|RESULT_ENUM_ERROR|DC_RESULT_MISSING|OP_RESULT_MISSING|AC_RESULT_MISSING|DC_EXTRACT_ERROR|OP_EXTRACT_ERROR|AC_EXTRACT_ERROR|OP_PATH_MISSING|BIAS_NONNUMERIC|BIAS_READ_ERROR|BIAS_SOURCE_MISSING)\b')


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def table(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
    if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
        raise ValueError('Invalid CSV header')
    if any(None in row or None in row.values() for row in rows):
        raise ValueError('Ragged CSV')
    return reader.fieldnames, rows


def hashed(directory, expected, names=None):
    if names is not None and set(expected) != set(names):
        return False
    for name, digest in expected.items():
        path = directory / name
        if not path.resolve().is_relative_to(directory.resolve()) or not path.is_file() or sha(path) != digest:
            return False
    return True


def payload(directory):
    headers, rows = {}, {}
    for name in TABLES:
        headers[name], rows[name] = table(directory / (name + '.csv'))
    with np.load(directory / 'ac_response.npz', allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in archive.files}
    return headers, rows, np.load(directory / 'frequency.npy', allow_pickle=False), arrays


def values(row, fields):
    return tuple(float(row[k]) for k in fields)


def flag(value):
    return str(value).lower() in ('pass', 'true', '1')


def same(actual, expected):
    if expected is None:
        return actual == ''
    if isinstance(expected, (bool, np.bool_)):
        return actual.lower() == str(bool(expected)).lower()
    if isinstance(expected, (int, float, np.number)):
        try:
            return math.isclose(float(actual), expected, rel_tol=2e-10, abs_tol=1e-15)
        except (TypeError, ValueError):
            return False
    return actual == expected


def response_metrics(freq, response, top):
    amplitude = abs(response)
    with np.errstate(divide='ignore'):
        db = 20 * np.log10(amplitude)
    peak_index = int(np.argmax(amplitude))
    peak, lf = db[peak_index], db[0]
    target = peak - 3
    x = np.log10(freq)
    metric = dict(ac_data_pass='pass', lf_gain_db=lf if np.isfinite(lf) else None,
                  peak_gain_db=peak, peaking_db=peak-lf if np.isfinite(lf) else None,
                  peak_frequency_hz=freq[peak_index],
                  peak_location='lower_boundary' if peak_index == 0 else
                  'upper_boundary' if peak_index == len(freq)-1 else 'interior')

    def crossing(a, b):
        if db[a] == target:
            return freq[a]
        if db[b] == target:
            return freq[b]
        if np.isfinite(db[[a, b]]).all():
            return 10 ** (x[a] + (x[b]-x[a]) * (target-db[a])/(db[b]-db[a]))
        return None

    hits = np.flatnonzero(db[peak_index+1:] <= target)
    j = peak_index+1+int(hits[0]) if len(hits) else None
    upper = crossing(j-1, j) if j is not None else None
    metric.update(post_peak_3db_frequency_hz=upper, post_peak_3db_status=
                  'peak_at_upper_boundary' if peak_index == len(freq)-1 else
                  'not_reached_by_100ghz' if j is None else
                  'crossing_bracket_zero_magnitude' if upper is None else 'crossed')
    for ghz in (10, 25, 40, 50):
        f = ghz * 10**9
        i = np.searchsorted(freq, f)
        metric[f'gain_{ghz}ghz_db'] = (db[i] if freq[i] == f else
            np.interp(np.log10(f), x[i-1:i+1], db[i-1:i+1]))
    if top == 'CTLE-IND':
        hits = np.flatnonzero(db[:peak_index] <= target)
        i = int(hits[-1]) if len(hits) else None
        lower = crossing(i, i+1) if i is not None else None
        both = lower is not None and upper is not None
        metric.update(peak_minus_3db_lower_hz=lower, peak_minus_3db_upper_hz=upper,
                      peak_minus_3db_width_hz=upper-lower if both else None,
                      peak_minus_3db_width_decades=math.log10(upper/lower) if both else None,
                      lower_crossing_censored=lower is None, upper_crossing_censored=upper is None,
                      peak_at_lower_edge=peak_index == 0, peak_at_upper_edge=peak_index == len(freq)-1)
    if top == 'CTLE-Path':
        metric['diagnostic_flags'] = ';'.join(
            code for code, active in [('VERY_LOW_LF_GAIN', lf < -60),
                ('LARGE_PEAKING', np.isfinite(lf) and peak-lf > 30),
                ('ZERO_MAGNITUDE', (amplitude == 0).any())] if active)
    return metric


class Audit:
    def __init__(self, scope, split):
        self.scope, self.split = scope, split
        self.checks, self.issues, self.batches, self.formats = [], [], [], []

    def check(self, name, failures=0, evidence='', severity='P1', tested=None, remedy=''):
        count = int(failures)
        if self.split == 'blind':
            evidence = ''
        self.checks.append(dict(topology=self.scope, split=self.split, check=name,
                                status='FAIL' if count else 'PASS', checked=tested,
                                issue_count=count, evidence=evidence))
        if count:
            self.issues.append(dict(topology=self.scope, split=self.split, severity=severity,
                                    check=name, count=count, evidence=evidence, remedy=remedy))

    def limitation(self, name, evidence, status='NOT_VERIFIED'):
        self.checks.append(dict(topology=self.scope, split=self.split, check=name, status=status,
                                checked=None, issue_count=0,
                                evidence=evidence if self.split != 'blind' else ''))

    def verdict(self):
        if any(r['severity'] in ('P0', 'P1') for r in self.issues):
            return 'FAIL'
        return 'PASS_WITH_WARNINGS' if self.issues else 'PASS'


def frozen_inputs(project, audit):
    p = project / 'dataset/setup/stage4/stage4c_preflight'
    private = p / 'private_blind'
    report, config = read(p/'preflight_results.json'), read(p/'stage4c_preflight_config.json')
    mapping = read(p/'netlist_mapping_review.json')
    audit.check('冻结审查记录', report['status'] != 'STATIC_PASS_PENDING_RESEARCH_REVIEW'
                or read(p/'validation_report.json')['offline_checks_status'] != 'PASS')
    tables = {}
    for key, folder, total in [('development', p, 18000), ('blind', private, 2000),
                               ('reserve', private, 1536)]:
        path = folder / (key + '_manifest.jsonl')
        audit.check('全局冻结 SHA-256/' + key, sha(path) != report[key+'_sha256'])
        tables[key] = [json.loads(line) for line in path.read_bytes().splitlines()]
        audit.check('全局冻结条数/' + key, len(tables[key]) != total, tested=len(tables[key]))
    plans = {}
    for top, entry in TOPOLOGIES.items():
        spec = read(project/'script'/(entry+'_stage4c_v01.json'))
        stats = next(g for g in report['groups'] if g['topology'] == top)
        policy = next(g for g in config['topologies'] if g['topology'] == top)
        groups = {g['name']: g for g in policy['groups']}
        selected = {k: [r for r in items if r['topology'] == top] for k, items in tables.items()}
        fields = spec['fields']
        mapped = {r['field']:r['symbol'] for r in mapping
                  if r['template'].replace('\\','/').endswith(f'/{top}/stage4b/template.scs')
                  and r['field'] in fields and r['declared'] and r['used']}
        reference_top = read(p.parent/top/'stage4b/topology.json')
        failures = Counter()
        failures['冻结网表绑定'] = mapped != {r['field']:r['netlist'] for r in reference_top['parameters']}
        failures['配置及参考 SHA-256'] = (not hashed(p, {
            'stage4c_preflight_config.json':spec['freeze_config_sha256'],
            'preflight_results.json':spec['freeze_report_sha256']}) or
            not hashed(p.parent/top/'stage4b', spec['reference_sha256']))
        failures['备用总量'] = len(selected['reserve']) != spec['reserve_count']
        for k, rows in selected.items():
            canonical = ''.join(json.dumps(r, sort_keys=True, separators=(',', ':'),
                                           ensure_ascii=False)+'\n' for r in rows)
            pin = stats['reserve_sha256' if k == 'reserve' else k+'_manifest_sha256']
            failures['拓扑冻结 SHA-256'] += hashlib.sha256(canonical.encode('utf-8')).hexdigest() != pin
            for r in rows:
                bounds = groups[r['group']]['parameter_bounds']
                vector = r['parameters_si']
                failures['冻结身份与参数字段'] += (r['uid'] != f"{top}|stage4c|{r['candidate_id']}"
                    or r['config_sha256'] != spec['freeze_config_sha256']
                    or set(vector) != set(bounds) or set(vector) != set(fields)
                    or r['split'] != ('reserve_unscheduled' if k == 'reserve' else k))
                for field, v in vector.items():
                    low, high, step = (bounds[field][name] for name in ('lower','upper','quantization_step'))
                    failures['冻结参数边界及量化'] += (not math.isfinite(v) or not low-1e-20 <= v <= high+1e-20
                        or (step is not None and abs(v/step-round(v/step)) >= 1e-6))
        all_rows = sum(selected.values(), [])
        failures['冻结 UID 及参数互斥'] = (len({r['uid'] for r in all_rows}) != len(all_rows)
            or len({values(r['parameters_si'],fields) for r in all_rows}) != len(all_rows))
        for split, n in SIZES.items():
            rows = selected[split]
            failures['冻结组及批次配额'] += (Counter(r['group'] for r in rows) !=
                Counter({g: v[split+'_count'] for g,v in groups.items()}) or
                Counter(r['batch_id'] for r in rows) != {f'{split}_{i+1:03}':500 for i in range(n//500)})
            for g in groups:
                orders = sorted(r['reserve_order_within_split'] for r in selected['reserve']
                                if r['group'] == g and r['reserve_for'] == split)
                failures['冻结备用顺序'] += orders != list(range(1,33))
        failures['冻结备用身份'] = sum(r['batch_id'] != 'unscheduled_reserve' or
            r['reserve_for'] not in SIZES for r in selected['reserve'])
        for name, count in failures.items():
            audit.check(top+'/'+name, count, tested=len(all_rows) if name.startswith('冻结') else None,
                        severity='P0' if name in ('冻结 UID 及参数互斥', '拓扑冻结 SHA-256') else 'P1')
        plans[top] = spec, selected
    return plans


def check_privacy(project, plans, audit):
    root = project/'dataset/setup/stage4'
    private = root/'stage4c_preflight/private_blind'
    git = ['git', '-C', str(project)]
    tracked = subprocess.check_output(git+['ls-files','-z','--',str(private)], stderr=subprocess.PIPE)
    targets = ['blind_manifest.jsonl','reserve_manifest.jsonl','private_seeds.json','stage4c/probe']
    audit.check('私有目录 Git 隔离', len(tracked.split(b'\0'))-1 + sum(
        subprocess.run(git+['check-ignore','-q','--no-index','--',str(private/f)]).returncode != 0
        for f in targets), severity='P0', tested=len(targets))
    private_ids = {r['candidate_id'].encode() for _, p in plans.values() for r in
                   p['blind'] + [r for r in p['reserve'] if r['reserve_for']=='blind']}
    files = set()
    paths = [project.parent/'demo', root/'stage4c_preflight'] + [root/t/'stage4c' for t in plans]
    for folder in paths:
        for path, dirs, names in os.walk(folder):
            dirs[:] = [d for d in dirs if d not in ('private_blind','.venv','.git','__pycache__','_work_tmp')]
            for n in names:
                file = Path(path)/n
                if n.endswith(('.csv','.json','.jsonl','.npz','.yaml','.yml','.tsv')):
                    files.add(file)
    leaks, unreadable = 0, 0
    for file in sorted(files):
        try:
            if file.suffix == '.npz':
                with np.load(file, allow_pickle=False) as archive:
                    keys = {'uid','uids','sample_ids'} & set(archive.files)
                    matches = {m for k in keys for v in archive[k].ravel()
                               for m in ID_RE.findall(str(v).encode())}
            else:
                matches = set()
                with file.open('rb') as stream:
                    for line in stream:
                        matches.update(ID_RE.findall(line))
            leaks += bool(private_ids & matches)
        except (OSError, ValueError, KeyError):
            unreadable += 1
    audit.check('公开开发及 demo 文本/NPZ 标识泄漏', leaks, severity='P0', tested=len(files))
    if unreadable:
        audit.limitation('公开泄漏扫描读取限制', f'{unreadable} 个输入未能解析')
    audit.limitation('隐私检查范围', '检查当前 Git index、公开数据及 demo 可读 CSV/JSON/JSONL/YAML/TSV、NPZ 标识，不检查 Git 历史或任意二进制内容。', 'SCOPE')


def history(stage, top, fields, audit):
    result = set()
    for label, expected in [('stage4a',1000), ('stage4b',4000)]:
        h = stage/top/label
        dirs = [h/'data'] if (h/'data/parameters.csv').is_file() else sorted((h/'_checkpoints').glob('*/data'))
        items = [values(r, fields) for d in dirs for r in table(d/'parameters.csv')[1]]
        audit.check('历史参数覆盖/'+label, len(items) != expected,
                    evidence='合并表' if dirs == [h/'data'] else f'{len(dirs)} 个原始检查点',
                    tested=len(items))
        result.update(items)
    return result


def compatibility(audit, stage, out, headers, freq, arrays, spec, topology, cfg):
    root = stage / audit.scope
    ref = root/'stage4b'
    a4 = root/'stage4a'
    a4data = a4/'data' if (a4/'data/parameters.csv').is_file() else next(
        iter(sorted((a4/'_checkpoints').glob('*/data'))), a4/'data')
    for name in TABLES:
        bheader = table(ref/'data'/(name+'.csv'))[0]
        ahead = table(a4data/(name+'.csv'))[0]
        actual = headers[name]
        expected = bheader + (list(TRACE) if name=='sampling_manifest' else [])
        audit.formats.append(dict(topology=audit.scope, file=name+'.csv',
            status='COMPATIBLE' if actual == expected else 'SCHEMA_MISMATCH',
            stage4a_equals_stage4b=ahead==bheader, added=';'.join(k for k in actual if k not in bheader),
            missing=';'.join(k for k in bheader if k not in actual)))
        audit.check('Stage 4B CSV/'+name, actual != expected)
    for name in ('template.scs','mapping.il'):
        audit.check('Stage 4B 字节一致/'+name, sha(ref/name)!=sha(out/name), severity='P0')
    reference_top, reference_cfg = read(ref/'topology.json'), read(ref/'config.json')
    allowed_top = {'stage','split','sample_prefix','sweep','sampling_mode','input_sha256_by_sample',
                   'config_sha256','template_sha256','mapping_sha256','sampling_plan_sha256'}
    allowed_cfg = {'stage','split','sampling','pilot_n','lhs_sample_count','sampling_method','sampling_source'}
    audit.check('网表端口、器件、共享变量和 SI 拓扑定义', any(
        reference_top.get(k)!=topology.get(k) for k in reference_top.keys()|topology.keys()
        if k not in allowed_top) or topology['response_definition']!='(out_p-out_n)/(in_p-in_n)',
        severity='P0')
    audit.check('Stage 4B 固定仿真条件', any(reference_cfg.get(k)!=cfg.get(k)
        for k in reference_cfg.keys()|cfg.keys() if k not in allowed_cfg) or
        (cfg['number_of_fingers'],cfg['multiplicity'],cfg['expected_points'],cfg['points_per_decade'])
        !=(8,1,1201,200), severity='P0')
    hist_grid = np.load(ref/'data/frequency.npy',allow_pickle=False)
    with np.load(ref/'data/ac_response.npz',allow_pickle=False) as old:
        compatible = set(old.files)==set(arrays) and all(old[k].dtype==arrays[k].dtype or
            (k=='sample_ids' and old[k].dtype.kind==arrays[k].dtype.kind) for k in arrays)
    audit.check('Stage 4B NPZ 键与数组类型', not compatible)
    audit.check('Stage 4B 频率网格', not np.allclose(freq,hist_grid,rtol=1e-12,atol=0), severity='P0')
    audit.formats.extend(dict(topology=audit.scope,file=name,status=status) for name,status in [
        ('ac_response.npz','COMPATIBLE' if compatible else 'SCHEMA_MISMATCH'),
        ('frequency.npy','COMPATIBLE'),('template.scs / mapping.il','BYTE_COMPARISON'),
        ('topology.json / config.json','STAGE_METADATA_ADDITIONS'),
        ('summary.json / sampling_plan.json','NEW_BATCH_AND_FREEZE_CONTRACT')])
    models = cfg.get('provenance', {}).get('resolved_model_files', [])
    missing = sum(not Path(m['path']).is_file() for m in models)
    wrong = sum(Path(m['path']).is_file() and sha(Path(m['path']))!=m['sha256'] for m in models)
    audit.check('可读取 PDK 的文件哈希', wrong, tested=len(models)-missing, severity='P0')
    if missing or not models:
        audit.limitation('Linux PDK 绝对路径', f'本机不可读取 {missing}/{len(models)} 个引用，运行 deck 仍须匹配存档。')


def collect_raw(audit, out, cfg, topology, adapter, tables, response, frequency, attempts, binding):
    """Use the Stage 4B pure collector for OP flags, independently reconstruct H."""
    adapter.configure(cfg)
    index = {r['sample_id']:i for i,r in enumerate(tables['parameters'])}
    devices = len(topology['devices'])
    problems, coverage = Counter(), Counter()
    repaired_log = re.compile(r'Spectre\s+(?:completes|completed)\s+with\s+0\s+errors?',re.I)
    accepted = set()
    for attempt in attempts:
        point = attempt['parameters']
        cid, batch = point['sample_id'], attempt['batch_id']
        work = out/'_work_tmp'/batch
        raw = adapter.raw_directory(work,cid)
        ok = not attempt['technical_reason']
        if not raw.is_dir():
            problems['原始尝试目录缺失'] += 1
            continue
        try:
            if not raw.resolve().is_relative_to(out.resolve()):
                problems['原始路径重定向'] += 1
                continue
            problems['原始路径或参数绑定'] += (raw.relative_to(out).as_posix()!=attempt['raw_path']
                or read(raw/'parameters.json')!=point)
            deck = adapter.render(binding[0], binding[1], point, topology)
            source = raw/'input.scs'
            problems['实际 deck 与 Stage 4B 渲染不符'] += (
                source.read_text(encoding='utf-8').replace('\r\n','\n') != deck.replace('\r\n','\n'))
            record = read(work/'records'/(cid+'.json'))
            problems['持久化尝试记录不符'] += {k:v for k,v in record.items()
                if k not in ('tables','response_sha256')} != attempt
            launch_file = work/'records'/(cid+'.launches')
            problems['Spectre 启动次数记录不符'] += (read(launch_file) if launch_file.is_file() else 1) != attempt['launch_count']
            execution = read(raw/'execution.json')
            problems['执行记录不符'] += execution != attempt['execution']
            log = (raw/'spectre.log').read_text(errors='replace') if (raw/'spectre.log').is_file() else ''
            extraction = (raw/'extraction.log').read_text(errors='replace') if (raw/'extraction.log').is_file() else ''
            console = (raw/'console.log').read_text(errors='replace') if (raw/'console.log').is_file() else ''
            coverage['spectre_success'] += execution['status']=='completed' and execution.get('returncode')==0
            if not ok:
                technical = (execution['status']!='completed' or FATAL.search(log+'\n'+console+'\n'+extraction)
                             or TECH_LOG.search(extraction))
                if not technical:
                    try:
                        _, mos, circuit, valid, h = adapter.collect(raw,topology)
                        technical = (h is None or valid['ac_data_pass']!='pass' or
                                     valid['op_data_pass']!='pass' or valid['dc_success']!='pass'
                                     or not adapter.complete_op(mos,circuit,topology))
                    except (ValueError, UnicodeError, OverflowError, OSError):
                        technical = True
                problems['技术失败未由原始证据支持'] += not bool(technical)
                continue
            accepted.add(cid)
            problems['成功记录缺少谱仿真完成证据'] += (
                execution['status']!='completed' or execution.get('returncode')!=0
                or not repaired_log.search(log) or bool(FATAL.search(log+'\n'+console+'\n'+extraction))
                or bool(TECH_LOG.search(extraction)))
            marker = read(raw/'stage4c_extraction.json')
            problems['提取文件哈希不符'] += (marker['status']!='pass' or
                not hashed(raw,marker['hashes'],('ac.tsv','dc.tsv','extraction.log')))
            i = index[cid]
            wave = np.loadtxt(raw/'ac.tsv',ndmin=2)
            native = wave.shape==(1201,12) and np.isfinite(wave).all() and np.allclose(
                wave[:,::3], frequency[:,None],rtol=1e-8,atol=0)
            if native:
                inp, inn, op, on = (wave[:,1::3]+1j*wave[:,2::3]).T
                native = np.allclose(inp,cfg['vac_per_side_v'],rtol=1e-6,atol=1e-9) and np.allclose(
                    inn,-cfg['vac_per_side_v'],rtol=1e-6,atol=1e-9)
                native = bool(native) and np.allclose((op-on)/(inp-inn),response[i],atol=1e-14,rtol=2e-12)
            problems['原始四端口差分复算不符'] += not native
            coverage['raw_ac'] += 1
            with np.load(raw/'accepted_response.npz',allow_pickle=False) as z:
                problems['接受频响缓存不符'] += (sha(raw/'accepted_response.npz')!=record['response_sha256']
                    or not np.array_equal(z['H_real'],response[i].real)
                    or not np.array_equal(z['H_imag'],response[i].imag))
            found, mos, circuit, valid, _ = adapter.collect(raw,topology)
            adapter.numeric(valid)
            good_op = valid['op_data_pass']=='pass' and valid['dc_success']=='pass' and adapter.complete_op(mos,circuit,topology)
            coverage['raw_op'] += 1
            coverage['op_complete'] += good_op
            problems['原始 DC/MOS OP 与 CSV 绑定不符'] += (not good_op or found!=point or len(mos)!=devices
                or any(not same(v,circuit.get(k)) for k,v in tables['circuit_op'][i].items())
                or any(not same(v,raw_m.get(k)) for j,raw_m in enumerate(mos)
                       for k,v in tables['mos_op'][i*devices+j].items()))
            gate_fields = RULES+['region_pass','run_status','dc_operating_valid','numeric_op_pass']
            problems['原始 Numeric OP 标签复算不符'] += any(
                not same(tables['validation'][i][k],valid[k]) for k in gate_fields)
            problems['接受记录与正式 CSV 不符'] += any(
                len(record['tables'][name])!=(devices if name=='mos_op' else 1) or
                any(not same(v,raw_row.get(k)) for j,raw_row in enumerate(record['tables'][name])
                    for k,v in tables[name][i*devices+j if name=='mos_op' else i].items())
                for name in TABLES)
        except (OSError, KeyError, ValueError, IndexError, TypeError) as exc:
            problems['原始证据无法读取或解码 '+type(exc).__name__] += 1
    problems['正式 ID 缺少接受记录'] = len(set(index)-accepted)
    for name in ('原始尝试目录缺失','原始路径或参数绑定','实际 deck 与 Stage 4B 渲染不符',
                 '持久化尝试记录不符','执行记录不符','Spectre 启动次数记录不符','技术失败未由原始证据支持',
                 '成功记录缺少谱仿真完成证据','提取文件哈希不符','原始四端口差分复算不符',
                 '接受频响缓存不符','原始 DC/MOS OP 与 CSV 绑定不符','原始 Numeric OP 标签复算不符',
                 '接受记录与正式 CSV 不符','正式 ID 缺少接受记录'):
        problems.setdefault(name,0)
    for name,count in problems.items():
        audit.check(name,count,evidence='_work_tmp/<batch>/<sample> 与正式数据',
                    severity='P0' if ('不符' in name and any(k in name for k in ('绑定','deck','差分','缓存'))) else 'P1',
                    tested=coverage['raw_ac'] if '频响' in name or '差分' in name else len(attempts),
                    remedy='逐样本核对原始执行及提取证据，确认后仅重建受影响的产物。')
    return coverage


def audit_stream(project, top, split, out, spec, frozen, audit):
    n = SIZES[split]
    stage = project/'dataset/setup/stage4'
    expected = {f'{split}_{i+1:03}' for i in range(n//500)}
    checkpoints = {p.name for p in (out/'_checkpoints').iterdir() if p.is_dir()} if (out/'_checkpoints').is_dir() else set()
    if not (out/'summary.json').is_file() or not (out/'data').is_dir():
        audit.check('正式发布缺失', 1, evidence=f'已有 {len(checkpoints)} 个检查点', remedy='核对批次完整性后按独立审批执行发布。')
        return dict(published=0, checkpoints=len(checkpoints))
    headers, rows, freq, arrays = payload(out/'data')
    manifest, params, validation = [rows[t] for t in ('sampling_manifest','parameters','validation')]
    ids = [r['sample_id'] for r in manifest]
    by_id = set(ids)
    fields = spec['fields']
    summary, cfg, topology, plan, lock = [read(out/f) for f in
        ('summary.json','config.json','topology.json','sampling_plan.json','_locked.json')]
    attempts = read(out/'attempts.json')
    audit.check('正式数量和 ID 唯一性', len(ids)!=n or len(by_id)!=len(ids) or '' in by_id,
                tested=len(ids), severity='P0' if len(by_id)!=len(ids) else 'P1')
    audit.check('正式数据、元数据及尝试记录哈希', not (
        hashed(out/'data',summary['data_sha256'],DATA) and hashed(out,summary['metadata_sha256'],META)
        and sha(out/'attempts.json')==summary['attempts_sha256']), severity='P0')
    audit.check('运行锁中的元数据哈希', not hashed(out, lock['metadata'],
        set(META)|{'_plans/bindings.json'}|{f'_plans/{b}.json' for b in expected}), severity='P0')
    audit.check('运行代码与当前源码哈希', not hashed(project/'script',lock['code_sha256']),
                evidence='_locked.json / code_sha256', severity='P2',
                remedy='保存与运行锁哈希一致的历史代码，以便复核运行版本。')
    reserve_path = stage/'stage4c_preflight/private_blind/stage4c/_reserve_index'/f'{top}_{split}.json'
    audit.check('私有备用索引哈希', not hashed(reserve_path.parent, {reserve_path.name:lock['reserve_index_sha256']}))
    for name in set(TABLES)-{'mos_op'}:
        observed = [r['sample_id'] for r in rows[name]]
        audit.check('严格 ID 顺序/'+name, observed!=ids, tested=len(observed), severity='P0')
    devices = [m['name'] for m in topology['devices']]
    mos_identity = [(m['sample_id'],m['device_name']) for m in rows['mos_op']]
    audit.check('MOS 实例逐样本位置', mos_identity!=[(sid,d) for sid in ids for d in devices],
                evidence=f'每样本 {len(devices)} 个器件', tested=len(mos_identity), severity='P0')
    audit.check('参数字段顺序', headers['parameters']!=['sample_id']+fields)
    grid_ok = freq.shape==(1201,) and freq.dtype==np.float64 and np.isfinite(freq).all() and (
        np.diff(freq)>0).all() and np.allclose(freq,GRID,atol=0,rtol=1e-12)
    grid_evidence = f'{freq.shape}, {freq.dtype}, {freq[0]:g}–{freq[-1]:g} Hz' if freq.ndim==1 and len(freq) else 'shape invalid'
    audit.check('统一 AC 频率网格', not grid_ok, evidence=grid_evidence, severity='P0')
    good_arrays = set(arrays)=={'sample_ids','H_real','H_imag'} and all(
        arrays[k].shape==(len(ids),1201) and arrays[k].dtype==np.float64 and np.isfinite(arrays[k]).all()
        for k in ('H_real','H_imag'))
    check_ids = 'sample_ids' in arrays and arrays['sample_ids'].ndim==1 and arrays['sample_ids'].tolist()==ids
    audit.check('NPZ 全量数组/样本索引', not good_arrays or not check_ids,
                evidence=f'键 {sorted(arrays)}，H shape {arrays.get("H_real",np.empty(0)).shape}', tested=len(ids), severity='P0')
    if not good_arrays or not check_ids or not grid_ok or any(
        len(rows[t])!=len(ids) for t in TABLES if t!='mos_op') or len(mos_identity)!=len(ids)*len(devices):
        return dict(published=len(ids), checkpoints=len(checkpoints), ac_valid=None)
    response = arrays['H_real']+1j*arrays['H_imag']
    ac_valid = np.isfinite(abs(response)).all(axis=1) & (abs(response)>0).any(axis=1)
    audit.check('AC 有效及非占位', (~ac_valid).sum(), tested=len(ids), severity='P0')
    originals = frozen[split]
    ordered = sorted(originals,key=lambda r:r['batch_id'])  # Stable source order inside each batch.
    by_slot = defaultdict(list)
    for a in attempts:
        by_slot[a['frozen_uid']].append(a)
    reserves = defaultdict(list)
    for r in frozen['reserve']:
        if r['reserve_for']==split:
            reserves[r['group']].append(r)
    for group in reserves:
        reserves[group].sort(key=lambda r:r['reserve_order_within_split'])
    audit.check('私有备用索引和真实冻结序列', read(reserve_path)!=dict(reserves),severity='P0')
    used, bad, seen = Counter(), Counter(), set()
    actual_vectors = []
    op_pass = 0
    for i,(actual, param, valid, metrics) in enumerate(zip(manifest,params,validation,rows['response_metrics'])):
        if i>=len(ordered):
            bad['正式槽位缺少冻结原始条目']+=1
            continue
        orig = ordered[i]
        chain = by_slot.pop(orig['uid'],[])
        bad['原始冻结槽位及拓扑/批次/组/split'] += any(actual[k]!=v for k,v in dict(
            frozen_uid=orig['uid'],frozen_candidate_id=orig['candidate_id'],batch_id=orig['batch_id'],
            sampling_group=orig['group'],topology=top,stage='stage4c',split=split).items())
        candidate = None
        for j,a in enumerate(chain,1):
            group = orig['group']
            candidate = orig if j==1 else next(iter(reserves[group][used[group]:used[group]+1]),None)
            if j>1:
                used[group]+=1
            if candidate is None:
                bad['备用耗尽或顺序错误']+=1
                continue
            bad['技术失败链、重复候选或备用归属'] += (a['actual_uid']!=candidate['uid']
                or a['actual_uid'] in seen or a['split']!=split or a['batch_id']!=orig['batch_id']
                or a['sampling_group']!=group or a['attempt_number']!=j or a['launch_count']<1
                or a['parameters']!=dict(candidate['parameters_si'],sample_id=candidate['candidate_id'])
                or bool(a['technical_reason'])!=(j<len(chain)))
            seen.add(a['actual_uid'])
        vector = values(param,fields)
        actual_vectors.append(vector)
        bad['正式 SI 参数或实际接受候选错位'] += (candidate is None or actual['actual_uid']!=candidate['uid']
            or actual['sample_id']!=candidate['candidate_id'] or int(actual['attempt_number'])!=len(chain)
            or vector!=values(candidate['parameters_si'],fields) or vector!=values(actual,fields))
        bad['正式 AC/OP 状态不一致'] += (valid['run_status']!='completed' or actual['spectre_status']!='completed'
            or not flag(actual['include_in_formal_stage4']) or any(not flag(valid[k]) for k in
            ('dc_success','ac_success','ac_data_pass','op_data_pass','frequency_grid_pass'))
            or any(actual[k]!=valid[k] for k in ('run_status','ac_data_pass','op_data_pass','numeric_op_pass')))
        numeric = (all(valid[k]=='pass' for k in RULES) and valid['region_pass'] in ('pass','unknown')
                   and 'MODEL_RANGE' not in valid['failure_reason'] and valid['run_status']=='completed')
        op_pass += flag(valid['numeric_op_pass'])
        bad['Numeric OP 规则标签不符'] += numeric!=flag(valid['numeric_op_pass'])
        if ac_valid[i]:
            independent = response_metrics(freq,response[i],top)
            bad['频响指标独立复算不符'] += any(not (
                math.isclose(float(metrics[k]),v,rel_tol=2e-10,abs_tol=1e-10)
                if k.endswith('_db') and v is not None and metrics[k] else same(metrics[k],v))
                for k,v in independent.items())
    audit.check('无额外尝试链', len(by_slot), severity='P1')
    for name in ('原始冻结槽位及拓扑/批次/组/split','技术失败链、重复候选或备用归属',
                 '正式 SI 参数或实际接受候选错位','正式 AC/OP 状态不一致',
                 'Numeric OP 规则标签不符','频响指标独立复算不符'):
        bad.setdefault(name,0)
    for name,count in bad.items():
        audit.check(name,count,tested=len(ids),severity='P0' if '错位' in name else 'P1')
    historical = history(stage,top,fields,audit)
    audit.check('参数向量组内重复', len(actual_vectors)-len(set(actual_vectors)),severity='P0')
    audit.check('与 Stage 4A/B 参数完全重复', len(set(actual_vectors)&historical),severity='P0')
    opposite = 'blind' if split=='development' else 'development'
    other_rows = frozen[opposite]+[r for r in frozen['reserve'] if r['reserve_for']==opposite]
    audit.check('与另一身份冻结候选/备用参数相交',
        len(set(actual_vectors)&{values(r['parameters_si'],fields) for r in other_rows}),severity='P0')
    audit.check('正式组配额及计划逐批冻结一致', Counter(r['sampling_group'] for r in manifest)!=
        Counter(r['group'] for r in originals) or plan['count']!=n or plan['split']!=split or any(
        plan['batches'].get(b)!=[r for r in originals if r['batch_id']==b] for b in expected))
    audit.check('检查点批次集合', len(expected^checkpoints), tested=len(checkpoints))
    attempts_by_batch = defaultdict(list)
    for a in attempts:
        attempts_by_batch[a['batch_id']].append(a)
    offset, committed, reserve_prefix = 0, 0, Counter()
    for b in sorted(expected):
        cp = out/'_checkpoints'/b
        data = dict(topology=top,split=split,batch=b,planned=500,committed=False)
        try:
            cs = read(cp/'summary.json')
            bh, bt, bf, ba = payload(cp/'data')
            count = len(bt['parameters'])
            group_attempts = attempts_by_batch[b]
            initial_reserve = dict(reserve_prefix)
            reserve_prefix.update(e['sampling_group'] for e in group_attempts if e['attempt_number']>1)
            stats = count_outputs(bt['sampling_manifest'],group_attempts)
            valid_count = sum(flag(r['ac_data_pass']) for r in bt['validation'])
            data.update(stats,op_complete=sum(flag(r['op_data_pass']) for r in bt['validation']),
                ac_valid=valid_count,published=count,committed=True,
                spectre_success=sum(e['execution']['status']=='completed' and
                                    e['execution'].get('returncode')==0 for e in group_attempts))
            start, stop = offset, offset+count
            merged = all(bt[t]==rows[t][start*len(devices):stop*len(devices)] if t=='mos_op'
                         else bt[t]==rows[t][start:stop] for t in TABLES) and all(
                         np.array_equal(ba[k],arrays[k][start:stop]) for k in arrays)
            pinned = (hashed(cp/'data',cs['data_sha256'],DATA) and read(out/'_plans'/(b+'.json'))['slots']
                      ==[r for r in originals if r['batch_id']==b])
            counts_match = all(cs[k]==v for k,v in stats.items()) and cs['reserve_used']==dict(reserve_prefix)
            work = out/'_work_tmp'/b
            state = read(work/'state.json')
            local_chains = defaultdict(list)
            for attempt in group_attempts:
                local_chains[attempt['frozen_uid']].append(attempt['parameters']['sample_id'])
            states_match = (state['initial_used']==initial_reserve and state['used']==dict(reserve_prefix)
                and state['next_slot']==len(bt['sampling_manifest']) and not state['attempts']
                and state['accepted']==[dict(sample_id=r['sample_id'],failed=local_chains[r['frozen_uid']][:-1])
                                        for r in bt['sampling_manifest']]
                and {p.stem for p in (work/'records').glob('*.json')}==
                    {a['parameters']['sample_id'] for a in group_attempts}
                and (work/'ocean_console.log').is_file())
            audit.check('批次合并与校验/'+b, not (merged and bh==headers and np.array_equal(freq,bf)
                and pinned and cs['attempts']==group_attempts and cs['batch_id']==b and counts_match and states_match
                and count==500 and valid_count==500
                and all(r['batch_id']==b for r in bt['sampling_manifest'])),
                tested=count,severity='P0' if not merged else 'P1')
            offset=stop
            committed+=1
        except (FileNotFoundError, ValueError, KeyError, OSError) as exc:
            audit.check('批次无法核查/'+b,1,evidence=type(exc).__name__)
        audit.batches.append(data)
    stats = count_outputs(manifest,attempts)
    audit.check('发布汇总与逐记录账目', offset!=len(ids) or any(summary[k]!=v for k,v in stats.items())
        or summary['topology']!=top or summary['split']!=split or summary['stage']!='stage4c'
        or summary['frequency_points']!=len(freq) or summary['integrity_verified'] is not True
        or summary['reserve_used']!=dict(used)
        or summary['additional_attempt_count']!=stats['actual_attempt_count']-n
        or summary['attempt_budget_exceeded']!=(stats['actual_attempt_count']-n>50))
    audit.check('额外仿真预算监控',stats['actual_attempt_count']-n>50,severity='P2')
    compatibility(audit,stage,out,headers,freq,arrays,spec,topology,cfg)
    entry = TOPOLOGIES[top]
    if os.name == 'nt' and 'fcntl' not in sys.modules:
        # The Stage 4B files import POSIX locking for their CLI. The pure
        # collector and renderer use no locking. Expose no lock functions.
        sys.modules['fcntl'] = types.ModuleType('fcntl')
    adapter = importlib.import_module(entry+'_stage4c')
    binding = read(out/'_plans/bindings.json')
    print(f'{top} {split}: checking {len(attempts)} raw attempts',flush=True)
    raw = collect_raw(audit,out,cfg,topology,adapter,rows,response,freq,attempts,binding)
    pending = out/'_final_pending'
    if pending.is_dir():
        coherent = all(not (pending/f).is_file() or sha(pending/f)==sha(out/f)
                       for f in ('summary.json','attempts.json'))
        audit.check('发布暂存目录仍在',1,evidence='留存内容与发布一致' if coherent else '内容与发布不一致',
                    severity='P2' if coherent else 'P1',remedy='归档旁路暂存目录，保留正式发布及原证据。')
    work_batches = {p.name for p in (out/'_work_tmp').glob(f'{split}_*') if p.is_dir()}
    audit.check('无额外未提交工作批次',len(work_batches-expected),tested=len(work_batches))
    remnants = sum(p.is_dir() for p in (out/'_work_tmp').rglob('psf'))
    audit.limitation('PSF 工作目录留存', f'{remnants} 个 PSF 目录，原始 TSV 支持独立复算。', 'INFO')
    if not Path('/proc/sys/kernel/random/boot_id').is_file():
        audit.limitation('Linux 进程存活', '本机不能核实 Linux PID，核查的是已落盘发布与完成证据。')
    return dict(stats, published=len(ids), ac_valid=int(ac_valid.sum()), checkpoints=committed,
                planned_batches=len(expected), op_complete=raw['op_complete'],
                raw_ac=raw['raw_ac'], raw_op=raw['raw_op'],spectre_success=raw['spectre_success'],
                numeric_op_fail=len(ids)-op_pass)


def count_outputs(manifest, attempts):
    return dict(planned_count=len(manifest),actual_attempt_count=sum(e['launch_count'] for e in attempts),
        attempted_count=len({e['actual_uid'] for e in attempts}),
        technical_failure_count=sum(bool(e['technical_reason']) for e in attempts),
        replacement_count=sum(e['attempt_number']>1 for e in attempts),
        ac_valid_count=sum(flag(r['ac_data_pass']) for r in manifest),
        numeric_op_pass_count=sum(flag(r['numeric_op_pass']) for r in manifest),
        sampling_group_counts=dict(Counter(r['sampling_group'] for r in manifest)))


def blind_dirs(private, top):
    candidates = [private/'stage4c'/top,private/top/'stage4c',private/'stage4c_runs'/top]
    candidates += [p.parent for p in private.rglob('summary.json') if
                   top in p.parts and p.parent.name not in ('_final_pending','data')
                   and not {'_checkpoints','_work_tmp','_raw_batches'}.intersection(p.parts)]
    return sorted({p.resolve() for p in candidates if p.is_dir()})


def csv_report(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def check_consumer(project, audit, out):
    """Exercise the existing development reader without entering its merge path."""
    if audit.split != 'development' or not (project.parent/'demo/prepare_dataset.py').is_file():
        return
    sys.path.insert(0,str(project.parent/'demo'))
    try:
        consumer = importlib.import_module('prepare_dataset')
        source = consumer.old.Source(audit.scope,'4C',out,out/'data',out)
        block = consumer.old.load_block(source)
        audit.check('现有底层开发读取器', len(block.issues),tested=len(block.index),severity='P2')
        try:
            consumer.design(block,read(out/'sampling_plan.json'))
        except (AttributeError, KeyError, ValueError, TypeError) as exc:
            audit.check('现有合并器采样计划输入',1,
                        evidence=f'demo/prepare_dataset.py::design: {type(exc).__name__}: {exc}',
                        severity='P2',remedy='以冻结配置的组参数界限适配新计划，将开发配额设为 4,500，并保持私有盲测独立。')
            audit.formats.append(dict(topology=audit.scope,file='sampling_plan.json (demo design)',
                                      status='CONSUMER_BLOCKED',added='groups 为组名到整数计数'))
        # Read-only probe of the separate aggregate-count gate in assemble().
        if len(block.index) != 5000:
            audit.limitation('现有合并器数量门槛', 'assemble() 仍要求 Stage 4C 等于 5,000 行，实有 4,500 开发行。',
                             'CONSUMER_BLOCKED')
    except (ImportError, OSError, KeyError, ValueError) as exc:
        audit.limitation('现有底层开发读取器', type(exc).__name__)
    finally:
        sys.path.pop(0)


def write_report(output, data, checks, issues):
    dev = [r for r in data['topologies'] if r['split']=='development']
    blind = [r for r in data['topologies'] if r['split']=='blind']
    available = sum(r.get('ac_valid') or 0 for r in dev)
    accepted = data['global_status']!='FAIL' and all(r['status'].startswith('PASS') for r in dev)
    lines = ['# Stage 4C 四拓扑工程验收', '',
        f'在本地共享工程成果中核查了 {available:,} 条 Development AC 有效记录。'
        + ('四套开发发布均通过工程验收，可进入仅使用 Development 的研究分析。'
           if accepted else '至少一项校验尚未通过，具体证据见问题表。'),
        '', '## 逐拓扑结果', '',
        '| 拓扑 | Development | 批次 | 不同候选 / 启动 | Spectre 成功 | 技术失败 / 补位 | AC / OP 完整 | 正式发布 | Numeric OP Pass / Fail | Blind Test |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---|']
    for r,b in zip(dev,blind):
        get = lambda k: r.get(k,'—')
        lines.append(f'| {r["topology"]} | {r["status"]} | {get("checkpoints")}/9 | '
            f'{get("attempted_count")} / {get("actual_attempt_count")} | {get("spectre_success")} | '
            f'{get("technical_failure_count")} / {get("replacement_count")} | '
            f'{get("ac_valid")} / {get("op_complete")} | {get("published")} | '
            f'{get("numeric_op_pass_count")} / {get("numeric_op_fail")} | {b["status"]} ({b["published"]}) |')
    lines += ['', 'Development 计划为每拓扑 9 批，每批 500。盲测计划为每拓扑 1 批、500 条。'
        '正式盲测状态来自当前统一路径与已知旧路径的输出检查。普通 Numeric OP 未通过仍保留在发布数据。',
        '', '## 检查证据', '',
        '- 按真实冻结 JSONL 字节和每拓扑 canonical 字节分别校验 SHA-256。核对 UID、组配额、固定批次、SI 边界、W/L 网格、备用归属和备用顺序。'
        '开发与盲测的冻结计划和备用参数向量互斥。逐条对齐正式参数、冻结 UID、实际 UID、原始输入及尝试记录。',
        '- 校验六张 CSV、频率文件、NPZ、元数据、尝试清单和批次哈希。按发布顺序逐行比对检查点及正式输出，MOS 粒度为样本与实例。核查工作状态、尝试链及启动次数。',
        '- 用存档四端口 TSV 独立计算复数差分传递函数，对比正式 NPZ。逐行从复数数组复算已有响应指标。用现有 Stage 4B 纯提取函数从 DC TSV 重算 OP 表和规则标签。',
        '- AC 网格为 float64，100 kHz 至 100 GHz，每 decade 200 点，共 1,201 点。频率网格与 Stage 4B 一致性、数组形状与原始键列在 data_integrity.csv。',
        '- 校验实际 deck 与存档绑定所渲染的 deck、固定电路条件、Stage 4B 模板和映射，以及当前源码与运行锁。'
        'Windows 上仅调用纯读取与渲染函数。POSIX 锁模块的兼容占位不提供锁操作。',
        '- 参数重复检查读取真实 Stage 4A/B 参数表。SD-CTLE 的 Stage 4A 使用两个已提交检查点。公开数据和 demo 的文本及 NPZ 标识扫描只记录数量。',
        '', '## 工程问题与下一阶段', '']
    for item in issues:
        if item['split']=='blind':
            continue
        lines.append(f'- **{item["severity"]} · {item["topology"]}** {item["check"]}（{item["count"]}）'
                     f'。{item["evidence"]}。{item["remedy"]}'.rstrip('。')+'。')
    if accepted:
        lines += ['', '当前证据未要求重仿真任何 Development 样本或批次。发布暂存目录属于可单独处理的残留。'
            'CSV 和 NPZ 沿用 Stage 4B 数据契约，采样清单追加五个追溯字段。',
            '', '研究分析可以基于已验收的 Development 数据启动。现有 demo 合并入口须先适配组计数和冻结边界，'
            '并把开发配额改为 4,500，待经独立验证后再做整合。盲测保持独立。']
    limits = [r for r in checks if r['status']=='NOT_VERIFIED' and r['evidence']]
    lines += ['', '## 验证边界', '',
        '核查的是已落盘运行结果。仅用现有 Spectre、OCEAN 日志和提取记录验证执行证据。'
        '正常清理的 PSF 不作为缺件。未启动仿真、未发布、未清理、未合并数据。']
    for evidence in sorted({r['evidence'] for r in limits}):
        lines.append('- '+evidence)
    lines += ['', '## 重跑', '', '在仓库根目录执行', '', '```powershell',
        'python -B -X utf8 Inverse-main/script/audit_stage4c.py', '```', '',
        '明细见同目录 audit_summary.json、topology_acceptance.csv、batch_acceptance.csv、'
        'data_integrity.csv、format_compatibility.csv 和 issue_list.csv。']
    (output/'audit_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def run(project, output):
    checks, issues, batches, formats, topologies = [], [], [], [], []
    global_audit = Audit('ALL','shared')
    plans = frozen_inputs(project,global_audit)
    check_privacy(project,plans,global_audit)
    stage = project/'dataset/setup/stage4'
    private = stage/'stage4c_preflight/private_blind'
    for top,(spec,frozen) in plans.items():
        for split in SIZES:
            audit = Audit(top,split)
            dirs = blind_dirs(private,top) if split=='blind' else [stage/top/'stage4c']
            result = dict(published=0)
            if not dirs and split=='blind':
                status = 'NOT_RUN'
                audit.limitation('盲测正式及历史输出定位','',status)
            elif len(dirs)!=1:
                audit.check('多个可能的盲测输出目录',len(dirs),severity='P1')
                status='NOT_VERIFIED'
            else:
                try:
                    result = audit_stream(project,top,split,dirs[0],spec,frozen,audit)
                    check_consumer(project,audit,dirs[0])
                except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
                    audit.check('验收中断',1,evidence=type(exc).__name__+
                        (f': {exc}' if split=='development' else ''),
                        remedy='补齐或核对引用的文件和字段后重跑审计。')
                status = audit.verdict()
            result.pop('sampling_group_counts',None)
            if split=='blind':
                result = dict(published=result.get('published',0))
                audit.batches[:] = [dict(topology=top,split=split,batch=r['batch'],
                    committed=r['committed'],published=r.get('published',0)) for r in audit.batches]
                audit.formats.clear()
            topologies.append(dict(topology=top,split=split,status=status,
                                   issue_count=sum(r['count'] for r in audit.issues),**result))
            checks.extend(audit.checks); issues.extend(audit.issues)
            batches.extend(audit.batches); formats.extend(audit.formats)
            print(f'{top} {split}: {status}, published={result.get("published")}',flush=True)
    checks = global_audit.checks + checks
    issues = global_audit.issues + issues
    data = dict(topologies=topologies,global_status=global_audit.verdict(),
                severity_counts=dict(Counter(r['severity'] for r in issues)),
                python=os.sys.version.split()[0],numpy=np.__version__)
    output.mkdir(parents=True,exist_ok=True)
    (output/'audit_summary.json').write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    for name,values_ in [('topology_acceptance',topologies),('batch_acceptance',batches),
                         ('format_compatibility',formats),('data_integrity',checks),('issue_list',issues)]:
        csv_report(output/(name+'.csv'),values_)
    write_report(output,data,checks,issues)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    default_project = Path(__file__).resolve().parents[1]
    p.add_argument('--project',type=Path,default=default_project)
    p.add_argument('--output',type=Path)
    args = p.parse_args()
    project = args.project.resolve()
    output = (args.output or project/'reports/stage4c_acceptance').resolve()
    if output.is_relative_to(project/'dataset'):
        p.error('Output must be outside the source dataset tree')
    run(project,output)
