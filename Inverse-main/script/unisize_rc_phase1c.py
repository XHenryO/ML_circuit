"""UniSize Model B Phase 1C. Fixed REG-01 AB validation designs for CTLE-RC. Linux Python 3.6+ with the Stage 4C Cadence environment."""

import argparse
from collections import Counter, defaultdict
import copy
import hashlib
import importlib
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path

import numpy as np

import stage4c_batch_support as base
from stage4c_batch_support import atomic, hash_files, quiet, read_json, require, save, sha

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EXPERIMENT = ROOT / 'dataset/setup/inverse/unisize_phase1c'
EXPERIMENT_ID = 'UNISIZE-RC-PHASE1C'
RUN = 'run_reg01_s44_20261221'
TOP = 'CTLE-RC'
DEFAULT = HERE / 'unisize_rc_phase1c_candidates.json'
DIGEST = 'd6e47cc3191d1e84cb4c05225818b811b23507c00c01e617716e1dd2a9c4e27c'
EXTRACTORS = {TOP: '0c0ba38d218db14351bc1766c132aaab727c340d07b390bcc5b4538b28356665'}
MODELS = {
    'S0': ('R0', 'best_freq.pt', 44, 256, .003),
    'S1': ('R2', 'best_param.pt', 56, 256, .2),
    'S2': ('R2', 'best_freq.pt', 203, 256, .2),
    'S3': ('R6', 'best_freq.pt', 175, 128, .1),
}
TRACE = ('experiment_id run_id candidate_uid target_uid target_sample_id target_index target_row '
         'prediction_row difficulty target_numeric_op_pass method model_id trial variant seed '
         'checkpoint checkpoint_epoch checkpoint_sha256 state_sha256 config_sha256 prediction_sha256 '
         'projection_box').split()
FIELDS = 'w_finger_m l_m rl_ohm rs_ohm cs_f ibias_a rlf_ohm clf_f'.split()
UNITS = ['m', 'm', 'ohm', 'ohm', 'F', 'A', 'ohm', 'F']
FATAL = re.compile(r'(?m)^(?:PSF_OPEN_ERROR|RESULT_ENUM_ERROR|DC_RESULT_MISSING|'
                   r'OP_RESULT_MISSING|AC_RESULT_MISSING|DC_EXTRACT_ERROR|OP_EXTRACT_ERROR|'
                   r'AC_EXTRACT_ERROR|OP_PATH_MISSING|BIAS_NONNUMERIC|BIAS_READ_ERROR|BIAS_SOURCE_MISSING)\b')


def validate(doc):
    rows = doc['candidates']
    require(doc['run_id'] == RUN and doc['experiment_id'] == EXPERIMENT_ID and
            doc['topology'] == TOP and doc['source'] == 'UNISIZE-AB-REG-01/reg01'
            and len(rows) == 160 and set(doc['models']) == set(MODELS), 'Wrong experiment')
    require(doc['parameter_order'] == FIELDS and doc['units'] == UNITS and
            doc['steps'] == [1e-8, 1e-9] + [0.0]*6, 'Wrong RC schema')
    targets = {}
    for i, c in enumerate(rows):
        model = 'S%d' % (i % 4)
        j = i // 4 + 1
        cid = 'USRC_%s_%04d' % (model, j)
        require(c['candidate_uid'] == cid and c['target_index'] == j and c['model_id'] == model,
                'Expected candidate ' + cid)
        require((c['variant'], c['checkpoint'], c['checkpoint_epoch'], c['hidden_dim'],
                 c['dropout']) == MODELS[model] and c['seed'] == 44 and c['trial'] == 'O2_F1'
                and c['method'] == 'O2_F1_' + model and c['run_id'] == RUN
                and c['experiment_id'] == EXPERIMENT_ID and c['topology'] == TOP
                and all(c[k] == v for k, v in doc['models'][model].items()), 'Model linkage ' + cid)
        stage, sid = c['stage'], c['target_sample_id']
        require(stage in ('4A', '4B') and c['target_uid'] ==
                'CTLE-RC|%s|stage4/CTLE-RC/stage%s/data|%s' % (stage, stage.lower(), sid)
                and c['target_row'] == c['prediction_row'] and 0 <= c['target_row'] < 500,
                'AB validation linkage ' + cid)
        key = (c['target_uid'], c['target_row'], c['difficulty'], c['target_numeric_op_pass'],
               c['source_group'])
        require(targets.setdefault(j, key) == key, 'Unpaired target ' + cid)
        require(c['parameter_order'] == FIELDS and c['units'] == UNITS and
                set(c['parameters_si']) == set(FIELDS), 'SI schema ' + cid)
        box = doc['boxes'][c['projection_box']]
        require(len(box) == 8 and c['projection_box'].split('/')[0] in ('4A', '4B'),
                'Invalid AB projection box ' + cid)
        for k, name in enumerate(FIELDS):
            x = c['parameters_si'][name]
            lo, hi = box[k]
            require(math.isfinite(x) and x > 0 and
                    max(lo, doc['lower'][k])*(1-1e-10) <= x <= min(hi, doc['upper'][k])*(1+1e-10),
                    'Outside frozen RC box ' + cid + '/' + name)
            step = doc['steps'][k]
            if step:
                require(abs(x/step-round(x/step)) < 1e-7, 'Off grid ' + cid + '/' + name)
    require(len({v[0] for v in targets.values()}) == len({v[1] for v in targets.values()}) == 40
            and Counter(v[2] for v in targets.values()) == Counter(Regular=32, Difficult=8),
            'Target coverage')
    return rows


def candidates(manifest):
    raw = manifest.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == DIGEST, 'Changed Phase 1C manifest: ' + str(manifest))
    doc = json.loads(raw.decode('utf8'))
    return validate(doc), doc['production']


def verify_deck(driver, deck, point):
    require(deck.count('acResp ac start=100k stop=100G dec=200') == 1
            and 'temp=27 tnom=27 reltol=1e-3 vabstol=1e-6 iabstol=1e-12' in deck, 'AC/TT options')
    # Fingerprint every non-parameter line against archived Step 4A input decks.
    body = '\n'.join(x for x in deck.splitlines() if not x.startswith('parameters '))
    require(hashlib.sha256(body.encode('utf8')).hexdigest() == driver.circuit_sha256,
            'Circuit differs from Step 4A')
    declarations = {}
    for line in deck.splitlines():
        if line.startswith('parameters '):
            for symbol, value in re.findall(r'(\w+)\s*=\s*(\S+)', line):
                require(symbol not in declarations, 'Duplicate symbol ' + symbol)
                declarations[symbol] = value
    for spec in driver.topology['parameters']:
        field = spec['field']
        require(float(declarations[spec['netlist']]) == point[field], 'Deck mismatch ' + field)
    for key, expected in (('Vdd', .9), ('Vin', .5), ('Vdc', .5), ('CL', 40e-15)):
        require(float(declarations[key]) == expected, key)
    # Compare unescaped terminal names to the frozen ADE port and device maps.
    lines = deck.replace('\\', '').splitlines()
    ports = driver.topology['ports']
    for device in driver.topology['devices']:
        name = device['name']
        tokens = next(x for x in lines if x.startswith(name + ' ('))
        geom = 's' if name in ('M6', 'M7') else ''
        pins = ' '.join(device[t] for t in 'dgsb')
        require(tokens.startswith('%s (%s) nmos_rf_ulvt_nw ' % (name, pins)) and
                {'multi=1', 'nr=8', 'wr=W'+geom, 'lr=L'+geom} <= set(tokens.split()),
                'MOS geometry/pins ' + name)
    for side, phase in (('p', '0'), ('n', '180')):
        source = next(x for x in lines if '(%s 0) vsource' % ports['in_'+side] in x)
        require({'phase='+phase, 'mag=Vdc', 'dc=Vin'} <= set(source.split()), 'Input polarity')
        for part in ('resistor r=RL', 'capacitor c=CL'):
            require(any(x.endswith(part) and ports['out_'+side] in x for x in lines), 'Load ' + side)
    required = ['RS (net1 net2) resistor r=Rs', 'CS (net1 net2) capacitor c=CS',
                'I8 (net1 0) isource dc=ibias type=dc', 'I9 (net2 0) isource dc=ibias type=dc',
                'V0 (vdd! 0) vsource dc=Vdd type=dc mag=0', 'dcOp dc',
                'dcOpInfo info what=oppoint where=rawfile']
    required += ['RLF (net1 net5) resistor r=RLF', 'CLF (net5 net2) capacitor c=CLF',
                 'RL1 (vdd! Vout+) resistor r=RL', 'RL2 (vdd! Vout-) resistor r=RL',
                 'CL (Vout+ 0) capacitor c=CL', 'CL2 (Vout- 0) capacitor c=CL']
    for item in required:
        require(lines.count(item) == 1, 'Missing/duplicate ' + item)


def prepare(manifest, offline, status_only=False):
    stem, name = 'ctle_rc', TOP
    rows, production = candidates(manifest)
    if offline and os.name == 'nt':
        sys.modules.setdefault('fcntl', types.ModuleType('fcntl'))
    adapter = importlib.import_module(stem + '_stage4c')
    config = HERE / (stem + '_stage4c_v01.json')
    spec = read_json(config)
    require(spec['topology'] == name and spec['entry'] == stem+'_stage4c',
            'Wrong topology adapter')
    driver = base.BatchDriver(adapter, config, 'inverse', EXPERIMENT / RUN / name)
    cfg, driver.topology = driver.reference_metadata()
    driver.circuit_sha256 = production['circuit_sha256']
    require(driver.spec['reference_sha256'] == production['reference'], 'Stage 4B reference identity')
    require(driver.out.resolve() == driver.out and not driver.out.is_symlink(),
            'Redirected Phase 1C path')
    require([x['field'] for x in driver.topology['parameters']] == FIELDS and
            driver.spec['fields'] == FIELDS and
            [x['netlist'] for x in driver.topology['parameters']] ==
            ['W', 'L', 'RL', 'Rs', 'CS', 'ibias', 'RLF', 'CLF'], 'RC variable mapping')
    if status_only:
        return driver, rows
    driver.lines, driver.names = driver.bindings(offline=offline)
    adapter.configure(cfg)
    require(cfg['corner'] == 'TT' and cfg['model_section'] == 'top_tt' and
            cfg['temperature_c'] == cfg['tnom_c'] == 27, 'Circuit identity')
    mapping = (driver.reference/'mapping.il').read_text(encoding='utf8')
    require('ctlePorts=list("net3" "net4" "Vout+" "Vout-")' in mapping, 'AC mapping')
    model = cfg['provenance']['resolved_model_files'][0]
    for c in rows:
        point = c['parameters_si']
        p = dict(point, sample_id=c['candidate_uid'])
        deck = adapter.render(driver.lines, driver.names, p, driver.topology)
        require('include "%s" section=top_tt' % model['path'] in deck, 'PDK binding')
        verify_deck(driver, deck, p)
    hashes = driver.code_hashes()
    require(hashes == production['scripts'], 'Step 4A dependency mismatch: ' +
            str(sorted(k for k in set(hashes) | set(production['scripts'])
                       if hashes.get(k) != production['scripts'].get(k))))
    return driver, rows


def ocean_script(driver, paths):
    # Keep the complete production extraction procedures, replacing only the LHS dispatcher.
    source = HERE / (driver.spec['entry'] + '.ocn')
    procedures, marker, _ = source.read_text(encoding='utf-8').partition('procedure(ctle4cCall(')
    require(marker and hashlib.sha256(procedures.encode('utf8')).hexdigest() == EXTRACTORS[driver.top],
            'Changed production OCN extraction procedures: ' + str(source))

    def quoted(path):
        return '"' + str(path).replace('\\', '\\\\').replace('"', '\\"') + '"'

    body = [procedures, 'procedure(step4aExtract()', '  let((result port)',
            '    load(%s)' % quoted(driver.reference / 'mapping.il')]
    for path in paths:
        body.extend(['    result=errset(ctleExtract(%s) t)' % quoted(path),
                     '    port=outfile(%s)' % quoted(path / 'extracted.txt'),
                     '    fprintf(port "%s\\n" if(result then "pass" else "fail"))',
                     '    close(port)'])
    body.extend(['    0', '  )', ')', 'step4aResult=errset(step4aExtract() t)',
                 'exit(if(step4aResult then car(step4aResult) else 1))', ''])
    return '\n'.join(body)


def extract(driver, work, lock):
    script = work / 'fixed.ocn'
    atomic(script, ocean_script(driver, [work]).encode('utf-8'))
    with (work / 'ocean_console.log').open('ab') as stream:
        proc = subprocess.Popen(['ocean', '-nograph', '-restore', str(script)], cwd=str(work),
                                env=driver.adapter.cadence_env(), stdout=stream, stderr=subprocess.STDOUT,
                                start_new_session=True, pass_fds=(lock.fileno(),))
        save(driver.out / '_ocean.json', base.process_id(proc.pid))
        status = proc.wait()
    quiet(driver.out, wait=120)
    require(status == 0 and (work/'extracted.txt').is_file() and
            (work/'extracted.txt').read_text().strip() in ('pass', 'fail'),
            'OCEAN stopped. Check %s/ocean_console.log and resume the same command.' % work)
    save(work/'ocean_done.json', dict(marker=sha(work/'extracted.txt')))


def collect(driver, path, point, launches):
    execution = read_json(path / 'execution.json')
    record = dict(sample_id=point['sample_id'], launch_count=launches, execution=execution,
                  deck_sha256=sha(path / 'input.scs'), technical_reason=None)
    if execution['status'] != 'completed':
        record['technical_reason'] = 'SPECTRE_' + execution['status'].upper()
        return record
    if not (path/'psf').is_dir():
        record.update(technical_reason='PSF_MISSING')
        return record
    if not (path/'extraction.log').exists():
        record.update(technical_reason='EXTRACTION_LOG_MISSING')
        return record
    try:
        found, mos, circuit, valid, response = driver.adapter.collect(path, driver.topology)
    except (ValueError, UnicodeError, OverflowError) as error:
        record.update(technical_reason='EXTRACTION_PARSE_ERROR', detail=str(error))
        return record
    require(found == point, 'Collector changed SI values')
    driver.adapter.numeric(valid)
    logs = '\n'.join((path / n).read_text(errors='replace') for n in
                     ('extraction.log', 'spectre.log', 'console.log') if (path / n).is_file())
    marker = path / 'extracted.txt'
    ok = marker.exists() and marker.read_text().strip() == 'pass' and not FATAL.search(logs)
    reason = base.technical_failure(execution, ok, valid, response, logs)
    if not reason and not driver.adapter.complete_op(mos, circuit, driver.topology):
        reason = 'OP_FIELDS_MISSING'
    if reason:
        record.update(technical_reason=reason, validation=valid)
        return record
    require([m['device_name'] for m in mos] == [d['name'] for d in driver.topology['devices']],
            'MOS order mismatch')
    record.update(validation=valid, mos_op=mos, circuit_op=circuit,
                  response_metrics=driver.adapter.metrics(point['sample_id'], response),
                  diagnostics_retained=bool((path/'extraction.log').read_text().strip()
                                            or execution.get('recovered') or launches > 1))
    with io.BytesIO() as stream:
        np.save(stream, response, allow_pickle=False)
        atomic(path / 'response.npy', stream.getvalue())
    record['response_sha256'] = sha(path / 'response.npy')
    return record


def checked_record(path, cid):
    rec = read_json(path/'record.json')
    digest = rec.pop('record_sha256')
    require(digest == hashlib.sha256(base.canonical([rec])).hexdigest() and
            rec['sample_id'] == cid and rec['manifest_sha256'] == DIGEST and
            rec['deck_sha256'] == sha(path/'input.scs') and
            rec['execution'] == read_json(path/'execution.json'), 'Checkpoint changed ' + cid)
    if not rec['technical_reason']:
        require(sha(path/'response.npy') == rec['response_sha256'], 'AC changed ' + cid)
    return rec


def execute(driver, batch, c, lock):
    cid = c['candidate_uid']
    path = driver.raw(batch, cid)
    if batch == 'fixed' and not (path/'record.json').exists():
        require(not driver.raw('retry', cid).exists(), 'Missing original attempt ' + cid)
    if (path/'record.json').exists() or (path/'execution.json').exists():
        require(all((path/n).is_file() for n in ('parameters.json', 'input.scs')),
                'Missing checkpoint inputs ' + cid)
    path, point = driver.attempt(batch, dict(c, candidate_id=cid))
    if (path/'record.json').exists():
        return checked_record(path, cid)
    # Each directory is one launch only. Never overwrite an interrupted Spectre run.
    execution = path/'execution.json'
    # The legacy Path writer writes execution.json in place. Preserve a torn
    # file before recovering from the terminal log, after the process guard.
    if execution.exists():
        try:
            read_json(execution)
        except json.JSONDecodeError:
            prior = Path(tempfile.mkdtemp(prefix='torn_', dir=str(path)))
            execution.rename(prior/execution.name)
    if not execution.exists() and any((path/n).exists() for n in ('console.log', 'spectre.log', 'psf')):
        log = path/'spectre.log'
        done = log.exists() and re.search(r'Spectre\s+(?:completes|completed)\s+with\s+0\s+errors?\b',
                                         log.read_text(errors='replace'), re.I)
        ok = done and (path/'psf').is_dir()
        save(execution, dict(status='completed' if ok else 'interrupted',
                             seconds=None, returncode=0 if ok else None, recovered=True))
    if not execution.exists():
        require(not any((path/n).exists() for n in ('response.npy', 'ocean_done.json', 'ac.tsv')),
                'Extraction found without execution evidence ' + cid)
        driver.adapter.simulate(path, driver.out)
    state = read_json(execution)
    if state['status'] == 'completed' and (path/'psf').is_dir():
        print('[%s] %s Spectre completed. Reading PSF' % (driver.top, cid), flush=True)
        marker = path/'ocean_done.json'
        if not marker.exists():
            partial = [path/n for n in ('dc.tsv', 'ac.tsv', 'extraction.log', 'extracted.txt')
                       if (path/n).exists()]
            if partial:
                prior = Path(tempfile.mkdtemp(prefix='partial_', dir=str(path)))
                for f in partial:
                    f.rename(prior/f.name)
            extract(driver, path, lock)
        require(read_json(marker)['marker'] == sha(path/'extracted.txt'), 'Extraction marker changed')
    rec = collect(driver, path, point, 1)
    rec['manifest_sha256'] = DIGEST
    rec['record_sha256'] = hashlib.sha256(base.canonical([rec])).hexdigest()
    save(path/'record.json', rec)
    return checked_record(path, cid)


def simulate(driver, rows, lock):
    attempts = {'fixed': {}, 'retry': {}}
    started = time.monotonic()
    for i, c in enumerate(rows, 1):
        cid = c['candidate_uid']
        prefix = '[%s] [%02d/%d] %s %s' % (driver.top, i, len(rows), cid, c['model_id'] + '/' + c['checkpoint'])
        for batch in ('fixed', 'retry'):
            path = driver.raw(batch, cid)
            cached = (path/'record.json').exists()
            print(prefix, batch, 'checking checkpoint' if cached else 'running', flush=True)
            rec = execute(driver, batch, c, lock)
            attempts[batch][cid] = rec
            if rec['technical_reason']:
                print(prefix, rec['technical_reason'], path, flush=True)
                continue
            op = str(rec['validation']['numeric_op_pass']).lower()
            label = 'PASS' if op in base.TRUE else 'UNKNOWN' if op == 'unknown' else 'FAIL'
            print(prefix, 'AC verified, Numeric OP', label, flush=True)
            break
        print(prefix, 'verified' if cached else 'saved',
              'done=%d/%d elapsed=%.1fs' % (i, len(rows), time.monotonic()-started), flush=True)
    return attempts


def result_status(reason, numeric):
    if reason == 'AC_INVALID':
        return 'AC_INVALID'
    if reason in ('OP_FIELDS_MISSING', 'OP_OR_EXTRACTION_INCOMPLETE'):
        return 'OP_INVALID'
    if reason:
        return 'TECHNICAL_FAILURE'
    if str(numeric).lower() in base.TRUE:
        return 'SUCCESS'
    if str(numeric).lower() in ('false', '0', 'fail'):
        return 'NUMERIC_OP_FAIL'
    return 'NUMERIC_OP_UNKNOWN'


def publish(driver, rows, attempts, manifest_hash):
    tables = {key: [] for key in base.TABLES}
    responses, successful = [], []
    schema = dict(driver.schema)
    extra = TRACE + ('launch_count technical_reason technical_success source_stage deck_sha256 '
                     'first_technical_reason result_status dc_operating_valid diagnostics_path').split()
    schema['sampling_manifest'] = list(dict.fromkeys(schema['sampling_manifest'] + extra))
    for c in rows:
        cid = c['candidate_uid']
        chain = [(b, attempts[b][cid]) for b in ('fixed', 'retry') if cid in attempts[b]]
        require(chain and chain[0][0] == 'fixed' and
                (len(chain) == 2) == bool(chain[0][1]['technical_reason']), 'Retry chain ' + cid)
        for attempt, saved in chain:
            require(checked_record(driver.raw(attempt, cid), cid) == saved,
                    'Record changed before publication ' + cid)
        batch, rec = chain[-1]
        path = driver.raw(batch, cid)
        valid = rec.get('validation', {})
        total = sum(r['launch_count'] for _, r in chain)
        ok = rec['technical_reason'] is None
        point = dict(c['parameters_si'], sample_id=cid)
        tables['sampling_manifest'].append(dict(
            point, source_stage=c['stage'], first_technical_reason=chain[0][1]['technical_reason'],
            result_status=result_status(rec['technical_reason'], valid.get('numeric_op_pass')),
            diagnostics_path=path.relative_to(driver.out).as_posix(),
            topology=driver.top, stage='unisize_phase1c', batch_id=batch, split='inverse',
            sampling_group=c['source_group'], sampling_method='fixed_inverse',
            sampling_config_version='REG01_PHASE1C',
            include_in_formal_stage4='false', launch_count=total, attempt_number=len(chain),
            technical_success=ok, technical_reason=rec['technical_reason'], attempted='true',
            run_status=valid.get('run_status', rec['execution']['status']),
            spectre_status=rec['execution']['status'], ac_data_pass=valid.get('ac_data_pass'),
            op_data_pass=valid.get('op_data_pass'), numeric_op_pass=valid['numeric_op_pass'] if ok else 'unknown',
            dc_operating_valid=valid.get('dc_operating_valid'), diagnostics_retained=str(
                rec.get('diagnostics_retained', True)).lower(), deck_sha256=rec['deck_sha256'],
            frozen_uid=cid, actual_uid=cid, frozen_candidate_id=cid, **{k: c[k] for k in TRACE}))
        if not ok:
            continue
        require(sha(path/'response.npy') == rec['response_sha256'], 'Response changed')
        successful.append(cid)
        responses.append(np.load(str(path/'response.npy'), allow_pickle=False))
        tables['parameters'].append(point)
        tables['mos_op'].extend(rec['mos_op'])
        for key in ('validation', 'response_metrics', 'circuit_op'):
            tables[key].append(rec[key])
    with tempfile.TemporaryDirectory(dir=str(driver.out)) as temp:
        staging = Path(temp) / 'data'
        base.payload(staging, schema, tables, responses)
        for name, fields in schema.items():
            expected = [{k: '' if row.get(k) is None else str(row[k]) for k in fields}
                        for row in tables[name]]
            require(base.csv_rows(staging, name) == expected, 'CSV round trip: ' + name)
        with np.load(str(staging/'ac_response.npz'), allow_pickle=False) as z:
            require(list(z['sample_ids']) == successful and np.array_equal(
                z['H_real']+1j*z['H_imag'], np.asarray(responses).reshape(len(successful), 1201)),
                'Response verification')
        counts = Counter(m['result_status'] for m in tables['sampling_manifest'])
        summary = dict(experiment_id=EXPERIMENT_ID, status_counts=dict(counts), numeric_op_fail=counts['NUMERIC_OP_FAIL'],
                       retries=len(attempts['retry']), run_id=RUN, technical_failed=len(rows)-len(successful), topology=driver.top,
                       manifest_sha256=manifest_hash, requested=len(rows),
                       technical_success=len(successful), numeric_op_pass=sum(
                           str(v['numeric_op_pass']).lower() in base.TRUE for v in tables['validation']),
                       launches=sum(r['launch_count'] for r in tables['sampling_manifest']),
                       data_sha256=hash_files(staging, driver.data_names()))
        save(staging/'summary.json', summary)
        verify_data(driver, rows, staging)
        base.atomic_directory(staging, driver.out/'data')
    return summary


def verify_data(driver, rows, data):
    summary = read_json(data/'summary.json')
    require(summary['manifest_sha256'] == DIGEST and summary['topology'] == driver.top
            and summary['run_id'] == RUN and summary['experiment_id'] == EXPERIMENT_ID and summary['requested'] == len(rows)
            and summary['data_sha256'] == hash_files(data, driver.data_names()), 'Published data changed')
    tables = {k: base.csv_rows(data, k) for k in base.TABLES}
    manifest = tables['sampling_manifest']
    require(len(manifest) == len(rows), 'Missing candidate')
    accepted = []
    for c, m in zip(rows, manifest):
        require(m['sample_id'] == c['candidate_uid'] and
                m['topology'] == driver.top and all(m[k] == str(c[k]) for k in TRACE) and
                m['sampling_group'] == c['source_group'] and m['source_stage'] == c['stage'] and
                m['result_status'] == result_status(m['technical_reason'], m['numeric_op_pass']) and
                all(float(m[k]) == x for k, x in c['parameters_si'].items()), 'Candidate changed')
        require(m['launch_count'] in ('1', '2') and
                m['batch_id'] == ('fixed' if m['launch_count'] == '1' else 'retry') and
                m['technical_success'] == str(not m['technical_reason']), 'Attempt mismatch')
        if not m['technical_reason']:
            accepted.append(m)
    ids = [m['sample_id'] for m in accepted]
    counts = Counter(m['result_status'] for m in manifest)
    require(dict(counts) == summary['status_counts'] and
            counts['NUMERIC_OP_FAIL'] == summary['numeric_op_fail'] and
            summary['retries'] == summary['launches'] - len(rows) and
            len(ids) == summary['technical_success'] and
            len(rows)-len(ids) == summary['technical_failed'] and
            sum(int(m['launch_count']) for m in manifest) == summary['launches'] and
            sum(m['numeric_op_pass'].lower() in base.TRUE for m in accepted) == summary['numeric_op_pass'],
            'Summary counts')
    for key in ('parameters', 'validation', 'response_metrics', 'circuit_op'):
        require([r['sample_id'] for r in tables[key]] == ids, 'Sample order ' + key)
    require([(r['sample_id'], r['device_name']) for r in tables['mos_op']] ==
            [(cid, d['name']) for cid in ids for d in driver.topology['devices']], 'MOS order')
    for m, p, v, op in zip(accepted, tables['parameters'], tables['validation'], tables['circuit_op']):
        require(all(p[k] == m[k] for k in driver.spec['fields']) and
                v['numeric_op_pass'] == m['numeric_op_pass'] and math.isfinite(float(op['p_vdd_w']))
                and v['ac_data_pass'] == v['op_data_pass'] == 'pass', 'Invalid SI/OP linkage')
    hz = np.load(str(data/'frequency.npy'), allow_pickle=False)
    require(hz.shape == (1201,) and np.allclose(hz, base.GRID, rtol=1e-12, atol=0), 'Frequency grid changed')
    with np.load(str(data/'ac_response.npz'), allow_pickle=False) as z:
        require(list(z['sample_ids']) == ids and all(z[k].shape == (len(ids), 1201) and
                z[k].dtype == np.float64 and np.isfinite(z[k]).all() for k in ('H_real', 'H_imag')),
                'AC shape or UID mismatch')
    return summary


def status(driver, rows):
    out = driver.out
    active = base.active(out/'_owner.json')
    if (out/'identity.json').exists():
        require(read_json(out/'identity.json') == identity_for(driver), 'Wrong run identity')
    else:
        require(not (out/'data').exists() and not (out/'_work_tmp').exists(), 'Missing run identity')
    states = Counter()
    pending = []
    if (out/'data').exists():
        summary = verify_data(driver, rows, out/'data')
        if (out/'summary.json').exists():
            require(read_json(out/'summary.json') == summary, 'Conflicting summaries')
            phase = 'PUBLISHED'
        else:
            phase = 'PENDING FINAL SUMMARY'
        states.update(summary['status_counts'])
    else:
        require(not (out/'summary.json').exists(), 'Published data missing')
        for c in rows:
            cid = c['candidate_uid']
            for batch in ('fixed', 'retry'):
                path = driver.raw(batch, cid)
                if not (path/'record.json').exists():
                    pending.append(cid + '/' + batch)
                    break
                rec = checked_record(path, cid)
                reason = rec['technical_reason']
                if not reason or batch == 'retry':
                    states[result_status(reason, rec.get('validation', {}).get('numeric_op_pass'))] += 1
                    break
        phase = 'RUNNING' if active else 'NOT STARTED' if not out.exists() else 'PAUSED'
        if not pending:
            phase = 'PENDING PUBLICATION'
    done = sum(states.values())
    good = states['SUCCESS'] + states['NUMERIC_OP_FAIL'] + states['NUMERIC_OP_UNKNOWN']
    print('[%s %s] %s done=%d/%d (%.2f%%) remaining=%d technical_success=%d technical_failed=%d '
          'OP_pass=%d OP_fail=%d OP_unknown=%d next=%s' %
          (driver.top, RUN, phase, done, len(rows), 100.*done/len(rows), len(rows)-done,
           good, done-good, states['SUCCESS'], states['NUMERIC_OP_FAIL'],
           states['NUMERIC_OP_UNKNOWN'], pending[0] if pending else '-'))
    print('Output:', out)


def identity_for(driver):
    return dict(run_id=RUN, experiment_id=EXPERIMENT_ID, manifest_sha256=DIGEST,
                scripts=driver.code_hashes(), driver=sha(Path(__file__).resolve()),
                reference=driver.spec['reference_sha256'], schema=driver.schema)


def acquire(lock):
    import fcntl
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise ValueError('CTLE-RC Phase 1C already running')


def run(driver, rows, manifest):
    out = driver.out
    require(out.resolve() == out and not out.is_symlink(), 'Redirected inverse output')
    out.mkdir(parents=True, exist_ok=True)
    require(not (out/'.lock').is_symlink(), 'Redirected lock')
    with (out/'.lock').open('a+') as lock:
        acquire(lock)
        quiet(out)
        require(not any(p.is_symlink() for p in out.rglob('*')), 'Symlink in Phase 1C output')
        require(sha(manifest) == DIGEST, 'Manifest changed')
        identity = identity_for(driver)
        if (out/'identity.json').exists():
            require(read_json(out/'identity.json') == identity, 'Run inputs changed')
        else:
            require(all(p.name in ('.lock', '.identity.json.tmp') for p in out.iterdir()),
                    'Unrecognized existing Phase 1C output')
            save(out/'identity.json', identity)
        if not (out/'data').exists():
            require(not (out/'summary.json').exists(), 'Published data missing, refusing rerun')
            require(shutil.which('spectre') and shutil.which('ocean'), 'Cadence environment required')
            save(out/'_owner.json', base.process_id(os.getpid()))
            attempts = simulate(driver, rows, lock)
            require(sha(manifest) == DIGEST, 'Manifest changed during run')
            require(identity['scripts'] == driver.code_hashes() and
                    identity['driver'] == sha(Path(__file__).resolve()), 'Driver changed during run')
            driver.reference_metadata()
            publish(driver, rows, attempts, DIGEST)
        finish(driver, rows)


def finish(driver, rows):
    """Under the topology lock, finish an atomic publication even after an interruption."""
    out = driver.out
    summary = verify_data(driver, rows, out/'data')
    if (out/'summary.json').exists():
        require(read_json(out/'summary.json') == summary, 'Conflicting summaries')
        print('[%s] Already published. Skipping simulation.' % driver.top)
    else:
        save(out/'summary.json', summary)
    manifests = base.csv_rows(out/'data', 'sampling_manifest')
    for batch in ('fixed', 'retry'):
        accepted = [r for r in manifests if r['batch_id'] == batch and r['technical_success'] == 'True']
        verified = []
        for r in accepted:
            cid = r['sample_id']
            path = driver.raw(batch, cid)
            require(path.resolve() == path and out in path.parents, 'Unsafe cleanup')
            if (path/'psf').exists():
                rec = checked_record(path, cid)
                require(not rec['technical_reason'] and rec['deck_sha256'] == r['deck_sha256'],
                        'Unverified cleanup')
                verified.append(dict(parameters=dict(sample_id=cid), technical_reason=None))
        driver.cleanup_batch(batch, dict(attempts=verified), accepted)
    status(driver, rows)


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('mode', nargs='?', choices=('status', 'run'))
    parser.add_argument('--offline', action='store_true')
    args = parser.parse_args()
    if args.offline and args.mode:
        parser.error('Choose --offline, status or run')
    driver, rows = prepare(DEFAULT, args.offline or args.mode == 'status',
                           status_only=args.mode == 'status')
    if args.mode == 'status':
        status(driver, rows)
        return
    script = ocean_script(driver, [driver.raw('fixed', rows[0]['candidate_uid'])])
    code = re.sub(r'"(?:\\.|[^"\\])*"|;[^\n]*', '', script)
    require(code.count('(') == code.count(')') and script.count('result=errset(ctleExtract(') == 1
            and 'ctleStage4C(' not in code, 'OCN structure')
    if args.offline:
        # Exercise the exact on-disk writer with no changes to the real run directory.
        trial = copy.copy(driver)
        with tempfile.TemporaryDirectory(prefix='unisize-rc-phase1c-') as scratch:
            trial.out = Path(scratch)
            for c in rows:
                cid = c['candidate_uid']
                path, point = trial.attempt('fixed', dict(c, candidate_id=cid))
                require(path.name == cid and read_json(path/'parameters.json') ==
                        dict(c['parameters_si'], sample_id=cid), 'UID or SI write ' + cid)
                verify_deck(trial, (path/'input.scs').read_text(encoding='utf8'), point)
                require(ocean_script(trial, [path]).count('result=errset(ctleExtract(') == 1,
                        'OCN extraction count')
        print('[%s] PASS %d fixed decks verified offline. PENDING_SPECTRE' % (driver.top, len(rows)))
    else:
        run(driver, rows, DEFAULT)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        sys.exit('Interrupted. Wait for child processes to exit and repeat the same command.')
    except (OSError, ValueError, RuntimeError, ImportError, KeyError) as exc:
        sys.exit('Phase 1C: %s' % exc)
