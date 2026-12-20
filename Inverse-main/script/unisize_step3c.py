"""Step 3C: ten fixed UniSizeNet slots per topology. No training or sampling."""
import argparse
import hashlib
import importlib
import json
import math
import os
import re
import shutil
import sys
import tempfile
import time
import types
from collections import Counter
from pathlib import Path

import numpy as np
import stage4c_batch_support as base
from inverse_step4a import collect, extract, ocean_script, verify_deck
from stage4c_batch_support import hash_files, quiet, read_json, require, save, sha

HERE = Path(__file__).resolve().parent
RUN = 'run_20261220T071908Z_unisize40'
DIGEST = '08cb12b0e6ca6fd0f7f659941a7120215e544af677a5f959378769c8fb631ce4'
DEFAULT = HERE / 'unisize_step3c_candidates.json'
EXPERIMENT = HERE.parent/'dataset/setup/inverse/step3c'
TOPS = {'sd_ctle':'SD-CTLE', 'ctle_ind':'CTLE-IND', 'ctle_rc':'CTLE-RC', 'ctle_path':'CTLE-Path'}
DIMS = {'SD-CTLE':6, 'CTLE-IND':7, 'CTLE-RC':8, 'CTLE-Path':11}


def validate(doc):
    config = doc['config']
    config_id = hashlib.sha256(json.dumps(config, sort_keys=True, allow_nan=False).encode()).hexdigest()
    require(doc['run_id'] == RUN and doc['config_sha256'] == config_id, 'Run/config mismatch')
    rows = doc['candidates']
    require(len(rows) == len(set(c['target_uid'] for c in rows)) == 40, 'Target coverage')
    for i, c in enumerate(rows):
        top = c['topology']
        require(c['candidate_uid'] == 'S3C_%03d' % (i+1) and c['prediction_row'] == i
                and c['target_uid'].startswith(top+'|') and c['method'] == 'UniSizeNet'
                and c['config_sha256'] == config_id and len(c['parameters_si']) == DIMS[top]
                and all(c[k] == v for k,v in doc['models'][top].items()), 'Slot identity mismatch')
    for top in DIMS:
        require(Counter(c['category'] for c in rows if c['topology']==top) ==
                dict(core=6, ordinary=2, difficult=2), 'Category counts ' + top)


def prepare(stem, manifest, offline, status_only=False):
    raw = manifest.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == DIGEST, 'Step 3C manifest changed')
    doc = json.loads(raw.decode('utf8'))
    validate(doc)
    name = TOPS[stem]
    rows = [c for c in doc['candidates'] if c['topology']==name]
    deps = doc['config']['dependencies'][name]
    require(hash_files(HERE, deps) == deps, 'Historical script/config changed: ' + name)
    if offline and os.name == 'nt':
        sys.modules.setdefault('fcntl', types.ModuleType('fcntl'))
    adapter = importlib.import_module(stem + '_stage4c')
    config = HERE / (stem + '_stage4c_v01.json')
    spec = read_json(config)
    require(spec['topology'] == name and spec['entry'] == stem+'_stage4c',
            'Wrong topology adapter')
    driver = base.BatchDriver(adapter, config, 'inverse', EXPERIMENT / RUN / name)
    cfg, driver.topology = driver.reference_metadata()
    driver.dependencies = deps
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
        require(set(point) == set(driver.spec['fields']), 'Independent fields')
        for spec in driver.topology['parameters']:
            k = spec['field']
            x = point[k]
            require(math.isfinite(x) and x > 0, 'Invalid SI ' + k)
            if spec.get('step'):
                tick = x / spec['step']
                require(abs(tick-round(tick)) < 1e-7, 'Off grid ' + k)
        p = dict(point, sample_id=c['candidate_uid'])
        deck = adapter.render(driver.lines, driver.names, p, driver.topology)
        require('include "%s" section=top_tt' % model['path'] in deck, 'PDK binding')
        verify_deck(driver, deck, p)
    require(set(driver.code_hashes()) | {'inverse_step4a.py'} == set(deps), 'Missing dependency pin')
    return driver, rows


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
    path, point = driver.attempt(batch, dict(c, candidate_id=cid))
    if (path/'record.json').exists():
        previous = checked_record(path, cid)
        require(previous['attempt']==batch, 'Wrong attempt')
        return previous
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
        save(execution, dict(status='completed' if ok else 'interrupted_unconfirmed',
                             seconds=None, returncode=0 if ok else None, recovered=True))
    if not execution.exists():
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
            save(path/'extraction_sha.json', hash_files(path, [n for n in ('ac.tsv','dc.tsv','extraction.log')
                                                            if (path/n).is_file()]))
        if (path/'extraction_sha.json').exists():
            hashes = read_json(path/'extraction_sha.json')
            require(hash_files(path, hashes) == hashes, 'Extraction files changed')
        require(read_json(marker)['marker'] == sha(path/'extracted.txt'), 'Extraction marker changed')
    rec = collect(driver, path, point, 1)
    rec['attempt'] = batch
    rec['manifest_sha256'] = DIGEST
    rec['record_sha256'] = hashlib.sha256(base.canonical([rec])).hexdigest()
    save(path/'record.json', rec)
    return checked_record(path, cid)


def simulate(driver, rows, lock):
    attempts = {'fixed': {}, 'retry': {}}
    started = time.monotonic()
    for i, c in enumerate(rows, 1):
        cid = c['candidate_uid']
        prefix = '[%s] [%02d/%d] %s %s' % (driver.top, i, len(rows), cid, c['method'])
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


def publish(driver, rows, attempts):
    tables = {key: [] for key in base.TABLES}
    schema = dict(driver.schema)
    fields = ('candidate_uid target_uid category method prediction_row config_sha256 '
              'checkpoint_sha256 scaler_sha256 design_sha256 boundary_corrected').split()
    extras = fields + ['technical_success','technical_reason','first_technical_reason',
                       'launch_count','deck_sha256','manifest_sha256']
    schema['sampling_manifest'] = list(dict.fromkeys(schema['sampling_manifest'] + extras))
    responses = []
    for c in rows:
        cid = c['candidate_uid']
        first = attempts['fixed'][cid]
        batch = 'retry' if first['technical_reason'] else 'fixed'
        rec = attempts[batch][cid]
        total = 1 + int(batch=='retry')
        ok = not rec['technical_reason']
        path = driver.raw(batch, cid)
        v = rec.get('validation', {})
        point = dict(c['parameters_si'],sample_id=cid)
        row = dict(point, **{k:c[k] for k in fields})
        row.update(topology=driver.top, stage='inverse_step3c', batch_id=batch, split='inverse',
                   sampling_group=c['domain'], sampling_method='fixed_inverse',
                   sampling_config_version='step3c-v1', include_in_formal_stage4='false',
                   launch_count=total,attempt_number=total,technical_success=ok,
                   technical_reason=rec['technical_reason'],first_technical_reason=first['technical_reason'],
                   manifest_sha256=DIGEST, attempted='true', spectre_status=rec['execution']['status'],
                   run_status=v.get('run_status',rec['execution']['status']),
                   ac_data_pass=v.get('ac_data_pass'),op_data_pass=v.get('op_data_pass'),
                   numeric_op_pass=v['numeric_op_pass'] if ok else 'unknown',
                   dc_operating_valid=v.get('dc_operating_valid'),deck_sha256=rec['deck_sha256'],
                   diagnostics_retained=str(rec.get('diagnostics_retained',True)).lower(),
                   diagnostics_path=path.relative_to(driver.out).as_posix(),
                   frozen_uid=cid, actual_uid=cid, frozen_candidate_id=cid)
        tables['sampling_manifest'].append(row)
        if ok:
            require(sha(path/'response.npy')==rec['response_sha256'], 'Changed response')
            responses.append(np.load(str(path/'response.npy'),allow_pickle=False))
            tables['parameters'].append(point)
            tables['mos_op'].extend(rec['mos_op'])
            for key in ('validation','response_metrics','circuit_op'):
                tables[key].append(rec[key])
    with tempfile.TemporaryDirectory(dir=str(driver.out)) as tmp:
        staging = Path(tmp)/'data'
        base.payload(staging,schema,tables,responses)
        for name,fields in schema.items():
            expected=[{k:'' if r.get(k) is None else str(r[k]) for k in fields} for r in tables[name]]
            require(base.csv_rows(staging,name)==expected,'CSV round trip: '+name)
        states = [str(v['numeric_op_pass']).lower() for v in tables['validation']]
        summary = dict(run_id=RUN, topology=driver.top, requested=len(rows),
                       config_sha256=rows[0]['config_sha256'],manifest_sha256=DIGEST,
                       technical_success=len(states),technical_failed=len(rows)-len(states),
                       numeric_op_pass=sum(x in base.TRUE for x in states),
                       numeric_op_fail=sum(x in ('false','fail','0') for x in states),
                       numeric_op_unknown=states.count('unknown'),
                       launches=sum(r['launch_count'] for r in tables['sampling_manifest']),
                       data_sha256=hash_files(staging,driver.data_names()))
        save(staging/'summary.json',summary)
        verify_data(driver,rows,staging)
        with np.load(str(staging/'ac_response.npz'),allow_pickle=False) as z:
            require(np.array_equal(z['H_real']+1j*z['H_imag'],np.asarray(responses).reshape(-1,1201)),
                    'AC round trip')
        base.atomic_directory(staging,driver.out/'data')


def verify_data(driver, rows, data):
    summary = read_json(data/'summary.json')
    require(summary['manifest_sha256'] == DIGEST and summary['topology'] == driver.top
            and summary['run_id'] == RUN and summary['requested'] == len(rows)
            and summary['data_sha256'] == hash_files(data, driver.data_names()), 'Published data changed')
    tables = {k: base.csv_rows(data, k) for k in base.TABLES}
    manifest = tables['sampling_manifest']
    require(len(manifest) == len(rows), 'Missing candidate')
    accepted = []
    for c, m in zip(rows, manifest):
        require(m['sample_id'] == c['candidate_uid'] and m['manifest_sha256'] == DIGEST and
                int(m['prediction_row']) == c['prediction_row'] and m['sampling_group'] == c['domain'] and
                all(m[k] == c[k] for k in ('candidate_uid', 'target_uid', 'topology', 'method',
                                           'config_sha256', 'design_sha256', 'category', 'checkpoint_sha256', 'scaler_sha256')) and
                all(float(m[k]) == x for k, x in c['parameters_si'].items()), 'Candidate changed')
        require(m['launch_count'] in ('1', '2') and
                int(m['attempt_number'])==int(m['launch_count']) and
                bool(m['first_technical_reason'])==(m['launch_count']=='2') and
                (not m['technical_reason'] or m['launch_count']=='2') and
                m['batch_id'] == ('fixed' if m['launch_count'] == '1' else 'retry') and
                m['technical_success'] == str(not m['technical_reason']), 'Attempt mismatch')
        if not m['technical_reason']:
            accepted.append(m)
    ids = [m['sample_id'] for m in accepted]
    states = [m['numeric_op_pass'].lower() for m in accepted]
    require(states.count('unknown') == summary['numeric_op_unknown'] and
            sum(x in ('false','fail','0') for x in states)==summary['numeric_op_fail'] and
            sum(summary['numeric_op_'+k] for k in ('pass','fail','unknown'))==len(ids) and
            summary['config_sha256']==rows[0]['config_sha256'], 'OP/config mismatch')
    require(len(ids) == summary['technical_success'] and
            len(rows)-len(ids) == summary['technical_failed'] and
            sum(int(m['launch_count']) for m in manifest) == summary['launches'] and
            sum(m['numeric_op_pass'].lower() in base.TRUE for m in accepted) == summary['numeric_op_pass'],
            'Summary counts')
    for key in ('parameters', 'validation', 'response_metrics', 'circuit_op'):
        require([r['sample_id'] for r in tables[key]] == ids, 'Sample order ' + key)
    require([(r['sample_id'], r['device_name']) for r in tables['mos_op']] ==
            [(cid, d['name']) for cid in ids for d in driver.topology['devices']], 'MOS order')
    for m, p, v, op, metric in zip(accepted, tables['parameters'], tables['validation'],
                                   tables['circuit_op'], tables['response_metrics']):
        require(all(p[k] == m[k] for k in driver.spec['fields']) and
                v['numeric_op_pass'] == m['numeric_op_pass'] and math.isfinite(float(op['p_vdd_w']))
                and v['ac_data_pass'] == v['op_data_pass'] == metric['ac_data_pass'] == 'pass', 'Invalid SI/OP linkage')
    hz = np.load(str(data/'frequency.npy'), allow_pickle=False)
    require(hz.shape == (1201,) and np.allclose(hz, base.GRID, rtol=1e-12, atol=0), 'Frequency grid changed')
    with np.load(str(data/'ac_response.npz'), allow_pickle=False) as z:
        require(list(z['sample_ids']) == ids and all(z[k].shape == (len(ids), 1201) and
                z[k].dtype == np.float64 and np.isfinite(z[k]).all() for k in ('H_real', 'H_imag')),
                'AC shape or UID mismatch')
    return summary


def status(driver, rows):
    out = driver.out
    if (out/'identity.json').exists():
        require(read_json(out/'identity.json')==identity_for(driver), 'Wrong run identity')
    if (out/'data').exists():
        summary = verify_data(driver, rows, out/'data')
        if (out/'summary.json').exists():
            require(read_json(out/'summary.json') == summary, 'Conflicting summaries')
            state = 'COMPLETE'
        else:
            state = 'PENDING FINAL SUMMARY'
        print('[%s] %s %d/%d launches=%d technical_success=%d Numeric OP pass=%d' %
              (driver.top, state, len(rows), len(rows), summary['launches'],
               summary['technical_success'], summary['numeric_op_pass']))
        return
    require(not (out/'summary.json').exists(), 'Published data missing')
    count = failed = 0
    pending = []
    for c in rows:
        cid = c['candidate_uid']
        for batch in ('fixed', 'retry'):
            path = driver.raw(batch, cid)
            if not (path/'record.json').exists():
                pending.append(cid + '/' + batch)
                break
            reason = checked_record(path, cid)['technical_reason']
            if not reason or batch == 'retry':
                count += 1
                failed += int(bool(reason))
                break
    print('[%s] %d/%d saved, technical_failed=%d, next=%s, driver_active=%s' %
          (driver.top, count, len(rows), failed, pending[0] if pending else 'publish',
           base.active(out/'_owner.json')))


def identity_for(driver):
    return dict(manifest_sha256=DIGEST, scripts=driver.dependencies,
                driver=sha(Path(__file__).resolve()),reference=driver.spec['reference_sha256'],
                schema=driver.schema)


def acquire(lock,top):
    import fcntl
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise ValueError(top+' already running')


def run(driver, rows, manifest):
    out = driver.out
    require(out.resolve() == out and not out.is_symlink(), 'Redirected inverse output')
    out.mkdir(parents=True, exist_ok=True)
    require(not (out/'.lock').is_symlink(), 'Redirected lock')
    with (out/'.lock').open('a+') as lock:
        acquire(lock,driver.top)
        quiet(out)
        require(not any(p.is_symlink() for p in out.rglob('*')), 'Symlink in Step 3C output')
        require(sha(manifest) == DIGEST, 'Manifest changed')
        identity = identity_for(driver)
        if (out/'identity.json').exists():
            require(read_json(out/'identity.json') == identity, 'Run inputs changed')
        else:
            require(all(p.name in ('.lock', '.identity.json.tmp') for p in out.iterdir()),
                    'Unrecognized existing Step 3C output')
            save(out/'identity.json', identity)
        if not (out/'data').exists():
            require(not (out/'summary.json').exists(), 'Published data missing, refusing rerun')
            require(shutil.which('spectre') and shutil.which('ocean'), 'Cadence environment required')
            save(out/'_owner.json', base.process_id(os.getpid()))
            attempts = simulate(driver, rows, lock)
            require(sha(manifest)==DIGEST and hash_files(HERE,driver.dependencies)==driver.dependencies
                    and identity_for(driver)==identity,'Inputs changed during run')
            driver.reference_metadata()
            publish(driver, rows, attempts)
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
        print(out)


def offline_decks(driver, rows):
    # Use the production input writer, isolated from the real output tree.
    import copy
    test = copy.copy(driver)
    with tempfile.TemporaryDirectory(prefix='S3C_offline_') as tmp:
        test.out = Path(tmp)
        for c in rows:
            path, point = test.attempt('fixed',dict(c,candidate_id=c['candidate_uid']))
            verify_deck(test,(path/'input.scs').read_text(encoding='utf8'),point)
            require(read_json(path/'parameters.json')==point, 'SI round trip')


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('stem', choices=tuple(TOPS))
    parser.add_argument('mode', nargs='?', choices=('status', 'run'))
    parser.add_argument('--offline', action='store_true')
    args = parser.parse_args()
    if args.offline and args.mode:
        parser.error('Choose --offline, status or run')
    driver, rows = prepare(args.stem, DEFAULT, args.offline or args.mode == 'status',
                           status_only=args.mode == 'status')
    if args.mode == 'status':
        status(driver, rows)
        return
    script = ocean_script(driver, [driver.raw('fixed', rows[0]['candidate_uid'])])
    code = re.sub(r'"(?:\\.|[^"\\])*"|;[^\n]*', '', script)
    require(code.count('(') == code.count(')') and script.count('result=errset(ctleExtract(') == 1
            and 'ctleStage4C(' not in code, 'OCN structure')
    if args.offline:
        offline_decks(driver, rows)
        print('[%s] PASS %d fixed decks verified offline. PENDING_SPECTRE' % (driver.top, len(rows)))
    else:
        run(driver, rows, DEFAULT)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        sys.exit('Interrupted. Wait for child processes to exit and repeat the same command.')
    except (OSError, ValueError, RuntimeError, ImportError, KeyError) as exc:
        sys.exit('Step 3C: %s' % exc)
