"""Offline acceptance: genuine frozen manifests and decks, synthetic solver outcomes."""
import ast
import contextlib
import csv
import importlib
import io
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import types
from pathlib import Path
from unittest.mock import patch

import numpy as np

if os.name == 'nt':
    # The Linux-only driver and locks are never used on Windows.
    sys.modules.setdefault('fcntl', types.ModuleType('fcntl'))

import stage4c_batch_support as batch


SCRIPT = Path(__file__).resolve().parent
ENTRIES = ('sd_ctle', 'ctle_ind', 'ctle_rc', 'ctle_path')
PUBLICATION_FIELDS = ('numeric_op_pass', 'op_data_pass', 'run_status', 'ac_data_pass')


def check_ocn(stem):
    def extraction(path):
        text = path.read_text(encoding='utf-8')
        start = text.index('procedure(ctleMatch(')
        end = re.search(r'\nprocedure\(ctle(?:4bCall|4cCall|IndStage4B|RcStage4B|Stage4B)\(', text).start()
        return '\n'.join(x for x in text[start:end].splitlines() if not x.lstrip().startswith(';')).strip()

    new = SCRIPT / (stem + '_stage4c.ocn')
    assert extraction(new) == extraction(SCRIPT / (stem + '_stage4b.ocn'))
    text = new.read_text(encoding='utf-8')
    code = re.sub(r'"(?:\\.|[^"\\])*"|;[^\n]*', '', text)
    depth = 0
    for character in code:
        depth += (character == '(') - (character == ')')
        assert depth >= 0
    assert depth == 0 and text.count('exit(') == 1


def check_decks(driver, plan, temp):
    lines, names = driver.bindings(offline=True)
    _, topology = driver.reference_metadata()
    samples = {}
    for slots in plan['batches'].values():
        for row in slots:
            samples.setdefault(row['group'], row)
    for row in samples.values():
        point = dict(row['parameters_si'], sample_id=row['candidate_id'])
        deck = driver.adapter.render(lines, names, point, topology)
        file = temp / (point['sample_id'] + '.scs')
        file.write_text(deck, encoding='utf-8')
        content = file.read_text(encoding='utf-8')
        assert content.count('acResp ac start=100k stop=100G dec=200') == 1
        assert 'temp=27 tnom=27 reltol=1e-3 vabstol=1e-6 iabstol=1e-12' in content
        declarations = {}
        for line in content.splitlines():
            if line.startswith('parameters '):
                for name, value in re.findall(r'(\w+)=(\S+)', line):
                    assert name not in declarations
                    declarations[name] = value
        for param in topology['parameters']:
            assert math.isclose(float(declarations[param['netlist']]), point[param['field']], rel_tol=1e-14)
        assert float(declarations['Vin']) == .5 and float(declarations['Vdc']) == .5
        assert float(declarations['Vdd']) == .9 and float(declarations['CL']) == 40e-15
        for side, phase in (('p', '0'), ('n', '180')):
            port = topology['ports']['in_' + side]
            source = next(x for x in content.splitlines() if '(%s 0) vsource' % port in x)
            assert re.search(r'\bphase=' + phase + r'\b', source)
        for device in topology['devices']:
            line = next(x for x in content.splitlines() if x.startswith(device['name'] + ' ('))
            assert 'multi=1' in line and 'nr=8' in line
        if driver.top == 'CTLE-IND':
            assert len(re.findall(r'^L[01] .*?inductor l=IND\b', content, re.M)) == 2
        if driver.top == 'CTLE-RC':
            assert re.search(r'^RLF \(net1 net5\) resistor r=RLF', content, re.M)
            assert re.search(r'^CLF \(net5 net2\) capacitor c=CLF', content, re.M)
        if driver.top == 'CTLE-Path':
            assert len(point) == 12 and re.search(r'^I14 \(net5 0\) isource dc=ibiass\b', content, re.M)
    return len(samples)


def check_simulator_call(driver, plan, temp):
    """Run the actual Stage 4B launcher body with only Popen replaced."""
    row = next(iter(plan['batches'].values()))[0]
    point = dict(row['parameters_si'], sample_id=row['candidate_id'])
    directory = driver.adapter.raw_directory(temp / 'launch', point['sample_id'])
    directory.mkdir(parents=True)
    batch.save(directory / 'parameters.json', point)
    (directory / 'input.scs').write_text('// launcher-only fixture\n', encoding='utf-8')
    config, _ = driver.reference_metadata()
    driver.adapter.configure(config)
    calls = []

    class Process:
        pid = 0

        def wait(self, timeout=None):
            assert timeout == config['timeout_s']
            return 0

    def popen(args, **kwargs):
        calls.append(args)
        assert Path(kwargs['cwd']) == directory and kwargs['start_new_session']
        assert kwargs['env']['LD_LIBRARY_PATH'] == 'cadence-fixture'
        (directory / 'psf').mkdir()
        return Process()

    with contextlib.ExitStack() as stack:
        stack.enter_context(patch.object(subprocess, 'Popen', popen))
        stack.enter_context(patch.dict(os.environ, {'CTLE_CADENCE_LD_LIBRARY_PATH': 'cadence-fixture'}))
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        if os.name == 'nt':
            native = getattr(driver.adapter, 'stage4b', driver.adapter.core)
            if hasattr(native, 'atomic_json'):
                stack.enter_context(patch.object(native, 'atomic_json', batch.save))
            for name in ('fsync_dir', 'sync_dir'):
                if hasattr(native, name):
                    stack.enter_context(patch.object(native, name, lambda path: None))
        driver.adapter.simulate(directory, temp / 'launch-destination')
    assert calls == [['spectre', 'input.scs', '-format', 'psfbin', '-raw', 'psf', '+log', 'spectre.log']]
    assert batch.read_json(directory / 'execution.json')['status'] == 'completed'


def check_ocean_startup(driver, plan, batch_name, temp):
    # A CentOS 7 invocation can pass a relative __file__ into the driver.
    relative_config = Path(os.path.relpath(str(driver.config_path)))
    reopened = batch.BatchDriver(driver.adapter, relative_config, driver.split, driver.out)
    lock_path = driver.out / '_locked.json'
    old_lock = batch.read_json(lock_path)
    old_lock['code_sha256'][Path(batch.__file__).name] = batch.RELATIVE_LAUNCHER_SHA256
    batch.save(lock_path, old_lock)

    # The original lock is eligible for renewal only while the first batch is empty.
    reopened.batch_setup(batch_name, {})
    work = reopened.work(batch_name)
    (work / 'ocean_console.log').write_text('previous OCN path failure\n', encoding='utf-8')
    with contextlib.redirect_stdout(io.StringIO()):
        reopened.check_metadata(plan, repair_unstarted_launcher=True)
    assert batch.read_json(lock_path)['code_sha256'] == reopened.code_hashes()

    class Ocean:
        pid = 0

        def wait(self):
            return 1

    def popen(argv, **kwargs):
        assert Path(kwargs['cwd']) == work
        assert argv[:3] == ['ocean', '-nograph', '-restore']
        entry = driver.spec['entry']
        assert Path(argv[3]) == SCRIPT / (entry + '.ocn')
        assert Path(kwargs['env']['CTLE4C_HELPER']) == SCRIPT / (entry + '.py')
        assert Path(argv[3]).is_file()
        kwargs['stdout'].write(b'current OCN diagnostic\n')
        return Ocean()

    with patch.object(subprocess, 'Popen', popen), (temp / 'mock.lock').open('w') as lock:
        try:
            reopened.run_ocean(batch_name, lock, 3)
        except ValueError as exc:
            assert 'current OCN diagnostic' in str(exc) and 'previous OCN path failure' not in str(exc)
        else:
            raise AssertionError('Ocean exit failure was not reported')
    assert 'previous OCN path failure' in (work / 'ocean_console.log').read_text(encoding='utf-8')

    batch.save(lock_path, old_lock)
    (work / 'records').mkdir()
    try:
        reopened.check_metadata(plan, repair_unstarted_launcher=True)
    except ValueError as exc:
        assert 'no sample artifacts' in str(exc)
    else:
        raise AssertionError('Launcher lock updated after a sample artifact appeared')
    (work / 'records').rmdir()
    with contextlib.redirect_stdout(io.StringIO()):
        reopened.check_metadata(plan, repair_unstarted_launcher=True)


def fixture(driver, plan, temp):
    """Use two short batches to exercise state transitions and real publication I/O."""
    batches = sorted(plan['batches'])[:2]
    rows = [plan['batches'][b][0] for b in batches]
    small = dict(plan, count=len(rows), batches=dict(zip(batches, ([r] for r in rows))),
                 originals={r['uid']: r for r in rows})
    driver.initialize(small, driver.bindings(offline=True))
    driver.check_metadata(small)
    check_ocean_startup(driver, small, batches[0], temp)
    _, topology = driver.reference_metadata()
    calls = []

    def simulate(path, out):
        calls.append(path.name)
        (path / 'psf').mkdir()
        (path / 'console.log').write_text('synthetic Spectre output\n', encoding='utf-8')
        batch.save(path / 'execution.json', dict(status='completed', seconds=.1, returncode=0))

    def extract():
        path = driver.raw(name, calls[-1])
        point = batch.read_json(path / 'parameters.json')
        bias = point['ibias_a']
        dc = dict(dc_analysis=1, ac_analysis=1, vdd_v=.9, vin_p_v=.5, vin_n_v=.5,
                  vout_p_v=.6, vout_n_v=.6, vsource1_v=.1, vsource2_v=.1,
                  vsource3_v=.1, vsource4_v=.1, i_vdd_a=-2*bias, i_bias1_a=bias, i_bias2_a=bias,
                  i_ibias1_a=bias, i_ibias2_a=bias, i_ibiass1_a=point.get('ibiass_a'))
        for node in topology.get('dc_all_nodes', []):
            dc['node.' + node] = .1
        for d in topology['devices']:
            ops = dict(path=d.get('op_path') or d['name'], region=2., vgs=.4, vds=.5,
                       vbs=0., vgd=-.1, vgb=.4, vbd=-.5, vth=.3, vdsat=.8,
                       id=bias, gm=.002, gds=.00001, gmbs=.0001, cgs=1e-15, cgd=1e-15,
                       cdb=1e-15, ext_g=.5, ext_d=.6, ext_s=.1, ext_b=.1)
            dc.update({d['name'] + '.' + key: value for key, value in ops.items()})
        if point['sample_id'] == rows[0]['candidate_id']:
            dc.pop(topology['devices'][0]['name'] + '.vth')
        (path / 'dc.tsv').write_text(''.join('%s\t%s\n' % (k, v) for k, v in dc.items()
                                             if v is not None), encoding='utf-8')
        (path / 'extraction.log').write_text('', encoding='utf-8')
        f = batch.GRID
        z = np.zeros_like(f)
        np.savetxt(str(path / 'ac.tsv'), np.column_stack(
            (f, z+.5, z, f, z-.5, z, f, z+.5, z+1, f, z-.5, z-1)), fmt='%.17g')

    used = {}
    native_process_id = batch.process_id
    fake = [os.getpid(), 'offline-fixture', 'offline-fixture']
    with patch.object(driver.adapter, 'simulate', simulate), patch.object(driver.adapter, 'recover', lambda _path: None), \
         patch.object(batch, 'process_id', lambda pid: fake if pid == os.getpid() else native_process_id(pid)):
        for name in batches:
            env = dict(CTLE4C_OWNER=str(os.getpid()), CTLE4C_OWNER_ID=json.dumps(fake),
                       CTLE4C_BATCH_HASH=batch.sha(driver.out / '_plans' / (name + '.json')),
                       CTLE4C_BINDINGS_HASH=batch.sha(driver.out / '_plans' / 'bindings.json'),
                       CTLE4C_TOPOLOGY_HASH=batch.sha(driver.out / 'topology.json'),
                       CTLE4C_RESERVE_HASH=batch.sha(driver.reserve_file))
            driver.batch_setup(name, used)
            with patch.dict(os.environ, env), contextlib.redirect_stdout(io.StringIO()) as out:
                driver.worker('next', name, [])
                driver.worker('next', name, [])  # Restart with completed Spectre, uncommitted extraction.
                assert calls.count(calls[-1]) == 1
                extract()
                driver.worker('extracted', name, ['pass'])
                if name == batches[0]:
                    assert driver.state(name)['next_slot'] == 0
                    driver.worker('next', name, [])
                    extract()
                    driver.worker('extracted', name, ['pass'])
                driver.worker('next', name, [])
                assert out.getvalue().splitlines()[-1] == 'done'
                with patch.dict(os.environ, {'CTLE4C_SLOT_LIMIT': '1'}):
                    driver.worker('next', name, [])
                    assert out.getvalue().splitlines()[-1] == 'done'
            driver.publish_batch(name, small['batches'][name])
            before = batch.sha(driver.checkpoint(name) / 'summary.json')
            driver.publish_batch(name, small['batches'][name])
            assert before == batch.sha(driver.checkpoint(name) / 'summary.json')
            summary, tables, _ = driver.read_batch(name, small, used)
            used = summary['reserve_used']
            driver.cleanup_batch(name, summary, tables['sampling_manifest'])
    assert len(calls) == 3
    assert (driver.raw(batches[0], rows[0]['candidate_id']) / 'psf').is_dir()
    # Interrupt after the data rename but before the summary is committed.
    atomic = batch.atomic
    def interrupted(path, payload):
        if path == driver.out / 'summary.json':
            raise OSError('simulated interrupted publication')
        atomic(path, payload)
    with patch.object(batch, 'atomic', interrupted):
        try:
            driver.finalize(small)
        except OSError as exc:
            assert str(exc) == 'simulated interrupted publication'
        else:
            raise AssertionError('finalize interruption was not injected')
    final = driver.finalize(small)
    assert driver.verify_final(small) == final
    assert final['planned_count'] == 2 and final['actual_attempt_count'] == 3
    assert final['replacement_count'] == final['technical_failure_count'] == 1
    assert final['numeric_op_pass_count'] == 0 and final['ac_valid_count'] == 2
    assert 'reserve_order_within_split' not in (driver.out / 'sampling_plan.json').read_text()
    audit = batch.read_json(driver.out / 'attempts.json')
    assert audit[1]['actual_uid'] == plan['reserves'][rows[0]['group']][0]['uid']
    try:
        batch.choose_candidate(rows[0], ['failed'], plan['reserves'], {rows[0]['group']: 32})
    except ValueError as exc:
        assert 'exhausted' in str(exc)
    else:
        raise AssertionError('Exhausted reserve accepted')
    return {'simulated_slots': 2, 'simulated_attempts': 3, 'technical_failures': 1,
            'retained_numeric_op_failures': 2, 'finalize_resume': 'PASS'}


def main():
    code = [SCRIPT / (stem + '_stage4c.py') for stem in ENTRIES] + [Path(batch.__file__)]
    for source in code:
        tree = ast.parse(source.read_text(encoding='utf-8'), feature_version=(3, 6))
        assert not any(isinstance(n, ast.keyword) and n.arg in ('capture_output', 'text', 'missing_ok')
                       for n in ast.walk(tree))
    report = {'python36_grammar': 'PASS', 'ocean_spectre': 'NOT_TESTED_SPECTRE', 'topologies': {}}
    compatibility = []
    for stem in ENTRIES:
        check_ocn(stem)
        mod = importlib.import_module(stem + '_stage4c')
        config = SCRIPT / (stem + '_stage4c_v01.json')
        dev = batch.BatchDriver(mod, config, 'development')
        blind = batch.BatchDriver(mod, config, 'blind')
        assert batch.PREFLIGHT / 'private_blind' in blind.out.parents
        assert batch.PREFLIGHT / 'private_blind' not in dev.out.parents and dev.out != blind.out
        a, b = batch.frozen(dev.spec, dev.split), batch.frozen(blind.spec, blind.split)
        assert len(a['batches']) == 9 and len(b['batches']) == 1
        for flags, expected in (([], 'development'), (['--blind'], 'blind')):
            with contextlib.redirect_stdout(io.StringIO()) as result:
                batch.main(mod, config, flags + ['preflight'])
            assert json.loads(result.getvalue())['split'] == expected
        with tempfile.TemporaryDirectory(prefix='ctle4c-offline-') as root:
            fixture_dev = batch.BatchDriver(mod, config, 'development', Path(root) / 'run')
            decks = check_decks(dev, a, Path(root))
            states = fixture(fixture_dev, a, Path(root))
            check_simulator_call(dev, a, Path(root))
        for name, fields in dev.schema.items():
            for field in fields:
                relationship = 'stage4b_same_column'
                if field in batch.EXTRA:
                    relationship = 'stage4c_append'
                elif name == 'sampling_manifest' and field in (
                        'random_seed', 'group_seed', 'actual_group_seed',
                        'batch_shuffle_seed', 'batch_assignment_seed'):
                    relationship = 'stage4b_column_blank_when_no_equivalent_seed_or_private'
                compatibility.append((dev.top, name + '.csv', field,
                                      relationship))
        report['topologies'][dev.top] = dict(development=a['count'], blind=b['count'],
                                             real_parameter_decks=decks, static_ocn='PASS',
                                             cli_split_routing='PASS', mocked_spectre_launch='PASS',
                                             ocean_absolute_worker_paths='PASS',
                                             unstarted_launcher_lock_recovery='PASS', **states)
    out = batch.ROOT / 'dataset/analysis'
    batch.save(out / 'stage4c_offline_acceptance.json', report)
    with (out / 'stage4c_csv_compatibility.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(('topology', 'file', 'field', 'relationship'))
        writer.writerows(compatibility)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
