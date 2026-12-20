#!/usr/bin/env python3
"""Offline tests. All candidates and waveforms here are synthetic, in temp dirs."""
import copy
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import sd_ctle_stage4c as c


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2) + '\n', encoding='utf-8')


def fixture(root):
    # Bounds copied from the public Stage 4B configuration. No real frozen rows
    # or seeds are read. The synthetic RNG exists only in this test module.
    old = c.core.load_json(c.ROOT / 'sd_ctle_stage4b_v01.json')['sampling']['groups']
    groups = []
    for g in old:
        bounds = {}
        for k in c.FIELDS:
            lo, hi = g['bounds'][k]
            bounds[k] = dict(lower=lo, upper=hi, unit=c.UNITS[k],
                             distribution='linear' if k in c.GEOM else 'log',
                             quantization_step=c.GEOM.get(k))
        dev, blind = c.SPEC['quotas'][g['name']]
        groups.append(dict(name=g['name'], development_count=dev, blind_count=blind,
                           parameter_bounds=bounds))
    config = dict(version=c.VERSION, topologies=[dict(topology='SD-CTLE', groups=groups)])
    root.mkdir(parents=True, exist_ok=True)
    private = root / 'private_blind'
    private.mkdir()
    dump(root / 'stage4c_preflight_config.json', config)
    config_hash = c.core.digest(root / 'stage4c_preflight_config.json')
    rng = np.random.RandomState(12345)
    rows = {'development': [], 'blind': [], 'reserve_unscheduled': []}
    seq = Counter()
    for split in rows:
        for g in groups:
            n = 64 if split == 'reserve_unscheduled' else g[split + '_count']
            if not n:
                continue
            strata = {k: rng.permutation(n) for k in c.FIELDS}
            for i in range(n):
                u = {k: (int(strata[k][i]) + float(rng.random_sample())) / n for k in c.FIELDS}
                pre, post = {}, {}
                for k in c.FIELDS:
                    s = g['parameter_bounds'][k]
                    lo, hi = s['lower'], s['upper']
                    pre[k] = lo+u[k]*(hi-lo) if k in c.GEOM else math.exp(
                        math.log(lo)+u[k]*(math.log(hi)-math.log(lo)))
                    post[k] = min(hi,max(lo,lo+round((pre[k]-lo)/c.GEOM[k])*c.GEOM[k])) if k in c.GEOM else pre[k]
                if split == 'reserve_unscheduled':
                    cid = 'SD_4C_R_%s_%03d' % (g['name'], i+1)
                    batch = 'unscheduled_reserve'
                else:
                    seq[split] += 1
                    j = seq[split]
                    cid = 'SD_4C_%s_%06d' % ('D' if split == 'development' else 'B', j)
                    batch = c.BATCHES[split][(j-1)//500]
                r = dict(topology='SD-CTLE', group=g['name'], split=split, candidate_id=cid,
                         uid='SD-CTLE|stage4c|'+cid, batch_id=batch, group_index=i+1,
                         sampler_version=c.VERSION, config_sha256=config_hash,
                         parameters_si=post, prequant_si=pre, lhs_u=u,
                         lhs_strata={k:int(strata[k][i]) for k in c.FIELDS},
                         random_stream_id='synthetic')
                if split == 'reserve_unscheduled':
                    r.update(reserve_for='development' if i%2 == 0 else 'blind',
                             reserve_order_within_split=(i+2)//2)
                rows[split].append(r)
    paths = {'development':root/'development_manifest.jsonl', 'blind':private/'blind_manifest.jsonl',
             'reserve_unscheduled':private/'reserve_manifest.jsonl'}
    for split, path in paths.items():
        path.write_bytes(c.canonical(rows[split]))
    hashes = {s:c.core.digest(p) for s,p in paths.items()}
    group = dict(topology='SD-CTLE', mapping_errors=[],
                 template_sha256=c.core.digest(c.REFERENCE/'template.scs'),
                 topology_sha256=c.core.digest(c.REFERENCE/'topology.json'))
    for split, key in (('development','development_manifest_sha256'),
                       ('blind','blind_manifest_sha256'),('reserve_unscheduled','reserve_sha256')):
        group[key] = c.sha(c.canonical(rows[split]))
    result = dict(status='STATIC_PASS_PENDING_RESEARCH_REVIEW', reproducibility='PASS',
                  spectre_executed=False, groups=[group], development_sha256=hashes['development'],
                  blind_sha256=hashes['blind'], reserve_sha256=hashes['reserve_unscheduled'])
    dump(root/'preflight_results.json', result)
    dump(root/'validation_report.json', dict(offline_checks_status='PASS',spectre_executed=False))
    mappings = [dict(field=k,symbol=v,declared=True,used=True,
                     template='synthetic/SD-CTLE/template.scs') for k,v in c.SYMBOLS.items()]
    dump(root/'netlist_mapping_review.json', mappings)
    (root/'netlist_mapping_review.csv').write_text(
        'topology,field,symbol,declared,used\n' + ''.join(
        'SD-CTLE,%s,%s,True,True\n' % (r['field'],r['symbol']) for r in mappings))
    dump(root/'git_isolation_check.json', dict(status='PASS',git_ls_files_private_blind=[]))
    (root/'failure_replacement_protocol.md').write_text('Synthetic protocol\n')
    spec = copy.deepcopy(c.SPEC)
    spec['preflight_pins'] = {n:c.core.digest(root/n) for n in spec['preflight_pins']}
    return spec, rows


def renderer(tmp):
    topo, cfg = c.reference_setup()
    model = tmp/'synthetic_model.scs'
    model.write_text('// synthetic test stub, never simulated\n')
    template = tmp/'synthetic_template.scs'
    text = (c.REFERENCE/'template.scs').read_text()
    text = text.replace('/home/minlei/iPDK/iPDK_CRN28HPC/tsmcN28/../models/spectre/toplevel.scs', str(model))
    template.write_text(text)
    c.core.CFG['model_include'] = str(model)
    mapped = copy.deepcopy(topo)
    lines, names, _ = c.core.prepare_netlist(template, mapped)
    return topo, cfg, lines, names


def mini_plan():
    point = dict(w_finger_m=1.5e-6,l_m=120e-9,rl_ohm=130.,rs_ohm=700.,cs_f=2e-14,ibias_a=.001)
    def item(cid, batch, order=None):
        return dict(uid='SD-CTLE|stage4c|'+cid, candidate_id=cid, group='global_lhs',
                    split='development', batch_id=batch, group_index=1, parameters_si=dict(point),
                    group_seed='',reserve_order=order)
    originals = [item('SD_4C_D_%06d'%i, 'development_%03d'%((i-1)//2+1)) for i in range(1,5)]
    reserves = [item('SD_4C_R_global_lhs_%03d'%i, 'unscheduled_reserve',i) for i in (1,2,3)]
    return dict(topology='SD-CTLE',stage='stage4c',split='development',
                sampling_config_version=c.VERSION, originals=originals,reserves=reserves)


def fake_output(dest, item):
    cid = item['candidate_id']
    d = c.raw_directory(dest, cid)
    if (d/'execution.json').exists():
        return
    starts = dest/'_starts'/cid
    starts.mkdir(parents=True, exist_ok=True)
    dump(starts/'one.json',dict(state='started'))
    dump(d/'execution.json',dict(status='completed',seconds=.01,returncode=0))
    (d/'console.log').write_text('synthetic\n')
    (d/'spectre.log').write_text('')
    (d/'psf').mkdir(exist_ok=True)
    dump(d/'extraction_done.json',dict(ocean_returned=True))
    sat = .8 if cid == 'SD_4C_D_000002' else .1
    dc = dict(dc_analysis=1,ac_analysis=1,vdd_v=.9,vin_p_v=.5,vin_n_v=.5,
              vout_p_v=.6,vout_n_v=.6,vsource1_v=.1,vsource2_v=.1,
              i_vdd_a=-.002,i_bias1_a=.001,i_bias2_a=.001)
    for mos in ('M2','M3'):
        for key, value in dict(region=2.,vgs=.4,vds=.5,vbs=0.,vth=.3,vdsat=sat,
                               id=.001,gm=.002,gds=.00001).items():
            dc[mos+'.'+key] = value
    (d/'dc.tsv').write_text(''.join('%s\t%s\n'%(k,v) for k,v in dc.items()))
    # One original and its first reserve have a technical AC failure.
    if cid not in ('SD_4C_D_000001','SD_4C_R_global_lhs_001'):
        f=c.core.GRID
        h=1+1j*f/1e11
        waves = np.column_stack([f, np.full_like(f,.5),np.zeros_like(f),
                                 f,np.full_like(f,-.5),np.zeros_like(f),
                                 f,h.real/2,h.imag/2,f,-h.real/2,-h.imag/2])
        np.savetxt(str(d/'ac.tsv'), waves, fmt='%.17g')


class OfflineTests(unittest.TestCase):
    def test_cli_routes_only_requested_split(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            plans = {'development': mini_plan(), 'blind': dict(mini_plan(), split='blind')}
            routed = []
            def plan(records, split):
                routed.append(split)
                return plans[split]
            def out(split):
                return root / split
            for argv, expected in (([], 'development'), (['run'], 'development'),
                                   (['--blind'], 'blind'), (['run','--blind'], 'blind')):
                routed[:] = []
                with mock.patch.object(sys, 'argv', ['driver'] + argv), \
                     mock.patch.multiple(c, check_dependencies=mock.DEFAULT, check_git_isolation=mock.DEFAULT,
                                         load_inputs=mock.DEFAULT, reference_setup=mock.DEFAULT,
                                         stream_plan=mock.DEFAULT, output=mock.DEFAULT,
                                         project_lock=mock.DEFAULT, prepare_renderer=mock.DEFAULT,
                                         run_stream=mock.DEFAULT) as m, \
                     mock.patch.object(c.shutil, 'which', return_value='/synthetic/tool'), \
                     mock.patch.object(c.subprocess, 'run',
                                       return_value=SimpleNamespace(returncode=0, stdout='synthetic')):
                    m['load_inputs'].return_value = {}
                    m['stream_plan'].side_effect = plan
                    m['output'].side_effect = out
                    m['project_lock'].return_value = root/'lock'
                    m['prepare_renderer'].return_value = (None, {'provenance': {}}, None, None)
                    self.assertEqual(c.main(), 0)
                    self.assertEqual(m['run_stream'].call_count, 1)
                    self.assertEqual(m['run_stream'].call_args[0][1]['split'], expected)
                    self.assertTrue(all(call[0][0] == expected for call in m['output'].call_args_list))
                self.assertEqual(routed, [expected] if expected == 'development' else ['blind','development'])
            for args in (['--blind','--blind'], ['run','status'], ['--unknown']):
                with self.assertRaises(c.StageError):
                    c.parse_cli(args)

    def test_shell_preserves_cadence_environment(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake = root/'fake-python'
            fake.write_text('#!/bin/sh\nprintf "%s\\n" "$*" "${LD_LIBRARY_PATH-unset}" '
                            '"${LD_PRELOAD-unset}" "${CTLE_CADENCE_LD_LIBRARY_PATH-unset}" '
                            '"${CTLE_CADENCE_LD_PRELOAD-unset}"\n')
            fake.chmod(0o700)
            env = os.environ.copy()
            env.update(CTLE_PYTHON=str(fake), LD_LIBRARY_PATH='/synthetic/cadence', LD_PRELOAD='libc.so.6')
            launcher = str(c.ROOT/'run_sd_ctle_stage4c.sh')
            lines = subprocess.check_output(['bash',launcher,'--blind','status'], env=env,
                                            universal_newlines=True).splitlines()
            self.assertEqual(lines, ['script/sd_ctle_stage4c.py --blind status','unset','unset',
                                     '/synthetic/cadence','libc.so.6'])
            with mock.patch.dict(os.environ, {'CTLE_CADENCE_LD_LIBRARY_PATH':'/synthetic/cadence',
                                               'CTLE_CADENCE_LD_PRELOAD':'libc.so.6'}, clear=True):
                self.assertEqual(c.core.cadence_env()['LD_LIBRARY_PATH'], '/synthetic/cadence')
                self.assertEqual(c.core.cadence_env()['LD_PRELOAD'], 'libc.so.6')
            for key in ('LD_LIBRARY_PATH','LD_PRELOAD'):
                env.pop(key, None)
            env['CTLE_CADENCE_LD_LIBRARY_PATH'] = 'stale'
            env['CTLE_CADENCE_LD_PRELOAD'] = 'stale'
            lines = subprocess.check_output(['bash',launcher], env=env, universal_newlines=True).splitlines()
            self.assertEqual(lines[1:], ['unset']*4)

    def test_budget_counts_and_private_totals(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dev, blind = root/'dev', root/'private'/'blind'
            dp = mini_plan()
            bp = dict(dp, split='blind', originals=[dict(dp['originals'][0], candidate_id='SD_4C_B_000001')],
                      reserves=[])
            def starts(dest, cid, states):
                d = dest/'_starts'/cid
                d.mkdir(parents=True)
                for i, state in enumerate(states):
                    dump(d/('%d.json'%i), {'state':state})
            starts(dev, 'SD_4C_D_000001', ['started','started','launch_intent','not_started'])
            starts(dev, 'SD_4C_R_global_lhs_001', ['started','launch_intent'])
            starts(blind, 'SD_4C_B_000001', ['started','started'])
            (dev/'_records'/'.record_interrupted').mkdir(parents=True)
            with mock.patch.multiple(c, DEV_OUT=dev, BLIND_OUT=blind), \
                 mock.patch.object(c, 'verify_metadata'):
                d = c.budget_report('development', dp)
                self.assertEqual((d['extra_confirmed'], d['extra_possible']), (2,4))
                self.assertEqual(set(d['streams']), {'development'})
                b = c.budget_report('blind', bp, dp)
                self.assertEqual((b['extra_confirmed'], b['extra_possible']), (3,5))
                c.write_budget('development', dp)
                self.assertNotIn('blind', (dev/'budget_report.json').read_text())
                c.write_budget('blind', bp, dp)
                self.assertTrue((blind/'budget_report.json').is_file())
                with mock.patch.dict(c.SPEC, {'extra_simulation_budget_per_topology': 3}):
                    self.assertEqual(c.budget_report('blind', bp, dp)['budget_status'], 'EXCEEDED')

    def test_finalize_cli_never_starts_cadence(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dest = root/'dev'
            dest.mkdir()
            plan = mini_plan()
            with mock.patch.object(sys, 'argv', ['driver','finalize']), \
                 mock.patch.multiple(c, check_dependencies=mock.DEFAULT, check_git_isolation=mock.DEFAULT,
                                     load_inputs=mock.DEFAULT, reference_setup=mock.DEFAULT,
                                     stream_plan=mock.DEFAULT, output=mock.DEFAULT, project_lock=mock.DEFAULT,
                                     existing_plans=mock.DEFAULT, finalize=mock.DEFAULT,
                                     write_budget=mock.DEFAULT) as m, \
                 mock.patch.object(c.subprocess, 'Popen', side_effect=AssertionError('no process')), \
                 mock.patch.object(c.subprocess, 'run', side_effect=AssertionError('no command')):
                m['stream_plan'].return_value = plan
                m['output'].return_value = dest
                m['project_lock'].return_value = root/'lock'
                self.assertEqual(c.main(), 0)
                m['finalize'].assert_called_once_with(dest, plan)

    def test_reused_pid_with_live_session_blocks_cleanup(self):
        boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        marker = dict(pid=444, start_ticks='old', session=444, boot_id=boot)
        def identity(pid):
            return dict(start_ticks='new', state='S', session=123 if pid == 444 else 444)
        with mock.patch.object(c, 'linux_identity', side_effect=identity), \
             mock.patch.object(Path, 'iterdir', return_value=iter([Path('/proc/555')])):
            self.assertTrue(c.live_session(marker))

    def test_model_range_replacement_and_legacy_adoption(self):
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(c.core.CFG):
            root = Path(td)
            dest = root/'dev'
            render = renderer(root)
            plan = mini_plan()
            batches = {'development':('development_001','development_002'), 'blind':('blind_001',)}
            def fake_ocean(d, rd, count, lock):
                for item in c.core.load_json(rd/'queue.json'):
                    fake_output(d, item)
                    if item['candidate_id'] == 'SD_4C_D_000003':
                        (c.raw_directory(d, item['candidate_id'])/'spectre.log').write_text('CMI-2440\n')
            with mock.patch.multiple(c, DEV_OUT=dest, BLIND_OUT=root/'private', BATCHES=batches), \
                 mock.patch.dict(c.SPEC, {'batch_size':2}), \
                 mock.patch.object(c, 'run_ocean', side_effect=fake_ocean):
                with mock.patch.object(c, 'code_hashes', return_value=c.SPEC['legacy_code_sha256']):
                    with (root/'lock').open('a') as lock:
                        c.run_stream(dest, plan, render, lock)
                summary = c.core.load_json(dest/'summary.json')
                self.assertEqual(summary['technical_failure_count'], 3)
                self.assertEqual(summary['numeric_op_not_pass_count'], 1)
                self.assertIn('MODEL_RANGE', c.read_record(dest,'SD_4C_D_000003')['technical_reason'])
                before = c.core.digest(dest/'sampling_plan.json')
                with self.assertRaises(c.StageError):
                    c.verify_metadata(dest, plan)
                c.adopt(dest, plan)
                c.verify_metadata(dest, plan)
                self.assertEqual(c.core.digest(dest/'sampling_plan.json'), before)
                c.adopt(dest, plan)
                with mock.patch.object(c, 'run_ocean', side_effect=AssertionError('must skip')):
                    with (root/'lock').open('a') as lock:
                        c.run_stream(dest, plan, render, lock)

    def test_frozen_format_and_corruption(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'preflight'
            spec, rows=fixture(p)
            loaded=c.load_inputs(p,spec)
            self.assertEqual([len(loaded[k]) for k in rows], [4500,500,320])
            g=c.core.load_json(p/'stage4c_preflight_config.json')['topologies'][0]['groups'][0]
            bad=copy.deepcopy(rows['development'][0])
            bad['parameters_si']['w_finger_m'] += 1e-9
            with self.assertRaises(c.StageError):
                c.validate_row(bad,g,spec['preflight_pins']['stage4c_preflight_config.json'],'development')
            with (p/'private_blind/blind_manifest.jsonl').open('ab') as f:
                f.write(b'\n')
            with self.assertRaises(c.StageError):
                c.load_inputs(p,spec)

    def test_git_isolation(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            p=root/'dataset/setup/stage4/stage4c_preflight'
            private=p/'private_blind'
            private.mkdir(parents=True)
            (p/'.gitignore').write_text('/private_blind/\n')
            (private/'blind_manifest.jsonl').write_text('synthetic\n')
            subprocess.check_call(['git','init','-q',str(root)])
            with mock.patch.multiple(c, PROJECT=root, PRIVATE=private, BLIND_OUT=private/'stage4c_results/SD-CTLE'):
                c.check_git_isolation()
                subprocess.check_call(['git','-C',str(root),'add','-f',str(private/'blind_manifest.jsonl')])
                with self.assertRaises(c.StageError):
                    c.check_git_isolation()

    def test_render_and_resume_replacement_publication(self):
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(c.core.CFG):
            tmp=Path(td)
            render=renderer(tmp)
            plans={'development':mini_plan(), 'blind':mini_plan()}
            self.assertEqual(c.deck_check(plans,render),0)
            deck=c.core.render(render[2],render[3],dict(mini_plan()['originals'][0]['parameters_si'],
                                                       sample_id='synthetic'),render[0])
            self.assertEqual(deck.count('acResp ac start=100k stop=100G dec=200'),1)
            self.assertEqual({k:render[3][v] for k,v in c.SYMBOLS.items()},{k:k for k in c.FIELDS})
            batches={'development':('development_001','development_002'), 'blind':('blind_001',)}
            dest=tmp/'development'
            plan=mini_plan()
            calls=[]
            def fake_ocean(d, rd, count, lock):
                queue=c.core.load_json(rd/'queue.json')
                calls.append(len(queue))
                for item in queue:
                    fake_output(d,item)
                    if len(calls)==1:
                        raise RuntimeError('synthetic interruption')
            with mock.patch.multiple(c, DEV_OUT=dest, BLIND_OUT=tmp/'blind', BATCHES=batches), \
                 mock.patch.dict(c.SPEC, {'batch_size':2}), \
                 mock.patch.object(c,'run_ocean',side_effect=fake_ocean):
                with (tmp/'lock').open('a') as lock:
                    with self.assertRaises(RuntimeError):
                        c.run_stream(dest,plan,render,lock)
                    c.run_stream(dest,plan,render,lock)
                state=c.validate_state(dest,plan)
                chains=state['batches']['development_001']
                self.assertEqual(len(chains[0]['chain']),3)
                self.assertEqual(len(chains[1]['chain']),1)
                summary=c.core.load_json(dest/'summary.json')
                self.assertEqual(summary['ac_valid_count'],4)
                self.assertEqual(summary['technical_failure_count'],2)
                self.assertEqual(summary['confirmed_launch_count'],6)
                self.assertEqual(summary['numeric_op_not_pass_count'],1)
                self.assertFalse((dest/'_work').exists())
                self.assertTrue((dest/'raw/SD_4C_D_000001/input.scs').is_file())
                self.assertTrue((dest/'raw/SD_4C_R_global_lhs_001/dc.tsv').is_file())
                old_calls=len(calls)
                with mock.patch.object(c.subprocess,'Popen',side_effect=AssertionError('must not launch')):
                    c.finalize(dest,plan)
                    c.cleanup(dest,plan)
                    c.verify_publication(dest,dest,plan,state,batches['development'])
                self.assertEqual(len(calls),old_calls)
                with (dest/'lock').open('a') as lock:
                    c.run_stream(dest,plan,render,lock)
                self.assertEqual(len(calls),old_calls)


    def test_blind_stream_isolation(self):
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(c.core.CFG):
            tmp=Path(td)
            render=renderer(tmp)
            dev, blind=tmp/'development',tmp/'private'/'blind'
            batches={'development':('development_001','development_002'), 'blind':('blind_001',)}
            dp=mini_plan()
            bp=copy.deepcopy(dp)
            bp['split']='blind'
            bp['originals']=bp['originals'][:2]
            for i,r in enumerate(bp['originals'],1):
                cid='SD_4C_B_%06d'%i
                r.update(candidate_id=cid,uid='SD-CTLE|stage4c|'+cid,split='blind',batch_id='blind_001')
            bp['reserves']=[]
            def fake_ocean(d, rd, count, lock):
                for item in c.core.load_json(rd/'queue.json'):
                    fake_output(d,item)
            with mock.patch.multiple(c, DEV_OUT=dev, BLIND_OUT=blind, PRIVATE=tmp/'private', BATCHES=batches), \
                 mock.patch.dict(c.SPEC, {'batch_size':2}), \
                 mock.patch.object(c,'run_ocean',side_effect=fake_ocean):
                with (tmp/'lock').open('a') as lock:
                    c.run_stream(dev,dp,render,lock)
                    c.run_stream(blind,bp,render,lock)
                self.assertEqual(c.core.load_json(blind/'summary.json')['ac_valid_count'],2)
                self.assertEqual(c.core.load_json(dev/'summary.json')['ac_valid_count'],4)
                self.assertNotIn('SD_4C_B_', (dev/'sampling_plan.json').read_text())
                self.assertNotIn('SD_4C_B_', (dev/'data/sampling_manifest.csv').read_text())
                self.assertTrue((blind/'raw/SD_4C_B_000001/input.scs').is_file())
                self.assertFalse((dev/'raw/SD_4C_B_000001').exists())

    def test_numeric_failure_is_not_technical(self):
        execution={'status':'completed'}
        v={'run_status':'completed','ac_data_pass':'pass','op_data_pass':'pass',
           'dc_success':'pass','saturation_pass':'fail','failure_reason':'SAT_MARGIN'}
        self.assertEqual(c.technical_reason(execution,v,np.ones(1201)), '')
        v['op_data_pass']='unknown'
        self.assertIn('OP_EXTRACTION_MISSING',c.technical_reason(execution,v,np.ones(1201)))
        v['op_data_pass']='pass'
        v['failure_reason']='MODEL_RANGE'
        self.assertIn('MODEL_RANGE',c.technical_reason(execution,v,np.ones(1201)))
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d/'console.log').write_text('MODEL_RANGE\n')
            v['failure_reason'] = 'SAT_MARGIN'
            v['reasons_json'] = '[]'
            c.mark_model_range(d, v)
            self.assertIn('MODEL_RANGE', c.technical_reason(execution, v, np.ones(1201)))
            self.assertEqual(json.loads(v['reasons_json'])[0]['code'], 'MODEL_RANGE')


    def test_fake_process_and_extraction_resume(self):
        import os
        with tempfile.TemporaryDirectory() as td:
            tmp=Path(td)
            dest=tmp/'stream'
            d=dest/'_work'/'SD_4C_D_000001'
            d.mkdir(parents=True)
            (d/'input.scs').write_text('// synthetic\n')
            (d/'parameters.json').write_text('{}')
            fake=tmp/'fake_spectre'
            fake.write_text('#!/bin/sh\nmkdir psf\necho synthetic\n')
            fake.chmod(0o700)
            real_popen=subprocess.Popen
            launches=[]
            def fake_popen(args, **kwargs):
                self.assertEqual(args[0],'spectre')
                launches.append(args)
                return real_popen([str(fake)], **kwargs)
            item=dict(candidate_id='SD_4C_D_000001')
            with mock.patch.object(c,'worker_item',return_value=(dest,d,item)), \
                 mock.patch.object(c.subprocess,'Popen',side_effect=fake_popen):
                self.assertEqual(c.simulate(1),0)
                self.assertEqual(c.simulate(1),0)
                self.assertEqual(len(launches),1)
                (d/'dc.tsv').write_text('partial\n')
                self.assertEqual(c.needs_extract(1),0)
                self.assertFalse((d/'dc.tsv').exists())
                self.assertEqual(c.mark_extract(1,True),0)
                self.assertEqual(c.needs_extract(1),1)
            marker=tmp/'active.json'
            dump(marker,c.linux_identity(os.getpid()))
            with self.assertRaises(c.StageError):
                c.no_live_marker(marker)

    def test_reserve_exhaustion(self):
        with tempfile.TemporaryDirectory() as td:
            dest=Path(td)
            plan=mini_plan()
            batches={'development':('development_001','development_002'), 'blind':('blind_001',)}
            with mock.patch.multiple(c,BATCHES=batches), mock.patch.dict(c.SPEC,{'batch_size':2}):
                state=c.state_initial(plan)
                state['batches']['development_001'][0]['chain'] += [
                    r['candidate_id'] for r in plan['reserves']]
                c.previous.atomic_json(dest/'state.json',state)
                with mock.patch.object(c,'read_record',return_value={'technical_status':'failed'}):
                    with self.assertRaises(c.StageError):
                        c.advance_state(dest,plan,'development_001')


    def test_stage4b_headers_and_ocn_structure(self):
        # Headers transcribed from the actual Stage 4B published CSV files.
        expected={
          'parameters':'sample_id,w_finger_m,l_m,rl_ohm,rs_ohm,cs_f,ibias_a',
          'circuit_op':'sample_id,vdd_v,vin_p_v,vin_n_v,vout_p_v,vout_n_v,vsource1_v,vsource2_v,vin_cm_v,vout_cm_v,vout_diff_dc_v,i_vdd_a,i_bias1_a,i_bias2_a,p_vdd_w',
          'mos_op':'sample_id,device_name,mos_type,role,op_path,region_raw,region_label,vg_v,vd_v,vs_v,vb_v,vgs_ext_v,vds_ext_v,vgd_ext_v,vgb_ext_v,vbs_ext_v,vbd_ext_v,vgs_v,vds_v,vgd_v,vgb_v,vbs_v,vbd_v,vth_v,vdsat_v,saturation_margin_v,id_a,gm_s,gds_s,gmb_s,cgs_f,cgd_f,cdb_f,gm_over_id_per_v,gm_over_gds',
          'validation':'sample_id,parameter_valid,run_status,dc_success,ac_success,op_data_pass,region_pass,saturation_pass,voltage_pass,bias_pass,node_pass,symmetry_pass,power_pass,body_junction_pass,frequency_grid_pass,ac_data_pass,dc_operating_valid,reliability_status,body_layout_status,reliability_verified,final_valid,release_verified,failure_reason,reasons_json,simulation_time_s,warning_count,numeric_op_pass',
          'response_metrics':'sample_id,ac_data_pass,lf_gain_db,peak_gain_db,peaking_db,peak_frequency_hz,peak_location,post_peak_3db_frequency_hz,post_peak_3db_status,gain_10ghz_db,gain_25ghz_db,gain_40ghz_db,gain_50ghz_db',
          'sampling_manifest':'sample_id,topology,stage,batch_id,sampling_group,random_seed,group_seed,sampling_method,sampling_config_version,include_in_formal_stage4,run_status,spectre_status,ac_data_pass,op_data_pass,numeric_op_pass,diagnostics_retained,diagnostics_path,w_finger_m,l_m,rl_ohm,rs_ohm,cs_f,ibias_a,sampling_origin,group_row,batch_shuffle_seed,batch_assignment_seed,exploratory_group'
        }
        self.assertEqual({k:','.join(v) for k,v in c.previous.schemas().items()},expected)
        text=(c.ROOT/'sd_ctle_stage4c.ocn').read_text()
        depth=0
        for line in text.splitlines():
            quoted=False
            escaped=False
            for ch in line:
                if escaped:
                    escaped=False
                elif quoted and ch == chr(92):
                    escaped=True
                elif ch == '"':
                    quoted=not quoted
                elif not quoted and ch == ';':
                    break
                elif not quoted and ch == '(':
                    depth+=1
                elif not quoted and ch == ')':
                    depth-=1
                    self.assertGreaterEqual(depth,0)
        self.assertEqual(depth,0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
