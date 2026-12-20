"""Offline-only tests. Never calls Ocean/Spectre or writes formal manifests."""
import collections
import copy
import hashlib
import json
import re
import os
import subprocess
import shutil
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).parent))
import ctle_ind_stage4c as s

def synthetic_frozen_regression():
    """Real 18k/2k/1536 layout; all bytes synthetic and confined to TemporaryDirectory."""
    original_conf=s.load(s.SETTINGS)
    source_pre=s.PRE; source_stage4b=s.SOURCE
    with tempfile.TemporaryDirectory(prefix='ind4c_hash_test_') as tmp:
        root=Path(tmp); project=root/'Inverse-main'; base=project/'dataset/setup/stage4'
        pre=base/'stage4c_preflight'; private=pre/'private_blind'; private.mkdir(parents=True)
        (pre/'.gitignore').write_text('/private_blind/\n')
        subprocess.run(['git','init','-q',str(root)],check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        stage4b=base/'CTLE-IND/stage4b'; stage4b.mkdir(parents=True)
        script=project/'script'; script.mkdir(parents=True)
        for name in ('stage4c_preflight_config.json','validation_report.json','netlist_mapping_review.json'):
            shutil.copyfile(str(source_pre/name),str(pre/name))
        for name in ('template.scs','topology.json','config.json'):
            shutil.copyfile(str(source_stage4b/name),str(stage4b/name))
        specs={g['name']:g['parameter_bounds'] for g in next(x for x in s.load(source_pre/'stage4c_preflight_config.json')['topologies'] if x['topology']=='CTLE-IND')['groups']}
        rows={'development':[],'blind':[],'reserve':[]}
        serial={'development':0,'blind':0}; n_unique=0
        for group,(nd,nb) in original_conf['groups'].items():
            for split,n in (('development',nd),('blind',nb),('reserve',64)):
                for index in range(1,n+1):
                    n_unique+=1; fields=specs[group]
                    params={f:sp['lower'] if sp['quantization_step'] else (sp['lower']+sp['upper'])/2 for f,sp in fields.items()}
                    cs=fields['cs_f']; params['cs_f']=cs['lower']+(cs['upper']-cs['lower'])*n_unique/100000
                    if split=='reserve':
                        cid='IND_4C_R_'+group+'_%03d'%index; batch='unscheduled_reserve'
                    else:
                        serial[split]+=1; order=serial[split]
                        cid='IND_4C_'+('D' if split=='development' else 'B')+'_%06d'%order
                        batch=split+'_%03d'%((order-1)//500+1)
                    row=dict(topology='CTLE-IND',group=group,split=split if split!='reserve' else 'reserve_unscheduled',candidate_id=cid,uid='CTLE-IND|stage4c|'+cid,batch_id=batch,config_sha256=original_conf['preflight_config_sha256'],parameters_si=params)
                    if split=='reserve': row.update(reserve_for='development' if index%2 else 'blind',reserve_order_within_split=(index+1)//2,group_index=index)
                    rows[split].append(row)
        expected_total={'development':18000,'blind':2000,'reserve':1536}
        files={'development':pre/'development_manifest.jsonl','blind':private/'blind_manifest.jsonl','reserve':private/'reserve_manifest.jsonl'}
        conf=copy.deepcopy(original_conf); report=s.load(source_pre/'preflight_results.json')
        ind=next(x for x in report['groups'] if x['topology']=='CTLE-IND')
        report_keys={'development':'development_sha256','blind':'blind_sha256','reserve':'reserve_sha256'}
        local_keys={'development':'development_manifest_sha256','blind':'blind_manifest_sha256','reserve':'reserve_manifest_sha256'}
        for split,path in files.items():
            # Other-topology rows force global and IND hashes to have different scopes.
            others=[]
            for i in range(expected_total[split]-len(rows[split])):
                other=copy.deepcopy(rows[split][i%len(rows[split])]); other['topology']='SD-CTLE'
                other['uid']='SD-CTLE|stage4c|SD_SYN_%06d'%i
                others.append(other)
            path.write_bytes(s.canonical_rows(rows[split]+others))
            report[report_keys[split]]=s.sha(path)
            local=hashlib.sha256(s.canonical_rows(rows[split])).hexdigest()
            conf[local_keys[split]]=local
            ind['reserve_sha256' if split=='reserve' else local_keys[split]]=local
            assert report[report_keys[split]]!=local
        (pre/'preflight_results.json').write_text(json.dumps(report))
        settings=script/'ctle_ind_stage4c_v01.json'; settings.write_text(json.dumps(conf))
        dev=base/'CTLE-IND/stage4c'; blind=private/'stage4c_runs/CTLE-IND'
        with patch.multiple(s,PROJECT=project,BASE=base,PRE=pre,PRIVATE=private,SOURCE=stage4b,DEV=dev,BLIND=blind,SETTINGS=settings),patch.object(s,'verify_models',return_value=None):
            _,selected,reserve=s.frozen()
            assert [len(selected[k]) for k in ('development','blind','reserve')]==[4500,500,384]
            assert all(len(reserve[(sp,g)])==32 for sp in ('development','blind') for g in conf['groups'])
            prepared,_=s.prepare('development')
            assert prepared['count']==4500 and len(prepared['slots'])==4500
            assert s.plan('development')[0]['count']==4500
            assert not blind.exists() and 'IND_4C_B_' not in (dev/'sampling_plan.json').read_text()
            s.prepare('blind')
            assert s.plan('blind')[0]['count']==500
            assert 'IND_4C_D_' not in (blind/'sampling_plan.json').read_text()
            # Tampering with global bytes rejects both frozen() and the recovery plan().
            blind_bytes=files['blind'].read_bytes()
            files['blind'].write_bytes(blind_bytes+b'\n')
            for call in (s.frozen,lambda:s.plan('development')):
                try: call()
                except ValueError as error: assert 'Global blind manifest SHA-256' in str(error)
                else: raise AssertionError('Global blind tampering accepted')
            files['blind'].write_bytes(blind_bytes)
            # Re-sign only the global hash: per-topology canonical hash still detects change.
            changed=copy.deepcopy(rows['development']); changed[0]['parameters_si']['cs_f']*=1.00001
            extra=files['development'].read_text().splitlines()[4500:]
            files['development'].write_bytes(s.canonical_rows(changed)+('\n'.join(extra)+'\n').encode())
            report['development_sha256']=s.sha(files['development'])
            (pre/'preflight_results.json').write_text(json.dumps(report))
            for call in (s.frozen,lambda:s.plan('development')):
                try: call()
                except ValueError as error: assert 'CTLE-IND development canonical' in str(error)
                else: raise AssertionError('Per-topology candidate tampering accepted')
    return True

def shell_environment_regression():
    sh=Path(__file__).with_name('run_ctle_ind_stage4c.sh')
    assert subprocess.run(['bash','-n',str(sh)],check=False).returncode==0
    with tempfile.TemporaryDirectory() as temp:
        bindir=Path(temp)/'bin'; bindir.mkdir()
        capture=Path(temp)/'capture.txt'
        fake=bindir/'python3'
        fake.write_text('#!/bin/sh\nprintf "%s\\n" "${CTLE_CADENCE_LD_LIBRARY_PATH-UNSET}" "${CTLE_CADENCE_LD_PRELOAD-UNSET}" "${LD_LIBRARY_PATH-UNSET}" "${LD_PRELOAD-UNSET}" "$*" > "$CTLE_SHELL_CAPTURE"\n')
        fake.chmod(0o755)
        env=os.environ.copy()
        env.update(PATH=str(bindir)+os.pathsep+env.get('PATH',''),LD_LIBRARY_PATH='/tmp/ctle-cadence-libs',LD_PRELOAD='libm.so.6',CTLE_SHELL_CAPTURE=str(capture))
        subprocess.run(['bash',str(sh),'status','development'],env=env,check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        assert capture.read_text().splitlines()==['/tmp/ctle-cadence-libs','libm.so.6','UNSET','UNSET','script/ctle_ind_stage4c.py status development']
    with patch.dict(os.environ,{'CTLE_CADENCE_LD_LIBRARY_PATH':'/tmp/ctle-cadence-libs',
                                 'CTLE_CADENCE_LD_PRELOAD':'libm.so.6'},clear=True):
        restored=s.core.cadence_env()
        assert restored['LD_LIBRARY_PATH']=='/tmp/ctle-cadence-libs'
        assert restored['LD_PRELOAD']=='libm.so.6'
        assert 'CTLE_CADENCE_LD_LIBRARY_PATH' not in restored
    return True

def check():
    report={}
    c=s.load(s.SETTINGS); pre=s.load(s.PRE/'preflight_results.json')
    entry=next(x for x in pre['groups'] if x['topology']==s.TOPOLOGY)
    assert [entry['development'],entry['blind'],entry['reserve_n']]==[4500,500,384]
    assert c['development_manifest_sha256']==entry['development_manifest_sha256']
    assert c['blind_manifest_sha256']==entry['blind_manifest_sha256']
    assert c['reserve_manifest_sha256']==entry['reserve_sha256']
    assert s.sha(s.PRE/'stage4c_preflight_config.json')==c['preflight_config_sha256']
    assert s.sha(s.SOURCE/'template.scs')==c['template_sha256']
    assert s.sha(s.SOURCE/'topology.json')==c['topology_sha256']
    assert sum(x[0] for x in c['groups'].values())==4500
    assert sum(x[1] for x in c['groups'].values())==500
    assert len(s.BATCHES['development'])==9 and len(s.BATCHES['blind'])==1
    report['public_hash_quota_batch']='PASS'
    assert shell_environment_regression()
    report['linux_shell_cadence_env_handoff']='PASS'
    assert synthetic_frozen_regression()
    report['global_vs_topology_hash_prepare_blind_tamper']='PASS'
    p={'sample_id':'IND_4C_D_000001','w_finger_m':8e-7,'l_m':60e-9,'rl_ohm':100.,'rs_ohm':500.,'cs_f':100e-15,'ibias_a':500e-6,'ind_h':400e-12}
    top=s.load(s.SOURCE/'topology.json')
    d=s.deck(p,top)
    assert len(re.findall(r'^L[01] \([^\n]+inductor l=IND$',d,re.M))==2
    assert d.count('l=IND')==2
    assert 'acResp ac start=100k stop=100G dec=200' in d
    assert 'reltol=1e-3 vabstol=1e-6 iabstol=1e-12' in d
    assert any(line.startswith('Vin\\- ') and 'phase=180' in line for line in d.splitlines()) and any(line.startswith('Vin\\+ ') and 'phase=0' in line for line in d.splitlines())
    assert 'CL=4.0000000000000001e-14' in d or 'CL=4e-14' in d
    assert 'RL=100' in d and ('IND=4.0000000000000001e-10' in d or 'IND=4e-10' in d)
    assert 'W=7.9999999999999996e-07' in d and 'L=5.9999999999999995e-08' in d
    assert 'include "' in d and 'section=top_tt' in d
    for field in s.FIELDS:
        sym=next(x['netlist'] for x in top['parameters'] if x['field']==field)
        assert re.search(r'\b'+sym+r'=',d)
    report['deck_units_bindings_grid_phase']='PASS'
    s.init_core()
    with tempfile.TemporaryDirectory() as temp:
        data=Path(temp)/'data'
        sid=p['sample_id']
        one=lambda fields: dict.fromkeys(fields,'')
        val=one(s.core.SPEC['headers']['validation'].split(',')); val.update(sample_id=sid,run_status='completed',ac_data_pass='pass',op_data_pass='pass',numeric_op_pass='false')
        manifest=one(s.MANIFEST); manifest.update(sample_id=sid,actual_uid='CTLE-IND|stage4c|'+sid,ac_data_pass='pass',numeric_op_pass='false')
        params=dict(p)
        mos=[one(s.core.SPEC['headers']['mos_op'].split(',')) for _ in top['devices']]
        for m,t in zip(mos,top['devices']): m.update(sample_id=sid,device_name=t['name'])
        circuit=one(s.core.SPEC['headers']['circuit_op'].split(',')); circuit['sample_id']=sid
        metrics=one(s.core.METRICS); metrics['sample_id']=sid
        tables={'parameters':[params],'mos_op':mos,'circuit_op':[circuit],'validation':[val],'response_metrics':[metrics],'sampling_manifest':[manifest]}
        import numpy as np
        h=np.exp(-1j*np.linspace(0,1,1201))
        s.write_dataset(data,tables,[sid],[h])
        rows=s.verify_data(data,1)
        assert rows['sampling_manifest'][0]['actual_uid']==manifest['actual_uid']
        assert set(x.name for x in data.iterdir())==set(s.core.DATA)
        with np.load(str(data/'ac_response.npz'),allow_pickle=False) as z:
            assert np.allclose(z['H_real'][0]+1j*z['H_imag'][0],h)
    report['stage4b_file_names_csv_npz_roundtrip']='PASS'
    private_files=(s.PRIVATE/'blind_manifest.jsonl',s.PRIVATE/'reserve_manifest.jsonl')
    if all(path.is_file() for path in private_files) and (s.PRE/'development_manifest.jsonl').is_file():
        s.frozen()  # Fail visibly if supplied frozen bytes or Git isolation are wrong.
        report['real_private_manifest']='PASS'
    else:
        report['real_private_manifest']='NOT_TESTED: original development/blind/reserve manifests absent'
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        dev=root/'public'; blind=root/'private'
        original={'uid':'CTLE-IND|stage4c|IND_4C_D_000001','candidate_id':'IND_4C_D_000001','batch_id':'development_001','group':'global_lhs','parameters_si':{k:p[k] for k in s.FIELDS}}
        reserve=copy.deepcopy(original); reserve['uid']='CTLE-IND|stage4c|IND_4C_R_global_lhs_001'; reserve['candidate_id']='IND_4C_R_global_lhs_001'; reserve['reserve_for']='development'; reserve['reserve_order_within_split']=1
        stubs=collections.defaultdict(list,{('development','global_lhs'):[reserve]})
        def fake_plan(split): return {'slots':[original]},top,stubs
        def fake_target(split): return dev if split=='development' else blind
        def fake_deck(split,b,slot):
            uid=s.state(split,b,slot)['active_uid']; path=fake_target(split)/'_raw'/b/s.safe_uid(uid)
            path.mkdir(parents=True,exist_ok=True)
            (path/'input.scs').write_text('mock frozen deck')
            return path
        def fake_classify(split,b,slot):
            uid=s.state(split,b,slot)['active_uid']
            return (False,{'technical_reason':'AC_MISSING'}) if uid==original['uid'] else (True,{'numeric_op_pass':'false'})
        with patch.object(s,'plan',fake_plan),patch.object(s,'target',fake_target),patch.object(s,'slot_row',lambda *a: original),patch.object(s,'ensure_deck',fake_deck),patch.object(s,'classify',fake_classify):
            s.complete('development','development_001',1)
            a=s.state('development','development_001',1)
            assert a['active_uid']==reserve['uid'] and len(a['attempts'])==1 and a['attempts'][0]['accepted'] is False
            s.complete('development','development_001',1)
            a=s.state('development','development_001',1)
            assert a['accepted_uid']==reserve['uid'] and len(a['attempts'])==2
            s.complete('development','development_001',1)
            assert len(s.state('development','development_001',1)['attempts'])==2
            assert s.budget_info('development')['technical_failures_observed']==1
            assert not s.budget_info('development')['budget_exceeded']
            assert not blind.exists()
        report['technical_replacement_numeric_op_no_replacement_resume']='PASS'
        report['extra_attempt_budget_monitor']='PASS'
        report['private_output_isolation']='PASS'
        for batch in s.BATCHES['development']:
            (dev/'_checkpoints'/batch).mkdir(parents=True,exist_ok=True)
        (dev/'summary.json').write_text('{}')
        with patch.object(s,'frozen',return_value=(None,None,None)),patch.object(s,'target',fake_target),patch.object(s,'verify',return_value={'verified':True}),patch.object(s,'prepare',side_effect=AssertionError('prepare on committed result')),patch.object(s.subprocess,'run',side_effect=AssertionError('Ocean started')):
            assert s.run('development')=={'verified':True}
        report['committed_run_skips_ocean']='PASS'
        with patch.object(s,'plan',fake_plan),patch.object(s,'target',fake_target),patch.object(s,'simulate',side_effect=AssertionError('simulator invoked')):
            try: s.finalize('development')
            except ValueError as error: assert 'Incomplete batches' in str(error)
            else: raise AssertionError('Finalize accepted missing checkpoints')
        report['finalize_never_simulates']='PASS'
    report['spectre_ocean_pdk']='NOT_TESTED: no Cadence execution performed'
    return report

if __name__=='__main__':
    result=check()
    path=Path(__file__).parents[1]/'CTLE-IND_stage4c_offline_report.json'
    path.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
