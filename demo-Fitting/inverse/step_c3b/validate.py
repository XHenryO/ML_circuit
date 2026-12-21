"""Offline only. Cadence launch paths are forbidden; all test results live in TemporaryDirectory."""
import ast
import contextlib
import copy
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from unittest.mock import patch
import numpy as np
import evaluate as ev
from generate import (OUT,S,INV,REPORT,MANIFEST,STEMS,RUN,load,dump,table,check,sha,build,grids)
m=ev.sim


def reject(f,*args):
    try:
        f(*args)
    except (ValueError,FileNotFoundError,KeyError):
        return
    raise AssertionError('Should have rejected '+str(f))


def forbidden(*a,**kw):
    raise AssertionError('No external process allowed in logic tests')


def launch_checks(inv):
    bash=shutil.which('bash')
    if os.name=='nt':
        bash=next((str(p) for p in [Path('E:/Git/bin/bash.exe'),Path('C:/Program Files/Git/bin/bash.exe')]
                   if p.exists()),bash)
    check(bash,'Bash missing')
    env=dict(os.environ,CTLE_PYTHON=Path(sys.executable).as_posix(),PYTHONPATH='',PYTHONDONTWRITEBYTECODE='1')
    def safe(args):
        check(args[0]=='-n' or args[1:] in ([],['--offline'],['status']),'Disallowed mode')
        res=subprocess.run([bash]+args,cwd=inv,env=env,capture_output=True,text=True)
        check(not res.returncode,res.stderr)
        return res.stdout
    scripts=inv/'script'
    rec=scripts/'recover_step_c3b_psf.sh'
    files=[rec]+[scripts/('run_'+stem+'_inverse_step_c3b.sh') for stem in STEMS.values()]
    for path in files:
        check(b'\r' not in path.read_bytes() and path.read_bytes().startswith(b'#!'),path)
        safe(['-n','script/'+path.name])
    for stem in STEMS.values():
        script='script/run_'+stem+'_inverse_step_c3b.sh'
        check('usage:' in safe([script]),'default must be help')
        msg=safe([script,'--offline'])
        check('PENDING_SPECTRE' in msg,msg)
        print(msg.strip(),safe([script,'status']).strip(),flush=True)
    check(not (inv/'dataset/setup/inverse/step_c3b').exists(),'Unexpected run outputs')


def simulated_attempt(d,c,batch,failed):
    # Synthetic in-memory fixture only. No solver, no OCEAN dispatch.
    sid=c['simulation_uid']
    loc,p=d.attempt(batch,dict(c,candidate_id=sid))
    (loc/'console.log').write_text('SYNTHETIC ONLY')
    m.save(loc/'execution.json',dict(status='interrupted' if failed else 'completed',
                                     returncode=None if failed else 0))
    if failed:
        return m.execute(d,batch,c,None)
    # Directly exercise publication with synthetic checkpoint payloads.
    for log in ('spectre.log','ocean_console.log'):
        (loc/log).write_text('SYNTHETIC ONLY')
    value=np.ones(1201,dtype=np.complex128)*(1+int(sid[-3:])/1000+1j*.1)
    np.save(loc/'response.npy',value)
    op=['pass','fail','unknown'][int(sid[-3:])%3]
    valid=dict(sample_id=sid,ac_data_pass='pass',op_data_pass='pass',numeric_op_pass=op,
               run_status='completed',reliability_status='unknown')
    (loc/'extracted.txt').write_text('SYNTHETIC ONLY')
    m.save(loc/'ocean_done.json',dict(marker=sha(loc/'extracted.txt'),files={}))
    obj=dict(sample_id=sid,manifest_sha256=m.DIGEST,launch_count=1,execution=load(loc/'execution.json'),
             deck_sha256=sha(loc/'input.scs'),parameters_sha256=sha(loc/'parameters.json'),technical_reason=None,
             response_sha256=sha(loc/'response.npy'),validation=valid,diagnostics_retained=True,
             mos_op=[dict(sample_id=sid,device_name=x['name']) for x in d.topology['devices']],
             circuit_op=dict(sample_id=sid,p_vdd_w=.001),response_metrics=dict(sample_id=sid),
             extractions=1,manual=0,interrupted=False)
    obj['record_sha256']=m.hashlib.sha256(m.base.canonical([obj])).hexdigest()
    m.save(loc/'record.json',obj)
    return m.checked_record(loc,sid)


def recovery_checks(tmp,recovery):
    # Exercise the guard and copy only. Never dispatch main(), --extract or an OCEAN process.
    ns={'__name__':'offline_guard_test'}
    exec(compile(recovery,'recovery_check','exec'),ns)
    for top,stem in STEMS.items():
        archived=list((INV/'dataset/setup/stage4/test'/top).rglob('acResp.ac'))
        for a in archived:
            m.psf_signature(a.parent.parent)
        print(top,'read-only historical PSF structural checks:',len(archived))
        d,rows=m.prepare(stem,MANIFEST,True)
        d.out=tmp/'guards'/top
        d.out.mkdir(parents=True)
        m.save(d.out/'identity.json',m.identity_for(d))
        c=rows[0];sid=c['simulation_uid']
        loc,point=d.attempt('fixed',dict(c,candidate_id=sid))
        for f in ('console.log','spectre.log'):
            (loc/f).write_text('SYNTHETIC_ONLY')
        m.save(loc/'execution.json',dict(status='completed',returncode=0))
        psf=loc/'psf';psf.mkdir()
        (psf/'logFile').write_text(' '.join(m.PSF)+' END')
        for name in m.PSF[1:]:
            (psf/name).write_bytes(b'SYNTHETIC_ONLY'*16+b'Clarissa'+(10).to_bytes(4,'big'))
        m.save(loc/'psf_sha256.json',m.psf_signature(loc))
        (loc/'fixed.ocn').write_bytes(m.ocean_script(d,[loc]).encode())
        args=[d,rows,'fixed',sid]
        _,found,hashes=ns['check'](*args)
        check(point==found,'Wrong recovery binding')
        work=d.out.parent/('local_'+stem);work.mkdir()
        ns['stage'](d,loc,work,hashes)
        reject(ns['check'],d,rows,'fixed','C3B_999')
        (psf/m.PSF[1]).write_bytes(b'truncated')
        reject(ns['check'],*args)


def logic(tmp,doc):
    scratch=tmp/'dataset/setup/inverse/step_c3b'/RUN
    modified=tmp/'bad.json';modified.write_bytes(MANIFEST.read_bytes()+b' ')
    reject(m.candidates,modified,'SD-CTLE')
    for top,stem in STEMS.items():
        d,rows=m.prepare(stem,MANIFEST,True)
        d.out=scratch/top
        d.out.mkdir(parents=True)
        d.adapter.simulate=forbidden
        m.save(d.out/'identity.json',m.identity_for(d))
        for i,c in enumerate(rows):
            simulated_attempt(d,c,'fixed',i in (0,1))
            if i in (0,1):
                simulated_attempt(d,c,'retry',i==1)
            if i==len(rows)-2:
                buf=io.StringIO()
                with contextlib.redirect_stdout(buf):
                    m.status(d,rows)
                check(rows[-1]['simulation_uid'] in buf.getvalue(),'Last pending UID')
        with contextlib.redirect_stdout(io.StringIO()):
            attempts=m.simulate(d,rows,None)
            check(len(attempts['retry'])==2 and attempts==m.simulate(d,rows,None),'No duplicate attempts')
            with patch.object(m.base,'atomic_directory',side_effect=InterruptedError):
                try:m.publish(d,rows,attempts,m.DIGEST)
                except InterruptedError:pass
                else:raise AssertionError('Expected commit interruption')
            check(not (d.out/'data').exists(),'Partial publication')
            summary=m.publish(d,rows,attempts,m.DIGEST)
            check(summary['launches']==len(rows)+2 and summary['technical_failed']==1,'Attempt counts')
            m.finish(d,rows);m.finish(d,rows)
        check(summary['numeric_op_fail']>0 and summary['status_counts']['NUMERIC_OP_UNKNOWN']>0,'OP labels')
        reject(m.verify_data,d,rows[::-1],d.out/'data')
        reject(m.psf_signature,d.out)
        # Re-entry must refuse a changed input without launching either executable.
        last=d.raw('fixed',rows[-1]['simulation_uid'])/'input.scs'
        clean=last.read_bytes()
        last.write_bytes(b'bad')
        reject(m.execute,d,'fixed',rows[-1],None)
        last.write_bytes(clean)
        if top=='SD-CTLE':
            partial,_=ev.inspect(scratch)
            check(partial['status']=='PARTIAL' and len(partial['missing_simulation_uids'])==137,'Partial')
    state,obs=ev.inspect(scratch)
    check(state['status']=='READY' and len(obs)==177,'Physical coverage')
    tar=grids()
    fake=dict(tar,response=np.ones((40,1201),dtype=np.complex128))
    mock={n:np.zeros(n) for n in (200,1201)}
    labeled=[]
    for c in doc['logical_candidates']:
        labeled+=ev.evaluate_one(c,obs[c['simulation_uid']],fake,mock)
    check(len(labeled)==1200 and sum('full' in x for x in labeled)<1200,'Missing AC policy')
    for sid in obs:
        paired=[r for r in labeled if r['simulation_uid']==sid and r['kind']=='true' and r['grid']==200]
        check(len({(r['result_status'],r.get('full')) for r in paired})==1,'Inconsistent reuse')
    controls=[dict(x,experiment_id='GNN_'+x['experiment_id'],simulation_uid='TEST_'+x['simulation_uid'])
              for x in labeled if x['experiment_id']!='E']
    ev.compare(labeled+controls,tmp)
    ev.summarize(labeled,tmp)
    check(len(table(tmp/'paired.csv'))==1600,'Paired coverage')
    import tarfile
    (tmp/'script').mkdir()
    h=tmp/'script'/MANIFEST.name
    driver=tmp/'script'/'inverse_step_c3b.py'
    shutil.copyfile(MANIFEST,h)
    shutil.copyfile(m.__file__,driver)
    with patch.object(m,'EXPERIMENT',scratch.parent),patch.object(m,'ROOT',tmp), \
         patch.object(m,'DEFAULT',h),patch.object(m,'__file__',str(driver)):
        with contextlib.redirect_stdout(io.StringIO()):
            m.pack()
        with tarfile.open(tmp/(RUN+'-return.tar.gz')) as z:
            names=z.getnames()
            for f in ('ac_response.npz','frequency.npy','validation.csv','candidate_mapping.json'):
                check(sum(x.endswith('/data/'+f) for x in names)==4,f)
            check(sum(x.endswith('/console.log') for x in names)==185,'Attempt logs')
            check(sum(x.endswith('/ocean_console.log') for x in names)==173,'OCEAN logs')
        failed_log=d.raw('fixed',rows[0]['simulation_uid'])/'console.log'
        failed_log.rename(failed_log.with_suffix('.missing'))
        with contextlib.redirect_stdout(io.StringIO()):
            try:m.pack()
            except ValueError as exc:check('Missing simulation log' in str(exc),'Missing log guard')
            else:raise AssertionError('Unreported missing simulation log')
    (d.out/'data/frequency.npy').write_bytes(b'INVALID_SYNTHETIC')
    reject(ev.inspect,scratch)


def main():
    check(not m.EXPERIMENT.exists(),'Run offline validation only before the official run')
    doc=build()
    check(doc==load(MANIFEST) and m.DIGEST==sha(MANIFEST),'Rebuild differs')
    recovery=(S/'recover_step_c3b_psf.sh').read_text().split("<<'PY'\n",1)[1].rsplit('\nPY',1)[0]
    ast.parse(recovery,feature_version=(3,6))
    check('simulate(' not in recovery and 'core.run(' not in recovery,'Recovery dispatcher')
    for fn in {'inverse_step_c3b.py'}|{f for p in doc['production'].values() for f in p['scripts'] if f.endswith('.py')}:
        ast.parse((S/fn).read_text(encoding='utf8'),feature_version=(3,6))
    launch_checks(INV)
    # Only frozen Model C predictions. No physical evaluation.
    curves=ev.forward(doc,grids())
    check(len(curves)==200,'Model inference')
    with tempfile.TemporaryDirectory(prefix='C3B_SYNTHETIC_ONLY_') as t, \
         patch.object(subprocess,'Popen',forbidden),patch.object(m,'extract',forbidden):
        recovery_checks(Path(t),recovery)
        logic(Path(t),doc)
    check(not m.EXPERIMENT.exists(),'Unexpected official outputs')
    print('PASS synthetic checkpoints, restart, pairing, metrics, negative tests')
    dump(REPORT/'offline_checks.json',dict(status='PENDING_SPECTRE',manifest_sha256=m.DIGEST,
        logical=200,physical=177,fields_checked=1600,physical_decks=177,ocn_files=177,
        model_forward_1201_vs_200='PASS',shell_offline_status_help='PASS',syntax_py36='PASS',
        synthetic_replay='PASS',synthetic_psf_guard_copy='PASS',spectre_launches=0,ocean_launches=0,
        untested=['Linux flock','PDK','Cadence runtime','real PSF recovery','live evaluation']))


if __name__=='__main__':
    main()
