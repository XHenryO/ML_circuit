"""Vendor the verified C3B functions, no execution of any historical CLI."""
from .common import *
import importlib.util, ast, re
DRIVER='inverse_e1b04a.py'
PLAN='inverse_e1b04a_candidates.json'
def generate(run_id,digest):
    path=I/'inverse_step_c3b.py'
    check(path,C['driver_sha'])
    src=path.read_text('utf8')
    def part(a,b):return src[src.index(a):src.index(b,src.index(a)+len(a))]
    code=part('import argparse','EXPERIMENT =')+"""
EXPERIMENT = ROOT/'dataset/setup/inverse/e1b04a'
TOPS = {'ctle_ind':'CTLE-IND'}
DEFAULT = HERE/'inverse_e1b04a_candidates.json'
RUN = %r
DIGEST = %r
"""%(run_id,digest)
    code+='EXPECTED_SCHEMA = '+repr(read(HIST/'identity.json')['schema'])+'\n'
    code+=part('EXTRACTORS =','EXPERIMENTS =')+part('TRACE =','def candidates(')
    code+=part('def verify_point(','def simulate(')+part('def result_status(','def finish(')
    for old,new in [
        ('def execute(driver, batch, c, lock):','def execute(driver, batch, c, lock, rescue=False):'),
        ('        driver.adapter.simulate(path, driver.out)',"        require(not rescue, 'Extraction-only mode')\n        driver.adapter.simulate(path, driver.out)"),
        ('            extract(driver, path, lock)','            extract_local(driver, path, point, lock)'),
        ("dict(mode='automatic')","dict(mode='manual' if rescue else 'automatic')"),
        ('attempts = simulate(driver, rows, lock)','attempts = process(driver, rows, lock)'),
        ("'FITTING-C3A-01'","'E1-B-04A-A1'"),("'inverse_step_c3b'","'e1b04a'"),("'FITTING-C3B-01'","'E1-B-04A'"),
        ("'Unrecognized existing C3B output'","'Unrecognized E1-B-04A output'"),('Symlink in C3B output','Symlink in E1-B-04A output'),
        ("    for c in logical:\n        verify_point(driver, c)","""    for c in logical:
        verify_point(driver, c)
        for p in driver.topology['parameters']:
            k=p['field']
            require(c['min_si'][k]==p['min'] and c['max_si'][k]==p['max'],'Domain changed '+k)"""),
        ("        verify_deck(driver, deck, p)","""        verify_deck(driver, deck, p)
        require(c['spectre_directory']==driver.raw('fixed',p['sample_id']).relative_to(ROOT).as_posix(),'output identity')"""),
        ("    cfg, driver.topology = driver.reference_metadata()", "    cfg, driver.topology = driver.reference_metadata()\n    require(driver.schema==EXPECTED_SCHEMA,'Stage 4B CSV schema')"),
        ("        save(staging/'candidate_mapping.json',driver.logical)","""        save(staging/'candidate_mapping.json',driver.logical)
        np.savez_compressed(str(staging/'ac_polar.npz'),sample_ids=np.array(successful,dtype=str),
            magnitude_db=20*np.log10(np.abs(np.asarray(responses).reshape(len(successful),1201))),
            phase_deg=np.angle(np.asarray(responses).reshape(len(successful),1201),deg=True))"""),
        ('summary = dict(mapping_sha256=',"summary = dict(driver_sha256=sha(Path(__file__).resolve()),polar_sha256=sha(staging/'ac_polar.npz'),mapping_sha256="),
        ("    require(summary['mapping_sha256']","    require(summary['driver_sha256']==sha(Path(__file__).resolve()) and summary['polar_sha256']==sha(data/'ac_polar.npz'),'Driver or polar file changed')\n    require(summary['mapping_sha256']")]:
        must(code.count(old)==1,old)
        code=code.replace(old,new)
    code='"""E1-B-04A. Project-specific, derived from pinned C3B and Step 4A.3."""\n'+code+(SRC/'cadence_body.txt').read_text('utf8')
    ast.parse(code,feature_version=(3,6))
    return code

def module(script):
    # Import module functions only. No CLI entry and no child processes.
    sys.path.insert(0,str(I.resolve()))
    try:
        path=script/DRIVER
        spec=importlib.util.spec_from_file_location('e1b04a_offline_driver',path)
        core=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(core)
        core.HERE=I.resolve()
        return core
    finally:sys.path.pop(0)

def prepare_offline(script):
    core=module(script)
    sys.path.insert(0,str(I.resolve()))
    try:
        driver,rows=core.prepare('ctle_ind',core.DEFAULT,True)
        return core,driver,rows
    finally:sys.path.pop(0)

def render(script):
    core,d,rows=prepare_offline(script)
    decks={}
    for a in rows:
        p=dict(a['parameters_si'],sample_id=a['simulation_uid'])
        deck=d.adapter.render(d.lines,d.names,p,d.topology)
        core.verify_deck(d,deck,p)
        decks[p['sample_id']]=deck
    return decks
def folder(r):return r/'spectre_export/Inverse-main/script'
def export(r):
    script=folder(r)
    script.mkdir(parents=True)
    src=r/'predictions/candidate_manifest.json'
    shutil.copyfile(src,script/PLAN)
    (script/DRIVER).write_text(generate(r.name,sha(src)),'utf8',newline='\n')
    wrapper=(I/'run_ctle_ind_inverse_step_c3b.sh').read_text('utf8').split('exec env')[0]
    cmd='exec env -u LD_LIBRARY_PATH -u LD_PRELOAD "${CTLE_PYTHON:-python3}" -B script/inverse_e1b04a.py '
    for name,action in [('run_ctle_ind','run'),('resume','resume'),('recover','recover'),('status','status'),('offline','offline')]:
        file=name+'_e1b04a'+('_psf' if name=='recover' else '')+'.sh'
        (script/file).write_text(wrapper+'if (( $# )); then echo "This launcher takes no arguments" >&2; exit 2; fi\n'+cmd+action+'\n','utf8',newline='\n')
    decks=render(script)
    out=r/'spectre_export/decks'
    out.mkdir()
    result=[]
    for uid,deck in decks.items():
        p=out/(uid+'.scs')
        p.write_bytes(deck.encode())
        result.append(dict(simulation_uid=uid,deck_sha256=sha(p),parameters='verified',ports='verified',points=1201))
    save(result,r/'spectre_export/deck_audit.csv')
    must(len(decks)==len(set(decks.values()))==24,'24 unique decks')
    (script/'e1b04a.sha256').write_text(''.join(sha(p)+'  script/'+p.name+'\n' for p in sorted(script.iterdir())),'utf8',newline='\n')

