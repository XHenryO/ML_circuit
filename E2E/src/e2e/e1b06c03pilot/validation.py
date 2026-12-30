from .common import *
def tests(r,d):
    a0=read(A/'resolved_config.json')
    b0=read(ROOT/'configs/e1b04c/formal.json')
    env=dict(os.environ,E1B04A_RUN=a0['conditions']['prior'],E1B04B_RUN=b0['parent_run_id'],E1B04C_RUN=C['parents'][0],
        E1B05_RUN=HV.name,CHECK_C_OUTPUT='yes',CHECK_05_OUTPUT='yes',E1B06A_RUN=AID,E1B06B_RUN=BID,E1B06C01_REVIEW=str(CV),PILOT_RUN=r.name)
    p=subprocess.run([sys.executable,'-B','-m','pytest','-q','--tb=short','-p','e2e.e1b05.historical_tests'],
        cwd=ROOT,env=env,text=True,capture_output=True)
    txt(d/'pytest.log',p.stdout+p.stderr)
    print(p.stdout[-650:],flush=True)
    need(p.returncode==0,d/'pytest.log')

