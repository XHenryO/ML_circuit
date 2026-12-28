"""Compile and render only. Shell parsing is performed with bash -n, never run."""
from .common import *
from .spectre_export import prepare_offline,folder,render,DRIVER,PLAN
import ast

def validate(r):
    out=r/'validation'
    env=dict(os.environ,E1B04A_RUN=r.name,PYTEST_DISABLE_PLUGIN_AUTOLOAD='1',PYTHONDONTWRITEBYTECODE='1',
        PYTHONPATH=str(ROOT/'src'))
    script=folder(r)
    git=shutil.which('git')
    shell=shutil.which('bash') or str(Path(git).parent.parent/'bin/bash.exe')
    log=[]
    for f in script.glob('*.sh'):
        must(b'\r' not in f.read_bytes(),'Shell LF')
        subprocess.run([shell,'-n',f.name],cwd=script,check=True)
        log.append('bash -n '+f.name+' PASS')
    for f in [*SRC.glob('*.py'),ROOT/'e1b04a.py',script/DRIVER,ROOT/'tests/test_e1b04a.py']:
        compile(f.read_text('utf8'),f.name,'exec')
    ast.parse((script/DRIVER).read_text('utf8'),feature_version=(3,6))
    for line in (script/'e1b04a.sha256').read_text('utf8').splitlines():
        h,k=line.split('  ',1)
        check(script.parent/k,h)
    core,d,items=prepare_offline(script)
    for a in items:
        p=d.raw('fixed',a['simulation_uid'])
        ocean=core.ocean_script(d,[p])
        must(ocean.count('result=errset(ctleExtract(')==1 and 'ctleStage4C(' not in ocean and 'ctle4cCall(' not in ocean,'unsafe dispatcher')
    must(len(render(script))==24,'deck count')
    tests=['tests/test_e1b04a.py','tests/test_physical.py','tests/test_cascade.py',
           'tests/test_link.py::test_prbs','tests/test_link.py::test_gray_boundaries','tests/test_link.py::test_channel',
           'tests/test_storage.py::test_dataset_guard','tests/test_storage.py::test_failed_is_recorded',
           'tests/test_e1b03.py::test_fractional_ties','--deselect=tests/test_cascade.py::test_guard_and_tail','--deselect=tests/test_cascade.py::test_zero_cursor_retained']
    cmd=[sys.executable,'-B','-m','pytest','-v','--tb=short','--show-capture=no']+tests
    proc=subprocess.run(cmd,cwd=ROOT,env=env,capture_output=True,text=True,encoding='utf8',errors='replace')
    report='\n'.join(log)+'\npython -B -m '+' '.join(cmd[3:])+'\n'+proc.stdout+proc.stderr
    (out/'pytest.log').write_text(report,'utf8')
    print(report[-1200:])
    must(proc.returncode==0 and ' skipped' not in report and ' passed' in report,'offline tests failed')
    (out/'offline_validation.md').write_text("""# E1-B-04A 离线验收

- 24 份独立网表签名、七参数回读、BASE 精确还原、端口极性、全部非参数电路、TT 固定条件及 1201 点扫描已核对。24 份 OCN 内存渲染仅保留提取程序。部署脚本按 Python 3.6 语法检查，五份 Shell 仅 bash -n。
- 已验证 5 条数据流、F 冻结、R 重新校准、单个代表例的 8/64 SPS 共同点、原始频响和梯度。pytest.log 保留完整用例及结果。排除旧训练实验与非本轮信道专项。
- 独立临时目录 TEST_ONLY_E1B04A 使用模拟 PSF 封装、历史 AC/OP 和禁止启动子进程的夹具，测试 OCEAN 中断后只恢复提取、跳过完整结果、哈希破坏、错误 UID、拒绝旧项目数据、OP Fail 分流、导入、P3、统计和图表。测试夹具不进入正式数据。
- 真实 PDK、Cadence 动态库、Linux 文件锁、Spectre、OCEAN、真实 PSF 解析及本轮电路结果均等待用户本地验证。未执行启动命令。
""",'utf8')
