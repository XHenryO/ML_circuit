from common2 import *
from report2 import put
import importlib.metadata,re
from html.parser import HTMLParser
def audit_html(Q):
    class Links(HTMLParser):
        def handle_starttag(self,tag,attr):
            if tag in ['img','a']:
                href=dict(attr)['src' if tag=='img' else 'href']
                assert (Q/href).is_file(),href
    msg=(Q/'report.html').read_text('utf8')
    Links().feed(msg)
    assert msg.count('<h2')>=30 and msg.count('<table>')>=30
def seal(Q):
    files=sorted(p for p in Q.rglob('*') if p.is_file() and p.name not in ['FILES.csv','checksums.sha256'] and '__pycache__' not in p.parts)
    entries=[]
    for p in files:
        k=p.relative_to(Q).as_posix()
        cls='A'
        if p.suffix=='.npz' or k.startswith(('histories/','selected_models/','representatives/')) or p.name in ['parameter_changes.csv','split_manifest.csv','representative_index.csv','commands.log','experiment_manifest.json']:cls='A+E'
        elif k.startswith('frequency_error_statistics/') or k.startswith('regions_'):cls='B'
        assert p.stat().st_size<100000000,p
        entries.append(dict(file=k,bytes=p.stat().st_size,sha256=sha(p),review=cls))
    table(Q/'FILES.csv',entries)
    put(Q,'checksums.sha256','\n'.join(o['sha256']+'  '+o['file'] for o in entries)+'\n'+sha(Q/'FILES.csv')+'  FILES.csv')
    return len(entries)+2
def finish(R):
    Q,V=paths(R)
    m=read(R/'audit.json')
    verify(m)
    lock=read(R/'lock.json')
    for k,h in lock['fixed']['source'].items():assert sha(HOME/k)==h
    frozen=read(Q/'frozen.json')
    assert sha(R/'lock.json')==frozen['lock'] and sha(PLAN)==frozen['plan']
    for k,h in frozen['checkpoints'].items():assert sha(R/k)==h
    for file in V.rglob('*'):
        if file.is_file() and '__pycache__' not in file.parts:assert sha(file)==sha(Q/'selected_models'/file.relative_to(V))
    for row in csv(Q/'evaluation_hash.csv').itertuples():
        for kind,ext in [('pole_zero_metrics','.npz'),('per_sample_metrics','.npz'),('frequency_error_statistics','.csv')]:
            assert getattr(row,kind)==sha(Q/kind/row.topology/(row.alias+ext))
    src=Q/'source'
    for k in code():
        dest=src/k;dest.parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(HOME/k,dest)
    for name in ['audit.json','commands.log','lock.json']:shutil.copyfile(R/name,Q/name)
    shutil.copyfile(HOME/'tests/recompute.py',Q/'recompute.py')
    env={k:importlib.metadata.version(k) for k in ['numpy','scipy','torch','pandas','Markdown','matplotlib','PyYAML']}
    m.update(code=code(),run_id=R.name,v2_run=OLD,dependencies=env,formal_lock=lock,version=read(PLAN)['abc'],selection_sha=sha(Q/'frozen.json'),model_registry_sha=sha(V/'registry.json'),deterministic=True,device=DEV)
    save(Q/'experiment_manifest.json',m)
    put(Q,'requirements.txt','\n'.join(k+'=='+v for k,v in env.items()))
    put(Q,'README.md',f"""# MC-CPLX-02　独立科研复核

本目录对应 {R.name}。从 [中文报告](report.html) 开始，也可先看 [核心结论](executive_summary.md) 和 [上传说明](UPLOAD_GUIDE.md)。保持目录层次以显示图和链接。这里是开发测试，未执行盲测。

## 如何复算

Python 3.13、NumPy、pandas、PyTorch。独立脚本不依赖旧项目，也不需要重新拟合。请在本目录运行。第一种方式从逐设计结果与代表响应复算，第二种方式还会从正式原始数据复算 38000 组 V3 输出及每一组完整分母的极点。

~~~powershell
python -B recompute.py
python -B recompute.py --abc D:/git_ML_circuit/demo/dataset_4abc
~~~

复核使用 checksums.sha256 和 [FILES.csv](FILES.csv)。FILES 不包含自身和校验文件，校验文件另外覆盖 FILES。最终执行日志在实验根目录 manifests 下，独立于被校验文件。完整复核需要所有文件，任何精简公开副本均不能替代。

## 查找数据

- split_manifest.csv 的 uid 是完整身份，sample_id 仅方便展示。domain、split、numeric_op_pass、difficulty 定义评价集合。G2 / 各 G3 / G4 / 各 G5 列为训练集合，shared_OP 为共同先验。AB 和 C 的并集是 ABC。
- experiment_registry.csv 中每条记录都指明拓扑、训练组、协议、系数哈希和 qualified。evaluation_map.csv 将 key 映射到 alias。只有相同拓扑、系数逐字节相同才复用数值。标记为 False 的记录只用于研究。P1 和 P2 同轮时共享底层评价。
- per_sample_metrics/拓扑/alias.npz 与 pole_zero_metrics/拓扑/alias.npz 以 uid、names、data 存储。每个文件 9500 行，按 uid 与划分表连接。所有布尔检查在 data 中以 0/1 保存。无前缀为全带，low、mid、core、high、link、near28、interp28 为分带。complex_pct 为百分数，nrmse 为比值，频率 Hz，相位度，时延 ps，极点 rad/s。NaN 仅用于无截止点等不可定义的字段。frequency_error_statistics 为 ABC 测试集的逐频点统计。
- summary_by_* 和 summary_regular_difficult_full 以 model 标明协议，regions_*.csv 列出按采样组、阶段、边界、高压降、特殊区域及 OP 和难度交叉统计。additional_band_metrics.csv 给出分带辅助量的均值、绝对均值、P95 和有效数。阈值对应顺序见 [选轮与统计](model_selection_protocol.md)。
- outlier_summary、worst_samples 和 path_special_analysis 以 alias 为单位。outlier_analysis 列出 V1/V2/V3 上尾、严重退化、份额至少 1% 或历史跟踪的测试条目。代表样本原始波形按 sample_id 从 representative_responses.npz 取值，顺序 Spectre / V1 / V2 / V3。详细原始身份见 representative_index.csv。代表图中相位只为显示对齐 360 度整数圈。
- [最终模型](selected_models/registry.json) 提供 4 组 G4-P2，调用方式见 [接口](model_contract.md)。历史 V2 对照位于 MC-CPLX-01/review/{OLD}/selected_models。histories 是训练与验证指标。全部逐轮系数及两协议 checkpoint 仅在实验根目录 runs/{R.name}/拓扑/组名 下保留。
- source 为本次实现快照。全套训练和重新生成报告需要在原仓库目录结构下使用，旧版依赖见 experiment_manifest。报告中的解释、结论和摘要标题针对当前冻结运行，改动数据或配置后须重新核对，不能套用。
""")
    put(Q,'UPLOAD_GUIDE.md',f"""# MC-CPLX-02 文件交付与公开边界

未提交、推送或发布。所有路径相对本次实验目录。完整私下验收与 Git 上传用途不同。禁止将整包直接提交。

## A　受控科研验收

需要完整验收时，在得到数据和模型共享许可后交付 review/{R.name}/ 整个目录，含 FILES.csv、checksums.sha256 和所有子目录，维持相对路径。明细按文件列在 [FILES](FILES.csv)，A+E 需要明确的私下共享决定。核心项为报告、数据审计、划分、选轮、冻结、历史回归、逐样本误差、训练指标、极零点、代表响应、四模型、source、recompute.py。若授权范围不含 E，只能做部分统计复核。另附 manifests/{R.name}.verification.txt。原始全量 AC 核验须由验收方在获授权环境提供匹配的 demo/dataset_4abc/。

## B　详细分析及 Git 候选

建议包括全部分层明细 regions_*.csv、频率统计 frequency_error_statistics/、figures/、模型对照与统计表。仅在将来明确要求上传时，才按仓库 AGENTS.md 按内容筛选代码、配置、分析报告、图、汇总统计与最终预测结果。详细图和引用个体 UID 的表也需检查数据授权。不要把 FILES 标记当作 Git 白名单。

## C　本地复现

保留 run.py、configs/、src/、tests/、index/、manifests/、runs/{R.name}/、models/V3/{R.name}/ 和本次完整 review。保留相同仓库的 demo/dataset、demo/dataset_4abc、demo-Fitting 的 models、fitting、results/forward、E1-B-01 与 MC-CPLX-01 代码和指定冻结目录。外部依赖逐文件哈希见 experiment_manifest.json。原仓库内按 README 的步骤重新运行，新实验使用独立 ID。

## D　临时数据

Python 字节码、绘图库缓存和意外中断产生且已确认无效的 .pending 文件不属于交付内容。无需补传本地虚拟环境。正式 NPZ、训练记录和已冻结状态均应保留于本地。

## E　敏感内容

selected_models/、models/V3/、runs/ 内的全量系数、先验、逐轮状态、parameter_changes.csv、histories/、全部 .npz、逐设计数据、样本 OP 和 MOS、原始频响、含本机路径的日志及未公开参数范围需另行决定共享范围。Git 默认排除权重、逐迭代明细、大型中间数据、临时缓存和一切 NPZ。不得用压缩包规避筛选。原始 Spectre 数据不随实验复制，不要整包 ZIP。
""")
    cmd=f"""Set-Location D:/git_ML_circuit/demo-Fitting/experiments/MC-CPLX-02
$py='D:/git_ML_circuit/demo/.venv/Scripts/python.exe'
$id='{R.name}'
& $py -B run.py audit
& $py -B run.py baseline $id
& $py -B run.py fit $id
& $py -B run.py score $id
& $py -B run.py stats $id
& $py -B run.py models $id
& $py -B run.py plots $id
& $py -B run.py plots $id --cases
& $py -B run.py report $id
& $py -B run.py verify $id
& $py -B "review/$id/recompute.py" --abc D:/git_ML_circuit/demo/dataset_4abc"""
    put(HOME,'README.md',f"""# MC-CPLX-02　四拓扑联合拟合数据扩容

[报告](review/{R.name}/report.html) · [摘要](review/{R.name}/executive_summary.md) · [独立复核](review/{R.name}/README.md) · [上传说明](review/{R.name}/UPLOAD_GUIDE.md) · [V3 模型](models/V3/{R.name}/registry.json)

本次主命令记录如下。逐次执行信息见 [日志](review/{R.name}/commands.log)。audit 自动分配新 ID，以下 $id 指历史运行。不要用它启动新拟合。中断后对同一个未冻结 ID 再次调用 fit 可恢复，score 可按已完成文件哈希续算。report 只读已有指标生成报告，改动产物后用 verify 重新封存。新实验可直接执行 python -B run.py all，须保留原仓库依赖。本次报告解释对应本次冻结数据。

~~~powershell
{cmd}
~~~
""")
    put(Q,'commands.md','# 本次主要命令\n\n按实际步骤记录。audit 分配新 ID，重跑时用新 ID 替换历史编号。\n\n~~~powershell\n'+cmd+'\n~~~')
    audit_html(Q)
    count=seal(Q)
    print('integrity + HTML PASS',count,flush=True)
    log=HOME/'manifests'/(R.name+'.verification.txt')
    proc=subprocess.run([sys.executable,'-B',str(Q/'recompute.py'),'--abc',str(ABC)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf8')
    print(proc.stdout,flush=True)
    put(log.parent,log.name,now()+'\n'+proc.stdout+'\nexit '+str(proc.returncode)+'\nSHA256 checksums.sha256 '+sha(Q/'checksums.sha256'))
    proc.check_returncode()
    dest=HOME/'manifests'/(R.name+'.sha256')
    files=[*R.rglob('*'),*V.rglob('*'),Q/'checksums.sha256',log,*(HOME/f for f in code())]
    put(dest.parent,dest.name,'\n'.join(sha(p)+'  '+p.relative_to(HOME).as_posix() for p in files if p.is_file() and '__pycache__' not in p.parts))
    save(HOME/'index'/(R.name+'.json'),dict(run_id=R.name,review=Q.relative_to(HOME).as_posix(),models=V.relative_to(HOME).as_posix(),sha256=sha(dest),verification='PASS',verified=now()))
    print('sealed',R.name,flush=True)


