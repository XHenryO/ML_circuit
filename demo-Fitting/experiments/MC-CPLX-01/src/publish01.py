from base01 import *
from export01 import export,seal
from report01 import report
from compact import compact
import importlib.metadata as meta
import tempfile,re
from PIL import Image
def prepare(R,Q):
    for k in ['dataset_summary.csv','historical_regression.csv','training_summary.csv','validation_selection.csv','replicate.csv','smoke.csv','lock.json','frozen.json','commands.log']:
        shutil.copyfile(R/k,Q/k)
    (Q/'resolved_config.yaml').write_text(yaml.safe_dump(read(R/'lock.json')['config'],allow_unicode=True,sort_keys=False),'utf8')
    shutil.copyfile(ROOT/'tests/recompute.py',Q/'recompute.py')
    (Q/'.gitattributes').write_text('* -text\n','utf8')
    (Q/'README.md').write_text(f"""# MC-CPLX-01 · 复核目录

运行 {R.name}。可直接阅读 [中文报告](report.md)，或将本目录保留在本地，打开 [离线网页](report.html)。[选择协议](model_selection_protocol.md)和 [冻结记录](frozen.json)区分验证选模与历史开发测试评价。[接口说明](model_contract.md)描述候选加载和升幂分式。

在本目录运行 **python -I -B recompute.py**。需要 Python ≥3.11、NumPy、pandas。可离线检查散列、分位数、能量分解、配对改善、Top K、留一、极点、入选记录和代表曲线。仅凭统计复核包无法重新训练或重建全部原始频响。

- per_sample_metrics/ 每拓扑每组一份 CSV，共 150000 行。主键为拓扑、组、uid。各组每条设计只取 seed 42，V1 记 0。A2 的 seed 43 复跑与主结果逐轮一致，另存 replicate.csv。full 为 100 kHz–100 GHz，link 为 1–60 GHz，core 为 10–40 GHz。幅频单位 dB，相位度，时延 ps，complex_pct 为百分数，complex_nrmse 无量纲。带符号误差是预测减参考。28 指最近点，interp28 指双方实虚部按频率插值。
- frequency_error_statistics/ 和 pole_zero_metrics/ 中单表 gzip 压缩，可用 pandas.read_csv 直接读取，保留 12 位有效数字。复根的实虚部单位 rad/s。逐频表是各频率的跨设计统计，实部、虚部、复数的单位 V/V。原精度详细表在本地 runs/{R.name}/detailed/。复数和实虚部各自的逐样本 RMSE、MAE 等见相应本地明细与本包汇总。
- outlier_analysis.csv 保留单项贡献超过 1% 或触发极端判据的行。share 为逐设计误差平方占比，raw_share 为原始残差平方总量占比。全集及历史测试全部逐行留一在本地 detailed/outlier_analysis/，复核可由逐样本表重算。case_comparison.csv 含具体极端样本，各组同 UID 并排复核时先按 scope 过滤。
- histories/ 包含每次正式拟合独立记录。训练总损失按本组定义。全部组概览见 training_summary.csv，最终四个选中运行号在 selected_models/registry.json。参数变化表只给出对 V1 的差值。模型近抵消诊断中的 model_cancel_ratio 是基于简化单路跨导的代理量，正文始终按历史 cancel_ratio 固定分组。
- representatives/ 提供与本地 NPZ 等价的四条复数曲线，真实 UID 与入选原因见 representative_index.csv。figures/ 中联合图、消融图和所有分拓扑子图由 report.md 链接。新旧曲线很接近时请看误差子图。
- 本地保留全部内容。按仓库上传策略，FILES.csv 的 local_only=True 行不列入默认上传，包括 NPZ、逐轮记录、模型系数及相关嵌套校验表。其余内容连同 FILES.csv 和 checksums.sha256 可用于 GitHub 统计审核，保留 .gitattributes 避免换行转换。仅统计审核版无权重、无逐轮复选，仍可复算候选排名。完整复现需原工程、原数据及历史初始化日志。未自动提交、推送或打包 ZIP。
""",'utf8')
    report(R,Q)
def inspect_files(R,Q):
    m=read(R/'audit.json')
    verify(m)
    for line in (BQ/'checksums.sha256').read_text('utf8').splitlines():
        h,k=line.split('  ',1)
        assert sha(BQ/k)==h,k
    for f in [R/'lock.json',R/'scored.json']:
        for k,h in read(f).get('sources',read(f).get('code',{})).items():
            assert sha(ROOT/k)==h,k
    assert sha(R/'frozen.json')==read(R/'scored.json')['freeze_hash']
    for k,h in read(R/'detailed_hashes.json').items():assert sha(R/'detailed'/k)==h
    for p in R.glob('*/*/scores.json'):
        for k,h in read(p).items():assert sha(R/'detailed'/k)==h
    figs=list(Q.rglob('*.png'))
    assert len(figs)==52+len(csv(Q/'representative_index.csv'))
    for p in figs:
        with Image.open(p) as img:img.verify()
    for name in ['report.md','report.html']:
        raw=(Q/name).read_text('utf8')
        targets=re.findall(r'\]\(([^)]+)\)' if name.endswith('md') else r'(?:src|href)="([^"]+)"',raw)
        for ref in targets:assert (Q/ref).is_file(),ref
        assert set(p.relative_to(Q).as_posix() for p in figs)<=set(targets)
    assert len(re.findall('^## [0-9]+[.] ',(Q/'report.md').read_text('utf8'),re.M))==26
    for folder in [Q/'selected_models',ROOT/'models/V2']:
        for k,v in read(folder/'registry.json').items():
            if not k.startswith(R.name):continue
            p=folder/v['file']
            assert sha(p)==v['coefficient_hash']
            for line in (p.parent/'checksums.sha256').read_text('utf8').splitlines():
                h,z=line.split('  ',1)
                assert sha(p.parent/z)==h
    m.update(run_id=R.name,code=sources(),completed=now(),frozen_hash=sha(R/'frozen.json'),lock_hash=sha(R/'lock.json'),audit_hash=sha(R/'audit.json'),commands=(R/'commands.log').read_text('utf8').splitlines(),packages={k:meta.version(k) for k in ['numpy','scipy','pandas','matplotlib','Markdown','torch','PyYAML','Pillow']},images=len(figs),groups=30,fits=30,observations=150000,baseline_verified=True,original_hashes_unchanged=True)
    save(Q/'experiment_manifest.json',m)
def checks(R,Q):
    inspect_files(R,Q)
    def local(p):return 'histories' in p.parts or p.name in ['training_history.csv','coefficients.json','checksums.sha256'] or p.suffix=='.npz'
    tab=[dict(file=p.relative_to(Q).as_posix(),bytes=p.stat().st_size,local_only=local(p)) for p in sorted(Q.rglob('*')) if p.is_file() and p not in [Q/'FILES.csv',Q/'checksums.sha256']]
    table(Q/'FILES.csv',tab)
    seal(Q)
    def verify_offline(where):
        v=subprocess.run([sys.executable,'-I','-B',str(where/'recompute.py')],check=True,stdout=subprocess.PIPE,text=True,cwd=where)
        print(v.stdout,flush=True)
        return v.stdout.strip()
    full=verify_offline(Q)
    with tempfile.TemporaryDirectory(dir=ROOT,prefix='offline_') as tmp:
        for k in [e['file'] for e in tab if not e['local_only']]+['FILES.csv','checksums.sha256']:
            out=Path(tmp)/k
            out.parent.mkdir(exist_ok=True,parents=True)
            os.link(Q/k,out)
        minimal=verify_offline(Path(tmp))
    status=dict(at=now(),run_id=R.name,checksums=sha(Q/'checksums.sha256'),local=full,github=minimal,files=len(tab)+2,review_mb=sum(z['bytes'] for z in tab)/1e6)
    atomic(R/'verified.json',status)
    index=ROOT/'index/experiments.json'
    records=read(index) if index.exists() else {}
    records[R.name]=status
    atomic(index,records)
    save(ROOT/'index'/(R.name+'.json'),read(Q/'selected_models/registry.json'))
    seal(R)
    print('MC-CPLX-01 COMPLETE',status)
def publish(R):
    from stats01 import summarize
    from grad_run import gradients
    from fig01 import plots
    Q=ROOT/'review'/R.name
    assert (R/'scored.json').exists() and not (R/'verified.json').exists()
    if not (R/'detailed').exists():
        if not (Q/'case_comparison.csv').exists():summarize(R,Q)
        if not (Q/'gradient_validation.csv').exists():gradients(R,Q)
        if not (Q/'figures/ablation.png').exists():plots(R,Q)
        export(R,Q)
    if not (R/'detailed_hashes.json').exists():compact(R,Q)
    prepare(R,Q)
    checks(R,Q)
