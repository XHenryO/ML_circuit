"""Generate audit bundle from a completed measurement and verify in isolation."""
from inputs import *
import subprocess,shutil,re,tempfile,importlib.metadata
from statistics_e1 import analyze
from diagnostics import diagnose
from plots import plots
from report import report
def check_run(name):
    assert __debug__ and re.fullmatch(r'run_[0-9]{8}T[0-9]{6}_[0-9]{6}Z',name)
    R=E/'runs'/name
    Q=E/'review'/name
    assert not (Q/'checksums.sha256').exists(),'Completed review already exists'
    m=read(R/'measurement.json')
    assert m['run_id']==name and m['measurement']=='PASS'
    for folder,group in [(REPO,'files'),(R,'outputs'),(E,'source')]:
        for file,h in m[group].items():assert sha(folder/file)==h,file
    return R,Q,m
def finish(name):
    R,Q,m=check_run(name)
    Q.mkdir(parents=True,exist_ok=False)
    analyze(R,Q)
    diagnose(R,Q)
    plots(R,Q)
    finalize(name)
def finalize(name):
    R,Q,m=check_run(name)
    from PIL import Image
    for k in ['pilot.csv','gradient_validation.csv',CFG.name]:
        shutil.copyfile(R/k,Q/k)
    shutil.copyfile(E/'tests/recompute.py',Q/'recompute.py')
    report(R,Q)
    npz='representative_responses.npz'
    images=list(Q.rglob('*.png'))
    for img in images:
        with Image.open(img) as f:f.verify()
    assert len(images)==18+csv(Q/'selected.csv').uid.nunique()
    for page in ['report.md','report.html']:
        content=(Q/page).read_text('utf8')
        links=re.findall(r'\]\(([^)]+)\)' if page.endswith('.md') else r'(?:src|href)="([^"]+)"',content)
        assert len(links)>55
        for link in links:assert (Q/link).is_file(),link
    assert len(re.findall('^## [0-9]+[.] ',(Q/'report.md').read_text('utf8'),re.M))==22
    def verify(folder):
        run=subprocess.run([sys.executable,'-I','-B',str(folder/'recompute.py')],cwd=folder,check=True,stdout=subprocess.PIPE,text=True)
        print(run.stdout,flush=True)
        return run.stdout.strip()
    full=verify(Q)
    (Q/'README.md').write_text(f"""# E1-B-01 · 独立复核

运行 {name}。先读 [中文报告](report.md) 或在本地打开 [HTML 版](report.html)。图表使用相对路径，请保留目录结构。[输入核查](input_audit.md)和 [运行清单](run_manifest.json)记录原始数据、冻结模型和代码来源。

## 独立复算

在本目录运行 **python -I -B recompute.py**。需 Python 3.11 及以上并已安装 NumPy、pandas。程序仅使用本目录内文件，无需模型、GPU 或全量原始数据。复核 SHA256、UID、历史幅频、误差分解、主指标分位数、合并值、异常贡献率与留一法、极零点、代表曲线。只凭此包不能重建全部频点的预测，完整复现实验请使用实验根目录的 run.py 和原项目。

## 文件导航

- per_sample_metrics.csv 含全量 20000 个完整 UID。uid 是跨表键，sample_id 是图中短名。取 split=test 即开发测试，numeric_op_pass 是历史工作点标签，difficulty 沿用历史 C0。不同拓扑特有参数的空列不适用。
- summary_by_*.csv 和 summary_regular_difficult_full.csv 为分组分位数及合并值。complex_nrmse 无量纲，complex_pct 为百分数，mag 为 dB，phase 为度，delay 为 ps。逐设计单点差为预测减参考，汇总使用绝对值。频率为 Hz。near28 是最近原始网格点。
- outlier_analysis.csv 含 All 和 test 的 4 项主指标。share 与 pooled_share 分别以指标平方与原始误差能量为分母口径，loo 为去掉一例的均值。worst_samples.csv 是各组前十。sensitivity.csv 列出保留与去除单例对照。complex_error_decomposition.csv 的占比均为 0 到 1。
- pole_zero_metrics.csv 的每个根用 [实部,虚部] 记录，单位 rad/s。root_recheck.csv 专查极高频和近消。delay_diagnostics.csv 含全量差分、解析及减采样对照。
- selected.csv 每个选择原因一行，重复 UID 共用一张图。representatives/ 中 CSV 给出代表性设计的实部和虚部。figures/ 含 {len(images)} 张图。
- FILES.csv 列出内容文件、字节数及上传建议，自身由 checksums.sha256 校验。散列使用原始字节，换行不转换。

## GitHub 审核范围

可上传本目录全部文件及子目录，唯一例外为本地冗余二进制 {npz}。它与 representatives/ 数据等价，复核脚本仅在文件存在时检验其散列和内容。保留 .gitattributes，避免换行转换。实验根目录的 README.md、INDEX.md、run.py、configs/、src/、tests/ 和 .gitattributes 可一起提供。排除 runs/、缓存、权重、所有 NPZ 及原始大数据。此次未提交或推送。
""",'utf8')
    (Q/'.gitattributes').write_text('* -text\n','utf8')
    m['measurement_sha256']=sha(R/'measurement.json')
    m['analysis_sources']={p.relative_to(E).as_posix():sha(p) for p in [E/'run.py',*sorted(E.glob('src/*.py')),*sorted(E.glob('tests/*.py')),CFG]}
    m['packages']={k:importlib.metadata.version(k) for k in ['torch','numpy','pandas','PyYAML','scipy','matplotlib','Pillow','Markdown']}
    m.update(review_generated_utc=now(),images=len(images),audit=full,optional_local=[npz],hash_paths=dict(files='repository',source='experiment',outputs='runs/'+name,analysis_sources='experiment'))
    save(Q/'run_manifest.json',m)
    files=sorted(p.relative_to(Q).as_posix() for p in Q.rglob('*') if p.is_file() and p.name not in ['FILES.csv','checksums.sha256'])
    table(Q/'FILES.csv',[dict(file=k,bytes=(Q/k).stat().st_size,github=k!=npz) for k in files])
    (Q/'checksums.sha256').write_text(''.join(sha(Q/k)+'  '+k+'\n' for k in sorted(files+['FILES.csv'])),'utf8')
    verify(Q)
    with tempfile.TemporaryDirectory(dir=E,prefix='verify_') as temp:
        target=Path(temp)/'bundle'
        shutil.copytree(Q,target,ignore=shutil.ignore_patterns('*.npz'))
        verify(target)
    idx=E/'INDEX.md'
    with idx.open('a',encoding='utf8') as out:
        if idx.stat().st_size==0:out.write('# E1-B-01 · 已通过复核的实验\n\n运行编号为 UTC 测量启动时刻。完整结果仅保留在本地。\n\n')
        out.write(f"- {name} · [中文报告](review/{name}/report.md) · [复核目录](review/{name}/README.md) · [配置](review/{name}/experiment_config.yaml) · [运行清单](review/{name}/run_manifest.json) · 本地 runs/{name}/\n")
    print('COMPLETE',Q,flush=True)
