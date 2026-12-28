from .store import *
from . import plots
from .study import save,compute
def publish(rid,mode):
    src=where(rid)
    verify(src)
    info=read(src/'run_manifest.json')
    assert info['profile']=='formal' and info['status']=='completed'
    dest=where(rid,'review')
    if dest.exists():
        verify(dest)
        return
    folder=ROOT/'data/e1b02'/rid/('post-'+uuid.uuid4().hex[:6])
    folder.mkdir(parents=True)
    print('preparing',folder,flush=True)
    for sub in ['figures','representative_cases']:(folder/sub).mkdir()
    for name in ['formal.json','input_audit.md','sources.json','model_registry.json','run_manifest.json']:
        shutil.copyfile(src/name,folder/name)
    for name in ['design.md','recompute.py']:shutil.copyfile(DOC/name,folder/name)
    for p in src.glob('*.csv'):shutil.copyfile(p,folder/p.name)
    if rid.startswith('A'):
        from .report_a import generate
        roots=pd.concat([pd.read_csv(R/t/'roots.csv',usecols=['uid','poles_rad_s','zeros_rad_s']) for t in read(DEP/'model_registry.json')])
        save(roots,folder,'roots')
        plots.stage_a(folder)
        generate(folder,info)
    else:
        shutil.copyfile(src/'benchmark_manifest.json',folder/'benchmark_manifest.json')
        cache=folder.parent/('tables-'+sha(Path(__file__).with_name('study.py'))[:12])
        if not cache.exists():
            tmp=folder/'tables'
            tmp.mkdir()
            compute(src,tmp)
            seal(tmp)
            tmp.rename(cache)
        verify(cache)
        for p in cache.glob('*.csv'):shutil.copyfile(p,folder/p.name)
        if mode=='post':
            print('post',cache,flush=True)
            return
        from .report_b import generate
        df=pd.read_csv(folder/'per_design_metrics.csv',dtype={'series':str})
        generate(folder,info,df)
    write(folder/'post_manifest.json',dict(timestamp=now(),command=sys.argv,source={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')}))
    (folder/'README.md').write_text(f"""# E1-B-02 · {rid}

从 [中文报告](report.md) 开始。核对 [输入](input_audit.md)、[规则](design.md)、[运行](run_manifest.json) 和 [参数](formal.json)。模型版本、参数顺序及逐输入签名见 model_registry.json 与 sources.json。仅有数值研究，无权重或原始 AC 数据包。原 CSV 使用 UTF-8，UID 整体为键。请保留文件夹结构，避免电子表格覆盖数字。

离线复核在本目录运行 `python -B recompute.py`，需要 NumPy 和 pandas。checksums.sha256 检查原件，其余检查重算关键统计；跨环境另按容差验证数值。post_manifest.json 记录后处理版本。""",encoding='utf8')
    seal(folder)
    subprocess.run([sys.executable,'-B',str(folder/'recompute.py')],check=True)
    dest.parent.mkdir(parents=True,exist_ok=True)
    folder.rename(dest)
    print('review',dest,flush=True)

