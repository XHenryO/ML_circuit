from .study import *
from .cases import export_cases
from . import plots
import shutil
from .store import seal

def generate(out,info,df):
    root=out.parent
    diagnostic=root/'diagnostic128'
    verify(diagnostic)
    for name in ['shortlist.csv','sensitivity128.csv','diagnostic.json']:shutil.copyfile(diagnostic/name,out/name)
    cache=root/('examples-'+sha(Path(__file__).with_name('cases.py'))[:12])
    if not cache.is_dir():
        export_cases(out,df)
        tmp=out/'replay'
        tmp.mkdir()
        for name in ['representative_cases','figures','path_patterns.csv']:(out/name).rename(tmp/name)
        seal(tmp)
        tmp.rename(cache)
    verify(cache)
    for name in ['representative_cases','figures']:shutil.copytree(cache/name,out/name,dirs_exist_ok=True)
    shutil.copyfile(cache/'path_patterns.csv',out/'path_patterns.csv')
    plots.stage_b(out,df)
    render(out,info,df)

def render(out,info,df):
    from .text_b import report
    report(out,info,df)

