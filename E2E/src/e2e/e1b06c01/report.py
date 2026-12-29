"""Offline deliverables, provenance and checksums."""
from .publish import *
from .figures import plot
import base64,markdown,re,html
from html.parser import HTMLParser
CSS="""
*{box-sizing:border-box}body{margin:0;background:#eef3f4;color:#1e3647;font:16px/1.86 "Microsoft YaHei","PingFang SC",sans-serif}
header{background:#102e41;color:#ecf7f6;padding:38px max(6%,calc((100% - 1290px)/2));border-bottom:5px solid #039481}
header b{color:#8bdacc;letter-spacing:2px;font-size:13px}h1{font-size:clamp(27px,4vw,41px);margin:5px 0}header small{color:#c6d9df}
main{display:grid;grid-template-columns:200px minmax(0,1fr);gap:24px;width:min(1330px,96%);margin:25px auto}
nav{position:sticky;top:20px;align-self:start;font-size:14px}nav a{display:block;margin:0 0 6px;padding:6px 10px;border-left:3px solid #a9c5cc}
a{color:#006d72;text-decoration:none;border-bottom:1px solid #afced2}a:hover{background:#d9eeeb}article{padding:15px clamp(18px,3vw,45px) 36px;border:1px solid #dde8eb;background:white;border-radius:12px;min-width:0}
h2{margin:50px 0 18px;border-bottom:2px solid #d6e5e8;padding:10px 0;color:#0b5960;scroll-margin-top:20px}
h3{line-height:1.55;margin:35px 0 14px;font-size:20px}p{margin:14px 0}
strong{color:#005d56} .table{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px;white-space:nowrap;font-variant-numeric:tabular-nums}
th{background:#16445a;color:white}td,th{padding:9px 12px;border-bottom:1px solid #dce8ee}
tr:nth-child(even){background:#eff8f7}pre{padding:14px;background:#eff6f7;overflow:auto}img{width:100%;display:block;margin:22px 0 5px;border:1px solid #dde8eb;border-radius:6px}
article p:nth-child(3){font-size:17px;padding:16px;background:#e8f6f4;border-left:4px solid #00927e}
@media(max-width:840px){main{display:block}nav{position:static}nav a{display:inline-block}article{padding:14px}body{font-size:15px}}
@media print{nav{display:none}main{display:block;width:100%}img,table,h2,h3{break-inside:avoid}h2,h3{break-after:avoid}body{font-size:11pt}header{padding:12pt;background:white;color:#182d3e}}
"""
def page(v,r):
    body=(DOC/'findings.md').read_text('utf8').replace('@RUN@',r.name)
    for i,u in enumerate(get(v,'figure_sources').itertuples(),1):body=body.replace(f'@FIG{i:02}@',f'![{u.title}]({u.file})')
    assert '@FIG' not in body
    txt(v/'final_report.md',body)
    txt(v/'executive_summary.md',body.split('![单步后')[0]+'''
## 验收要点

- P3 20 dB 硬根 MAE 0.002076 UI，软根 0.002620 UI，前五及八条最佳步全部命中。
- 23 个位置的 805 个导数分量通过。B 和 C 前向差为零。162 对实际扰动中 146 对有明确方向，B 命中 121，C 命中 139。
- 006 第 5 至 10 步固定旧时刻改善 4.98%，完整闭环恶化 4.09%。沿实际位移，B 预测 −0.008702，C 预测 +0.003819。
- C 的单步中位时间 279 ms，B 约 254 ms。建议 C 为主要方案，保留 B 做对照。单步结论不能外推到长期收敛或新电路实测。
- R2 共 216192 次，7 次未通过，全部保留。详见 [报告](final_report.html) 和 [复算说明](README.md)。
''')
    data=markdown.markdown(body.split('\n',1)[1],extensions=['tables'])
    links=[]
    def head(m):
        label=m[1];k='s'+str(len(links)+1)
        links.append(f'<a href="#{k}">{label}</a>');return f'<h2 id="{k}">{label}</h2>'
    data=re.sub(r'<h2>(.*?)</h2>',head,data)
    def embed(m):return 'src="data:image/png;base64,'+base64.b64encode((v/m[1]).read_bytes()).decode()+'"'
    data=re.sub(r'src="(figures/[^"]+)"',embed,data).replace('<table>','<div class="table"><table>').replace('</table>','</table></div>')
    txt(v/'final_report.html',f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>E1-B-06C-01 · CTLE 锁点与梯度</title><style>{CSS}</style><body><header id="summary"><b>E2E　/　E1-B-06C-01　　研究报告</b><h1>锁点梯度何时值得计算</h1><small>PAM4　·　Model C V2　·　R3 → R2　·　{r.name}</small></header><main><nav><a href="#summary">结论与单步结果</a>'+''.join(links)+'<a href="FILES.csv">文件清单</a></nav><article>'+data+'</article></main></body></html>')
def inventory(v):
    src=hashes(sourcefiles())
    dump(v,'source_manifest',[dict(path=k,sha256=h,size=(ROOT/k).stat().st_size) for k,h in sorted(src.items())])
    txt(v/'.gitattributes','* -text\n')
    inv=[dict(path=p.relative_to(v).as_posix(),size=p.stat().st_size,sha256=sha(p)) for p in files(v)]
    dump(v,'FILES',inv)
    rows=[dict(base='E2E',path=k,include=True,category='source',sha256=h) for k,h in sorted(src.items())]
    rows.extend(dict(base='review',path=q['path'],include=True,category='review',sha256=q['sha256']) for q in inv)
    rows.extend(dict(base='review',path=k,include=True,category='inventory') for k in ['FILES.csv','checksums.sha256','upload_manifest.csv'])
    rows.extend(dict(base='E2E',path=k,include=False,category='local_only') for k in ['runs/e1b06c01/','tmp/','.cache/','.venv/','dependencies/','*.npz','*.npy','__pycache__/'])
    dump(v,'upload_manifest',rows)
    seal(v)
def validate(v):
    verify(v)
    data=(v/'final_report.html').read_text('utf8')
    assert data.count('<img ')==data.count('data:image/png;base64,')==17 and len(re.findall(r'<h3>\d\d　',data))==25
    assert not re.search(r'(?:href|src)="https?://',data)
    for link in re.findall('href="([^"]+)"',data):
        if link.startswith('#'):assert f'id="{link[1:]}"' in data
        else:assert (v/link).is_file(),link
    for row in get(v,'figure_sources').itertuples():
        check(v/row.file,row.sha256)
        for name in row.csv.split('|'):assert (v/name).is_file()
    paths=set()
    for row in get(v,'upload_manifest').itertuples():
        if not row.include:continue
        p=(v if row.base=='review' else ROOT)/row.path
        assert p.is_file(),p
        if isinstance(row.sha256,str):check(p,row.sha256)
        if row.base=='review':paths.add(p)
    assert paths==set(files(v))
    print('recheck',verify_release(v),len(paths),flush=True)
def run(r,d):
    v=ROOT/'review'/CODE/r.name
    assert not v.exists()
    v.parent.mkdir(exist_ok=True,parents=True)
    tmp=r/('release_'+uuid.uuid4().hex[:5]);start=tick()
    res=prepare(r,tmp);supplemental(r,tmp)
    cold(r,tmp)
    plot(tmp,tmp)
    page(tmp,r)
    tests(r,tmp)
    items=[read(r/key/'status.json') for key in 'init baseline hard soft fd gradients steps closed analysis'.split()]
    items.append(dict(stage='report',completed=now(),seconds=tick()-start,peak_MiB=peak(),status='PASS'))
    dump(tmp,'stages',items)
    write(tmp/'experiment_manifest.json',dict(run_id=r.name,experiment=C['experiment'],version=C['version'],source_runs=C['parents'],
          parent=read(r/'origin.json')['parent'],counts=res,created=now(),tests=(tmp/'pytest.log').read_text('utf8').strip().splitlines()[-1],
          stage_hashes={i['stage']:sha(r/i['stage']/'checksums.sha256') for i in items[:-1]},
          configuration=sha(tmp/'resolved_config.json'),protocol=sha(tmp/'protocol.md'),input=sha(tmp/'input_audit.csv'),
          note='报告阶段的表内时间截至生成报告及运行测试，完整耗时见 runs 下 report/status.json。'))
    inventory(tmp);validate(tmp)
    tmp.rename(v)
    write(d/'receipt.json',dict(run_id=r.name,sha=sha(v/'checksums.sha256'),files={p.relative_to(v).as_posix():sha(p) for p in files(v)}))

