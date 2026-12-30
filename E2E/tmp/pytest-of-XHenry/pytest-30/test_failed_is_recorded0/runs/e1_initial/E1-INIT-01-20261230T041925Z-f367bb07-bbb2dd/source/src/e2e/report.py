"""Aggregate after checking completeness. Never select the best seed."""
from collections import defaultdict
import json
from pathlib import Path
import shutil
import numpy as np
from .store import rows,table,read,write,target,inventory,compare,key,sha,atomic,STAGE
from . import plots


def pooled_stats(metrics):
    groups = defaultdict(list)
    for r in metrics:
        groups[(float(r['fc_ghz']),float(r['snr_ref_db']),r['pattern'],r['method'])].append(r)
    pooled = []
    for (fc,snr,pattern,method),group in groups.items():
        errors = sum(int(r['bit_errors']) for r in group)
        bits = sum(int(r['bits']) for r in group)
        def mean(k):
            vals = [float(r[k]) for r in group if r.get(k) not in (None,'')]
            return float(np.mean(vals)) if vals else None
        pooled.append(dict(fc_ghz=fc,snr_ref_db=snr,pattern=pattern,method=method,
                     seeds=','.join(str(r['seed']) for r in group),bit_errors=errors,bits=bits,
                     ber=errors/bits,seed_ber=','.join(str(r['ber']) for r in group),
                     ser=mean('ser'),mse=mean('test_mse'),isi=mean('isi'),noise_db=mean('enhancement_db'),
                     eh=mean('eh_min'),ew=mean('ew_min'),source=group[0]['run_id']))
    return pooled


def summarize(root,path,m,c,metrics,extremes,checks):
    folder = path/'summary'
    table(path/'checks/checks.csv',checks)
    o = c['analysis']
    curves, hist, taps, responses = {}, [], [], []
    for row,extreme in zip(metrics,extremes,strict=True):
        fc,snr = row['fc_ghz'],row['snr_ref_db']
        regular = fc*1e9/(c['rs_hz']/2)>=o['regular_min_nyquist_ratio'] and snr>=o['regular_min_snr']
        row['group'] = 'Regular' if regular else 'Difficult'
        others = [v for v in metrics if v['case_id']==row['case_id'] and v['method']==row['method']
                  and v['seed']!=row['seed']]
        extreme['loo_ber'] = (sum(v['bit_errors'] for v in others)/sum(v['bits'] for v in others)) if others else None
        origin = target(root,'runs',row['run_id'])
        base = origin/'cases'/row['case_id']/f"seed_{row['seed']}"
        source = base/'methods'/row['method']
        ids = {k:row[k] for k in ('experiment_id','run_id','dataset_id','case_id','method','seed','model_id',
                                  'model_version','fc_ghz','snr_ref_db','pattern','split')}
        if (source/'history.csv').exists() and row['method']=='trainable_fir':
            hist.extend({**ids,**{k:v for k,v in r.items() if k!='taps'}} for r in rows(source/'history.csv'))
        if row['pattern']=='iid' or m['mode']=='eval':
            taps.extend({**ids,**v} for v in rows(source/'taps.csv'))
        if m['mode']=='eval':
            for kind in ['Channel','Analog','Equalizer','Overall']:
                responses.extend({**ids,'kind':kind,**v} for v in rows(source/(kind+'.csv')))
        elif row['seed']==c['seeds'][0] and row['pattern']=='iid':
            if row['method']=='trainable_fir':
                curves[(fc,snr)] = np.loadtxt(source/'Equalizer.csv',delimiter=',',skiprows=1)
            if [fc,snr]==c['main'] and m['mode']=='run':
                if row['method']=='trainable_fir':
                    plots.training(path,base,row)
                    shutil.copyfile(base/'eyes.png',path/'report/eyes.png')
                for kind in ['Equalizer','Overall']+(['Channel','Analog'] if row['method']=='bypass' else []):
                    responses.extend({**ids,'kind':kind,**v} for v in rows(source/(kind+'.csv')))
            elif row['method']=='trainable_fir':
                responses.extend({**ids,'kind':'Equalizer',**v} for v in rows(source/'Equalizer.csv'))
    table(folder/'metrics.csv',metrics)
    table(folder/'outliers.csv',extremes)
    table(folder/'history.csv',hist,None if hist else ['epoch','stage'])
    table(folder/'taps.csv',taps,None if taps else ['tap','value'])
    table(folder/'responses.csv',responses,None if responses else ['kind','frequency_hz'])
    pooled = pooled_stats(metrics)
    table(folder/'pooled.csv',pooled)
    for p in {r['pattern'] for r in metrics}:
        table(folder/(p+'.csv'),[r for r in metrics if r['pattern']==p])
    totals = []
    for group in ['Full','Regular','Difficult']:
        for method in sorted({r['method'] for r in metrics}):
            for p in sorted({r['pattern'] for r in metrics}):
                selected = [r for r in metrics if r['pattern']==p and r['method']==method
                            and (group=='Full' or r['group']==group)]
                if selected:
                    bits = sum(r['bits'] for r in selected)
                    err = sum(r['bit_errors'] for r in selected)
                    totals.append(dict(group=group,method=method,pattern=p,bits=bits,bit_errors=err,ber=err/bits))
    table(folder/'groups.csv',totals)
    if (path/'checks/sps.csv').exists():
        plots.checks_plot(path,c)
    if c['profile']=='sweep' and m['mode']=='run':
        plots.scan(path,pooled,curves,c['main'])
    if m['mode']=='eval':
        shutil.copyfile(base/'eyes.png',path/'report/eyes.png')
    write(path/'report/SUMMARY.md',summary_text(m,c,pooled,extremes,checks,metrics))


def summary_text(m,c,pooled,extremes,checks,metrics):
    severe = [r for r in extremes if r['flag']=='severe']
    statuses = {}
    for i in range(8):
        values = [r['status'] for r in checks if r['test']==f'T{i}']
        statuses[f'T{i}'] = next((s for s in ['FAIL','INCONCLUSIVE','PASS'] if s in values),'NOT_RUN')
    headline = '、'.join(f'{k} {v}' for k,v in statuses.items())
    verdict = '建议继续 E1 的数学模型研究' if set(statuses.values())=={'PASS'} and not severe and c['profile']!='smoke' else '本次不单独作为进入后续阶段的依据'
    lines = [f"# E1 初期实验 · {c['profile']} / {m['mode']}",'',f"运行 `{m['run_id']}`。{verdict}。",'',
             '检验有限样本线性均衡的训练目标是否与独立 LS 一致，并观察冻结后的符号误差与误码。'
             '采用归一化 Gray PAM4、矩形保持、二阶因果低通和低通后离散高斯噪声。','',
             f"{c['rs_hz']/1e9:g} GBd，每 UI {c['sps']} 点。共 {len(metrics)} 个方法与种子结果。"
             f"测试种子 {sorted(set(r['seed'] for r in metrics))}。参考功率 {c['p_ref']}。"
             '下表列出全部测试条件，噪声以均衡前每样点为准。']
    if m.get('base_run_id'):
        lines.append(f"其中重复工况引用已校验的运行 `{m['base_run_id']}`，原始结果独立保存。")
    if m['mode']=='eval':
        lines.append(f"仅复评指定模型 {metrics[0]['model_id']}，源运行 {m['parent_run_id']}。")
    lines += ['','## 验收','',headline,'',
              'T0 检查 Gray 互逆、工作组前缀及 8191 UI 周期，T1 检查非循环延迟，T2 检查极性、偏置和标签隔离。'
              'T3 以每符号错位数估计标准误，12 次比较用 4 倍标准误，实测或预期符号错误数低于 30 列为不确定。'
              'T4 核查 ZOH、时域和带宽，T5 核查级联与收敛，T6 核查配对和有限值，不以改善为通过条件。'
              'T7 核查梯度、加载和末轮训练 MSE，容差取 1e−8 与 LS 的 1% 中较大值，反向偏差限 1e−10。'
              '逐项理论值、差值、阈值与样本量见 checks.csv。未运行的项不推断结论。','',
              '## 配对结果','',
              '|fc (GHz)|SNR (dB)|码型|方法|错位数 / 总位数|合并 BER|校准 MSE|ISI|噪声增益 (dB)|最小 EH / EW (UI)|',
              '|---:|---:|---|---|---:|---:|---:|---:|---:|---:|']
    for r in pooled:
        count = f"{r['bit_errors']}/{r['bits']}"
        prob = f"{r['ber']:.5g}" if r['bit_errors'] else count
        opening = f"{r['eh']:.3g} / {r['ew']:.3g}" if r['eh']!=None else '样本不足'
        lines.append(f"|{r['fc_ghz']:g}|{r['snr_ref_db']:g}|{r['pattern']}|{r['method']}|{count}|{prob}|"
                     f"{r['mse']:.4g}|{r['isi']:.3g}|{r['noise_db']:.3g}|{opening}|")
    lines += ['','分母来自实际有效位总数。有限样本 0/N 仅表示本段未观察到错误。'
              '滤波会产生相关性，不将逐位 3/N 当作置信上界。独立 IID 重复见 pooled.csv 的 seed_ber 和 outliers.csv 的留一估计。']
    baseline = {(r['fc_ghz'],r['snr_ref_db'],r['pattern']):r['ber'] for r in pooled if r['method']=='bypass'}
    for name in ['zf_limited','ls_fir','trainable_fir']:
        changes = [np.sign(r['ber']-baseline[(r['fc_ghz'],r['snr_ref_db'],r['pattern'])])
                   for r in pooled if r['method']==name and baseline]
        if changes:
            lines.append(f"\n{name} 相对 bypass 有 {changes.count(-1)} 项 BER 降低、{changes.count(0)} 项持平、{changes.count(1)} 项升高。")
    gaps = [abs(r['gap']) for r in metrics if r.get('gap') is not None and r['pattern']=='iid']
    if gaps:
        lines += ['',f'训练 FIR 的末轮与 LS 训练目标最大绝对差为 {max(gaps):.4g}。'
                  '训练矩阵直接取自含噪输入，LS 与训练 FIR 使用相同窗口和目标。'
                  '逐次收敛见 history.csv，验证集选择的轮次见 metrics.csv。']
    for r in checks:
        if r['status'] in ('FAIL','INCONCLUSIVE'):
            lines.append(f"\n{r['test']} {r['condition']} 为 {r['status']}，实测 {r['simulation']}，阈值 {r['threshold']}，样本量 {r['samples']}。")
    if c['patterns'] and m['mode']=='run':
        lines += ['','冻结主工况模型后复测，未用码型调参。各种子使用同一确定性码型和独立噪声，不能当作独立码型。']
        for p,(n,off) in c['patterns'].items():
            lines.append(f"- {p} 从第 {off} UI 开始（零基），有效 {n} UI。")
    lines += ['','## 异常与局限','',
              f"逐行核查 {len(extremes)} 组平方误差，记录 IQR、MAD、最大样本及块贡献、去除后 MSE 和波形。"
              f"严重标记 {len(severe)} 组，块数不足 {sum(r['flag']=='small_n' for r in extremes)} 组。"
              '仅三种子时不硬判种子异常。所有条件仍保留在 Full。']
    for r in severe:
        lines.append(f"- {r['case_id']} / {r['method']} / {r['seed']} 样本 {r['sample']}、块 {r['block']} 集中贡献，需复核局部噪声和码型，建议增加独立重复。")
    lines += ['','以验证集全局仿射拟合与定时搜索冻结判决，门限 −2、0、2。眼高取上层 1% 减下层 99%，'
              '眼宽取冻结点连续开放格数，闭眼记零，宽度最多 1 UI。ISI 取无噪单符号响应 ±24 UI 的旁抽头能量比。'
              '训练仅优化采样前的幅度 MSE，最后一轮用于收敛，验证集选出的权重用于独立计分。'
              '主抽头归一化数据、校准前误差、采样相位与注入点实际 SNR 见 metrics.csv。','',
              '频率以 Hz 计，Channel 为 ZOH 数值系统，Analog 为连续目标，Equalizer 为因果 FIR，Overall 为二者的数值级联。'
              '以输入保持左边沿为零时刻，相位保留延迟。无频响训练目标。工作组示例的匹配不构成标准认证。'
              '本结果不代表实测 BER、接收光灵敏度、硬件 CTLE 性能或 BER 最优界。']
    return '\n'.join(lines)+'\n'


def make_review(root,path,m):
    out = target(root,'review',m['run_id'])
    if out.exists():
        failures = verify_review(out)
        if failures:
            raise ValueError(failures)
        return out
    tmp = out.with_name(out.name+'.tmp')
    tmp.mkdir(parents=True,exist_ok=False)
    for file in [path/'resolved_config.json',*(path/'report').glob('*'),*(path/'summary').glob('*.csv'),
                 *(path/'checks').glob('*.csv')]:
        if file.stem not in ['iid','prbs13q','prbs31q','checks']:
            shutil.copyfile(file,tmp/file.name)
    proofs = rows(path/'checks/checks.csv')
    for r in proofs:
        file = Path(r['evidence']).name
        r['evidence'] = file if (tmp/file).exists() else 'metrics.csv' if file in ('input.json','design.json','isi.csv') else 'checks.csv'
    table(tmp/'checks.csv',proofs)
    info = {k:v for k,v in m.items() if k not in ('files','models','cases','datasets','inputs')}
    info.update(run_manifest_sha=sha(path/'manifest.json'),datasets=list(m['datasets']),
                models=[{k:v for k,v in r.items() if k!='weights'} for r in m['models']],
                files=inventory(tmp,'manifest.json'))
    write(tmp/'manifest.json',info)
    table(tmp/'FILES.csv',inventory(tmp,'FILES.csv'))
    tmp.rename(out)
    return out


def verify_review(out):
    if not (out/'FILES.csv').is_file():
        return ['missing FILES.csv']
    files = rows(out/'FILES.csv')
    problems = compare(out,files,'FILES.csv')
    if problems:
        return problems
    for r in files:
        if (out/r['path']).stat().st_size!=int(r['bytes']):
            problems.append('size '+r['path'])
    meta = read(out/'manifest.json')
    if meta['run_id']!=out.name or key(read(out/'resolved_config.json'))!=meta['config_sha']:
        problems.append('review identity')
    for r in rows(out/'checks.csv'):
        if not (out/r['evidence']).is_file():
            problems.append('broken '+r['evidence'])
    data = rows(out/'metrics.csv')
    for r in data:
        if int(r['bit_errors'])/int(r['bits'])!=float(r['ber']) or int(r['symbol_errors'])/int(r['symbols'])!=float(r['ser']):
            problems.append('rate '+r['model_id'])
    expected = pooled_stats(data)
    actual = rows(out/'pooled.csv')
    if len(expected)!=len(actual) or any(str(v[k])!=r[k] for v,r in zip(expected,actual)
                              for k in ('method','pattern','bits','bit_errors','ber','fc_ghz','snr_ref_db')):
        problems.append('pooled totals')
    return problems
