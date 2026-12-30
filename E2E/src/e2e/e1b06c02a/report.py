"""Publish once, only after the standalone check succeeds."""
from .common import *
from . import spectra,statistics,replay,figures
import shutil,base64,markdown

def instructions(r):
    base=r'.\.venv\Scripts\python.exe -B .\e1b06c02a.py '
    args=' --run '+r.name
    return f"""# E1-B-06C-02A · {r.name}

## 启动和恢复

Linux 仅在需要检查时执行

```bash
cd /mnt/hgfs/Inverse-main
bash infra/E1-INFRA-08/linux/status.sh
```

若服务未运行且共享目录已经挂载，执行 `bash infra/E1-INFRA-08/linux/start.sh`。已在线时直接复用，不需要另启共享服务。不要启动第二个 Worker。

Windows 在确认准备好进行真实仿真后执行以下两行。中断后原样重用。

```powershell
Set-Location 'D:\\git_ML_circuit\\E2E'
{base}simulate{args} --execute
```

检查 Windows 已落地的结果

```powershell
{base}status{args}
```

ACCEPTED EXPORTS 16/16 表示全部仿真和提取成功。另看 PHYSICAL VALID，终态失败也可以分析。PENDING 或 INTENT 需用同一个 simulate 命令续收。状态未知时不要创建新 ID。台账冲突须先核查原作业。命令和回执目录在 runs/e1b06c02a/{r.name}，其中 spectre/results/<candidate_uid> 保存逐作业原始数据，spectre/events.jsonl 为客户端事件。Linux 原始日志目录按 job_receipt.json 中的 run_id 和 job_id 确定，详见 methods.md。

全批次终态后在同一 PowerShell 环境作一次性后处理

```powershell
{base}finish{args}
```

正式报告位于 review/e1b06c02a/{r.name}/final_report.html。离线报告位于独立的 _offline 目录。运行 `python -B recheck.py` 可从本复核目录检查结果，仅使用 NumPy、pandas、SciPy。FILES.csv 是复核内容索引，upload_manifest.csv 仅列建议范围。两份索引和 checksums.sha256 不递归索引自己。
"""

def fmt(x):
    if pd.isna(x):return '—'
    if isinstance(x,(float,np.floating)):return f'{x:.6g}'
    return str(x)

def grid(t,cols,labels):
    columns=cols.split()
    out=['| '+' | '.join(labels.split())+' |','|'+'---|'*len(columns)]
    for row in t[columns].itertuples(index=False,name=None):out.append('| '+' | '.join(map(fmt,row))+' |')
    return '\n'.join(out)

def questions(d,label):
    m=get(d,'receiver_metrics').query("cohort==@label and path=='P3'")
    t=get(d,'optimization_transfer').query("cohort==@label and valid==True")
    s=get(d,'summary_regular_difficult_full').query('cohort==@label').set_index('group')
    rank=get(d,'ranking_consistency').query('cohort==@label').iloc[0]
    val=get(d,'spectre_validation').query("method!='base'")
    po=get(d,'power_comparison').query("method!='base'")
    err=get(d,'model_vs_spectre').query("band=='all' and method!='base'")
    v=t[t.slot==6]
    aux=get(d,'ber_eye_comparison').query("path=='P3' and cohort==@label and comparison=='C-B' and case in @t.case")
    def names(z):return '、'.join(z['case']) or '无'
    def counts(q):
        return '，'.join(f"{n} {int(q.eq(k).sum())}" for k,n in [('improved','胜'),('tie','平'),('worse','负'),('uncertain','不确定')])
    def win(g):return counts(g['result_C-B_P3'])
    def mean(g,k):return fmt(g[k].mean()) if len(g) else '—'
    def branches(slot):
        rows=[]
        for case,g in m[m.slot==slot].groupby('case'):
            rows.append(case+' '+ ' / '.join(f'{z.method}={int(z.r0_d)}/8' for z in g.itertuples()))
        return '，'.join(rows)
    full=s.loc['Full'];a=s.loc['Without006'];w=t[t.slot==5]
    extra='，'.join(k+' '+counts(aux[aux.metric==k].result) for k in ['ber','eye_height','eye_width'])
    clear=names(t[t['result_C-B_P3']=='worse'])
    flip=names(t[(t.Adv_P2>0)&(t.Adv_P3<0)])
    loss='，'.join(k+' '+names(t[(t['I_'+k+'_P2']>0)&(t['I_'+k+'_P3']<0)]) for k in ['B','C'])
    signal=len(v)==3 and v['result_C-B_P3'].eq('improved').all() and v.I_C_P3.gt(0).all()
    safety=val.physical_valid.all() and len(t)==8 and not t['result_C-B_P3'].eq('worse').any()
    good=signal and safety and full.Adv_P3>0 and full.I_C_P3>0
    answers=[
      '16 组候选全部通过完整参数散列、扰动、双 cohort、网格和网表回读。003 使用被拒绝前的实际提案。',
      f"新作业仿真成功 {int(val.simulation_success.sum())}/16，AC 验收 {int(val.ac_valid.sum())}/16。本组 P3 实际启动 {int(m.runs.sum())} 次，有效配对 {len(t)}/8。",
      f"仿真成功但未通过物理验收的候选为 {', '.join(z.case+' '+z.method for z in val.itertuples() if z.simulation_success and not z.physical_valid) or '无'}。原因见 spectre_validation。",
      '工作点风险按最小饱和裕量、偏置和体端检查评估。'+ '，'.join(f"{k} 功耗平均变化 {mean(g,'delta_power_mw')} mW，增加 {int(g.delta_power_mw.gt(0).sum())}/{len(g)}，最小裕量 {fmt(g.min_margin_mv.min())} mV" for k,g in po.groupby('method')),
      '全频均方根误差均值为 '+'，'.join(f"{k} 幅度 {mean(g,'rmse_db')} dB，相位 {mean(g,'phase_rmse_deg')}°" for k,g in err.groupby('method'))+'。分段与局部误差变化见下表。',
      f"改善方向一致率 B {fmt(rank.direction_B_rate)}、C {fmt(rank.direction_C_rate)}。C 预测减真实均值 {fmt(rank.Error_C_mean)} 个百分点，正为高估。分类一致率 {fmt(rank.rank_match_rate)}，相对误差抵消率均值 {fmt(rank.cancel_BC_mean)}。",
      f"B 在有效位置的真实平均降幅为 {fmt(full.I_B_P3)}%。",
      f"C 的真实平均降幅为 {fmt(full.I_C_P3)}%，比 B 多 {fmt(full.Adv_P3)} 个百分点。",
      f"C 对 B 在 P3 中为 {win(t)}，无效 {8-len(t)}。",
      f"原八点 P2 为 6 胜 2 平 0 负。相同有效集合保留了 {int(rank.retained_count)}/{int(rank.P2_clear_wins)} 个明确优势，明确反转 {int(rank.reversal_count)} 个。",
      f"预测 C 均值较好但实际 B 较好的位置为 {flip}。P3 明确支持 B 的位置为 {clear}。",
      f"预测改善而真实均值恶化的位置为 {loss}。工程判定另见 paired_comparison。",
      f"006 的锁点移动方向吻合数为 B {int(v.move_match_B.sum())}/{len(v)}、C {int(v.move_match_C.sum())}/{len(v)}，展开与环形位移分别保留。",
      f"006 中 C 对 B 为 {win(v)}，C 对起点明确改善 {int(v.result_C_P3.eq('improved').sum())}/{len(v)}。单步证据只覆盖这三个位置，无法重建整条历史轨迹的因果关系。",
      f"剔除 006 后平均优势 {fmt(a.Adv_P3)} 个百分点，{win(t[t.slot!=6])}。该子集仅有 {int(a.n)} 个位置。",
      f"003 分支为 {branches(3)}。P2 为 10/8 到 9/8 UI。真实 B、C 降幅分别为 {mean(t[t.slot==3],'I_B_P3')}%、{mean(t[t.slot==3],'I_C_P3')}%。离散变化与负收益若同时出现，支持拒绝该步，无法隔离唯一原因。",
      f"005 分支为 {branches(5)}。B/C 判定 {win(w)}，排序分类变化 {int(w.rank_match.eq(False).sum())} 个。平均 e_B−e_C 为 {mean(w,'e_B_minus_C')}。相同方向的单点偏差可在差分中抵消。",
      f"辅助指标按正向配对差报告。{extra}。不能把 MSE 降低等同于误码和眼图同时改善。",
      '建议保留完整锁点梯度作为 006 的研究分支。' if signal else '现有真实证据不足以在 006 全部位置优先采用 C，建议保留 B 对照。',
      '本组满足进一步设计受控多步试验的初步条件，仍需独立组及物理风险交叉核实。本批没有启动后续优化。' if good else '本组不支持无条件进入连续优化，应先核对物理有效性、反转与辅助指标。本批没有启动后续优化。',
      '优先复查模型局部误差和增益分支，再评价目标是否需约束 BER 或眼图。' if not safety or rank.wrong_C_count else '优先核对校准边界和辅助指标权衡。单次小样本不支持直接改动模型或损失。']
    return '\n\n'.join(f'**{i}.** {x}' for i,x in enumerate(answers,1))

def narrative(d,r,offline):
    s=get(d,'summary_regular_difficult_full')
    t=get(d,'optimization_transfer')
    m=get(d,'receiver_metrics')
    b=get(d,'baseline_regression')
    par=pd.concat([get(d,'baseline_manifest'),get(d,'candidate_manifest')])
    path='P2' if offline else 'P3'
    tag='离线准备已通过 · 真实作业尚未提交' if offline else '真实 AC 验收与行为级闭环评价'
    lines=['# E1-B-06C-02A · CDR 锁点梯度优化',f'**{tag}**',f'批次 `{r.name}`',
       f"共复核 {len(get(d,'input_audit'))} 个输入路径。8 个历史起点、16 个固定提案通过身份校验。64 组回归覆盖 12288 次启动，最大 MSE 绝对差 {fmt(b.err_mse.max())}，最大增益差 {fmt(b.err_gain.max())}，最大锁点差 {fmt(b.err_time_unwrapped.max())} UI。",
       '仅检验已有参数。P2 使用 V2，P3 使用晶体管级小信号 AC，两者均驱动冻结的行为级 R2。这里没有重新验证数学梯度，没有晶体管级瞬态 BER 或芯片实测。']
    loops=get(d,'loop_failures')
    lines.append(f"保留 {len(loops)} 条含异常事件的启动，含 {int(loops.lock.eq(0).sum())} 次末段未锁定与 {int(loops.capture_slip.sum())} 次捕获滑移。详见 failure_records.csv，相关启动全部计入误差和锁定统计。")
    if offline:
        lines+=['16 个作业已用正式客户端逐个 plan，未创建 Worker 实验或提交任务。P3 只有历史起点。候选工作点、真实收益、排序、006 是否缓解退化及多步可行性均待真实回执。']
    else:
        vv=get(d,'spectre_validation').query("method!='base'")
        lines+=[f"新候选通过 AC 验收 {int(vv.ac_valid.sum())}/16，物理有效 {int(vv.physical_valid.sum())}/16。P3 实际启动 {int(m[m.path=='P3'].runs.sum())}/9216 次。仿真通过与物理有效性分列，缺失值用横线表示。"]
    out=get(d,'outlier_analysis')
    for label in COHORTS:
        a0=out[(out.metric==('Adv_P2' if offline else 'Adv_Error'))&(out.cohort==label)]
        if len(a0):
            z=a0.loc[a0.contribution.idxmax()]
            lines.append(f"{label} 先检查 {z.metric} 分布。中位数 {z['median']:.4g}，P90 / P95 为 {z.p90:.4g} / {z.p95:.4g}。平方贡献最大为 {z['case']}，占 {z.contribution:.2%}。主结论保留统计异常。")
        g=s[s.cohort==label].set_index('group');x=g.loc['Full']
        lines.append(f"**{label} · {path}**，{int(x.n)} 个可配对位置等权。B 降幅 {fmt(x['I_B_'+path])}%，C 降幅 {fmt(x['I_C_'+path])}%，C 相对 B 为 {fmt(x['Adv_'+path])} 个百分点。去 006 后为 {fmt(g.loc['Without006','Adv_'+path])} 个百分点。")
    lines+=['样本来自四条定向选择的轨迹。八个配对重复反映噪声变动，不能外推为独立电路总体。003 用于分支退化诊断。']
    txt(d/'executive_summary.md','\n\n'.join(lines))
    for label in COHORTS:
        lines+=['## '+label+' 的逐位置收益与敏感性']
        if not offline:lines.append(questions(d,label))
        g=t[t.cohort==label]
        for p in (['P2'] if offline else ['P2','P3']):
            lines+=[f'### {p} 按本路径起点归一化',grid(g,f'case base_{p} B_{p} C_{p} I_B_{p} I_C_{p} Adv_{p} ci_pp_{p} result_C-B_{p}',
                '位置 起点MSE B值 C值 B降幅% C降幅% 优势百分点 半宽 判定')]
        lines.append(grid(s[s.cohort==label],f'group n I_B_{path} I_C_{path} Adv_{path} {path}_improved {path}_tie {path}_worse {path}_uncertain',
            '分组 位置数 B降幅% C降幅% 优势百分点 胜 平 负 不确定'))
        lines.append('Keep003 将该位置两项降幅置零并按持平计。AnchorEqual 先按轨迹平均，胜平负仍按位置计。')
        g=m[(m.cohort==label)&(m.path==path)]
        lines+=['### '+path+' 锁定、误码与眼图',grid(g,'case method locks bit_errors total_bits ber eye_height eye_width delta_time_unwrapped',
            '位置 方法 锁定/192 错误位 总位 BER 最低眼高 眼宽UI 展开位移UI')]
        lines.append('零错误仅表示该窗口内未观测到错误。捕获与全帧指标、撤锁、滑移和抖动另见 receiver_metrics。')
    lines+=['## 四条轨迹的诊断','### 003 与 004',
        '003 历史搜索拒绝两个提案。检查 R0 分支变化与收益的共同出现。004 两个位置同时检查小幅优势、锁点与辅助指标的配对区间。']
    for slot in [3,4,5,6]:
        q=get(d,f'case{slot:03}_analysis').query("cohort=='test'")
        if slot==5:lines+=['### 005 的模型偏差与误码集中程度','误码占比按同方法、同路径、同测试组内全部可用位置计算。频响偏差只有真实 AC 可用时才能确定。']
        if slot==6:lines+=['### 006 的锁点回放与参数分离',
             grid(par[par.slot==6],'case method rl_ohm cs_f ind_h','位置 方法 RL/Ω CS/F Lind/H'),
             '七个参数共同更新，不能将变化单独归因于 RL。下表正值表示 MSE 降低。静态重锁和完整动态闭环分别核算。',
             grid(get(d,'case006_relock').query("cohort=='test'"),'case path method waveform relock dynamic residual','位置 路径 方法 波形收益 重锁收益 动态收益 残差')]
        lines.append(grid(q,'case method path r0_d gain noise_gain mse ber_share time_unwrapped rmse_db gd_rmse_ps',
                  '位置 方法 路径 R0码 增益 噪声增益 MSE 误码占比 锁点UI 幅误差dB 时延误差ps'))
    lines+=['## 模型与电路的偏差','各子带的平均误差如下。历史起点与新提案分列，含 AC 已通过但工作点无效的诊断响应。',
        grid(get(d,'model_vs_spectre').groupby(['method','band'],as_index=False)[['rmse_db','phase_rmse_deg','complex_relative','gd_rmse_ps']].mean(),
             'method band rmse_db phase_rmse_deg complex_relative gd_rmse_ps','方法 频段 幅度RMSE/dB 相位RMSE/° 复数相对误差 群时延RMSE/ps')]
    lines+=['### 历史起点的误差来源 · test',grid(get(d,'matched_errors').query("method=='base' and cohort=='test'"),
        'case error_mse error_gain error_noise_power error_gd28_ps error_time_unwrapped branch_disagreement',
        '位置 MSE误差 增益误差 噪声功率误差 时延误差ps 锁点误差UI 分支不同')]
    if not offline:
        matched=get(d,'matched_candidates')
        for label in COHORTS:
            z=matched[matched.cohort==label]
            lines+=['### '+label+' 的差分与辅助指标',
                grid(get(d,'optimization_transfer').query('cohort==@label'),'case e_base e_B e_C e_B_minus_C Error_B Error_C Adv_Error',
                     '位置 起点偏差 B偏差 C偏差 B减C B预测误差pp C预测误差pp 优势误差pp')]
            for method,w in z.groupby('method'):
                lines.append(f"{method} 平均幅度 RMSE 变化 {fmt(w.change_rmse_db.mean())} dB，相位 RMSE 变化 {fmt(w.change_phase_rmse_deg.mean())}°。绝对 MSE 偏差扩大 {int(w.error_growth.gt(0).sum())}/{len(w)} 个，增益分支不一致 {int(w.branch_disagreement.sum())} 个。")
            aux=get(d,'ber_eye_comparison').query("path=='P3' and cohort==@label and comparison=='C-B' and metric in ['ber','eye_height','eye_width']")
            lines+=['辅助差异正值表示 C 占优，区间半宽与原指标同单位。',
                 grid(aux,'case metric benefit half95 result','位置 指标 正向差 半宽 判定')]
            for slot in [4,5,6]:
                g=z[z.slot==slot]
                if len(g):
                    lines+=[f'#### 00{slot} 的配对误差与实际锁点移动',grid(g,'case method error_mse error_gain error_gd28_ps error_noise_gain delta_time_unwrapped delta_eye_height delta_bit_errors',
                       '位置 方法 MSE误差 增益误差 群时延误差ps 噪声增益误差 锁点移动UI 眼高变化 错误位变化')]
            h=get(d,'case006_relock').query("path=='P3' and cohort==@label")
            if len(h):
                lines.append(grid(h,'case method waveform relock dynamic residual','006位置 方法 波形收益 重锁收益 动态收益 残差'))
                a0=h.pivot(index='case',columns='method',values='relock').reindex(columns=['B','C']).dropna()
                lines.append(f"重锁使 B 损失部分波形收益的位置有 {int(a0.B.lt(0).sum())}/{len(a0)} 个，C 重锁项高于 B 的有 {int(a0.C.gt(a0.B).sum())}/{len(a0)} 个。回放含可用 AC 的诊断状态，物理无效位置不得用于工程结论。")
        corr=get(d,'error_associations').query("cohort=='test'").dropna()
        if len(corr):
            c0=corr.loc[corr.spearman_abs_mse.abs().idxmax()]
            lines.append(f"测试组中与绝对 MSE 偏差秩相关绝对值最大的是 {c0.method} 的 {c0.feature}，ρ={c0.spearman_abs_mse:.3f}，n={int(c0.n)}。不能由单变量相关判定误差来源。")
        q=pd.concat([get(d,f'case{i:03}_analysis') for i in range(3,7)]).query("path=='P3' and cohort=='test' and method!='base'")
        lines+=['相对同起点的真实 AC 误差变化。正值表示偏差扩大。',
          grid(q,'case method change_rmse_db change_phase_rmse_deg change_gd_rmse_ps change_complex_relative min_margin_mv',
          '位置 方法 幅度变化dB 相位变化° 群时延变化ps 复数相对误差变化 最小裕量mV')]
        diag=get(d,'direction_diagnostics').dropna(subset=['spearman'])
        if len(diag):
            u=diag.loc[diag.spearman.abs().idxmax()]
            lines.append(f"七维变化与误差变化中绝对秩相关最大的是 {u.field} 和 {u.metric}，ρ={u.spearman:.3f}。仅用于定位可能的失配方向，参数有共变且样本少。")
    lines+=['## 图表与复核','图源见 figure_sources.csv。图内各组使用共同初相和噪声。解释与公式见 methods.md。']
    for z in get(d,'figure_sources').itertuples():lines.append(f'![{z.title}]({z.file})')
    return '\n\n'.join(lines)


def htmlpage(text,d):
    html=markdown.markdown(text,extensions=['tables','fenced_code'])
    for z in get(d,'figure_sources').itertuples():
        data=base64.b64encode((d/z.file).read_bytes()).decode()
        html=html.replace('src="'+z.file+'"','src="data:image/png;base64,'+data+'"')
    return """<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>E1-B-06C-02A · CDR 锁点梯度</title><style>
body{margin:3em auto;padding:0 4%;max-width:1120px;color:#21364a;font:16px/1.8 "Microsoft YaHei",sans-serif}
h1{border-top:7px solid #167c77;padding-top:18px}h2{margin-top:2.5em;border-bottom:2px solid #b6d8d8;color:#105b67}
strong{color:#036867}code,pre{font-size:14px;background:#edf3f7;overflow-wrap:anywhere}pre{padding:12px;overflow:auto}
table{width:100%;border-collapse:collapse;display:block;overflow:auto;font-size:14px;white-space:nowrap;font-variant-numeric:tabular-nums}
td,th{padding:6px 11px;text-align:right;border-bottom:1px solid #e4eeee}th{color:white;background:#254460}
tr:nth-child(even){background:#f1f7f8}img{display:block;max-width:100%;margin:2em auto}
@media print{img,tr{break-inside:avoid}table{font-size:10px}td,th{padding:4px}}
</style><body>"""+html+'</body></html>'

def publish(r,d,offline):
    target=root_review(r,offline)
    need(not target.exists(),'immutable review '+str(target))
    target.parent.mkdir(parents=True,exist_ok=True)
    for stage,names in [('init','resolved_config.json experiment_manifest.json input_audit.csv baseline_manifest.csv candidate_manifest.csv parameter_validation.csv'),
                        ('regress','streams.csv baseline_regression.csv p2_reproduction.csv'),('plan','dry_run.csv health.json')]:
        for name in names.split():shutil.copyfile(r/stage/name,d/name)
    if not offline:shutil.copyfile(r/'preflight/pytest.log',d/'pytest.log')
    for k in ['protocol.md','methods.md']:shutil.copyfile(DOC/k,d/k)
    shutil.copyfile(SRC/'recheck.py',d/'recheck.py')
    txt(d/'README.md',instructions(r))
    txt(d/'.gitattributes','* -text\n')
    dump(d,'source_manifest',[dict(path=k,sha256=v,size=(ROOT/k).stat().st_size) for k,v in sources().items()])
    t=tick();bank=spectra.measure(r,d,offline)
    statistics.compare(d,offline);statistics.mismatch(d);replay.replay(d,bank,offline)
    figures.plots(d,offline)
    h=read(d/'experiment_manifest.json')
    stages={k:read(r/k/'timing.json') for k in ['init','regress','plan']}
    write(d/'experiment_manifest.json',dict(h,status='OFFLINE' if offline else 'TERMINAL',
        worker_submissions=0 if offline else 16,analysis_utc=now(),inputs_sealed=stages,source_sha256=sha(d/'source_manifest.csv'),
        analysis_seconds=tick()-t,python_markdown=markdown.__version__))
    text=narrative(d,r,offline)
    if offline:text+='\n\n'+instructions(r)
    report='offline_report' if offline else 'final_report'
    txt(d/(report+'.md'),text)
    txt(d/(report+'.html'),htmlpage(text+'\n\n'+(d/'methods.md').read_text('utf8'),d))
    view=d/'review';view.mkdir()
    for p in list(d.iterdir()):
        if p.is_file():shutil.copyfile(p,view/p.name)
        elif p.name in ['spectre_receipts','figures']:shutil.copytree(p,view/p.name)
    index=[]
    for p in files(view):
        k=p.relative_to(view).as_posix()
        local=k in ['health.json','pytest.log','eye_samples.csv','spectre_ac_complex.csv','paired_draws.csv','failure_records.csv',
                    'loop_failures.csv','sources.json'] or k.startswith('spectre_receipts/')
        index.append(dict(path=k,size=p.stat().st_size,sha256=sha(p),upload='local' if local else 'review'))
    dump(view,'FILES',index)
    dump(view,'upload_manifest',[x for x in index if x['upload']=='review'])
    seal(view);verify(view)
    out=subprocess.run([sys.executable,'-B',str(view/'recheck.py')],capture_output=True,text=True)
    txt(d/'recheck.log',out.stdout+out.stderr)
    need(out.returncode==0,out.stdout+out.stderr)
    print(out.stdout,flush=True)
    # Keep large per-start records only in runs. Review gets a separate immutable seal.
    view.rename(target)
    print(target,flush=True)
    return sha(target/'checksums.sha256')

