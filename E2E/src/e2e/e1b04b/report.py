"""Build a checksummed, self-contained review. Never overwrite an existing release."""
from .common import *
from .recompute import run as reconstruct


def collect(r,v):
    for group in ('manifest','trajectories','checkpoints','preflight','returns','evaluation'):
        for p in (r/group).iterdir():
            if p.name in ('checksums.sha256','trajectory_frequency.npz','model_eyes.npz','eye_samples.npz'):continue
            if group=='returns' and p.name not in ('ledger.json','jobs.json','final_health.json','evidence.json'):continue
            if p.is_file():
                assert not (v/p.name).exists()
                shutil.copyfile(p,v/p.name)
    shutil.copytree(r/'evaluation/spectre_receipts',v/'spectre_receipts')
    shutil.copyfile(SRC/'recompute.py',v/'recompute.py')
    shutil.copyfile(r/'commands.log',v/'commands.log')
    with np.load(r/'evaluation/eye_samples.npz',allow_pickle=False) as z:
        assert len(z)==30
        save(pd.concat([pd.DataFrame(dict(candidate_uid=k,path='P3',seed=TEST[0],time_ui=np.arange(len(y))/8,
                                          raw=y)) for k,y in z.items()],ignore_index=True),v/'eye_samples.csv')
    status=csv(v/'spectre_status.csv')
    jobs=csv(v/'candidate_mapping.csv').merge(status,on=JID,validate='1:1')
    assert len(jobs)==30
    jobs['ordinal']=np.arange(1,31)
    save(jobs,v/'spectre_job_manifest.csv')
    traj=csv(v/'optimization_trajectory.csv')
    stats=[]
    for i,g in traj.groupby('slot'):
        s=g[g.iteration>0]
        stats.append(dict(slot=i,sample_id=g.sample_id.iloc[0],planned=20,states=len(g),gradient_evaluations=len(g),
                          accepted=s.accepted.sum(),rejected=(~s.accepted).sum(),unchanged=(s.realized_step==0).sum(),
                          trials=s.attempts.sum(),backtracks=s.backtracks.sum(),rounds_backtracked=(s.backtracks>0).sum(),
                          edge_hits=s.boundary.sum(),repeated=s.repeated.sum(),minimum_cosine=s.cosine.min(),
                          drift=s.drift.iloc[-1],path_length=s.path_length.iloc[-1]))
    save(stats,v/'optimization_summary.csv')
    tests=reconstruct(v,r/'spectre/raw')
    save(tests,v/'independent_recheck.csv')
    return tests


def table(columns,rows):
    def join(row):
        return '| '+' | '.join(str(v).replace('|','\\|') for v in row)+' |'
    return '\n'.join([join(columns),join(['---']*len(columns)),*[join(row) for row in rows]])


def narrative(r,v):
    """Interpretation is for this completed, immutable experiment only."""
    assert r.name=='E1B04B_20261229T020132Z_1b5d3'
    t=csv(v/'iteration_improvement.csv')
    f=t.query("mode=='F'").sort_values(['slot','iteration'])
    final=f.query("iteration==20")
    rr=t.query("iteration==20 and mode=='R'").set_index('slot')
    stats=csv(v/'summary_regular_difficult_full.csv')
    full=stats.query("group=='Full' and scope=='intact' and mode=='F'")
    checks=csv(v/'independent_recheck.csv')
    agreement=csv(v/'checkpoint_selection.csv')
    assert agreement.hit.all() and agreement.chosen.eq(20).all() and agreement.regret.eq(0).all()
    assert t.query('iteration>0').change_ac.eq('improved').all() and t.op_ok.all()
    lowpower=csv(v/'boundary_analysis.csv')
    md=[]
    put=md.append
    def matrix(k,digits=6):
        return table(['起点','样本 ID',*['第 %d 步'%s for s in CP]],
            [[f'{i:03}',g.sample_id.iloc[0],*[format(x,f'.{digits}f') for x in g[k]]] for i,g in f.groupby('slot')])
    put(f"""# 20 步优化能否持续降低真实 AC 参考的判决误差？

**E1-B-04B　·　CTLE-IND　·　{r.name}**

本轮 6 个起点全部改善。在固定接收机 F 下，五个已验证检查点的 P3 平均判决 MSE 依次为 **0.220975、0.208396、0.173451、0.149594、0.122556**。第 20 步按起点平均下降 **48.17%**。模型选对了这六条轨迹的最佳已验证点，但对改善量的估计出现偏移。005 对结论的影响最大。

![图 1　模型轨迹与真实检查点](figures/01.png)

只有第 0、1、5、10、20 步完成了真实 Spectre AC。曲线来自冻结模型，参考点来自 30 次独立网表仿真后的离线通信重建。只有 6 个独立电路起点，不能由这些数据推断其他电路的成功概率。

## 01　实验约定与异常核查

固定 56 GBd Gray PAM4、20 GHz 二阶低通、8 SPS、周期矩形保持、无外加噪声。模型为 CTLE-IND Model C V2 C6 A4，seed 42，epoch 3。对七维对数归一化参数求判决 MSE 梯度，全程未指定目标均衡器频响。W 和 L 按 10 nm 和 1 nm 量化。投影、回退、接受和持平规则见 [冻结协议](protocol.md)。

- P1 将 Model C 连续时间状态空间接入 M3。P2 把 Model C 的 1201 点复频响送入和 P3 相同的重建链。P3 使用 Spectre 差分复频响。P2 和 P3 都用三次插值、实数 DC、80–100 GHz 渐消和共轭补全。
- F 只在每个起点的 P1 上用 40401 校准一次。R 在每个路径与检查点上独立重校准，保持同一电路轨迹。40402 只用于优化、回退和事前选择。40511–40513 在轨迹冻结后各计 16384 个符号。旧测试流另表报告。
- 先用每检查点六个起点的有符号误差和改善量误差计算 1.5 IQR、MAD、平方占比与逐一起点留出。主结果保留全部起点。敏感性表按模式去除任一步误差标记的并集，其他物理量的统计标记不作为剔除依据。

### 异常与失败清单

|对象|观测|对解释的影响|
|---|---|---|
|001、002|末态功耗增幅 27.37%、31.03%。002 的预测误差在第 5、10、20 步被标记|通信改善有能耗代价。002 的三个种子最小眼宽均为零|
|003、004|第 1 步 P1 信号质量排序反转。003 眼宽减小。004 终点上侧静态压差 12.78 mV|需要区分采样容限、带宽处理和电压摆幅|
|005|F 终点贡献改善量误差平方和的 95.93%。留出它后对应 MAE 从 0.008156 降到 0.002272|排名仍靠后。时间重校准带来的改善显著|
|006|F 末态改善量误差被标记。最小方向余弦 0.102，10 到 20 步收益很小|量化改变方向，接近平台。检查更长迭代的收益|
|电路状态|无技术失败、无 Numeric OP 失败、无触边、无编码变化、无不稳定模型状态|工作区语义和大信号可行性未评估|
|仿真警告|各 8 条，SFE-1131 ×4、SPECTRE-8059 ×2、SPECTRE-8282 ×2|回执仅提供代码和计数，不推定警告无害。已核对差分 AC 与偏置|
|编排程序|首次离线核验的路径基准错误。全部仿真返回后汇总器误读字符串 ID|分别修复路径和列表解析。沿原 ID 只读对账，仿真无重投，见 [验收](validation.md)|

[完整异常表](outlier_analysis.csv)　·　[逐种子配对差](seed_changes.csv)　·　[技术和 OP 状态](spectre_validation.csv)

## 02　五点配对结果

### Spectre AC 参考 P3 · F

{matrix('ac')}

### Model C V2 · P1 · F

{matrix('model')}

### P3 相对自身第 0 步的降幅（%）

{matrix('pct',2)}

### 第 20 步性能比较

{table(['起点','P1 MSE','P3 MSE','P1 降幅','P3 降幅','P1 − P3','变化量误差','P3 种子标准差'],
    [[f'{q.slot:03}',f'{q.model:.6f}',f'{q.ac:.6f}',f'{q.model_pct:.2f}%',f'{q.pct:.2f}%',f'{q.error:+.6f}',f'{q.transfer:+.6f}',f'{q.test_mse_sd:.6f}'] for q in final.itertuples()])}

### F 汇总与可信度

{table(['步','改善/退化/持平','平均降幅','中位降幅','均值之比降幅','预测 MAE','变化量 MAE','Δ 相关系数'],
     [[q.iteration,f'{q.improved}/{q.worse}/{q.tie}',f'{q.mean_pct:.2f}%',f'{q.median_pct:.2f}%',f'{q.pooled_pct:.2f}%',f'{q.mae:.6f}',f'{q.transfer_mae:.6f}',f'{q.corr:.4f}'] for q in full.itertuples() if q.iteration])}

平均降幅先在每个起点除以自身基准，再等权平均。均值之比降幅先求 MSE 平均，再除以基准均值，因而受高初始误差的影响更大。三种子是重复测量。F、R 的 144 个逐种子相邻差均为负，未观察到先升后降的收益反转。

## 03　模型误差如何变化

定义 E = P1 − P3，变化量误差为 E 减去起点 E。第 20 步的 P1 在六个起点上均低估 MSE。平均绝对误差前期下降，在 10 到 20 步略回升。变化量误差的平均绝对值一直上升。005 的 E 从 +0.030529 变为 −0.007049，变化量误差 −0.037578，模型预测改善 37.14%，参考改善 32.90%。因此应分别核验末态和改善幅度。

按 F 预设容差，与起点相比方向一致 24/24。相邻检查点一致 23/24。唯一分歧是 006 在 10 到 20 步 P1 判持平、P3 仍改善约 0.44%。未出现模型持续改善而参考退化的实例。对 24 个非零步配对，参数距起点的二范数和绝对变化量误差相关系数为 0.432，与绝对预测误差为 −0.071。上述重复观测仅做描述。无触边或 OP 编码变化，无法估计这两者和误差的相关性。

优化流事前选择六个第 20 步。F、R 的五点事后最佳均是第 20 步，最差均是第 0 步。每个选择排名 1，绝对和相对后悔值均为 0，终点与已验证最佳的差均为 0。五点全部单调，尚不能检验模型识别中途最优或后期恶化的能力。全部中间步骤仅有 P1 预测。

### 分组与异常敏感性

{table(['组别','模式','独立起点','平均降幅','中位降幅','均值之比降幅','预测 MAE','变化量 MAE'],
     [[q.group if q.scope=='intact' else 'Full 敏感性',q.mode,q.anchors,f'{q.mean_pct:.2f}%',f'{q.median_pct:.2f}%',f'{q.pooled_pct:.2f}%',f'{q.mae:.6f}',f'{q.transfer_mae:.6f}'] for q in stats.itertuples() if q.iteration==20 and (q.scope=='intact' or q.group=='Full')])}

Regular 为 001–004，Difficult 为 005、006。Ordinary 为 001、002，Excellent 为 003、004。F 敏感性排除 002、005、006 后只余 3 个，困难组为空。R 排除 002、005 后余 4 个。组别相互重叠，不合并为额外样本。详见 [分组全表](summary_regular_difficult_full.csv)。

## 04　采样与带宽诊断

{table(['起点','F→R 时刻 (UI)','F→R 增益','F→R 偏置','R 末态 MSE','R 降幅','F→R 排名'],
   [[f'{q.slot:03}',f'{q.time:.3f} → {u.time:.3f}',f'{q.gain:.4f} → {u.gain:.4f}',f'{q.bias:.5f} → {u.bias:.5f}',f'{u.ac:.6f}',f'{u.pct:.2f}%',f'{int(q.rank_ac)} → {int(u.rank_ac)}'] for q in final.itertuples() for u in [rr.loc[q.slot]]])}

P3 五点的 R 采样位置在各自轨迹内都没有跳变。003 保持 1.25 UI，006 保持 1.75 UI。005 在全部 P3 检查点都从 F 的 1.625 UI 改到 R 的 1.50 UI。其终点单独重拟合增益与偏置仅从 0.415499 改为 0.414704，允许重选时刻后降至 0.286037。P1、P2 的 005 重校准时刻在第 1 和 5 步之间从 1.625 UI 切换至 1.50 UI，详见 [接收机设置](receiver_settings.csv)。

F 和 R 相邻改善方向没有反转，004 与 006 的首位互换在三个新测试种子上分别一致。两者的终点差仅约 0.000045（F）和 0.000071（R）。R 是同一电路上的诊断，未生成另一条优化轨迹。

第 1 步 003/004 在 P1 上为 0.012503 / 0.012542，在 P2 上为 0.013109 / 0.012009，在 P3 上为 0.013486 / 0.012606。统一频带处理已足以复现这次排序反转。全体 F 的 P1 与 P2 间 MAE 从 0.000897 降至 0.000648，P2 与 P3 从 0.007665 降至 0.002795。005 终点 P2 仍低估约 0.00842，仅调整带宽无法消除此差异。

## 05　眼图、ISI 与有限序列 BER

{table(['起点','最小眼高（符号）','最小眼宽（UI）','ISI 能量比','BER','终点误比特数'],
 [[f'{q.slot:03}',f'{q.base_eh:.3f} → {q.eh:.3f}',f'{q.base_ew:.3f} → {q.ew:.3f}',f'{q.base_isi:.5f} → {q.isi:.5f}',f'{q.base_ber:.6f} → {q.ber:.6f}',q.total_errors] for q in final.itertuples()])}

F 下每个种子取三眼最小值后求均值。最小眼高用相邻符号的 1% 与 99% 分位间隔，眼宽还要求在固定门限处留有余量。002 即使平均眼高转正，最小眼宽仍为零。005 仍有分位重叠。003 的 MSE 下降但采样容限收窄。ISI 为前后各 24 UI 的游标能量除以主抽头能量。每点共 98304 bit，零误码只适用于这段无外加噪声的测试序列。

![图 17　003 和 004 的眼图](figures/17.png)""")


    put(f"""## 06　功耗与工作点

{table(['起点','功耗 mW','变化','Vout 共模 V','上侧静态压差 mV','末态最小 Vds−Vdsat mV','M2/M3 原码','数值 OP'],
 [[f'{q.slot:03}',f'{q.base_power_mW:.4f} → {q.power_mW:.4f}',f'{q.power_pct:+.2f}%',f'{.9-q.base_upper_mV/1000:.4f} → {q.vout_cm_v:.4f}',f'{q.base_upper_mV:.2f} → {q.upper_mV:.2f}',f'{q.min_margin_mV:.2f}',q.region,'通过'] for q in final.itertuples()])}

VDD 为 0.9 V，VSS 为 0 V，下侧压差等于共模电压。功耗按电源流出电流乘 VDD 复算。24 个非零步检查点中，功耗相对起点增加超过 5%、10%、20% 的分别有 9、3、2 个。功耗变化与 MSE 降幅的描述性相关系数为 0.489。003、005 在改善同时降功耗。只以功耗和 F 判决 MSE 两项比较，第 20 步非支配点为 001、006，未加入摆幅约束。

### 各检查点的 VDD 功耗（mW）

{matrix('power_mW',5)}

30 个电路的双管数值核查均通过。最小 Vds−Vdsat 为 104.96 mV，来自 005 起点。M2、M3 工作区编码未变化，保留原码，不推断器件物理工作区。003 上侧压差略缩，004、006 仍低于 20 mV 关注线。005 增益上升时共模向 VDD 移动，但末态上侧仍有 368 mV。偏置距离不能代替动态摆幅、压缩或线性度测量。Worker 返回的电气可行性和放行状态均未评估。

### 28 GHz 和复频响

{table(['起点','P3 增益 dB','P3 群时延 ps','末态复数 NRMSE','幅度 RMSE dB','相位 RMSE °'],
 [[f'{q.slot:03}',f'{q.base_gain28_db:.2f} → {q.gain28_db:.2f}',f'{q.base_gd28_ps:.3f} → {q.gd28_ps:.3f}',f'{q.complex_nrmse:.5f}',f'{q.mag_rmse_db:.4f}',f'{q.phase_rmse_deg:.4f}'] for q in final.itertuples()])}

005 的 28 GHz 增益上升约 1.70 dB，群时延增加 1.19 ps。006 的增益上升约 0.72 dB，群时延增加 1.03 ps。二者的末态复频响相对误差都在 1.3% 左右。频响相近时，时间选择仍可能显著改变通信指标。

## 07　优化轨迹与物理参数

{table(['起点','有效更新','试探次数','回退次数','发生回退的轮数','最小方向余弦','累计路程','离起点距离'],
 [[f'{q.slot:03}',q.accepted,q.trials,q.backtracks,q.rounds_backtracked,f'{q.minimum_cosine:.3f}',f'{q.path_length:.4f}',f'{q.drift:.4f}'] for q in csv(v/'optimization_summary.csv').itertuples()])}

每条轨迹进行了 20 次更新和一次末态梯度诊断。共 226 个试探中，106 个因损失下降不足而回退，120 个被接受。没有整轮拒绝、停滞或物理参数重复，归一化参数未触边。余弦使用量化后实际位移与连续负梯度方向。006 的回退多且量化后方向偏离大，10 到 20 步相对起点仅多降低约 0.073 个百分点。

### 末态相对起点变化（%）

{table(['起点','单指 W','L','RL','RS','CS','偏置电流','电感'],
 [[f'{i:03}',*[f'{100*g.set_index("parameter").at[k,"relative"]:+.2f}' for k in ORDER]] for i,g in lowpower.groupby('slot')])}

001 的电感减少 32.82%，002 的 RS 减少 30.35%。005 的 CS 增加 22.63%，RL 减少 18.61%，偏置电流减少 20.54%。[七维汇总](boundary_analysis.csv)列出各参数初值、终值、累计绝对变化、上下界停留、梯度平方占比和量化误差。[逐点实参](checkpoint_parameters.csv)以 SI 为单位。

## 08　历史一致性与验收

|历史专用对照|覆盖|结果|
|---|---|---|
|第 0 步 BASE 和第 1 步 NEG|各 6 个起点|参数、归一化坐标、起点梯度及优化损失复现，方向余弦偏差至多 1.12×10⁻¹⁶|
|历史网表与本轮独立重跑|12 组|网表 SHA-256 相同，复数频响差和功耗相对差均为 0，OP 一致|
|历史种子 40411–40413|P1 和 P3 各 72 条 F/R|MSE、最小眼高、眼宽、ISI 和 BER 差值为 0|

上述历史流不参与新测试均值。详见 [历史回放](historical_replay.csv)。本机 ctle-spectre 2.1.0 经协议 2 调用同版本 Worker，Spectre 23.1.0.242.isr1，OCEAN IC618。提交、受理、启动、成功均 30，失败和未决均 0。Worker 收尾在线空闲，队列为 0，本实验上限已用尽。没有人工 Linux 步骤。

独立脚本用 30 组原始 AC 差分端口及 DC 核对身份、频率轴、复数响应、功耗和 MOS 读数，再用独立傅里叶折叠重建 P3 与 P2。180 条 P3 记录最大 MSE 差为 {checks.abs_diff.max():.3e}，180 条 P2 记录为 {checks.p2_abs_diff.max():.3e}。误比特数一致，30 组 × 2048 个 P3 波形点最大绝对差 {checks.waveform_max_diff.max():.3e}。[独立复算表](independent_recheck.csv)　·　[任务清单](spectre_job_manifest.csv)　·　[复算方法](README.md)

## 09　下一步建议

建议把 50 步作为有条件的小规模试验。001、002 的末段仍有收益，但先纳入功耗约束。005 优先核对采样适配和变化量误差。003、004、006 应优先判断收益平台、容限和线性度。下一阶段可预先定义额外验证点和停止规则，保留模型出现反转时的候选，验证是否能识别提前最优。现有证据不足以直接扩到 100 或 200 步。其他拓扑须先独立核对模型、参数范围、梯度与 AC 一致性。本轮没有扩展步数、拓扑或通信条件。

## 10　图表索引

点击图号打开原图。所有图均使用同一批电路，完整 UID 映射见 [起点](initial_candidates.csv) 和 [检查点](checkpoint_manifest.json)。""")
    from .figures import T
    put('\n'.join(f'- [图 {i:02}　{title}](figures/{i:02}.png)' for i,title in enumerate(T,1)))
    result='\n\n'.join(md)+'\n'
    (v/'final_report.md').write_text(result,encoding='utf8')
    return result,t


def webpage(v,doc,t):
    import markdown
    from .figures import T
    html=markdown.markdown(doc,extensions=['tables','toc'])
    html=html.replace('<table>','<div class="scroll"><table>').replace('</table>','</table></div>')
    options=''.join(f'<option value="{i:02}">{i:02}　{title}</option>' for i,title in enumerate(T,1))
    widgets="""<section id="inspect">
<h2>逐点查看</h2>
<div class="controls">
<label>起点 <select id="anchor"><option value="0">全部</option>"""+''.join(
        f'<option value="{i}">{i:03}　{k}</option>' for i,k in enumerate(B['anchors'],1))+"""</select></label>
<label>接收机 <select id="mode"><option value="F">F 固定</option><option value="R">R 重校准</option></select></label>
<label>步数 <select id="step"><option value="-1">全部</option><option>0</option><option>1</option><option>5</option><option>10</option><option selected>20</option></select></label>
</div><div class="scroll"><table><thead><tr><th>候选 / 收据</th><th>P1</th><th>P2</th><th>P3</th><th>P3 降幅</th><th>眼高</th><th>眼宽 UI</th><th>BER</th><th>功耗 mW</th><th>距 VDD mV</th><th>时刻 UI</th></tr></thead>
<tbody id="details"></tbody></table></div><small>只显示已验证检查点，点候选编号查看原收据。筛选只作用于本表。</small>
</section>
<section id="gallery"><h2>图表浏览</h2><div class="controls"><button id="prev" aria-label="上一图">←</button>
<select id="view" aria-label="图号">"""+options+"""</select><button id="next" aria-label="下一图">→</button><a id="large" href="figures/01.png">打开原图</a></div>
<img alt="科研图表" id="plot" src="figures/01.png"></section>"""
    html=html.replace('<p><img alt="图 1　模型轨迹与真实检查点" src="figures/01.png" /></p>',widgets)
    assert 'id="inspect"' in html
    nav=''.join(f'<a href="#{id}">{label}</a>' for id,label in re.findall('<h2 id="([^"]+)">([^<]+)</h2>',html))
    fields='candidate_uid slot iteration mode P1 P2 P3 pct eh ew ber power_mW upper_mV time'.split()
    js="""const dataset="""+t[fields].to_json(orient='records',double_precision=15)+""";
const el=id=>document.getElementById(id);
function refresh(){
 const mode=el('mode').value, a=Number(el('anchor').value), n=Number(el('step').value);
 const rows=dataset.filter(x=>x.mode===mode&&(!a||x.slot===a)&&(n<0||x.iteration===n));
 el('details').innerHTML=rows.map(x=>'<tr><td><a href="spectre_receipts/'+x.candidate_uid+'.json">'+x.candidate_uid+'</a></td>'+
 [x.P1.toFixed(6),x.P2.toFixed(6),x.P3.toFixed(6),x.pct.toFixed(2)+'%',x.eh.toFixed(3),x.ew.toFixed(3),x.ber.toFixed(6),x.power_mW.toFixed(4),x.upper_mV.toFixed(2),x.time.toFixed(3)].map(k=>'<td>'+k+'</td>').join('')+'</tr>').join('');
}
for(const s of ['mode','anchor','step'])el(s).onchange=refresh;
refresh();
function gallery(d){
 const x=el('view');x.selectedIndex=(x.selectedIndex+x.length+d)%x.length;
 el('plot').src=el('large').href='figures/'+x.value+'.png';el('plot').alt=x.selectedOptions[0].textContent;
}
el('view').onchange=()=>gallery(0);el('prev').onclick=()=>gallery(-1);el('next').onclick=()=>gallery(1);
"""
    page="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>E1-B-04B · 20 步优化与 Spectre AC 验证</title>
<style>
*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:#f2f6f8;color:#18334b;font:16px/1.85 "Microsoft YaHei",sans-serif}
main{max-width:1460px;display:grid;grid-template-columns:234px minmax(0,1fr);margin:auto}
nav{position:sticky;top:0;padding:36px 14px 20px;max-height:100vh;overflow:auto;font-size:14px}
nav a{display:block;margin-bottom:6px;color:#3b5774}a{color:#007368;text-decoration:none}a:hover{text-decoration:underline}
article{padding:3vw;background:#fff;min-width:0}h1{font-size:clamp(24px,3.1vw,40px);line-height:1.38;margin:0 0 18px}
h2{font-size:24px;border-top:2px solid #dbe5ec;padding-top:24px;margin-top:42px}h3{font-size:19px}
strong,nav b{color:#096960}img{width:100%;display:block;height:auto}section{padding-bottom:8px}
.controls{display:flex;align-items:center;gap:12px;flex-wrap:wrap;margin-bottom:14px}
select,button{font:inherit;color:#134462;padding:5px 10px;border:1px solid #c3d3dd;background:#f6fafb;border-radius:5px;cursor:pointer;max-width:100%}
button{font-weight:bold}.scroll{overflow-x:auto}table{font-size:14px;border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:9px;border-bottom:1px solid #dce6ed;white-space:nowrap}
td:first-child,th:first-child{text-align:left}
th{background:#164564;color:#fff}tr:nth-child(even){background:#f3f7fa}tr:hover{background:#ddf2ed}
small{color:#59707f}li{margin:5px auto}
@media(max-width:990px){main{display:block}nav{display:none}article{padding:5vw}}
@media print{main{display:block}nav,.controls,#inspect{display:none}article{padding:0}table{font-size:10px}th,td{padding:3px;white-space:normal}tr,img{break-inside:avoid}h2,h3{break-after:avoid}}
</style><body><main><nav><b>CTLE-IND　/　04B</b><br><br>"""+nav+"""<br><a href="README.md">独立复算说明</a><a href="FILES.csv">文件索引</a><a href="UPLOAD_GUIDE.md">GitHub 审查清单</a></nav><article>"""+html+"""</article></main><script>"""+js+'</script></body></html>'
    (v/'final_report.html').write_text(page,encoding='utf8')


def support(r,v):
    for name in ('validation.md','automation.md','review_readme.md'):
        shutil.copyfile(DOC/name,v/('README.md' if name=='review_readme.md' else name))
    versions=[]
    for k,h in read(v/'approved.json')['code'].items():
        path=r/'submitted_code'/Path(k).name
        check(path,h)
        versions.append(dict(kind='approved',path=k,size=path.stat().st_size,sha256=h))
    for path in [ROOT/'e1b04b.py',ROOT/'tests/test_e1b04b.py',CFG,*sorted(SRC.glob('*.py')),*sorted(DOC.glob('*.md'))]:
        versions.append(dict(kind='current',path=path.relative_to(ROOT).as_posix(),size=path.stat().st_size,sha256=sha(path)))
    save(versions,v/'source_manifest.csv')
    # Original plan arguments, local CLI invocations and dated ACCEPTED/result events.
    cmds=[]
    for q in read(r/'returns/verified.json'):
        c=q['result']['candidate_id']
        plan=read(r/'checkpoints/plans'/(c+'.json'))
        lines=[json.loads(line) for line in (r/q['log']).read_text('utf8').splitlines()]
        accepted=[e for e in lines if isinstance(e['data'],dict) and e['data'].get('action')=='accepted']
        assert len(accepted)==1 and accepted[0]['data']['job_id']==q['job_id']
        cmds.append(dict(candidate_uid=c,job_id=q['job_id'],plan_utc=plan['utc'],plan=plan['args'],
                         cli_utc=lines[0]['utc'],cli=lines[0]['data'],accepted=accepted[0],result_utc=lines[-2]['utc']))
    assert len(cmds)==30
    write(v/'client_commands.json',cmds)
    table=csv(v/'iteration_improvement.csv').query("mode=='F'")
    for key,field in [('spectre','ac'),('model_c','model')]:
        save(table.pivot(index=['slot','sample_id','anchor_uid'],columns='iteration',values=field).reset_index(),v/(key+'_mse_matrix.csv'))
    save(table.query('iteration==20'),v/'final_comparison.csv')


def index(v):
    from .recompute import TRACES
    binary={'spectre_ac_response.npz','prediction_frequency.npz','frequency.npy','frequency_raw.npy'}
    extra={'client_commands.json','commands.log','evidence.json','pytest.log'}
    def category(path):
        if path.name in TRACES:return 'local_trace'
        if path.name in binary:return 'retain_binary'
        if path.name in extra:return 'support'
        return 'review'
    files=[p for p in sorted(v.rglob('*')) if p.is_file()]
    core=', '.join(p.name for p in files if p.parent==v and category(p)=='review')
    guide=f"""# GitHub 后续审查清单

未执行暂存、提交或推送。以下均相对本复核目录，FILES.csv 的 category 列给出逐文件建议。保留原始字节和相对路径。本目录的 .gitattributes 避免 Git 自动转换文本换行。

## 必须随审查保留

- 两份无损文本频响 spectre_frequency.csv、model_c_frequency.csv 均含 30 × 1201 个频点，含 UID、任务 ID、迭代、双频轴、实部、虚部、幅度和相位。即使有二进制也保留 CSV。
- 30 份 spectre_receipts/*.json、20 张 figures/*.png、FILES.csv、checksums.sha256、UPLOAD_GUIDE.md 以及以下根级复核文件。

{core}

- 按本实验要求，以下四个小型二进制已专门保留在待审查材料中，标为 retain_binary。{', '.join(sorted(binary))}。仓库默认排除 NPZ，实际上传时按用户确认的例外范围筛选。只上传文本时，独立脚本支持缺少这四个文件。
- 源码在 E2E/e1b04b.py、E2E/src/e2e/e1b04b/、E2E/tests/test_e1b04b.py、E2E/configs/e1b04b/、E2E/docs/e1b04b/。若审查变更前的实际提交逻辑，可附本批 runs 下 submitted_code 的 bridge.py 与 test_e1b04b.py 快照。复用代码的版本以 inputs.json 为准。独立重算无需训练工程。
- 为使原始摘要可直接核对，建议一并上传下列小型辅助文件。若只取部分辅助文件，请另做上传子集字节与哈希清单，保留本地原清单。

## 建议上传的辅助记录

{', '.join(sorted(extra))}。命令含本机路径，发布前检查个人路径信息。受理事件与原始结果指纹可辅助审计。

## 按默认策略留在本地

- 完整本地复核目录包含用户要求的逐步明细，按默认策略保留在本地。{', '.join(sorted(TRACES))}。摘要见 optimization_summary.csv、boundary_analysis.csv、final_comparison.csv 和两份 MSE 矩阵。
- 不上传 PDK、许可证、PSF、Worker 队列、虚拟环境、缓存、模型权重、逐批训练数据、全部 runs、临时草稿和历史无关数据。不上传打包夹带这些内容的压缩文件。不得改写既往实验。
- 实际上传前按仓库 AGENTS 核验范围、已跟踪文件、暂存区和待推送提交。复核上传的副本可在该目录执行 python -B recompute.py。该命令不发起新仿真。
"""
    (v/'UPLOAD_GUIDE.md').write_text(guide,encoding='utf8')
    save([dict(path=p.relative_to(v).as_posix(),size=p.stat().st_size,sha256=sha(p),category=category(p))
         for p in sorted(v.rglob('*')) if p.is_file()],v/'FILES.csv')
    seal(v)
    verify(v)


def report(r):
    from .figures import figures
    dest=ROOT/'review/e1b04b'/r.name
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists() or (r/'review_receipt.json').exists():raise FileExistsError(dest)
    v=r/('publish_'+uuid.uuid4().hex[:8])
    v.mkdir()
    collect(r,v)
    support(r,v)
    figures(v)
    webpage(v,*narrative(r,v))
    (v/'.gitattributes').write_text('* -text\n',encoding='utf8')
    index(v)
    for href in re.findall(r'(?:src|href)="([^"]+)"',(v/'final_report.html').read_text('utf8').split('<script>')[0]):
        if not href.startswith('#'):assert (v/href).is_file(),href
    for j in snapshots(r):
        assert (v/'spectre_receipts'/(j['candidate_uid']+'.json')).is_file()
    assert len(list((v/'figures').glob('*.png')))==20
    assert len(list((v/'spectre_receipts').glob('*.json')))==30
    # Simulate a text-only checkout without touching any original files.
    text_copy=r/('text_check_'+uuid.uuid4().hex[:8])
    shutil.copytree(v,text_copy,ignore=shutil.ignore_patterns('*.npz','*.npy','optimization_attempts.csv',
        'optimization_trajectory.csv','gradient_history.csv','parameter_history.csv','trajectory_prediction_metrics.csv'))
    subprocess.run([sys.executable,'-B',str(text_copy/'recompute.py')],check=True)
    v.rename(dest)
    verify(dest)
    entries=[dict(path=p.relative_to(dest).as_posix(),size=p.stat().st_size,sha256=sha(p))
             for p in sorted(dest.rglob('*')) if p.is_file()]
    write(r/'review_receipt.json',dict(run_id=r.name,sealed=now(),csv_only_pass=True,files=entries))
    print('Review OK',dest,len(entries),sum(q['size'] for q in entries))

