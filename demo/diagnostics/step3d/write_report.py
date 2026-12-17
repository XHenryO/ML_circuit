"""Build the Chinese Step 3D / Stage 4C preparation report from local artifacts."""
from pathlib import Path
import argparse, json
import pandas as pd
ROOT=Path(__file__).resolve().parents[3]
R=ROOT/'demo/reports/step3d_stage4c_preparation'
SOURCE=ROOT/'demo/results/gnn/GNN-01/diagnostics/step3d/run_20261216T_step3d'
RUN=ROOT/'demo/results/gnn/GNN-01/diagnostics/step3d/run_20261216T_step3d_summary'
S3=ROOT/'demo/reports/step3c_learning_curve_analysis'
def main():
 env=json.loads((SOURCE/'environment.json').read_text());pre=json.loads((SOURCE/'preflight.json').read_text()) if (SOURCE/'preflight.json').exists() else {}
 status=json.loads((RUN/'status.json').read_text()) if (RUN/'status.json').exists() else {'status':'RUNNING'}
 report=['# Step 3D 训练预算诊断与 Stage 4C 准备建议','',
 '## 实验范围与状态','',
 '复用 `demo/train/baseline.py::execute`、现有 GNN、loader、固定 4k/topology subset、Scaler 与 `evaluation.metrics.evaluate_gnn`；正式模型代码、正式配置、split、权重和结果未修改。训练只做 Validation 选优与评价。',
 f"运行状态：**{status['status']}**。本轮计划 6 次训练（3 个配对 seed），已汇总 {status.get('runs',0)} 次。",
 f"设备环境：Python {env['python'].split()[0]}，NumPy {env['numpy']}，PyTorch {env['torch']}，CUDA runtime {env['cuda_runtime']}，PyG {env['pyg']}，device={env['device']}；GPU={', '.join(env['devices'])}。",
 f"静态预检：{pre.get('status','待运行')}；训练 n={pre.get('train_count','—')}、固定 val n={pre.get('val_count','—')}，每拓扑训练数 {pre.get('topology_counts',{})}，Scaler n_samples_seen_={sorted(set(pre.get('scaler_fit_count',[])))}。同 subset seed=42，配对 Training Seed=42/43/44。",
 '', '## 配置与可恢复性','',
 'Baseline 逐项继承 `demo/configs/gnn_01.yaml`：hidden=256、4 层、Adam 1e-3、batch=256、weight decay=0、scheduler patience=3、early stopping=7、最大 1000 epoch。Step 3C 的 15 次 GNN 在 38–128 epoch 早停，最佳点均在结束前 7 轮，且学习率多次下降。Extended 保持其余内容，只将 scheduler patience=6（原值 2 倍）、early stopping=28（原值 4 倍）、最大 2000 epoch（2 倍），给多次降学习率留下恢复窗口。每 epoch 保存 `last.pt`、`training_history.csv`，验证改善时保存 `best.pt`；异常逐项写入 failures.jsonl。',
 '逐次配置、身份、UID、Scaler、runtime、历史、checkpoint 均在每个新 run 子目录；配对 config 和 UID 清单位于诊断父目录。复用加载器会将完整数据 bundle（含 Test 的原始数组及 UID 元数据）载入内存；没有生成 Development Test 预测或指标，Test 未参与训练、选模或指标汇总。',
 '训练使用生产入口的 Python、NumPy、PyTorch 种子设置。CUDA/PyG 的并行运算未强制确定性算法；同 seed 仍可能有数值差异。六次训练环境记录在每个 run 的 runtime.json，固定子集只反映训练随机性。',
 '因前台 GPU 负载及内存压力，seed 43、44 扩展组分别在已保存的第 62、85 轮后中断，随后通过 `resume_budget.py` 串行恢复。恢复保留优化器、scheduler、早停计数和随机状态；中断时尚未保存的轮次不计入更新。原目录保留中断标记，新目录保存恢复来源。',
 '本对照同时调整 scheduler 与 early stopping，因此差值表示整套预算设置的效果，不能单独归因于更新次数或某一个 patience。',
 '生产早停以验证 loss 严格小于历史 best 为改善，没有最小改善阈值。低学习率阶段很小的下降也会重置 28 轮窗口，实际更新成本应与 dB 收益一起判断。后续可预注册 min_delta 或更新数上限做独立对照。',
 'Step 3C 的 GNN 学习曲线还存在环境差异：seed 42 为 CPU PyTorch 2.11.0 / NumPy 2.4.6，seed 43/44 为 CPU PyTorch 2.11.0+cu128 / NumPy 2.5.4。Step 3D 的配对均在相同 CUDA 环境中运行。',
 '', '## 训练结果','']
 def markdown(d):
  d=d.copy()
  for c in d.select_dtypes(include='number').columns:
   if d[c].dtype.kind == 'f':d[c]=d[c].map(lambda x:f'{x:.3g}' if 0 < abs(x) < 0.0001 else f'{x:.4f}')
  cols=d.columns.tolist();return '\n'.join(['| '+' | '.join(map(str,cols))+' |','| '+' | '.join(['---']*len(cols))+' |']+['| '+' | '.join(map(str,row))+' |' for row in d.itertuples(index=False,name=None)])
 if (RUN/'runs.csv').exists():
  rr=pd.read_csv(RUN/'runs.csv');m=pd.read_csv(RUN/'metrics.csv');diff=pd.read_csv(RUN/'paired_differences.csv')
  report += ['逐次训练与最佳/末轮验证损失：','',markdown(rr[['seed','variant','best_epoch','completed_epochs','optimizer_updates','best_val_loss','last_val_loss','last_lr']]),'']
  first=rr.pivot(index='seed',columns='variant',values='first_val_loss').reset_index()
  report += ['同 seed 两组的第 1 轮验证损失（scheduler 尚未调整）：','',markdown(first),'', '首轮已出现差异，说明固定 seed 未保证两臂逐位一致；可能涉及 GPU 并行数值行为或其他非确定性，原因未单独验证。配对差含此不确定性，不能全部归因于预算。','']
  targets=[('ALL','all'),('ALL','10-40GHz'),('SD-CTLE','all'),('SD-CTLE','10-40GHz'),('CTLE-IND','all'),('CTLE-IND','10-40GHz'),('CTLE-RC','all'),('CTLE-RC','10-40GHz'),('CTLE-Path','all'),('CTLE-Path','path_100k-100m'),('CTLE-Path','5-60GHz'),('CTLE-Path','10-40GHz')]
  rows=[]
  for topo,band in targets:
   v=m[(m.topology==topo)&(m.band==band)];d=diff[(diff.topology==topo)&(diff.band==band)].rmse_db_extended_minus_baseline
   rows.append(dict(拓扑=topo,频段=band,Baseline均值=v[v.variant=='baseline'].rmse_db.mean(),Extended均值=v[v.variant=='extended'].rmse_db.mean(),配对差均值=d.mean(),配对差标准差=d.std()))
  report += ['各 seed 的 RMSE 均值与配对差（dB；差值为 Extended−Baseline，标准差为样本标准差）：','',markdown(pd.DataFrame(rows)),'']
  full=m[m.band.eq('all')].groupby(['topology','variant'])[['rmse_db','mae_db','p95_sample_rmse_db']].mean().reset_index()
  report += ['全频段各拓扑 Validation 指标（3 个 seed 的指标均值，dB；P95 为样本 RMSE 的分位数）：','',markdown(full),'']
  selected=diff[((diff.topology=='ALL')&diff.band.isin(['all','10-40GHz']))|((diff.topology=='CTLE-Path')&diff.band.isin(['all','path_100k-100m','5-60GHz','10-40GHz']))]
  report += ['关键频段逐 seed 差值：','',markdown(selected),'']
  for topo,band in [('ALL','all'),('ALL','10-40GHz'),('CTLE-Path','path_100k-100m'),('CTLE-Path','10-40GHz')]:
   d=diff[(diff.topology==topo)&(diff.band==band)].rmse_db_extended_minus_baseline
   report.append(f'{topo} {band}：{int((d<0).sum())}/3 个 seed 的 RMSE 下降，平均差 {d.mean():+.4f} dB，标准差 {d.std():.4f} dB。')
  updates=rr.pivot(index='seed',columns='variant',values='optimizer_updates')
  overall=diff[(diff.topology=='ALL')&(diff.band=='all')].rmse_db_extended_minus_baseline
  path_low=diff[(diff.topology=='CTLE-Path')&(diff.band=='path_100k-100m')].rmse_db_extended_minus_baseline
  report += ['', f'判断：全带平均 RMSE {"下降" if overall.mean()<0 else "上升"} {abs(overall.mean()):.4f} dB；Path 低频平均 {"下降" if path_low.mean()<0 else "上升"} {abs(path_low.mean()):.4f} dB。扩展组平均完成 {updates.extended.mean():.0f} 次更新，基线 {updates.baseline.mean():.0f} 次。结合逐 seed 差异与首轮差异判断收益；本实验无法单独识别训练轮次和 scheduler 设置的贡献。']
  for topo,band in [('ALL','all'),('CTLE-Path','all'),('CTLE-Path','path_100k-100m')]:
   tail=diff[(diff.topology==topo)&(diff.band==band)].p95_sample_rmse_db_extended_minus_baseline
   report.append(f'{topo} {band} 样本 RMSE P95：平均差 {tail.mean():+.4f} dB，{int((tail>0).sum())}/3 个 seed 上升。')
  report += ['', '完整 RMSE、MAE、样本 RMSE 的 P95 及各拓扑/频段逐次结果见汇总目录的 metrics.csv；配对差与均值/标准差见 paired_differences.csv、paired_summary.csv。仅 3 个配对 seed、固定数据子集，不能据此推断跨数据划分的收益或统计显著性。']
 else:report.append('训练完成后由汇总 CSV 写入结果表。')
 report += ['', '## Path 低频专项', '', 'Path 的 100 kHz–100 MHz、5–60 GHz 和 10–40 GHz 使用保存的验证响应矩阵重新按频率 mask 计算；所有误差以 dB 计。配对差按 seed 计算。无开发测试集结果。']
 report += ['', '## Stage 4C 方案建议（未批准、未执行）','',
 '总量建议维持每拓扑新增 5,000、四拓扑 20,000，最终各 10,000。学习曲线显示 GNN 500→4000 有持续收益，尤其核心 10–40 GHz；末区间全体 RMSE 仍改善约 0.045 dB、核心改善约 0.094 dB。原学习曲线更新次数不同，Step 3D 只在固定 4k 子集比较预算，不能完全分离原曲线的数据效应。总量计划作为研究目标仍合理，但当前结果不支持把更多样本自动倾斜至 Path 高频。',
 'Step 2 历史联合分析的决策状态仍为 `pending_research_review`：临时组别统计并未成为批准配额。本报告不能把任何组比例写成正式决策。现有 Stage 4A+B OP pass 为 14,713/20,000；各 sampling group 的 pass、coverage/target hit 和 cross-topology novelty 的分母与用途不同，应联合研判。',
 '目标命中按原联合分析定义：内点峰值，main 为 5≤峰频<60 GHz、3≤peaking<10 dB，core 为 10≤峰频<40 GHz、同一 peaking 窗。组内参数覆盖、收敛和跨拓扑匹配见原目录 `Inverse-main/dataset/analysis/stage4ab/joint_analysis/` 的 `parameter_coverage_by_group.csv`、`coverage_convergence_by_group.csv`、`cross_topology_matching.csv`；本报告旁的 `stage4c_group_evidence.csv` 摘录组别 OP、目标命中、同拓扑 A 及跨拓扑 OP 子集的幅度新颖率。新颖性为相对参考集超过原分析阈值（幅度 RMSE 1 dB）的比例，不能等同于预测误差。',
 '联合分析独立的 500 样本参考集上，随机覆盖的全带 1 dB 邻近命中率在 4,000→4,500 时：SD 99.56→99.60%、IND 98.30→98.40%、RC 99.96→100%、Path 96.41→96.60%。这些为原生网格最近邻覆盖，表明该阈值下边际收益已小；不能替代模型误差、目标窗或稀有 OP 区的评估。',
 '', '| 拓扑 | Step 3C 模型问题与目标联系 | 已有采样证据 | 建议方向 / 未证假设 |',
 '|---|---|---|---|',
 '| SD-CTLE | MLP Recall 64.9%，主要与 RC 混淆；GNN 4k 全带 RMSE 0.415 dB、10–40 GHz 0.363 dB | `global_lhs` 在 Stage 4B 样本量大、OP pass 约 67.5%，但目标核心命中约 7.3%；`high_frequency_tradeoff` 核心命中高约 88.4%，而跨拓扑新增幅度响应价值低 | 保留全局覆盖，针对 OP-pass 且符合目标峰值/peaking 的边缘区；查证 SD/RC 相似响应对应的逆向候选是否满足完整电路要求 |',
 '| CTLE-IND | GNN 全带 0.416 dB、核心 0.574 dB；最近区间改善最大约 0.077 dB | `high_frequency_transition` 样本约 400、OP pass 67%；核心命中约 73.5%。`high_peaking` 仅约 80、OP pass 67.5%，目标命中极低 | 保留 transition/midband 目标相关区；高 peaking 组先按 5–60 GHz 目标与应用门槛过滤 |',
 '| CTLE-RC | GNN 全带 0.354 dB、核心 0.495 dB；仍有 SD↔RC 分类混淆 | `moderate_peaking` 样本约 700、OP pass 91.6%，核心命中约 22%；`high_frequency` OP pass 67%、核心命中 51%。两者跨拓扑独特性有限 | 全局覆盖与 RC 独特的 OP-pass 区并行，分层检查低/高 CLF、RLF 小组；小组验证数少，不按点估计大幅配额 |',
 '| CTLE-Path | 全带 1.349 dB，10–40 GHz 0.577 dB；误差以低频及尾部为主 | `high_frequency_A` OP pass 100%、核心命中 17.5%、跨拓扑 OP 子集幅度新颖约 67.8%；`global_lhs` OP pass 67.4%、核心命中 6.6%。这些是组别覆盖统计，不是模型误差因果 | 不因全带 RMSE 大就盲目加高频；审查低频 response/目标可行边界和高 peaking OP-pass 区，并保留高频 A 的频响多样性价值；极低增益/路径抵消机制尚待验证 |',
 '', '最终配额前由研究负责人确认：每拓扑目标频率与 peaking 可行窗、绝对 gain/OP 判据、组边界版本、组候选总量及预期有效率、跨拓扑 novelty 阈值、模型导向采样与盲测隔离方式。',
 '', '## 最终盲测冻结规则','',
 '建议冻结规则（待批准）：在生成或模型导向采样前，每拓扑从拟新增的 5,000 个中预留 500 个盲测候选。研究负责人先冻结组配额与候选生成器版本；按组比例分配 500 个，余数按最大余数法、同分按组名排序。用独立 seed 20261216 为每组生成有固定 candidate_id 的参数候选，按 SHA256(`stage4c-blind-v1|seed|topology|group|candidate_id`) 升序取前述数量。先与已有参数和重复组去重并锁定候选、UID 映射和哈希，再生成盲测批次；失败时只按同一预排顺序补位，记录原因、失败数及 OP 通过率。开发候选也须排除锁定的盲测参数和重复组。盲测 UID/响应不得进入训练、Scaler、validation、early stopping 或主动采样 acquisition。此方案下最终每拓扑 10,000 为含盲测的总量；如要求 10,000 全用于开发，需另批盲测预算。',
 '冻结物理评价频段（全带、100 kHz–100 MHz、5–60 GHz、10–40 GHz）、误差度量（RMSE/MAE/样本 RMSE P95、频响与电路指标）、拓扑/采样组/OP 子组。OP 以 Stage 4B 各拓扑脚本的 numeric_op_pass 规则为准，冻结脚本哈希、各项检查与容差；unknown region 仅按原数值规则处理，不等于器件可靠性认证。模型、阈值和采样配额先用开发数据确定。盲测只在一切冻结后运行一次；不得依据其结果回调采样比例或模型。现有 Development Test 已参与 Step 3A/B/C 及历史研究，不能当作未触碰终测。',
 '具体 OP 数值规则：run_status=completed，parameter_valid、dc_success、op_data_pass、saturation_pass、voltage_pass、bias_pass、node_pass、symmetry_pass、power_pass、body_junction_pass 全为 pass，region_pass 为 pass 或 unknown，failure_reason 不含 MODEL_RANGE。冻结四个 `Inverse-main/script/*stage4b.py` 的规则与容差版本，并单列 region=unknown。',
 '', '## Path 单拓扑模型','',
 '本次未执行。现有 `curve_inputs` 按四拓扑取样；可以在独立适配层筛选 Path 的 train/val 图与 UID，按 Path 训练集拟合新 Scaler，再复用 `fit`、GNN 和 `run_epoch`。需核对图映射、Scaler 及同 seed 的预算，故建议作为后续独立探索。该比较改变训练任务组成，不能直接断言联合训练导致负迁移。',
 '', '## 命令与文件边界','',
 '训练命令（省略日志重定向）：`demo/.venv/Scripts/python.exe -u -X utf8 demo/diagnostics/step3d/paired_budget.py --run-id run_20261216T_step3d`；另外两次加 `--seeds 43 --run-id run_20261216T_step3d_seed43` 和 `--seeds 44 --run-id run_20261216T_step3d_seed44`。原驱动在 seed 42 两次结果保存后停止，避免重复运行；其已创建但未保存完整 epoch 的 seed 43 基线目录标为 `ABORTED_DUPLICATE`，不计入六次结果。恢复命令含 `--checkpoint <原 run>/last.pt --run-id resume_20261216_seed{44,43}_extended --append-record-to-source`，实际输出见 `resume_seed44.log`、`resume_seed43.log`。汇总命令见 `summary_command.txt`。没有运行 Development Test 评价、Spectre、电路仿真或 Stage 4C。',
 '新增代码：`demo/diagnostics/step3d/paired_budget.py`、`paired_gnn_budget.yaml`、`summarize_pairs.py`、`write_report.py`、`resume_budget.py`、`last_validation.py`。运行结果：`demo/results/gnn/GNN-01/diagnostics/step3d/` 下本轮三个 run 目录、`run_20261216T_step3d_summary/` 及末轮验证目录。报告及日志：`demo/reports/step3d_stage4c_preparation/`。',
 '若训练中断，可用 `demo/.venv/Scripts/python.exe -X utf8 demo/diagnostics/step3d/resume_budget.py --checkpoint <诊断运行目录>/last.pt` 恢复至新的目录；要求原 best.pt 和 UID 清单存在。恢复后需将该目录纳入汇总并核对配对记录。',
 '', '## 未完成和下一步','',
 '']
 report.append(f"训练状态：{status['status']}，已汇总 {status.get('runs',0)}/6。逐次 checkpoint/history 保留在各 run。原始驱动启动时的 UID 摘要及 Path 分段字段有误，脚本已修正；最终汇总从实际 UID 和验证矩阵重算，未使用这些字段。")
 report.append('人工确认事项：Stage 2/4A+B 实际分析与采样组配额；Stage 4C 各拓扑内部分配目标；盲测候选规模与仿真批次；预算诊断是否足以冻结 GNN patience。Stage 4C 总量建议不变，最终整数配额仍待研究审查。')
 last_dir=RUN.parent/'run_20261216T_step3d_last_validation_v2'
 if (last_dir/'metrics.csv').exists():
  lm=pd.read_csv(last_dir/'metrics.csv')
  last=lm[((lm.topology=='ALL')&lm.band.isin(['all','10-40GHz']))|((lm.topology=='CTLE-Path')&lm.band.isin(['all','path_100k-100m','5-60GHz','10-40GHz']))]
  ix=report.index('## Path 单拓扑模型')
  report[ix:ix]=['## 末轮 Validation 补充','',
   '使用 CUDA 对六个 `last.pt` 仅做 Validation 推理；选模仍使用 best checkpoint。首轮补充因误用 PyTorch DataLoader 而失败，改用现有 PyG DataLoader 后完成。完整逐次结果见 `run_20261216T_step3d_last_validation_v2/metrics.csv`。',
   '',markdown(last[['seed','variant','epoch','topology','band','rmse_db','mae_db','p95_sample_rmse_db']]),'']
 evidence=pd.read_csv(ROOT/'Inverse-main/dataset/analysis/stage4ab/joint_analysis/sampling_group_evaluation.csv')
 selected_groups={('SD-CTLE','global_lhs'),('SD-CTLE','high_frequency_tradeoff'),('SD-CTLE','high_peaking'),
  ('CTLE-IND','global_lhs'),('CTLE-IND','high_frequency_transition'),('CTLE-IND','midband_gain_tradeoff'),
  ('CTLE-RC','global_lhs'),('CTLE-RC','moderate_peaking'),('CTLE-RC','dual_objective'),
  ('CTLE-Path','global_lhs'),('CTLE-Path','high_frequency_A'),('CTLE-Path','moderate_peaking')}
 subset=evidence[[ (t,g) in selected_groups for t,g in zip(evidence.topology,evidence.sampling_group) ]]
 coverage=pd.DataFrame([dict(拓扑=r.topology,组=r.sampling_group,n=r.n,OP通过率=f'{r.op_pass_rate:.1%}',
  核心命中=f'{r.core_hit_rate:.1%}',参数新颖率=f'{r.parameter_novel_gt_0_1:.1%}',跨拓扑幅度新颖率=f'{r.novel_rate_other_AB_mag_op:.1%}')
  for r in subset.itertuples(index=False)])
 i=report.index('## 最终盲测冻结规则')
 report[i:i]=['## 采样证据摘录','',markdown(coverage),'',
  '参数新颖率为同拓扑 Stage 4B 组相对 4A 的归一化参数最近邻距离 >0.1 的比例；跨拓扑幅度新颖率为 OP 子集相对其他拓扑 A+B 的全带幅度最近邻距离 >1 dB 的比例。两者分母不同。完整组别见旁边的 CSV；覆盖收敛曲线另见原分析。','']
 evidence[['topology','sampling_group','n','op_pass_rate','main_hit_rate','core_hit_rate','novel_rate_same_A_mag','novel_rate_same_B_LOO_mag','novel_rate_other_AB_mag_op','novel_rate_other_AB_joint_op','parameter_novel_gt_0_1']].to_csv(R/'stage4c_group_evidence.csv',index=False)
 (R/'report.md').write_text('\n'.join(report)+'\n',encoding='utf8')
 print(R/'report.md')
if __name__=='__main__':
 ap=argparse.ArgumentParser(description=__doc__)
 ap.add_argument('--source', type=Path, default=SOURCE, help='Step 3D run parent containing environment.json')
 ap.add_argument('--summary', type=Path, default=RUN, help='paired summary directory')
 ap.add_argument('--report-dir', type=Path, default=R, help='diagnostic report directory')
 args=ap.parse_args()
 SOURCE, RUN, R = args.source.resolve(), args.summary.resolve(), args.report_dir.resolve()
 R.mkdir(parents=True, exist_ok=True)
 main()
