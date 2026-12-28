from .study import *
def report(out,info,df):
    x=df[df.series=='pooled']
    cross=[]
    for fc,d in df[(df.numeric_op_pass)&(df.series=='42')].groupby('fc'):
        z=d.pivot(index='uid',columns='s',values='P1_cal_mse')
        y=d[d.s==64].set_index('uid').loc[z.index,'P3_own_mse']
        for s in [8,16,32,64]:
            for k in [1,5,10,20]:
                cross.append(dict(fc=fc,s=s,k=k,pred_rank=y.rank().loc[z[s].idxmin()],ref_rank=z[s].rank().loc[y.idxmin()],
                            **select_stat(z[s].values,y.values,k)))
    save(cross,out,'coarse_to_fine')
    # All split-dependent columns remain in the underlying seed tables.
    keep=['uid','sample_id','topology','fc','s','series','difficulty','numeric_op_pass']+ERRORS+['13_nrmse','12_nrmse','23_nrmse',
        '13_diag_nrmse','13_diag_shift_ui','13_own_sample','13_shared_sample','13_fixed_sample','13_own_disagree',
        'fixed_mse','shared_mse','shared_eh','raw_eh','weighted','high','link','core','low','slow_ui','lf_gd_ps','dc_gain']
    keep+=[f'{p}_{r}_{k}' for p in ['P1','P2','P3'] for r in ['own','cal'] for k in OBJECTIVES]
    keep+=['sym_'+k for k in OBJECTIVES]
    save(df[keep],out,'per_design_metrics')
    text=f"""# E1-B-02B　V1 对已有 Spectre AC 线性参考的预测能力

**结论**　SD 与 RC 可先用于候选搜索方法研究。IND 低至中带宽的 MSE 排名很好，但高频相位误差使 40 GHz 的前列次序不稳。Path 需要独立检查 OP、低频抵消与长时间记忆。四者都值得保留候选集，不能只报单一胜者。

运行 {info['id']}，关联 {info['A']}，基准 {info['benchmark_id']}。仅 56 GBd 电气等效、无附加载荷、归一化 PAM4、无注入噪声。P3 由既有 Spectre 小信号 AC 得到，没有运行瞬态或芯片测量。测试集含 2000 个 UID，四拓扑各 500，OP Pass 共 1472。保留全部 528 个 OP Fail。8 SPS 三种子 18000 组，种子 42 另做 16/32/64 各 6000 组，三路径共 108000 条链路评价。128 SPS 另列诊断 252 组，未混入主统计。

![路径](figures/paths.png)

## 1　独立参考与边界

- P1 按归一化联合状态精确离散，解周期初值，先读后更新。种子 42 生成 64 SPS，抽取同相位子网格，其余 8 SPS。P2 用模型在 1201 个原始频点的响应，P3 用数据库的有符号复数。均未矫正增益、相位和延迟。
- 两段独立序列从原 E1-A-01 流开头生成，保留原有效符号和两侧 80 UI 后续接 IID，周期 N 分别为 5120、18432 UI。取 [80,4176)、[80,16464)。周期假设精确定义历史，有限周期下的结果不能自动外推到任意长随机过程。
- P2 与 P3 在 f=k·Rs/N 上对实虚部分别三次样条。DC 取最低频实部，80–100 GHz 余弦衰减至零。符号 DFT 为 X，正频 Fourier 系数为 X[k mod N]·sinc(k/N)·exp(−jπk/N)·Hch·Hctle·窗/N。sinc(x)=sin(πx)/(πx)。用实逆变换恢复负频及幅度，时零在符号左边沿。高频未知部分不作真实电路推断。带限使脉冲有前振铃，记录后半周期能量只作诊断，慢尾也可贡献。
- 129 个分层设计与信道组合中，直接求和最大绝对差 5.0×10⁻¹³，周期 M3 逐点对照 2.24×10⁻¹⁵，快速接收与旧实现最大差 2.14×10⁻¹⁴。P2 已知解析模型的线性、三次插值最坏相对差约 6.19×10⁻⁴ 和 5.57×10⁻⁷。P3 隔点留出三次样条误差至 1.40×10⁻⁵。P1 对带限 P2 最坏波形差 2.57%，变更为 90–100 GHz 过渡后 P3 最坏波形变动 1.17%，眼高 0.06365、眼宽 0.125 UI。强置 DC 为零的压力测试可使波形变化 1.27%。
- 100 GHz 足够定义共同带限的比较实验，无法独立确认 40 GHz 信道的精确绝对性能。建议先对前列和敏感样本补宽带扫频并核对 DC。224 GHz 属于 8 SPS 数值奈奎斯特，不决定扫频截止。无需全量 Vector Fitting。需要因果时域外推时可对困难样本引入独立稳定有理拟合，保留留出频点、阶数和延迟敏感性，不能补出未经观测的带外真值。

[插值、DC、带宽和参考验证](reference_validation.csv) · [运行条件](benchmark_manifest.json)

## 2　先检查数据

36,000 行逐条件记录无数值 NaN/Inf，无失效游标。8 SPS 的 18,000 组中 P3 有 14,255 组至少一眼闭合，3119 组未观察到比特错误。P1 与 P3 的独立接收时间相差超过 0.25 UI 的有 10 组。所有异常保留。每次测试 32768 bit。零计数无法证明真实 BER 为零或达到目标低误码率，码间相关会影响简单二项推断。

R1 取中点、增益 1、偏置 0。R2 从 P3 校准冻结时刻、增益和偏置。R3 各路径分别校准。均在 0–9 UI 最大化协方差平方除以方差，等价于最小仿射 MSE，阈值 −2/0/2，测试标签只用于评价。每眼取相邻两级 1% 下界与 99% 上界之差，按符号极性处理，保留负值。宽度按过门限前连续格数计，左右裕量插值。ISI 为主游标归一化前后 24 UI 能量，另保存 24 以外累计至 48、256、4096 的附加能量。P3 按周期脉冲取双侧。不能用归一化后的眼高推断实际电压。

## 3　全量测试误差

三种子先按 UID、信道取平均，再等权平均。波形为原始输出 NRMSE，以比较对的后者为分母。其余为 R3 指标逐种子绝对差的平均，EW 单位 UI，BER 差为概率。P1/P2 与 P2/P3 含相关项，不能相减求贡献。

|拓扑|P1/P2|P2/P3|P1/P3|P95|EH|EW|ISI|判决 MSE|BER|
|---|---|---|---|---|---|---|---|---|---|
"""
    for t,g in x.groupby('topology'):
        text+=f"|{t}|{g['12_nrmse'].mean():.3%}|{g['23_nrmse'].mean():.3%}|{g.wave.mean():.3%}|{g.wave.quantile(.95):.3%}|"+'|'.join(f'{g[k].mean():.6f}' for k in OBJECTIVES[1:4]+['mse','ber'])+'|\n'
    text+="""
P3/P1 同时开眼 3711，均闭眼 14206，参考开而预测闭 34，参考闭而预测开 49。通道 10/20/40 GHz 的整体波形差依次约 1.14%、1.52%、2.02%。OP Pass/Fail 为 1.45%/1.88%，历史 Regular/Difficult 为 1.52%/1.90%。通道分组仅继承旧 10 GHz 困难、20/40 GHz 常规这一维，旧理想 EQ_H 标签不套在物理拓扑上。40 GHz 的采样敏感性仍须单独判断。

![预测](figures/scatter.png)
![误差](figures/errors.png)

## 4　IND 相位与 Path 低频专项

IND 开发集 488/500 的 27.861 GHz 相位预测偏高。按 y−r≈−τr′ 投影，各设计平均 τ 约 −0.01457 UI，即 −0.260 ps。诊断残差从 2.402% 到 0.929%，只解释一阶时移分量，未用于正式输出。8 SPS 下固定、共享、独立的判决 MSE 绝对差均值为 0.05088、0.01355、0.01287。共享到独立只降低约 5%，采样 NRMSE 反而从 2.31% 增至 3.33%。同一 seed 42 下，64 SPS 的共享和独立误差为 2.37% 与 1.04%，正常校准可降低约 56%。相同条件下 MSE 差从 0.00991 降到 0.00820。增益、偏置、时间共同变化，不能把全部收益解释为相位。

IND_4B_001423 幅频 RMSE 仅 0.0518 dB，20 GHz 眼高误差却达 0.471。三例 Path 历史设计的三信道平均波形误差分别为 MP_4A_000653 1.235%、MP_4B_003834 2.268%、MP_4B_001097 24.584%。第一例全频群时延误差约 6527 ps，低频抵消未导致同量级的 IID 性能损失。第三例压降 0.841、OP Fail、历史 Difficult，在 10 GHz 贡献该组 58.98% 的波形误差平方，保留时均值 0.8467%，仅做留一诊断后为 0.7972%。高压降与模型适用性相关，未通过器件仿真确认原因。

周期交替 ±3 游程由 16 增至 8192 UI，20 GHz 下 MP_4B_001097 的 NRMSE 从 26.19% 到 45.33%。MP_4A_000653 的长游程端点回到接近零，基线明显漂移但两链路较一致。低频记忆、模型偏差、截断误差需分别处理。尽量限制在 OP Pass 及已覆盖参数域，对近抵消与高压降设计追加基线及游程检查，不凭这三例制定物理禁止区。

![长游程](figures/path.png)

## 5　实际电路排名

主表使用 OP Pass，按完整 UID，P1 仅用 Calibration 选型，P3 由独立 Test 评定。候选集合仅代表当前数据库覆盖，未施加额外功耗约束。MSE 越小越优，Regret 为候选在 P3 上相对参考最低值的损失。Top-K 复核收益使用集合内的 P3 最优值，是复核上界，实际部署仍需新的独立数据确认。

|信道 GHz|范围|Spearman|预测冠军在 P3 排名|Top-10 召回|Top-1 Regret|Top-10 Regret|
|---|---|---|---|---|---|---|
"""
    def get(k):return pd.read_csv(out/(k+'.csv'),dtype={'series':str})
    w=get('ranking_metrics').merge(get('topk_regret').query("K=='10'"))
    for r in w.query("rule=='cal' and pool=='Pass' and series=='pooled' and metric=='mse'").itertuples():
        text+=f'|{r.fc}|{r.topology}|{r.spearman:.6f}|{r.pred_best_rank:.1f}|{r.recall:.1%}|{r.top1_regret:.6g}|{r.regret:.6g}|\n'
    text+="""
40 GHz 联合池出现高相关、低前列召回。8 SPS 预测首位 IND_4B_001662 在参考中第 10，参考首位 IND_4A_000383 在预测中第 12。前 20 经同档 P3 复核可找回冠军。20 GHz 的 8 SPS 冠军 IND_4B_001346 在加密后改变。种子 42 以 64 SPS 的 P3 为统一目标，8 SPS 首选在 10/20/40 GHz 实际排 1/3/20；8 SPS 前十均含 64 SPS 冠军。32/64 SPS 同档均选到 SD_4A_000354 作为 40 GHz 冠军。

补充诊断仅按各档 **P1 校准** 前 20 并集冻结 10/20/40 GHz 的 20/24/40 个入围名额，三种子 128 SPS 复算。两种频带设置均与模型在入围池内选中 IND_4A_000467、IND_4B_001841、SD_4A_000354。最后一项 80 与 90 GHz 起始过渡的参考 MSE 为 0.00010394 与 0.00005196，模型校准 MSE 约 0.00000231。胜者稳定不代表绝对值可靠。这不是全池 128 SPS 排名。

![排名](figures/rank.png)

[逐指标相关与名次](ranking_metrics.csv) · [Top-K 与 Regret](topk_regret.csv) · [入选 UID](best_candidates.csv) · [跨网格](coarse_to_fine.csv) · [128 SPS 复核](sensitivity128.csv)

own 表示同一 Test 描述性排序，cal 表示独立选择。EH/EW 取最大，其余取最小。边界并列采用分数名额和平均秩，Top-1 是并列集合独立等概率选择时的命中期望。Top-K 后的 Regret 按并列组无放回抽取最小损失的期望计算，optimistic 为纳入所有边界并列后的结果。best_candidates 中同分只展示字典序首个 UID。常数序列不报相关系数。40 GHz 的 8 SPS 联合参考池有 588 个最低 BER 并列、32 个最大 EW 并列，应避免据此挑唯一最优。各拓扑数据库规模不同，不能用同一行号配对。

## 6　给 V2 的证据

在 100 kHz–100 GHz 原对数频率点用真实 Δf 梯形积分，权重 W=sinc²(f/Rs)|Hch|²，计算 √(∫W|ΔH|²/∫W|Hac|²)。20 GHz 下 IND 波形误差与幅频 RMSE、相频 RMSE、加权复误差的 Spearman 分别约 0.049、0.740、0.999。40 GHz 的 Path 对应约 0.415、0.525、0.776。频率加权有助于预测波形误差，但未捕获全部定时跳变、带外和候选排序效应。建议 V2 关注 IND 的相位斜率和残余色散，SD 与 RC 保留幅频和零极点稳定性，Path 单列低频抵消、压降和长游程。以同一 UID 和接收规则配对，复核前列召回、Regret 和最坏样本，不能仅比较平均幅度。

![相关性](figures/correlations.png)

## 7　复核字段与资源

- [电路键与参数](designs.csv) 含 OP、功率、难度、SI 输入和 E1-B-01 指标。per_seed_s倍率_种子.csv 保存各路径、模式、三眼、左右裕量、比特和错误计数。整数相位按 time=integer+phase。12/23/13 前缀为三组有向比较。diag_shift_ui 和 diag_nrmse 仅作误差归因。raw 为未归一化眼高，norm_eh 按主游标归一化，闭眼保留有符号高度。频率关联中 28 GHz 幅相偏差取绝对值。sym 指 2|x−y|/max(|x|+|y|,1e−11)，不用于闭眼准确率。
- [按 UID 聚合](per_design_metrics.csv) 的 pooled 仅指 8 SPS 三种子，42 为单种子对照。P1/P2/P3 列为指标本身，eh、ew、mse 等无路径前缀列为 P1 对 P3 绝对差。[分组表](summaries.csv) 中空白维度表示合并，n 为行数时另列唯一 UID。按信道在 UID 内先跨种子合并后做 IQR、MAD、平方贡献和留一。不同信道重复同一 UID，未把这些行当独立样本推断置信度。
- [异常](outlier_analysis.csv) · [最差设计](worst_samples.csv) · [开闭眼](eye_confusion.csv) · [代表样本](representative_cases/index.csv)。代表样本以 seed 42、32 SPS 另行回放 128 UI，完整复频响按 sample_id 关联 UID，眼图共用纵轴。图中单条短记录不替代主表统计。
"""
    text+=f"""
主实验耗时 {info['seconds']:.1f} s，矩阵本身 {info['matrix_s']:.1f} s，{info['workers']} 线程约 {6000/info['matrix_s']:.2f} 个设计与信道组合/s（每组包含三种子和各档）。峰值进程工作集 {info['peak_mib']:.1f} MiB。performance_benchmark 的 shared_forward_s 为同一种子多档共用的前向成本，不能跨档相加。校准与测试全在 CPU 上执行。
"""
    (out/'report.md').write_text(text,encoding='utf8')

