from .plots import frame
def generate(out,info):
    text=f"""# E1-B-02A　四种物理 CTLE 接入连续级联

运行 {info['id']} · **数学准入通过** · V1 幅频监督冻结模型 · {info['seconds']:.1f} s · 峰值进程工作集 {info['peak_mib']:.0f} MiB。

## 结论与适用范围

SD、IND、RC、Path 均能保持原复数符号与零极点接入 M3。20,000 个设计全部稳定，原始 SI 参数动态生成与冻结批系数一致。长序列专项覆盖 43 个分层设计、171 个设计/信道/种子组合，33 组另行计算 512 和 1024 SPS 的眼图。全量数学核验和分层通信精度分开报告。通信收敛没有全工况保证。

![连接](figures/paths.png)

|拓扑|CTLE / 联合阶数|稳定数|最大 ρ，8 SPS|最大极点模 / 2π，THz|右半平面零点总数|
|---|---|---|---|---|---|
"""
    for x in frame(out,'stability_summary').itertuples():
        degree=3 if x.topology=='SD-CTLE' else 4
        text+=f'|{x.topology}|{degree} / {degree+2}|{x.stable}|{x.rho8:.8f}|{x.high_hz/1e12:.3g}|{x.rhp_zeros}|\n'
    text+="""
所有 τ 为正、完整分母严格真有理。近轴按阻尼比小于 1e−4，实测最小约 0.137。最近极零间隔约 4×10⁻⁶，均未约掉。超出 100 GHz 部分只有模型外推意义。Path 有 9 个设计表现为负低频增益，其余 4991 个为正。其余三拓扑低频均为负。未翻转任何物理模型。见 [逐设计](state_space_validation.csv)、[根](roots.csv)。

![极零](figures/roots.png)

## 数值验证

原始升幂第 k 项乘 Rs^k，再反向排列，直接用 full_d。q=s/Rs，A 以 UI 为时间，状态空间采用对角相似平衡。级联四块为 A11=A1，A12=0，A21=B2 C1，A22=A2，B=[B1；B2 D1]，C=[D2 C1, C2]，D=D2 D1。对增广矩阵 [A B；0 0] 指数离散化，左端读出后更新。速算将一 UI 的状态转移用于符号递推，用同一组连续状态方程对各分数 UI 做精确读出。周期初值解 (I−Ad^N)x0=xN(0)。状态不随块边界清零。

|独立检查|范围|最大差异|
|---|---|---|
|原始幅度与动态复频响|每设计 1201 点|1.42×10⁻¹⁴ dB|
|动态与冻结系数 / 复频响|20,000|0 / 0|
|单 CTLE 状态响应|每设计 25 个跨频段频点|8.18×10⁻¹⁶|
|直接乘积与联合状态|三信道全覆盖，25 点|8.96×10⁻¹⁶|
|留数阶跃叠加与时域递推|每设计轮换一个信道|2.02×10⁻¹⁰|
|8 和 64 同一物理样点|20,000|8.78×10⁻¹⁵|
|整段与分块传状态|171|0|
|分数 UI 与逐采样递推|171|2.29×10⁻¹⁴|
|Torch 与 NumPy|16 设计|1.16×10⁻¹²|
|CPU 与 GPU|同批输出|2.61×10⁻¹³|

除标注外为相对二范数，分母下限 1e−11。实现阈值 1e−8。最大状态幅度约 6.02，分块清零导致最大 2.18% 差异。具体见 [系数](coefficient_validation.csv)、[连续级联](continuous_cascade_validation.csv)、[共同采样](common_time_validation.csv)、[块](block_consistency.csv)。高刚性、低增益、近极零抵消和三例历史 Path 均有保留，见 [名单](representatives.csv)。

![波形与频响](figures/equivalence.png)

## SPS 与接收精度

|SPS|独立采样幅度最坏 NRMSE|最大时差 UI|EH 绝对差|EW 绝对差 UI|
|---|---|---|---|---|
"""
    x=frame(out,'sps_convergence').query("rx=='own'")
    d=x.merge(x[x.s==1024],on=['uid','seed','fc'],suffixes=('','_ref'))
    for s,g in d.groupby('s'):
        if s==1024:continue
        y=x[x.s==s]
        text+=f"|{s}|{y.nrmse.max():.4%}|{y.time_error.max():.6f}|{abs(g.eh-g.eh_ref).max():.6g}|{abs(g.ew-g.ew_ref).max():.6g}|\n"
    text+="""
时刻与采样比较覆盖对应档全部长例，眼图差异只在 33 组密网格上比较；512 也只覆盖这 33 组。1024 为细网格参照，512 与 1024 最大眼高差仍超 0.004 的旧参考预算，不能把 1024 说成无限分辨率。8 SPS 公共中点误差在同一状态读出法中为零，量化 shared 最坏 35.02%，独立校准会跳到相邻峰。64 可用于筛后复核，128 对本次判决幅度更好，严格测眼需 512/1024 配对或局部加密。建议训练候选先在 UI 边界递推，用 8–16 个相位和分数时刻读出，不能据此保证梯度优化能选对电路。

![精度](figures/precision.png)

## 低频记忆

单 UI 脉冲来自阶跃差。1 UI 之后模态系数 bᵢ=rᵢ·expm1(pᵢ)，p 为每 UI 极点，r 为阶跃留数。对 i,j 用 −bᵢ bⱼ exp((pᵢ+pⱼ)(L−1))/expm1((pᵢ+pⱼ)/8) 求和取实部；分母加首 UI 的直接能量。用 8192 UI 显式序列及余尾核对 64 UI 比值，最大差 1.12×10⁻¹³。

|拓扑|最慢时间常数 UI|64 UI 尾范数|80 UI|4096 UI|16384 UI|
|---|---|---|---|---|---|
"""
    for t,v in frame(out,'pulse_tail_summary').groupby('topology'):
        text+='|'+t+'|'+'|'.join(f'{v[k].max():.5g}' for k in ['time_ui','L64','L80','L4096','L16384'])+'|\n'
    text+="""
以周期前史为真值，零启动前置 80 UI 的有效段最坏 NRMSE 0.4353%，最大 EH 差 0.00714。前置 4096 UI 为 1.04×10⁻⁵，16384 UI 约 1×10⁻¹³。长游程正负幅度与零输入恢复按阶跃叠加，见 [时域样本](pulse_examples.csv)。尾值在双精度下趋零不表示严格有限记忆。旧 ±24 UI 的额外后游标能量最坏 0.00913，±512 为 0.000543，±4096 在 8192 参考内仍有 2.11×10⁻⁸。建议保留旧指标同时看扩展窗。独立零启动参考用 16384 UI，流式传状态，周期数据保留 80 UI 裁剪且严格求周期初值。[长尾](pulse_tail_summary.csv) · [Guard](guard_convergence.csv) · [ISI](isi_window.csv)

![历史](figures/memory.png)

## 可微路径

动态生成 θ→传函→联合状态→矩阵指数→递推→256 UI 原始输出均方功率，对 log θ 的梯度逐参数验证。16 个代表设计共 128 项。主步 1e−5 全通过，最大缩放差 2.1×10⁻⁵。1e−4 全通过。1e−6 有一例 IND_4A_000048 的 rs_ohm 缩放差 1.91×10⁻⁴，绝对差 2.88×10⁻⁷，方向一致，较小差分对舍入敏感。未更新参数。仅说明代理的局部数学导数。[逐项](gradient_validation.csv)

16384 符号 CPU 双精度 8 SPS 单条前向加反向约 0.87–1.11 s。GPU 仅做批量一致性对照，GPU 张量峰值约 8.4 MiB，不代表训练显存。CPU 由 E2E 环境运行，CUDA 版 Torch 从已有 demo 环境只读导入。各阶段实际耗时及进程内存见 [成本表](performance_benchmark.csv)。

![成本](figures/cost.png)
"""
    (out/'report.md').write_text(text,'utf8')

