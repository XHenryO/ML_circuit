## 从网表到可微解析式

### 输入及固定条件

六个输入严格按下表顺序传 SI 数值。范围是全局采样域，分组有更窄的边界。每组上下界、数量和原始种子另见 sampling.json。只在训练样本的合法组内做连续微扰，推理不取整。

|变量|字段|范围|连接与含义|
|---|---|---|---|
|W|w_finger_m|0.30–2.70 μm，步长 10 nm|M2/M3 的 wr=W，单指宽度|
|L|l_m|30–216 nm，步长 1 nm|lr=L|
|RL|rl_ohm|100–600 Ω|RL1/2，各漏极至 vdd!|
|Rs|rs_ohm|50–2000 Ω|RS 跨 net1、net2|
|CS|cs_f|10–600 fF|CS 跨相同节点|
|I|ibias_a|0.10–1.50 mA|I8、I9 分别由 net1、net2 流向地|

器件为 nmos_rf_ulvt_nw。每只 nr=8、multi=1，名义总宽 8W，未假设工艺有效宽度等于版图宽度。M2 的 d/g/s/b 为 Vout+、net3、net1、net1，M3 对应 Vout−、net4、net2、net2。每侧 CL=40 fF 至地。供电 0.9 V，输入直流 0.5 V，两路交流各 0.5 V，0° 与 180°，差分激励 1 V。TT、27 °C 来自 design.json。理想独立直流源交流开路，每侧偏置就是 I。对称直流估算 Vd=0.9−I RL，训练集对 Vout+ 最大差约 1.68 μV。体源在外部短接，未另加独立 gmb 项。

### 公开资料核对

- [Electronics 2022, 11(10), 1546 · Receiver Analog Front-End Cascading Transimpedance Amplifier and Continuous-Time Linear Equalizer for Signals of 5 to 30 Gb/s](https://www.mdpi.com/2079-9292/11/10/1546) 图 2 与式 (1) 的正文将传统级称为单端传递函数，写正增益。其 Rs/2 因子、一个零点和两个极点与下式幅值一致。该式只显式包含 gm、退化网络和 RC 负载，未给出本项目输出极性。
- [Maximilian Thürmer · Modelling and performance analysis of multigigabit serial interconnects using real number based analog verification methods](https://archiv.ub.uni-heidelberg.de/volltextserver/23838/1/dissertation_thuermer.pdf#page=83)，§3.3.2，正文 68–69 页。原站直连拒绝访问，依据索引中的[第 68 页](https://archiv.ub.uni-heidelberg.de/volltextserver/23838/1/dissertation_thuermer.pdf#page=82)图 3.14 图注及第 69 页公式文本复核，未直接查看原图。图注为全差分源退化级，H(s) 正号，所见表达式未编号，后文 (3.11) 用于峰值与直流增益比。RD 对应 RL，传函写 CL，极点行出现 CD，按同一漏端负载理解。两处资料仅核对小信号结构，未采用外部标定数据。

### 奇模与经典基线 C0

令 s=j2πf，f 单位 Hz。奇模两侧电压互反，跨源极支路电流为 2vs(1/Rs+sCS)。因此半电路 Zs=Rs/[2(1+sRsCS)]，ZL=RL/(1+sRLCL)。两侧输入和输出做差时因子 2 相消。忽略输出电导和寄生，id=gm(vg−vs)，vs=Zs id，vd=−ZL id。按实际同侧漏极取差，H=(Vout+−Vout−)/(Vinp−Vinn)=vd/vg。

    H0 = −gm RL (1+s Rs CS) / [(1+gm Rs/2+s Rs CS)(1+s RL CL)]
    |A0| = gm RL / (1+gm Rs/2)
    ωz = 1/(Rs CS)       ωs = (1+gm Rs/2)/(Rs CS)       ωL = 1/(RL CL)
    |H0| = |A0| sqrt{[1+(ω/ωz)²] / [(1+(ω/ωs)²)(1+(ω/ωL)²)]}

角频率单位 rad/s，除以 2π 得 Hz。低频源退化压低增益，随频率升高 CS 逐渐旁路 Rs，负载电容导致最终每十倍频约 −20 dB 滚降。ωs 与 ωL 的顺序随设计变化。零点不决定实际峰频，峰值由原生频点搜索。C0 以 x 产生有效 gm，强反型平方律预期 gm/I 随电流密度及 L 增大而下降，短沟道速度饱和、反型程度和电压裕量使固定平方根律受限。

### 增强节点方程

记 g=gm，d=gds，a、b、c 分别为有效栅源、栅漏、漏体电容。体源相连使 c 跨漏源。o 为附加漏端对地电容，hₛ 为源端对地电容。T 为电荷转移的等效跨导一阶项，单位 F，代表由 vgs 驱动的附加受控电流 −sT vgs。它允许栅漏与漏栅电荷响应不互易。定义

    U=2/Rs, V=2CS+hₛ, Y=d+sc, G=1/RL, Lₒ=CL+b+o, g*=g−sT
    [ G+sLₒ+Y       −Y−g*           ] [vd]   [sb−g*] 
    [ −Y            U+s(V+a)+Y+g*  ] [vs] = [g*+sa] vg

每项导纳均为 S。第一行的 sb vg 是前馈，第二行包含奇模退化电流。CL 只计一次。C1、C2 令 T、o、hₛ 为零。C4 仅放开 hₛ。C5 起加入 T 和 o。C6 至 C8 另乘 1/(1+sτ) 表示高频附加衰减，数据无法唯一确认为栅电阻或某一种寄生。C3 是训练内独立对照，在 C2 上加 o 和经验前馈修正 sΔ(U+sa)。这只保留了电流重分配的一部分。若在右端两行分别加、减 sΔ，完整展开还会多出 s²ΔV。C3 未包含该交叉项，因此不把它解释为完整的非互易 KCL，也未进入正式候选。令 P=U+d+g，Q=V+c+a−T，则

    H=(N₀+sN₁+s²N₂)/[(D₀+sD₁+s²D₂)(1+sτ)]
    N₀=−gU
    N₁=−gV+ad+bP+(Δ+T)U
    N₂=ac+bQ+Δa+TV
    D₀=GP+dU
    D₁=GQ+LₒP+d(V+a)+cU
    D₂=LₒQ+c(V+a)
    F=10 log10{[(N₀−ω²N₂)²+(ωN₁)²]/[(D₀−ω²D₂)²+(ωD₁)²]} − 10 log10[1+(ωτ)²]

未启用的修正置零。各多项式项乘频率后均为 S²。T<a，故 Q 及三个分母系数均为正，二阶分母稳定，额外 τ 为正时也稳定。C0、C1、C8 均有 N₀<0、N₂≥0，实频分子不为零。去掉 d 与所有寄生、延迟即回到 H0。未裁剪、量化、detach 或使用数值下限，下限触发 0 次。域外及极端偏置不保证精度。

### 共享器件映射与系数顺序

令 w=W/(1 μm)，ℓ=L/(80 nm)，j=ln[(I/0.5 mA)/w]，t=ln ℓ，h=I RL/(0.3 V)。j 等于按总宽 8W 计算的电流密度与 0.5 mA/(8 μm) 之比的自然对数。k=softplus[(I RL−0.66−0.042j+0.045t)/0.052]，括号内电压以 V 计。softplus(z)=ln(1+exp z)。k 代表负载压降偏大时的平滑转折。下列基函数按行顺序分别和对应系数块点乘，再取 exp。g 和 d 乘 I×1 V⁻¹，a、b、c 乘 w×1 fF。所有拟合系数无量纲，完整精度见 coefficients.json 和 coefficient_table.csv，候选另见 candidates.json。电容按总器件缩放，未再乘 8。

    C1 的基础项，C0 只使用第一行
    g  1,j,t,jt,j²,t²,h,ht
    d  1,j,t,t²,h,ht
    a  1,t,j
    b  1,t,h
    c  1,t,j

    C2 起在每行末尾追加
    g  j³,t³,j²t,jt²,hj,h²,k,kt,kj
    d  jt,j²,t³,hj,h²,k,kt,kj
    a  jt,t²
    b  k,j
    c  jt

    C8 在 C2 的每行后继续追加，z=1/w，u=sigmoid[(47 nm−L)/(5 nm)]
    g  j⁴,t⁴,j²t²,z,zj,u,uj,t⁵
    d  u,uj,z
    a  j²,h,z
    b  jt,t²,z
    c  无

C8 用 z 描述窄指边缘效应，u 允许短沟道区平滑转折。C7 与 C8 分别从 C2 基函数出发。C7 另设 B=softplus[(I RL−0.74−0.06j+0.04t)/0.027]，g 追加 j⁴、t⁴、j²t²、kt²、B、Bj、Bt，d 追加 kt²、B、Bj、Bt，a 追加 j²、h，b 追加 jt、t²。

C3 最后两项为 Δ/a 和 ln[o/(w fF)]。C4 最后一项为 ln[hₛ/(w fF)]。C5 起尾部依次为 ln[hₛ/(w fF)]、logit(T/a)、ln[o/(w fF)]。C6 起再追加 τ 的三个系数，τ=1 ps × exp(p₀+p₁ ln w+p₂ t)。C8 全量训练后 hₛ≈0.397w fF，T≈0.355a，o≈0.967w fF，τ≈0.379 w^0.364 ℓ^0.332 ps。固定转折位置与尺度是训练阶段选择的结构常数，不计入自由系数个数。


