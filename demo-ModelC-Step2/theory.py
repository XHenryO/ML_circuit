refs="""### 资料核验与边界

- [Sam Palermo，Texas A&M，Lecture 18: RX FIR & CTLE Equalization](https://people.engr.tamu.edu/spalermo/ecen689/lecture18_ee689_rx_fir_ctle_eq.pdf#page=13)，第 13、15 页的有源 CTLE 及退化调谐示意，未编号。用于核对差模源退化机制。
- [Receiver Analog Front-End Cascading Transimpedance Amplifier and Continuous-Time Linear Equalizer for Signals of 5 to 30 Gb/s，Electronics 2022](https://www.mdpi.com/2079-9292/11/10/1546)，图 2、式 (1)。单端增益写正号，一级退化网络和一阶 RC 输出，可对照 gmRs/2 及零极点。这里的差分正负号由本地连接决定。
"""
specific={'IND':"""### 电感串联负载的奇模半电路

M2 接 net3→Vout+，M3 接 net4→Vout−。L1 和 L0 分别把 net5 和 net6 接至交流地，各自与 RL1 或 RL2 串联。这串联支路与单侧 CL 并联。template.scs 的电感只有电感量参数，故不拟合线圈串联损耗或自谐振。记电感为 ℒ，Y=1/Rs+sCS，Zs=1/(2Y)。负载及理想基线为

    ZL=(RL+sℒ)/(1+sRL CL+s²ℒ CL)
    H0=−ZL gm/(1+gm Zs)

除退化零点和极点外，负载零点为 −RL/ℒ，二阶特征频率 ω₀=1/√(ℒCL)，阻尼 ζ=RL√(CL/ℒ)/2。ζ<1 可有复极点，真实峰频由两个分子零点、退化极点及总阻尼共同决定，不能用 ω₀ 直接替代。ℒ→0 恢复普通 RC 负载。器件输出电导改变阻尼，栅漏、漏体跨接和输出附加电容会移动极点。

- [Mohan 等，Bandwidth Extension in CMOS with Optimized On-Chip Inductors，Stanford 作者稿](https://stanford.edu/~boyd/papers/pdf/bandwidth_ext.pdf#page=4)，IEEE JSSC 论文作者稿 §II.A 图 1、式 (1)–(2)，单极点共源级串联负载电感的峰化。其式 (2) 对应这里去掉源退化后的幅度。仅采用理想小信号结论。
""",
'RC':"""### 跨源极的三条并联支路

M2 接 net3→Vout+，M3 接 net4→Vout−。RLF 连接 net1 和 net5，CLF 连接 net5 和 net2。net5 无其他电流支路，消去该节点得到两端串联支路。记 τr=RLF CLF，Y 为两源极间的总导纳。

    Y=1/Rs+sCS+sCLF/(1+sτr)
    Zs=1/(2Y)       ZL=RL/(1+sRL CL)
    B(G)=G+s(CS+CLF+Gτr)+s² CS τr
    H0=−gm ZL B(1/Rs)/B(1/Rs+gm/2)

两零点为第一个 B 的根，另一个 B 给出两极点，另有负载极点。令 a=CS τr，b=CS+CLF+Gτr，二根为 −2G/(b+√(b²−4aG))、−(b+√(b²−4aG))/(2a)，避免相减损失。−1/τr 处的公共因子已消除。低频支路开路，直流增益不变。转折前 CLF 增加旁路作用，转折后支路导纳趋近 1/RLF，CS 继续随频率增大。Rs 和 CLF、CS 一同决定中频提升，近消时零极点分解的可辨识性弱。实际计算直接用导纳通分，不按根排序。CLF→0 或 RLF→∞ 回到单退化支路，RLF→0 时 CS 替换为 CS+CLF。

公开资料中未确认与此连接完全相同的有编号传函。由 net5 KCL 独立推导，未套用两个 CTLE 级联的公式。
""",
'Path':"""### 共享负载与差模抵消

Vout+ 接 M3 和 M7 的漏极。归一化取 net3 为 +1，net4 为 −1，M3 栅极为 −1，M7 的栅 net6 经 Rmul1 由 +1 驱动。M2、M6 在另一侧 Vout−，M6 的栅 net7 经 Rmul2 由 −1 驱动。两支输出极性相反。共尾 I14 在 net5 接两只辅助管，奇模下该对称点为虚地，直流每侧 Iₐ=ibiass/2。主路每侧 I=ibias。两路只共用一份 RL、CL。Cmul 横跨 net6、net7，故半电路为 2Cmul。

    Y=1/Rs+sCS     ZL=RL/(1+sRL CL)
    Gm=gm/(1+gm/(2Y))    Fa=1/(1+2sRmul Cmul)
    H0=ZL (Gm−ga Fa)

辅助低通极点为 −1/(2Rmul Cmul)，主路径从退化零点开始提升。低频差值小时相对扰动约为 (δGm−δga)/(Gm−ga)，故很小的器件变化也能翻转符号或放大 dB 偏差。Rmul 或 Cmul 增大使理想辅助极点下移。偏置 ibiass 同时影响 ga 和输出压降，不能单独平移增益。

增强模型以 v=Vout+、vₛ=net2、u=net6 为未知量。下面主路矩阵右端乘 −1，在第一行左端增加 [dₐ+s(cₐ+bₐ)]v + K u，其中 K=gₐ−s(Tₐ+bₐ)。第三行是

    −s bₐ v + [1/Rmul+s(2Cmul+aₐ+bₐ)]u = 1/Rmul

令 F=1+sRmul(2Cmul+aₐ+bₐ)，P 为下述主路矩阵右下元，N/D 为主路单独对正输入的复传函。消元得

    H=[−N F−K P] / { [D+(dₐ+s(cₐ+bₐ))P] F + K s Rmul bₐ P }

最后再乘主路共用的高频衰减因子。辅助 Cgd 既是栅极负载，又有回授和前馈。忽略辅助非理想项再让 ga→0 恢复换极性的主路。先合成复数再取幅值。没有把 dB 直接相减。

- [Recent Advances in Ultrahigh-Speed Wireline Receivers With ADC-DSP-Based Equalizers，DGIST 馆藏](https://scholar.dgist.ac.kr/bitstream/20.500.11750/57453/2/2_s2.0_85210900183.pdf#page=5)，图 8(b) 对应减法式 CTLE 的低通反相叠加。该页式 (1)–(2) 描述图 8(a) 的加法结构，未直接用于本电路。图 8(b) 的实现细节与本地共漏负载有别，故由 KCL 重建。
"""}
common="""### 增强小信号方程

取 s=j2πf，f 单位 Hz。每个跨源极元件的两端电压为 2vₛ，因而半电路源端导纳为 2Y。独立理想电流源交流开路。两只体端分别在外部接自身源极，忽略外部体效应控制电压。对称差分输出、输入取差产生的两倍相消。正输入侧 id=gm(vg−vₛ) 时 vd=−ZL id，故同侧漏极反相。H=(Vout+−Vout−)/(Vinp−Vinn)。

以 g,d,a,b,c 代表有效 gm、gds、Cgs、Cgd、Cdb。体源短接使 c 跨源漏。o、hₛ 分别是额外漏、源端对地电容。T 为一阶电荷转移项，维度 F，用 −sT(vg−vₛ) 表示受控电流的一阶变化。g*=g−sT，Yd=d+sc，YL=1/(RL+sℒ)+s(CL+b+o)，无电感时 ℒ=0。以下矩阵为单个主路对正栅压的基准，Path 必须按前述改动。

    [ YL+Yd       −Yd−g*                    ] [v ]   [sb−g*]
    [ −Yd         2Y+s(hₛ+a)+Yd+g*         ] [vₛ] = [g*+sa] vg

各矩阵元单位 S。以 P 表示右下元，N=(sb−g*)P+(Yd+g*)(g*+sa)，D=YL P+Yd[2Y+s(hₛ+a)]。未接辅助管时 H=N/D。把相同的分母因子乘入 N 和 D 即得 forward.py 的三阶实系数。若 N 的升幂系数为 n₀…n₃，则 |N|²=(n₀−ω²n₂)²+ω²(n₁−ω²n₃)²，D 同理。输出为 10 log10(|N|²/|D|²)−10 log10(1+ω²τ²)。τ 是附加极点时间常数，补偿高频残差，不能仅靠幅值确认其具体器件来源。CL 仅出现一次。无量化、裁剪或幅值地板，推理未使用 detach 或 NumPy。正输入域内使用光滑函数，精确传输零点处 dB 本身无定义，不保证任意外插输入。

### 全局器件映射与系数顺序

每只管为 nmos_rf_ulvt_nw，nr=8、multi=1，W 是单指宽，名义总宽 8W。每侧 CL=40 fF，Vdd=0.9 V，Vin=0.5 V，两路激励各 0.5 V、0°/180°，TT、27 °C。输出静态压降 V=RL×每侧总电流，Path 包括辅助管电流。主路取 w=W/μm，ℓ=L/(80 nm)，j=ln[I/(0.5 mA·w)]，t=ln ℓ，h=V/0.3 V，z=1/w，u=sigmoid[(47 nm−L)/5 nm]，v=softplus[(V−0.66−0.042j+0.045t)/0.052]。电压量用 V。Path 辅助路用 Ws、Ls、Iₐ 替换，归一化电流换为 30 μA，转折中心改为 0.57 V。softplus(x)=ln(1+exp x)。这些是结构选择，主路的 80 nm、47 nm、0.66 V 及尺度沿用前一步的经验形式，辅助尺度考虑弱反型电流域与较低电压裕量。它们不是由独立工艺提取证明的阈值。通过内部增量试验及关闭 v、边缘项检验收益。所有自由系数和 OP 初值均由本拓扑训练行独立求得。

依下表顺序在每个块末尾追加基函数，块顺序 g,d,a,b,c。点乘各自的无量纲系数后取指数。g,d 再乘 I×1 V⁻¹，a,b,c 乘 w fF。电流密度的归一化分子分母同时含 8，避免第二次乘指宽。C0 仅用 C1 的 g 行。C2 及以后保留前一级，C3 只增附加项。

    C1  g  1,j,t,jt,j²,t²,h,ht
        d  1,j,t,t²,h,ht
        a  1,t,j       b  1,t,h       c  1,t,j
    C2  g  j³,t³,j²t,jt²,hj,h²,v,vt,vj
        d  jt,j²,t³,hj,h²,v,vt,vj
        a  jt,t²       b  v,j         c  jt
    C4  g  j⁴,t⁴,j²t²,z,zj,u,uj,t⁵
        d  u,uj,z      a  j²,h,z      b  jt,t²,z
    C5  g  t³j,tj³,t²z,ut,utj,ht²,hjt
        d  ut,ht²,vt²  b  j²,ht（仅主路） c  t²,j²（仅主路）
    C6  g  zu,zjt,z²,j²u

主路五块后，C3 起追加 p₀…p₅，C6 再加 p₆…p₁₀。hₛ=w exp(p₀) fF，T=a sigmoid(p₁+p₆j+p₇t)，o=w exp(p₂) fF，τ=1 ps × exp[p₃+p₄ ln w+p₅t+p₈j+p₉jt+p₁₀(ln w)²]。C3–C5 的 p₆…p₁₀ 固定为零。Path 接着独立排列辅助路五块，C3 起再加一个系数 q，Tₐ=aₐ sigmoid(q)。C7 仅对 Path 探索，辅助 d 用 C1 加 v、vt，辅助 a,b,c 回到 C1。未启用的支路值为零。完整输出系数在 coefficients.json，编号在 coefficient_table.csv，均从零开始。
"""

