from data import *
import base64,markdown,re,html
def csv(name):return pd.read_csv(name+'.csv')
def table(a,cols=None,names=None,n=4):
    if cols:a=a[cols.split()]
    def fmt(v):
        if pd.isna(v):return '—'
        if isinstance(v,float):return f'{v:.{n}f}' if abs(v)>=.0001 or v==0 else f'{v:.2e}'
        return str(v).replace('|','&#124;')
    def row(r):return '|'+'|'.join(map(fmt,r))+'|'
    return '\n'.join([row(names.split() if names else a.columns),row(['---']*len(a.columns))]+[row(r) for r in a.itertuples(index=False,name=None)])
def textfile(n):return Path(n).read_text('utf8')
cfg=read('coefficients.json')
assert cfg['selected']=='C8'
save('sampling.json',design()['sampling'])
res=[]
for k,p in cfg['theta'].items():
    lengths={'C0':[8],'C1':[8,6,3,3,3],'C8':[25,17,8,8,4,6]}[k]
    assert sum(lengths)==len(p)
    pos=0
    for l,name in zip(lengths,'g d a b c correction'.split()):
        for i in range(l):
            res.append([k,pos,name,i,p[pos],'dimensionless'])
            pos+=1
pd.DataFrame(res,columns='model index block within_block theta units'.split()).to_csv('coefficient_table.csv',index=False)
m=csv('metrics')
main=m[m.group=='Full']
rates=csv('rates')
rates=rates[(rates.split=='test')&(rates.group=='Full')].copy()
for col in ['full','core','both']:rates[col]=[f'{i}/{n} ({r:.1f}%)' for i,n,r in zip(rates[col],rates.N,rates[col+'_pct'])]
comp=[]
for i in range(9):
    k='C'+str(i)
    a=read('logs/inner0_'+k+'.json')
    b=read('logs/check0_'+k+'.json')
    s=read('logs/stability_'+k+'.json')
    comp.append(dict(model=k,p=len(a['theta']),iterations=len(a['history']),init=b['op_init']['mean'],**b['metrics'],**s))
ab=pd.DataFrame(comp)
ab.to_csv('ablation.csv',index=False)
cases=csv('cases')
c=cases[cases.split=='test'].drop_duplicates('row').copy()
c['id']=c.uid.str.split('|').str[-1]
c[order]*=[1e6,1e9,1,1,1e15,1e3]
peak=csv('peaks')
grad=csv('gradients')
outliers=csv('outliers')
op=pd.DataFrame(read('op_diagnostic.json')).T.reset_index()
r=csv('recomputed')
desc='划分 模型 频段 N 均值 中位数 P90 P95 最大 pooled'
fields='split model band n mean median p90 p95 maximum pooled'
s=f"""# SD-CTLE 正向幅频预测

**MODEL-C-SD-AB-01　·　ctle-2.5.1　·　Stage 4A + 4B　·　2026-12-21**

## 结论与开发测试结果

{table(main[(main.split=='test')&main.band.isin(['full','core'])],fields,desc,5)}

在原始划分的 500 个开发测试设计上，**C8 全带逐曲线 RMSE 均值为 0.04691 dB，10–40 GHz 为 0.06282 dB**。仅输入 W、L、RL、Rs、CS 和每侧偏置电流，以及待求频率。相对 C0 的全带均值降低 91.6%，相对 C1 降低 76.4%。C8 全带优于 C0 的有 499 条，优于 C1 的有 490 条。全带和核心段同时不超过 0.1 dB 的有 419/500，放宽到 0.25 dB 时为 498/500。

经典式能给出低频退化与高频提升的基本形状，但高频尾部和高负载压降区域出现系统偏差。有限输出电导、漏源间的等效电容和受控电荷转移是有仿真残差依据的修正。单独增加源端对地电容在最终结构中的收益很小。最差设计在核心段仍有 0.66786 dB RMSE，不能从均值推断所有设计的误差上界。

以上均为相同设计参数处对 Spectre 的正向幅值误差。该开发测试集历史上参与过数据分析，未作独立盲测、跨工艺验证或可靠性签核。本次完成正向研究、冻结评价和复核，未进行逆向优化、额外仿真、外部数据标定或其他模型训练。

## 误差分布与影响最大的设计

![开发测试集累计误差分布](fig/cdf_test.png)

每条曲线先求 e=√mean₍f₎[(预测 dB−真实 dB)²]，再按设计等权取均值及分位数。pooled 为 √mean₍i₎(e²)。全带取原生 1201 点，核心取索引 1000–1120 共 121 点，末点约 39.81 GHz。≤100 MHz 共 601 点，>40 GHz 共 80 点。项目 200 点以 preprocess.py 的 rint(linspace(0,1200,200)) 取整，不插值、不增加样本。幅度为 20 log10|H|。

![典型与高影响曲线](fig/curves_test0.png)

图中阴影为核心频段，横轴为 Hz，k、M、G 表示数量级。按 C8 全带误差取最靠近中位数、P95 和最差的设计，同时检查相对 C0、C1 改善最多及最少者和各模型前三名。重复设计只画一次。下表以唯一 sample_id 简写，W 为 μm，L 为 nm，电阻为 Ω，CS 为 fF，I 为 mA，末两列为 C8 最大绝对偏差所在 GHz 和该处带符号误差。完整 UID 及每个模型的频段位置见 cases.csv 和文末图集。

{table(c,'id pass '+' '.join(order)+' C0_full C1_full C8_full C8_core C8_max_abs_at_GHz C8_signed_at_max','设计 OP W L RL Rs CS I C0 C1 C8 核心 最偏频率 偏差',3)}

- SD_4A_000415 是 C8 最差设计，也从 C0 获得最大改善。I RL≈0.759 V，预估漏极电压仅 0.141 V，Numeric OP 未通过。在 18.84 GHz 高估约 0.73 dB。高压降引起工作区变化是合理解释，单凭 OP 标志无法确认具体物理机制。
- SD_4B_000867 的全带误差从 C0 的 0.0493 升至 0.1070 dB，100 GHz 高估 0.251 dB。SD_4B_000719 相比 C1 从 0.1759 升至 0.2142 dB，核心段却只有 0.0374 dB，最大偏差在 100 GHz。SD_4B_003924 则是相对 C1 改善最多者。
- 高压降 I RL>0.5 V 的 13 条平均为 0.1056 dB，其余 487 条为 0.0453 dB。该分区仅作事后描述，样本少且变量相关。高频残差可能涉及分布电阻、频率相关电荷或其他被简化的器件效应，现有幅值不足以区分。

![有符号残差](fig/bands_test.png)

三幅图纵轴刻度不同。C0 在核心段整体偏高，高频负尾明显。C8 低频偏差收窄，100 GHz 附近仍有上翘。参数图中橙色为 Numeric OP 未通过者。

![六输入与误差](fig/params_test.png)

### 影响与敏感性

各划分、各模型均在原始全带误差上取上尾 e>Q3+1.5 IQR 或 e>中位数+3.5×1.4826 MAD。MAD 为绝对中位差。每条平方贡献为 e²/Σe²，去一均值下降量为 (e−均值)/(N−1)。下表列最大值。异常 UID 并集在三个模型上同步排除，仅用于敏感性分析，未据此重拟合或修改主表。

{table(outliers,'split model iqr mad n_iqr n_mad max_share max_drop','划分 模型 IQR MAD IQR数 MAD数 最大平方份额 最大均值下降',5)}

{table(m[(m.band=='full')&m.group.isin(['Full','Sensitivity'])],'split model group n mean median p95 maximum','划分 模型 口径 N 均值 中位数 P95 最大')}

开发测试并集为 67 条，剩余 433 条，C8 的 0.0407 dB 仅供敏感性参考。最差样本占 C8 平方误差约 4.64%，单独移除仅使均值降低约 0.00045 dB。

## 数据核验与隔离

仅从 demo/dataset 读取 ctle-2.5.1。manifest 的 SD 源为 4A 两个 500 条 checkpoint 和 4B 的 4000 条。先以公共索引的身份列筛出 SD，再核验 sample_ids、UID、merged_row、源块行号、全局行及 splits 中 position 和 data_splits.npz 对应关系，匹配原始 seed 42 和清单哈希。5000 个设计、响应键及 duplicate_group 各自唯一，跨集重复组为零。每个 UID 恰有 M2、M3 各一行，单位、分组域、网格步长及采样计划均通过。

|来源|Train|Val|Dev Test|总数|
|---|---:|---:|---:|---:|
|4A|800|100|100|1000|
|4B|3200|400|400|4000|
|Numeric OP 通过|3042|381|381|3804|
|Numeric OP 未通过|958|119|119|1196|

100 kHz–100 GHz 对数扫描，每十倍频 200 点。6,005,000 个幅值由 hypot(H_real,H_imag) 复算，最大差 0 dB，相角回算最大差 0°。所有 AC 有效，必需设计、OP 和 AC 字段无缺项或非有限值。340 个峰后 −3 dB 频率缺失，按截断保留。region_label 全空，保留原始数值字段，阶段专有字段缺项见核验文件。Numeric OP 未通过者全部参与。公共预处理模型、混合统计、4C 和其他拓扑未参与。

训练前只核对开发测试身份与划分。压缩 NPZ 的单个矩阵必须整块解压，脚本立即索引允许行，未在冻结前检查或统计留出响应。CSV 先按 UID 确定行号，跳过无关记录。Val 与开发测试均先由 x 完成预测，再核对真值和 OP 标记。训练集内部按阶段、采样组和 Numeric OP 分层五折，seed 4107。最小层只有 2 条，不能保证每折均含该层。使用第 0 折 800 条比较结构，其他 3200 条拟合。未采用旧实验难度标签。

候选在 4000 条训练上重拟合。Val 全带平均最小者优先，距最小值 ≤0.001 dB 时依次选系数更少、核心均值更低、P95 更低、名称靠前者。冻结于 {read('freeze.json')['time']}，开发测试预测与核验记录于 {read('test_event.json')['time']}。之后仅作既定统计、复算和说明。

{table(csv('selection'),'name ncoef mean core median p95 maximum pooled','候选 系数数 全带均值 核心均值 中位数 P95 最大 pooled',5)}

"""

s+=textfile('formula.md')
s+=f"""
## 分离电路近似和器件映射

训练集两侧 OP 对称性良好。下表统计双侧均值，最后两列为最大左右绝对差和负值个数。gm、gds 单位 S，三个电容字段为 F。文件提供工作点字段，没有足够的模型卡与电荷矩阵元数据来证明其等价于独立两端电容。符号与非对角电荷导数相容，先取负作为正电容试验，漏体电容放在漏源间。OP 代入只用于定位误差。

{table(pd.DataFrame.from_dict(read('audit_train.json')['op_ranges'],orient='index').reset_index(),names='字段 最小 中位数 最大 左右最大差 负值数',n=7)}

{table(op,'index mean median p95 worst core low hi','OP逐项加入 全带均值 中位数 P95 最大 核心均值 100k偏差 100G偏差')}

顺序是理想 gm、再加 gds、再加栅源、再加栅漏、最后加漏体。gds 对低频和极端值有效。直接加栅源后均值略降，P95 却从 1.338 升至 1.848 dB。全加后仍有 0.614 dB 均值。此时 100 GHz 短沟道 L<60 nm 中位残差约 +1.19 dB，长沟道 L>150 nm 为 −5.48 dB，提示机械套用电容值存在系统偏差。

在同一训练内留出 800 条上，依次比较真实 OP、仅由其余训练数据标定的 OP 映射初值和 AC 优化后的共享式。C8 的直接代入保留已拟合的附加支路，按真实 a 重算 T。三列均为全带逐曲线均值，详见 paired.json。

|结构|直接 OP|x 映射初值|AC 拟合后|
|---|---:|---:|---:|
|C0|0.98121|0.98844|0.56356|
|C1|0.62071|0.63919|0.20641|
|C8|0.32334|0.26827|0.04870|

初始 C1 中映射代价约 0.0185 dB，小于方程和支路近似的残余误差。C8 优化后 g、d、a、b、c 与对应 OP 绝对值的中位比约 0.975、1.011、1.109、1.570、12.105。尤其 c 吸收了其他耦合，不能解读为实际 Cdb。不同替换实验共享误差来源，不能把差值相加当作唯一误差分解。

### 拟合、消融与重复初始化

对每个器件量取对数并除去尺度，在训练子集内解 (BᵀB+10⁻⁴I)⁻¹Bᵀlog(OP/尺度) 作为系数初值。新增 C3 两项初值为 0.32、1.3，C4 为 1，C5 起为 1、−0.4、1，C6 起 τ 部分为 −1.6、1、0.5。使用所有原生频点的 dB MSE 加 10⁻⁵ Σ(θ−θ初)²，弱约束抑制不可辨识方向漂移，全部候选同权重，无频带重加权或额外 OP 损失。用阻尼 Gauss–Newton，每轮按解析频响对多项式系数的导数和器件映射自动微分组装正规方程，最多 65 轮，目标下降小于 10⁻¹⁰ 停止。未更新设计输入。

{table(ab,'model p iterations init mean core p95 worst pooled theta_max delta_rms','模型 参数 轮次 初值均值 全带均值 核心均值 P95 最大 pooled 系数最大差 预测差RMS',5)}

第二次初始化在同一先验附近加入 seed 71、标准差 0.06 的正态扰动。C1 第二次及 C3 两次触及轮次上限，保留日志，没有用验证或测试挑轮。正式候选采用确定性初值，全量拟合均达到停止条件。C8 两次留出预测最大差约 0.00050 dB，仍不证明系数唯一。

- C1 引入有限输出电导和三项有效寄生。C2 加电压裕量与密度、长度交互项。C3 尝试截断的前馈修正，均值改善不到 0.001 dB，P95 略升。C2 在长沟道、小 CS 设计的中高频出现明显低估，C4 检查源对地电容。C5 同时加入漏端附加电容和非互易电荷项，C6 再处理 100 GHz 残差。
- C7 增加第二个偏置拐点，最差误差从 C6 的 0.708 升至 1.801 dB，未进入正式候选。C8 用窄指、短沟道及平滑曲率项，均值和最差误差同时改善。C3、C4、C7 的取舍仅用训练数据。
- 单独关闭 C8 的 gds、b、c、T、o、hₛ、附加极点，保持其他项不动，留出均值依次变为 0.3961、0.2575、0.2340、0.5703、0.1013、0.0498、0.0732 dB。相对完整的 0.0487，电荷项和有限输出电导影响最大，hₛ 的边际影响很小。此项是冻结系数敏感度，重新拟合可能产生补偿。

## 泛化、分组与达标率

{table(main[main.band.isin(['full','core'])],fields,desc,5)}

全带 Val 减 Train 的均值差，C0 为 +0.00863、C1 为 −0.00718、C8 为 +0.00044 dB。C8 开发测试比训练高 0.00052 dB，核心段高 0.00083 dB。不同划分中的极端设计不同，不能仅凭小差距推断域外稳健性。

{table(main[main.band.isin(['low','high','project200'])],fields,desc,5)}

### 难度与 Numeric OP

Train 的 C0 折外全带误差 P90 为 {cfg['threshold']:.6f} dB。严格超过者为 Difficult，其余为 Regular。Train 使用折外判定，其余使用全量训练的冻结 C0，各模型共享同一批 UID。难度是相对于 C0 的条件分组，用到真值，不能当作预测特征或外推收益。开发测试的 Difficult 与 OP 未通过交集仅 1 条。完整统计 n<20 标 small，空组标 empty，未出现非有限预测。

{table(m[(m.split=='test')&(m.band=='full')&m.group.isin(['Regular','Difficult','Pass','Fail'])],'model group n mean median p95 maximum','模型 分组 N 均值 中位数 P95 最大')}

### 开发测试正向误差达标率

阈值按 ≤ 判定，双达标要求同一设计两段都通过。全划分、OP 分列及难度交叉表见 rates.csv。

{table(rates,'model threshold full core both','模型 阈值dB 全带 核心 双达标',2)}

下表再将 C8 按 Numeric OP 分开。前两列成功数分别对应独立的全带和核心段条件，最后一列百分比以该组 N 为分母。

{table(csv('rates').query("split=='test' and model=='C8' and group in ['Pass','Fail']"),'group threshold N full core both both_pct','状态 阈值dB N 全带 核心 双达标 双达标% ',2)}

### 低频与峰值

低频取首点，峰取原生幅值最大处。带边峰优先单列，其余在峰顶 0.05 dB 内跨度至少 0.30 个十倍频程的标为平坦峰。两个原始标志同时保留。低频和峰值偏差单位 dB，峰频差单位 GHz。bias 为预测减真值，MAE 取绝对差均值。log10_ratio 为预测峰频除以真实峰频后取常用对数。

{table(peak[(peak.split=='test')&((peak['shape']=='all')|(peak.model=='C8'))],'model shape metric n bias mae p95abs','模型 峰型 指标 N bias MAE 绝对差P95',5)}

124 条带边样本峰频误差为零，只说明两个网格最大值都在边界。平坦峰 26 条的峰频 MAE 达 1.113 GHz，幅值很接近也会使 argmax 移动。普通内部峰 350 条的峰频 MAE 为 0.400 GHz。

## 可微性与独立复核

以 seed 4107 选 40 条训练内点，逐样本按所属采样组的线性范围归一化，31 个原生频点，逐输入中心差分步长 10⁻⁴、10⁻⁵、10⁻⁶，所有扰动均在组内。相对误差分母为自动微分绝对值，≤10⁻⁶ 的近零项另计。下表为 10⁻⁵，绝对偏差单位为 dB/归一化坐标。

{table(grad[grad.h==1e-5],'field n abs_max rel_max rel_p95 near_zero near_zero_abs_max nonfinite','输入 N 最大绝对差 最大相对差 相对差P95 近零数 近零最大差 非有限',8)}

CS 在 SD_4A_000986、25.12 GHz 的最大绝对偏差从步长 10⁻⁴ 时的 0.001225 降到 10⁻⁶ 时的 1.24×10⁻⁷。小步长时近零区域相消会放大相对差，三档均无 NaN/Inf。仅验证实现自洽，未验证 Spectre 物理梯度。

直接复数 H0 与实数幅值最大差 7.11×10⁻¹⁵ dB。C8 复数 KCL 与多项式差 4.09×10⁻¹⁴ dB。测试包含输入顺序及 SI、差分因子、理想极限、划分隔离。临时目录只放前向源码、冻结系数及输入，子进程禁止读取原数据及缓存。500 条重载、逐条对批量、子网格对全网格最大差均为 0。独立 NumPy 复算 45 行，统计最大差 {r.max_stat_diff.max():.3g} dB，逐 UID 最大差 {r.max_uid_diff.max():.3g} dB。

## 高影响样本图集

"""
for split in ['test','val','train']:
    v=cases[cases.split==split].drop_duplicates('row').copy()
    s+='\n### '+split+' · 已去重展示的完整 UID\n\n'
    s+=table(v,'row case uid C0_full C1_full C8_full','行号 代表情形 UID C0 C1 C8')+'\n\n'
    for p in sorted(Path('fig').glob('curves_'+split+'*.png')):
        if p.stem!='curves_test0':s+='!['+p.stem+']('+p.as_posix()+')\n\n'
    if split!='test':
        for name in ['cdf','bands','params']:s+=f'![{name}](fig/{name}_{split}.png)\n\n'
s+=textfile('guide.md')
s+='\n\n本次从本地时间 10:10:53 开始，10:22:10 完成冻结开发评价，保留的拟合日志计时合计约 30.75 秒，不含环境启动、数据读取和报告。报告生成时间为 '+stamp()+'。\n'
Path('report.md').write_text(s,encoding='utf8')
body=markdown.markdown(s,extensions=['tables','fenced_code','toc'])
def embed(m):
    return 'src="data:image/png;base64,'+base64.b64encode(Path(m[1]).read_bytes()).decode()+'"'
body=re.sub('src="(fig/[^"]+)"',embed,body)
body=re.sub('(<table>.*?</table>)',r'<div class="scroll">\1</div>',body,flags=re.S)
page="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SD-CTLE · 正向预测复核</title>
<style>body{margin:0 auto;padding:4vw;max-width:1160px;font:16px/1.8 "Microsoft YaHei",sans-serif;color:#163447;background:#fbfcfd}h1{font-size:2.25em;margin:0}h2{margin-top:2em;border-top:2px solid #0b8278;padding-top:.7em}h3,strong,a{color:#006e68}table{border-collapse:collapse;font-size:14px;width:100%;background:white;font-variant-numeric:tabular-nums}td,th{padding:6px 10px;text-align:right;white-space:nowrap;border-bottom:1px solid #e1e9ec}th{background:#173c50;color:white}tr:nth-child(even){background:#eff6f6}tr:hover{background:#daf1ee}.scroll,pre{overflow:auto}pre{padding:15px;background:#edf3f6}img{width:100%;height:auto}li{margin:.6em 0}a{overflow-wrap:anywhere}</style><body>"""+body+'</body></html>'
assert page.count('data:image/png')==15 and page.count('<table>')>12
Path('report.html').write_text(page,encoding='utf8')
print(len(page),page.count('<table>'),stamp())



