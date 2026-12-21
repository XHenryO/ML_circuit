from report import *
from matplotlib import pyplot as plt
import matplotlib
matplotlib.use('Agg')
dst=root/'summary'
(dst/'fig').mkdir(exist_ok=True)
results=[]
timings=[]
for t in ['SD']+tops:
    sd=t=='SD'
    d=dst/'SD-CTLE' if sd else root/('CTLE-'+t)
    m=csv(d/('history.csv' if sd else 'metrics.csv'))
    model='C8' if sd else 'C6'
    m=m[(m.group=='Full')&(m.model==model)].set_index(['split','band'])
    def metric(s,b='full',v='mean'):return m.loc[(s,b),v]
    z=csv(d/'review/inputs.csv')
    times={}
    if not sd:
        a=csv(d/'timing.csv')
        for r in a.itertuples():times[r.device+('_grad' if r.backward else '_fwd')+str(r.batch)]=r.ms
    timings.append(dict(top=d.name,**times))
    rates={'joint_'+str(x):100*((z.full<=x)&(z.core<=x)).mean() for x in [.05,.1,.25,.5,1,2]}
    results.append(dict(top=d.name,model=model,inputs=len(z.columns)-6,params=68 if sd else len(read(d/'coefficients.json')['theta']),train=metric('train'),val=metric('val'),test=metric('test'),core=metric('test','core'),low=metric('test','low'),high=metric('test','high'),p200=metric('test','project200' if sd else 'p200'),median=metric('test','full','median'),p95=metric('test','full','p95'),p99=z.full.quantile(.99),worst=z.full.max(),pooled=metric('test','full','pooled'),**rates,**times))
df=pd.DataFrame(results)
df.to_csv(dst/'comparison.csv',index=False)
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'text.color':'#173c50','axes.labelcolor':'#173c50','font.size':10})
fig,axs=plt.subplots(1,2,figsize=(11.8,3.65))
for ax,cols,names,title in zip(axs,[['test','core','p95'],['joint_0.05','joint_0.1','joint_0.25']],[['全带均值','核心均值','全带 P95'],['0.05 dB','0.1 dB','0.25 dB']],['逐曲线误差 / dB','双频段达标率 / %']):
    for j,col in enumerate(cols):
        pos=np.arange(4)+(j-1)*.24
        ax.bar(pos,df[col],.215,label=names[j],color=['#183f59','#008875','#d17a3b'][j])
    ax.set_xticks(np.arange(4),df.top)
    ax.set_title(title,loc='left',pad=31)
    ax.legend(ncol=3,loc='lower left',bbox_to_anchor=(0,1),frameon=False)
    ax.grid(axis='y',alpha=.15)
fig.tight_layout()
fig.savefig(dst/'fig/comparison.png',dpi=145,bbox_inches='tight')
s=f"""# 四种 CTLE 的正向建模对照

**MODEL-C-THREE-AB-01 · 历史开发测试，每拓扑 500 个设计**

## 先看全样本结果

{table(df,'top model inputs params train val test core low high p200','拓扑 模型 输入 系数 Train Val Test 核心 低频 高频 200点')}

单位 dB。先对每条设计的频点误差取均方根，再按设计平均。Train、Val、Test 各列为全带；后四列为开发测试。SD-CTLE C8 仅引用历史结果，另外三套 C6 独立初始化、独立重拟合，参数不共享。四组有不同的器件参数域和采样分布，不能按 UID 配对，也不能从均值排名推出拓扑本身的物理优劣。

![误差和双频段达标](fig/comparison.png)

**在本数据域内，RC 的全带、核心和 P95 均最低。Path 的低频抵消与稀少高压降区域最难预测。** IND 的全带均值优于历史 SD，但核心段均值略高。Path 的核心均值也低于历史 SD，风险主要体现在少数设计的尾部。

{table(df,'top median p95 p99 worst pooled','拓扑 中位数 P95 P99 最大 pooled')}

### 双频段同时达标率

每格分母为该拓扑 500 条，单位 %。单频段和工作点分列在各自 rates.csv。SD 的 0.05 dB 项和 P99 均从已保存逐 UID 误差重算。

{table(df,'top joint_0.05 joint_0.1 joint_0.25 joint_0.5 joint_1 joint_2','拓扑 0.05dB 0.1dB 0.25dB 0.5dB 1dB 2dB')}

### 推理和梯度耗时

{table(df,'top cpu_fwd1 cpu_fwd64 cpu_grad1 cpu_grad64 cuda_fwd1 cuda_fwd64 cuda_grad1 cuda_grad64','拓扑 CPU单条 CPU批64 CPU单梯度 CPU批梯度 GPU单条 GPU批64 GPU单梯度 GPU批梯度')}

每次调用毫秒，包含 1201 个频点。梯度指前向及输出和对输入求导。预热 3 次，随后 12 次取中位数，使用四个 CPU 线程或 RTX 5070 Ti，CUDA 同步，含接口检查。短批量启动和同步可占主要耗时。SD 历史记录未提供同口径基准，按只读取既有结果的约束留空。

## 泛化、极端值和物理解释

- **SD** 的训练与开发均值相差约 0.00052 dB，说明历史域内表现接近。上一步已识别高压降和高频寄生风险。
- **IND** 的 Val 比 Train 高 0.00310 dB，Test 高 0.00084 dB。ζ<0.35 时核心均值 0.08165，负载峰化对电容和阻尼敏感。开发集最差仅 0.203 dB，但验证集极端高压降设计达 1.629 dB，不能假定对所有边界可靠。未给理想电感另加线圈损耗。
- **RC** 的 Val 比 Train 高 0.00246 dB，Test 高 0.00125 dB。显式消去串联支路并将导纳通分，可避免求根接近造成的数值抵消。低 RLF、高 CLF 的样本完整保留。最差设计属于全局组，窄指、长沟道且节点和电压检查失败。
- **Path** 的 Val 比 Train 高 0.00706 dB，Test 高 0.01310 dB，泛化差异较大。最差 MP_4B_001097 的 100 kHz 偏差为 −5.67 dB，贡献约 83.89% 的全带平方误差。删除这一条时均值从 0.06292 降至 0.05527，pooled 从 0.18940 降至 0.07610。这个敏感性对照不改变正式成绩。其估计漏极电压约 59 mV，饱和、电压和节点判据失败，抵消比却有 0.402。另 9 条抵消比低于 0.1 的低频平均 RMSE 为 0.3011 dB，说明低压降裕量和近抵消应分开处理。
- 训练和验证的均值差无法单独确认过拟合。IND 与 RC 未见明显普遍性恶化；Path 对少量工作区和初始化更敏感，具有更高的局部过拟合或外推风险。历史开发集非独立盲测。
- 三项均能复用奇模 KCL、归一化电流密度映射、有限输出电导、非互易电荷与高频时间常数。专用结构分别是电感峰化、跨源极串联 RC 支路，以及辅助低通和共享负载反馈。训练 OP 提供初始方向，幅值优化后的主路 Cdb 中位比在 3.77–9.54 之间，内部量不能直接用于器件签核。
- 三套新模型都通过独立复数矩阵、低频极限、拓扑退化、梯度和独立重载检查。Path 近抵消样本 MP_4B_002073 在 100 kHz 对归一化 ibias 的导数约 3212 dB/单位坐标，步长 10⁻⁴ 的绝对差 1.262，缩至 10⁻⁶ 后最大差约 0.000126。梯度较大本身就是后续优化风险。只验证了公式内部自洽。

## 后续适用范围

SD、RC 和 IND 可以进入受约束的后续逆向方法研究，建议保留合法域、工作点和最终仿真核验。IND 应专查高压降及弱阻尼区。Path 优先研究不同工作区的主辅导纳和接近抵消时的误差放大，暂不建议在整个域内直接依赖其梯度。未运行逆向优化、新仿真或神经网络。所有方案均未宣称实际电路梯度、跨工艺泛化或可靠性通过。

## 复核入口

综合数据在 comparison.csv。各拓扑的 report.md 与 report.html 含公式、系数、文献链接、数据核验、训练内迭代对照、消融、异常及收敛记录。根目录 README.md 给出实际命令。verify.py 读取普通 CSV，重算三种新模型 500 条开发测试全带和各频段误差，并汇总 Train、Val、Test 的逐 UID 表。另行核对 SD 历史 200 点数组。无需本地原始数据、训练缓存或 Git LFS。完整本地曲线另存各目录 curves_train.npz、curves_val.npz、curves_test.npz。
"""
render(dst,s,'四种 CTLE 正向对照')
print(df.iloc[:,:12].round(6).to_string(index=False))

