"""Local group meeting deliverables and reproducibility archive."""
from .common import *
from .validation import tests
from .figures import figures,meeting
import markdown,base64
from PIL import Image
def fmt(v):
    if pd.isna(v):return '—'
    if isinstance(v,(float,np.floating)):return f'{v:.6g}'
    return str(v)
def table0(g,keys,labels):
    cols=keys.split()
    need(len(labels.split())==len(cols),labels)
    out=['| '+' | '.join(labels.split())+' |','|'+'---|'*len(cols)]
    for z in g[cols].itertuples(index=False,name=None):
        out.append('| '+' | '.join(fmt(x) for x in z)+' |')
    return '\n'.join(out)

def narrative(r,v):
    z=get(v,'core_results');m=get(v,'receiver_metrics');t=get(v,'optimization_trajectory')
    g=get(v,'groups');pairs=get(v,'paired_changes');out=get(v,'outliers')
    old=get(v,'case006')
    meta=read(r/'prepare/inputs.json')
    step=get(v,'first_step_regression')
    reg=get(v,'receiver_regression')
    parts=['# 方案 C 连续优化能否改善动态 CDR 下的接收性能？',f"**E1-B-06C-03-PILOT**　·　`{r.name}`",DISCLAIMER,
    '## 组会结论',
    '006 是本轮最清楚的对照。E1-B-05 历史优化方案在第 5 步后出现反弹，方案 C 在测试和确认两组的六个预设检查点均逐点降低 MSE。004、005 和 006 的误码率、最低眼高和眼宽也同步改善。003 的起点已经接近本轮可达的 MSE，误码变化缺少明确方向。',
    '### 先看样本差异',
    '005 的确认组起始 MSE 为 0.670840，占四个起点 MSE 平方和的 93.85%，贡献了绝对改善量平方和的 96.85%。它触发了 MSE 的 IQR 和 MAD 异常标记，仍保留在主结果中。降幅已除以各自的起点值，005 的降幅在四个样本中未触发同样的异常标记。样本仅有四个，稳健 Z 在 MAD 很小时也容易放大。',
    table0(get(v,'outlier_distribution').query("metric=='drop_pct'"),'cohort minimum q1 median q3 maximum iqr mad','组 最小% Q1% 中位% Q3% 最大% IQR百分点 MAD百分点'),
    '### 固定第 50 步对第 0 步',
    '四个电路各算一次相对降幅，再等权平均，Test 为 **40.32%**，Confirm 为 **40.13%**。若先平均 MSE 再求降幅，Confirm 会得到 67.49%，这项数值受到 005 的高起点影响。Regular 与 Difficult 每组只有两个独立起点，无法据此估计其他电路的总体收益。',
    table0(g,'cohort group n mse0 mse50 mean_drop_pct ratio_of_means_pct','组 分层 电路数 起点均值 终点均值 等权降幅% 均值之比降幅%'),
    '逐一剔除敏感性见下表。去掉 005 或 006 后仍有正的平均收益，幅度明显减小。',
    table0(get(v,'leave_one_out'),'cohort group n mean_drop_pct','组 剔除项 余下电路 等权降幅%'),
    '## 1　四条连续训练轨迹',
    '每条轨迹初始状态只读取指定的原始参数。四个首轮候选逐位回归通过，七维完整梯度最大绝对差为 0。003 第 1 步切换了候选增益分支，目标没有降低，拒绝后从同一起点继续，第 2 轮允许回退。其余三条轨迹均接受 50 步。',
    table0(z.query("cohort=='confirm'"),'slot sample_id accepted backtracks p1_initial p1_final p1_drop_pct last5_p1_drop_pct','电路 样本 接受数 总回退 P1起点 P1终点 P1降幅% 末五步降幅%'),
    '共 200 轮、379 次候选前向评价，其中 199 次接受、180 次因损失未充分下降而拒绝。回退过程中被拒绝的试探不单算一轮。未发现非有限梯度、失稳、异常根或超过阈值的锁点跳跃。005 第 19 步开始触及偏置上界并持续 32 步，最终为 1.50 mA。其最后五步损失仍降 9.63%，50 轮是固定预算，不能宣称已收敛。003 和 004 末段下降较小。',
    '![训练损失](figures/Figure_01.png)',
    '## 2　动态 R2 的通信指标',
    '每个电路、检查点及数据组均有 192 次独立重启，包含 6,291,456 个稳态比特。下表的箭头均对应 0 到 50 步，眼高为归一化幅度，眼宽、抖动和锁点均用 UI，捕获时间为首次锁定所需的平均 UI 数。保留原始失败试次。']
    for label in ['test','confirm']:
        s=z[z.cohort==label].copy()
        def duo(k,pattern):return [format(x,pattern)+' → '+format(y,pattern) for x,y in zip(s[k+'0'],s[k+'50'])]
        for k,pattern in [('mse','.7f'),('bit_errors',',d'),('ber','.4g'),('ser','.4g'),('eye_height','.4f'),('eye_width','.4f'),
                         ('success','d'),('first_lock','.1f'),('time_unwrapped','.5f'),('jitter','.6f'),('slip','d')]:
            s[k]=duo(k,pattern)
        parts+=['### '+label,
           table0(s,'slot mse drop_pct bit_errors ber ser','电路 稳态MSE 降幅% 误码位数 BER SER'),
           table0(s,'slot eye_height eye_width success first_lock','电路 最低眼高 眼宽 锁定数/192 捕获UI'),
           table0(s,'slot time_unwrapped lock_shift_ui jitter slip','电路 展开锁点 位移UI 相位抖动 稳态滑移'),
           table0(pairs[(pairs.cohort==label)&(pairs.metric=='mse')&(pairs.contrast=='C_0_to_50')],
              'slot before_minus_after ci_lo ci_hi engineering_margin','电路 MSE绝对改善 95%下限 95%上限 工程阈值')]
    parts+=['两组的 4 个终点均严格锁定 192/192。所有检查点累计出现一次捕获期滑移和一次末段未锁定，均发生在 005 测试组。第 0 步的 68012、重复 1、初相 0 有一次捕获滑移，最终锁定。第 1 步的 68013、重复 1、初相 0 出现一次撤锁。稳态滑移总数为 0。完整异常行见 failure_records.csv。',
      '003 两组的 MSE 微降达到预设工程门限，Confirm 第 20 步的 MSE 略低于第 50 步，仍按预设比较终点。003 的误码计数分别从 16 增至 24、从 24 增至 27，BER 配对差区间包含零。004 和 006 的抖动略增。005 虽然改善最大，确认组 BER 仍为约 1.64×10⁻³，明显高于其余三条。',
      '![动态闭环](figures/Figure_02.png)','![误码率](figures/Figure_03.png)','![眼图](figures/Figure_04.png)',
      '## 3　006 是否仍有后期退化？',
      '历史方案取 E1-B-05 的 006 原轨迹，保留其原参数，按相同 P2 + R2 和实际输入重算六个节点。起点的 384 条逐次启动记录完全一致。历史方案的优化目标与方案 C 存在多项差异，本轮没有进行消融，不能将全部收益单独归因于隐式梯度。']
    for label in ['test','confirm']:
        u=old[old.cohort==label];history=u[u.route=='historical05'].set_index('iteration')
        c=u[u.route=='C'].set_index('iteration').copy();c['old']=history.mse;c['adv_pct']=100*(1-c.mse/c.old)
        parts+=['### '+label,table0(c.reset_index(),'iteration old mse adv_pct bit_errors eye_height eye_width time_unwrapped',
                        '步 历史MSE 方案C的MSE 相对历史降幅% C误码位 C眼高 C眼宽 C锁点UI')]
    parts+=[
      '方案 C 的 P1 训练目标连续 50 轮下降。动态 R2 在两组的六个检查点都逐点下降，未观测到先好转后退化。未评价的步数不能推断为逐步单调。',
      '确认组第 50 步 MSE 为 0.054439，较原始电路低 63.43%，较自身第 5 和第 10 步分别低 56.79% 和 49.31%。E1-B-05 历史方案从第 5 步 0.138954 回升至第 50 步 0.176876，高于起点 18.82%。方案 C 比历史终点低 69.22%，测试组低 69.53%。',
      '确认组第 50 步的 BER 为 32/6,291,456，约 5.09×10⁻⁶。历史终点为 11,860/6,291,456。方案 C 的最低眼高从 0.228 升至 0.875，眼宽从 0.177 升至 0.365 UI。抖动从 0.009800 增至 0.010659 UI，需与误码收益一并报告。',
      '![历史方案对比](figures/Figure_05.png)',
      '### 006 的参数与锁点',
      '方案 C 的 R0 校准码在第 20、31 步由 14 变 13，再变 12。确认组展开锁点从 1.69376 移至 1.48288 UI，提前约 0.211 UI。历史轨迹也提前，但终点为 1.61921 UI，MSE 反而上升，单靠锁点移动方向解释不了收益。',
      '前 20 步 RL 先小幅降低，再增至 111.18 Ω，Lind 增至 525.49 pH。第 20 至 50 步 RL 回落至 96.16 Ω，Lind 回落至 444.21 pH，沟道长降至 125 nm，偏置增大。对应 28 GHz 增益从起点 −9.14 dB 变为终点 −7.62 dB。历史终点 RL 为 88.39 Ω，偏置约 132 µA。不同参数组合同时改变波形、噪声、增益与锁点，不能以单个参数的方向解释全部差异。偏置增大对功耗和可实现性的影响仍需电路验证。',
      '## 4　七维电路参数与频响']
    params_table=get(v,'parameters')
    for key,title,unit,scale in zip(ORDER,['单指宽度','沟道长度','RL','Rs','CS','Ibias','Lind'],['µm','nm','Ω','Ω','fF','µA','pH'],[1e6,1e9,1,1,1e15,1e6,1e12]):
        q=params_table.parameter==key
        params_table.loc[q,'name']=title+' ('+unit+')'
        for k in ['initial','final']:params_table.loc[q,k]=params_table.loc[q,k+'_si']*scale
    parts+=[table0(params_table,'slot name initial final relative_pct','电路 参数与单位 原始 第50步 变化%'),
       '![幅频响应](figures/Figure_06.png)','![参数变化](figures/Figure_07.png)',
       '## 5　复现方法与验收',
       '模型固定为 Model C V2、C6、A4、seed 42、epoch 3，float64，模型 ID 为 `'+P['model']+'`。未训练新模型。七维参数先转对数归一化坐标。每轮重新建立连续 M3、以 40401 做 R0 增益校准，在 R1-G 附近寻找 R3-Soft 稳定根，温度固定为 0.08。优化码型 40402 只用于 P1 期望 MSE。损失为稳态符号均方误差加增益平方乘带限噪声功率。',
       '反向传播计算 G_C = L_z + L_τ τ_z，其中 τ_z = −F_z/F_τ。用零值隐式代理做独立反向一致性检查。沿归一化负梯度更新，再按物理边界截断和制造网格量化。每个候选重新计算增益、稳定锁点和噪声项。首次只试 0.01，之后最多再减半五次。仅当模型稳定、值有限、参数实际移动、梯度内积为负且损失降幅大于 max(10⁻¹²,10⁻¹⁰ L) 时接受。每个实际状态在下一轮作为唯一输入。',
       '全部轨迹先封存，再独立计算 P2 和 R2。P2 使用已有 1201 点网格，三次样条插值，直流取首点实部，80–100 GHz 余弦渐消。每个电路以自身的 P2 重新做 R0 与静态 R1-G，最终采样取实际 R2。Gray PAM4、56 GBd、8 SPS、20 GHz 二阶 Butterworth、0 ppm。前端带限噪声位于均衡器输入，SNR_ref 为 20 dB，公共功率参考为 '+fmt(PS)+'。Kp=1/32、Ki=0.000012，64 个相位码、16 UI 聚合，沿用 06B 严格锁定判据。',
       'Test 为 68011、68012、68013，Confirm 为 69011、69012、69013。每条码型 8 个噪声重复，每次 8 个初相。总长 26,624 UI，沿用原保护段，捕获 8,192 UI，稳态 16,384 UI。每次从头启动。每个噪声序号先平均 24 次启动，再用 8 个配对差构造 t 区间，半宽为 t(0.975,7) 乘配对样本标准差再除以 √8。MSE 工程门限为 max(10⁻⁶,0.001 MSE₀)。区间只描述配对噪声波动，不能当作电路总体区间。眼高为相邻电平 1% 和 99% 分位差的最小值，眼宽按冻结判定。图 4 使用同一组符号和原始噪声，在恢复时钟左右各 1 UI 绘制，中心列与实际样点一致。',
       f"共享数据集 `{P['dataset']}` 的 checksums.sha256 文件散列为 `{meta['shared_sha256']}`。独立数组已封存，原始 64 个流记录逐一吻合。模型系数 SHA256 为 `{P['coefficients_sha']}`。A3 原始频率文件可用，无需恢复。首轮接受状态与参数 4/4 通过。起点、首步及历史 006 的两组通信回归共 {len(reg)} 行，最大绝对差为 {reg.max_error.max():.3g}。方案 C 共 9,216 次启动，历史 006 重算 2,304 次，合计 11,520 次。",
       '复核目录含逐轮轨迹、七维梯度及分量、所有试探、共享数据清单、频响和恢复时钟眼图原始数据。执行 python -B recheck.py 可复核散列、连续性、配对统计与异常贡献。pytest.log 记录本次测试。原始逐次启动记录保留在运行目录的 ends/trials 和 middle/trials。']
    return '\n\n'.join(parts)+'\n'


def make_html(v,md):
    body=markdown.markdown(md,extensions=['tables'])
    for p in (v/'figures').glob('*.png'):
        data=base64.b64encode(p.read_bytes()).decode()
        body=body.replace('src="figures/'+p.name+'"','src="data:image/png;base64,'+data+'"')
    body=body.replace('<table>','<div class="wide"><table>').replace('</table>','</table></div>')
    css="""body{margin:3em auto;max-width:1120px;color:#15344c;padding:0 4%;font:16px/1.85 'Microsoft YaHei',sans-serif}
h1{line-height:1.35;border-top:6px solid #007e79;padding-top:18px}h2{color:#006964;border-bottom:1px solid #acd2d1;margin-top:2.3em}
h3{margin-top:1.6em}strong{color:#006964}img{display:block;max-width:100%;margin:2em 0}
code{overflow-wrap:anywhere;background:#ebf4f5}table{border-collapse:collapse;width:100%;font-size:14px;white-space:nowrap;font-variant-numeric:tabular-nums}
.wide{overflow:auto}th,td{padding:6px 9px;text-align:right;border-bottom:1px solid #d9e5eb}th{color:white;background:#183854}tr:nth-child(even){background:#eef6f7}
td:first-child,th:first-child{text-align:left}@media print{tr,img{break-inside:avoid}table{font-size:10px}td,th{padding:3px}}"""
    html='<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>E1-B-06C-03-PILOT</title><style>'+css+'</style><body>'+body+'</body></html>'
    need(html.count('data:image/png;base64,')==7,'embedded figures')
    txt(v/'full_report.html',html)

def report(r,d):
    target=REPORTS/r.name
    need(not target.exists(),target)
    target.parent.mkdir(exist_ok=True,parents=True)
    v=d/'review';v.mkdir()
    for p in (r/'analysis').glob('*.csv'):shutil.copyfile(p,v/p.name)
    for src,names in [(r/'prepare','input_audit.csv old006.csv'),(r/'train','first_step_regression.csv gradient_history.csv attempts.csv final_candidates.csv checkpoints.csv'),
                      (r/'middle','receiver_regression.csv'),(SHARED,'streams.csv initial_candidates.csv model.json controller.json bounds.json'),
                      (DOC,'README.md protocol.md shared.md'),(SRC,'recheck.py')]:
        for name in names.split():shutil.copyfile(src/name,v/name)
    shutil.copyfile(r/'train/trajectory.csv',v/'optimization_trajectory.csv')
    shutil.copyfile(SHARED/'manifest.json',v/'shared_manifest.json')
    shutil.copyfile(SHARED/'checksums.sha256',v/'shared_checksums.sha256')
    txt(v/'.gitattributes','* -text\n')
    write(v/'experiment_manifest.json',dict(**read(r/'run.json'),inputs=read(r/'prepare/inputs.json'),stages={
        k:read(r/(k+'.seal.json')) for k in ['prepare','train','ends','middle','analysis']},status='model_only',spectre_jobs=0))
    dump(v,'source_manifest',[dict(path=k,sha256=h) for k,h in source_map().items()])
    dump(v,'runtime_summary',[dict(stage=k,**read(r/k/'time.json')) for k in ['prepare','train','ends','middle','analysis']])
    tests(r,v)
    figures(r,v);meeting(r,v)
    for p in [v/'meeting_summary.png',*(v/'figures').glob('*.png')]:
        with Image.open(p) as im:
            need(im.size==(3840,2160),p.name);im.verify()
    md=narrative(r,v)
    txt(v/'full_report.md',md);make_html(v,md)
    txt(v/'integrity.md','# 验收摘要\n\n'+DISCLAIMER+'\n\n'+(v/'pytest.log').read_text('utf8').strip().splitlines()[-1]+
        '\n\n通过 64 个流散列、四个首轮、28 条历史通信回归、全部参数投影与连续性、11,520 次动态启动和眼图中心采样对齐检查。共享数据校验使用 data/shared/E1-SHARED-IND4-v1/load_shared.py。复核目录另有 recheck.py。\n')
    dump(v,'FILES',[dict(path=p.relative_to(v).as_posix(),bytes=p.stat().st_size,sha256=sha(p)) for p in files(v)])
    seal(v);verify(v)
    proc=subprocess.run([sys.executable,'-B',str(v/'recheck.py')],text=True,capture_output=True)
    txt(d/'recheck.log',proc.stdout+proc.stderr)
    need(proc.returncode==0,proc.stderr)
    print(proc.stdout,flush=True)
    write(d/'review.json',dict(sha256=sha(v/'checksums.sha256')))
    v.rename(target)
    print(target,flush=True)

