from .common import *
from .validation import collect
from .figures import plot
from ..e1b04b.report import table
import markdown
import html

OPTIONAL=set(k+'.csv' for k in ['optimization_trajectory','optimization_attempts','gradient_history','parameter_history',
    'trajectory_prediction_metrics','receiver_history','receiver_settings','receiver_calibration','receiver_switching',
    'receiver_sensitivity','trial_recheck','gradient_validation','initial_gradient','independent_recheck','historical_recheck'])
OPTIONAL.update(['gradient_directions.csv','commands.log','evidence.json','client_commands.json','preflight_log.md'])

def support(r,v):
    for p in (r/'validation').iterdir():
        if p.name!='checksums.sha256':shutil.copyfile(p,v/p.name)
    for p in ['README.md','protocol.md']:shutil.copyfile(DOC/p,v/p)
    for p in [r/'commands.log',r/'preflight/health.json']:
        shutil.copyfile(p,v/('initial_health.json' if p.name=='health.json' else p.name))
    src=[ROOT/'e1b05.py',CFG,*DOC.glob('*.md'),*SRC.glob('*.py'),*ROOT.joinpath('tests').glob('test_e1b05*.py'),ROOT/'tests/check_05_report.js']
    for name in ['physical','e1b03','e1b04a','e1b04b','e1b04c','cascade']:
        src+=list((SRC.parent/name).glob('*.py'))
    pre=read(v/'approved.json')['code']
    for k,h in pre.items():check(ROOT/k,h)
    save([dict(path=p.relative_to(ROOT).as_posix(),size=p.stat().st_size,sha256=sha(p),
          preflight_sha256=pre.get(p.relative_to(ROOT).as_posix(),'')) for p in sorted(src)],v/'source_manifest.csv')
    rows=[]
    for j in pending(r):
        c=j['candidate_uid']
        done=read(r/'spectre/receipts'/(c+'.json'))
        rows.append(dict(candidate=c,job_id=j['job_id'],intent=sha(r/'spectre/intents'/(c+'.json')),
            receipt=sha(v/'spectre_receipts/05'/(c+'.json')),plan=read(r/'checkpoints/plans'/(c+'.json')),
            cli=[json.loads(line) for line in (r/done['log']).read_text('utf8').splitlines()]))
    write(v/'client_commands.json',rows)
    rx=csv(v/'receiver_settings.csv')
    save(rx[rx.candidate_uid.isin(MATRIX)],v/'checkpoint_receivers.csv')
    write(v/'optional_local.json',sorted(OPTIONAL))
    (v/'.gitattributes').write_text('* -text\n','utf8')
    (v/'preflight_log.md').write_text('初次健康检查 Worker 忙，未提交任何任务。待空闲通过后启动。详见本地 runs 下的 preflight_work、preflight、commands.log 与 errors.log。','utf8')
    health=read(v/'initial_health.json')
    end=read(v/'final_health.json')
    (v/'automation.md').write_text(f"""# 仿真自动化

Windows 安装版 ctle-spectre 2.3.0 的 check 返回 DEPLOYED_RELEASE_MISMATCH。按技能故障处理规程核对本机发布，实际服务为 2.4.0，协议 2，服务 ID {health['service_id']}，实例 {health['worker_instance_id']}，发布 {health['code_sha256']}。安装版与 infra/E1-INFRA-06/scripts/spectre_multi.py 显式指定 CTLE-IND 逐项双规划，输出一致。真实执行通过配套 2.4.0 官方 CLI 的 run，保留发布、预算和恢复保护。旧版技能只用于只读历史校验。没有改动部署或手工操作队列。收到的每组数据均通过 parse_result 和独立差分端口检查。

初始 / 最终健康状态为 {health['state']} / {end['state']}，共享盘空余 {health['share_free_mib']} / {end['share_free_mib']} MiB，本地 {health['local_free_mib']} / {end['local_free_mib']} MiB，临时区 {health['tmp_free_mib']} / {end['tmp_free_mib']} MiB。磁盘告警 {health['disk_warning']} / {end['disk_warning']}。提交前要求 idle、无未决或队列、Spectre/OCEAN/PDK/模板检查全部通过。服务端额度见 ledger.json。提交意图、原始 CLI 输出、批量账本在 runs 的 spectre/intents、logs、gates，完整回传在 results，原始差分数据在 raw。

原始 04B、04C 与 05 作业按 source 和 job_id 追踪。candidate_uid 表示对应电路及步数，必须连同 design 使用。六个 05 起点保留 04B 原始 ID。用 worker_version、deck_sha256、parameter_hash、receipt_hash 和 submit_time/finish_time 核对。功耗为直流供电功率 W，汇总换算为 mW。NUMERIC_PASS 只代表数值条件，动态电气可行性仍为 NOT_ASSESSED。警告正文未由接口完整提供。""",'utf8')


    detail=csv(v/'receiver_sensitivity.csv',dtype={'design':str},low_memory=False)
    sens=detail[detail.candidate_uid.isin(MATRIX)].groupby(['design','path','cohort','slot','iteration'],as_index=False)[
        ['F','C_TG','R','F_AC0','time_only','gain_only','left','right','time','time_only_ui']].mean()
    save(sens,v/'checkpoint_ablation.csv')
    t=csv(v/'paired_04c_05_comparison.csv')
    summary=[]
    for (cohort,mode,it),g in t[t.iteration.isin(H['common'])].groupby(['cohort','mode','iteration']):
        for tag,slots in GROUPS.items():
            x=g[g.slot.isin(slots)]
            assert len(x)==len(slots)
            summary.append(dict(cohort=cohort,mode=mode,iteration=it,group=tag,n=len(x),mean_old=x.mse_04C.mean(),
              mean_new=x.mse_05.mean(),gain=x.improvement.mean(),mean_pct=x.improvement_pct.mean(),
              pct_of_means=x.improvement.sum()/x.mse_04C.sum()*100,strict=(x.strict=='improved').sum(),
              engineering=(x.engineering=='improved').sum(),ties=(x.engineering=='tie').sum()))
    save(summary,v/'paired_group_summary.csv')
    o=csv(v/'cross_evaluation.csv')
    endpt=o[(o.design=='05')&(o.iteration==50)&(o['mode']=='C_TG')&(o.cohort=='test')]
    save(endpt[['candidate_uid','sample_id','parameter_hash','job_id',*ORDER,'mse','power_mW','time','gain','bias']],v/'final_candidates.csv')
    g=csv(v/'gradient_history.csv')
    g['negative_unit']=-g.grad_z/g.norm_g
    g['real_dz']=csv(v/'parameter_history.csv').dz
    save(g,v/'gradient_directions.csv')
    w=read(v/'recheck.json')
    assert w['script']==sha(v/'recompute.py')
    txt=f"""# 验收记录

复核目录的 recompute.py 可脱离仓库运行。SHA-256 核对本地文件或允许缺少 optional_local.json 明确列出的本地文件。原始模式额外传 --raw 和依次为 04B、04C、05 的三个 spectre/raw 目录。复算使用 SciPy 部分分式独立积分矩形保持，重建 P1；P2、P3 用正频率谐波、UI 折叠、共轭恢复，100 GHz 截止、80–100 GHz 余弦平方渐消，DC 取首点实部。重新生成 Gray 符号并校验摘要；分别用一列和两列最小二乘重搜。直接从比特重判，独立分位数和门限余量复核三眼，抽头前后各 24 UI。检查收据、哈希、供电电流、MOS、差分端口、1201 点复数频响、A/B/C 分解及 MSE 均值。精简版不含原始端口时只能复核收据与导出数据。

共 {w['rows']} 条，容差为主要指标 1e−8、模型频响 1e−10、差分端口 1e−12、功耗 1e−14 W，所有整数误码和时刻索引严格一致。原始模式最大绝对差如下。

{table(['指标','最大绝对差'],[(k,f'{x:.4g}') for k,x in w['maxima'].items()])}

所有表格由对应 CSV 直接生成，report_tables.json 保存标题、源文件和表格摘要。图片由 figure_sources.csv 列出自身和输入摘要。复核两版报告的图像、索引、HTML 135 种查询与收据链接。读 CSV 请指定 design 为字符串并禁用分块类型推断，避免 05 被转换为整数。正式摘要已在完整复算后生成。

在 E2E 使用下列环境运行全量离线测试，C 的历史技能来自同摘要存档。前置 71 项，最终 74 项。运行日志见 pytest_preflight.log 和 pytest_final.log。

    $env:E1B04A_RUN='{B['prior']}'
    $env:E1B04B_RUN='{PARENT}'
    $env:E1B04C_RUN='{CR.name}'
    $env:E1B05_RUN='{r.name}'
    $env:CHECK_C_OUTPUT='yes'
    $env:CHECK_05_OUTPUT='yes'
    $env:PYTHONPATH="$PWD\\src"
    .\\.venv\\Scripts\\python.exe -B -m pytest -q -p e2e.e1b05.historical_tests

执行期间首次初始化把不同盘符的技能路径当作仓库相对路径，未进入正式运行。改为单独的 skill_hashes.json。正式批第一次预检遇到服务忙，未提交。分析阶段修正同名采样索引列，独立复算阶段修正分块读取时的设计编号类型。上述重试未修改任何优化状态、接收机定义或实仿输入输出。"""
    (v/'validation.md').write_text(txt,'utf8')

def narrative(v):
    assert read(v/'experiment_manifest.json')['run_id']=='E1B05_20261229T080957Z_8c300'
    def t(k):return csv(v/(k+'.csv'),low_memory=False,dtype={'design':str})
    sources=[]
    def tab(src,headers,rows):
        s=table(headers.split(),list(rows))
        sources.append(dict(headers=headers,files={n+'.csv':sha(v/(n+'.csv')) for n in src.split()},sha256=hashlib.sha256(s.encode()).hexdigest()))
        return s
    paired=t('paired_04c_05_comparison').query("iteration==50 and cohort=='test' and mode=='C_TG'").sort_values('slot')
    z=t('receiver_transfer').query("cohort=='test'").sort_values(['design','slot','iteration'])
    u=z.query("design=='05' and iteration==50")
    stats=t('paired_group_summary')
    decom=t('calibration_gain_decomposition').query("iteration==50 and cohort=='test'").sort_values('slot')
    a0=t('checkpoint_ablation').query("cohort=='test' and design=='05' and path=='P3' and iteration==50")
    q=t('iteration_improvement').query("design=='05' and cohort=='test' and mode=='C_TG'").set_index(['slot','start','end'])
    five=z.query("slot==5 and design=='05'").set_index('iteration')
    old=z.query("slot==5 and design=='04C'").set_index('iteration')
    groups=t('summary_regular_difficult_full').query("design=='05' and metric=='strategy' and iteration==50 and cohort=='test'")
    fig=t('figure_sources')
    def pic(n):
        row=fig[fig.figure==n].iloc[0]
        return f'![图 {n:02d}　{row.title}]({row.file})'
    report=f"""# 动态校准让六个 CTLE 的误差都降低了，固定接收机下结论反转

E1-B-05　·　CTLE-IND　·　{read(v/'experiment_manifest.json')['run_id']}

**主要发现**　以第 50 步、相同 C_TG、相同正式测试流比较，05 的六个电路都超过工程改善门槛。P3 六路等权平均 MSE 从 0.07499952 降到 0.03375027，降幅 **55.00%**。先算每个电路相对改善率再平均为 **27.74%**。两种平均的分母不同。全新确认组的均值降幅为 55.05%。

**使用条件**　F 下六路全部退化。05 对校准增益的依赖明显增加。005 改善最多，同时用满偏置电流，001、004、006 距上侧电源轨只有约 11–12 mV。建议把增益能力和摆幅余量放到下一阶段验证的首位。

P3 只表示真实晶体管级 Spectre AC 驱动的离线 PAM4 性能。功耗和 OP 来自 DC。本次未做晶体管级 PAM4 瞬态仿真。眼图和 BER 均限于无附加噪声、无抖动的有限序列。

## 一　先看异常样本与分布

独立单位是 6 个初始电路。步数、三条码型、重复评价都没有增加独立电路数。采用 1.5 IQR、MAD 稳健 Z 绝对值大于 3.5、单例平方占比和逐一留出。MAD 为零时不给不同于中位数的值虚构 Z，改看 IQR、原值与计数。小组仅作描述。

005 占终点策略收益平方和的 **93.96%**，占绝对预测误差平方和的 56.47%，占相对起点变化量误差平方和的 95.16%。策略收益稳健 Z 为 26.89，002 也达 6.13。去掉 005 后平均收益仍为 0.011604，幅度明显收缩。逐一去掉任一电路均不改变六路平均收益的符号。所有主结果保留原样本。

{tab('summary_regular_difficult_full','组别 样本 平均收益 中位数 最小值 最大值 留出电路 剩余数 留出后均值',([tag,int(x.n),f'{x["mean"]:.6f}',f'{x["median"]:.6f}',f'{x.minimum:.6f}',f'{x.maximum:.6f}',f'{int(y.removed):03d}',int(y.remaining),f'{y["mean"]:.6f}'] for tag,g in groups.groupby('group') for x,y in [(g.iloc[0],g.iloc[1])]))}

[分位数和异常标记](outlier_analysis.csv) · [逐个留出](leave_one_out.csv) · [分组统计](summary_regular_difficult_full.csv)。离群检查还覆盖增益、功耗、幅度、切换、边界与前向差异。仅 6 个起点，不作显著性推断。

{pic(33)}

## 二　统一接收条件的配对结果

表中改善为 (04C−05)/04C，功耗单位 mW。每个电路、每个评价组的误码分母是 98,304 bit。判决 MSE 按三个种子等权汇总，位错误数按种子相加。

{tab('paired_04c_05_comparison','电路 04C 05 改善 04C功耗 05功耗 04C误比特 05误比特',([f'{x.slot:03d}',f'{x.mse_04C:.7f}',f'{x.mse_05:.7f}',f'{x.improvement_pct:.2f}%',f'{x.power_mW_04C:.4f}',f'{x.power_mW_05:.4f}',int(x.total_errors_04C),int(x.total_errors_05)] for x in paired.itertuples()))}

{pic(2)}

以 04C 优化得到的电路为参照，在 P3 上切换接收机后，策略收益会反转。F 和 F_AC0 都冻结了初始增益，无法吸收幅度变化。R 与 C_TG 的结果十分接近。在当前链路和码型中，重新估计截距没有显示稳定的附加价值。

{tab('paired_group_summary','码型 接收机 04C均值 05均值 均值降幅 严格改善数 工程改善数',([x.cohort,x.mode,f'{x.mean_old:.7f}',f'{x.mean_new:.7f}',f'{x.pct_of_means:.2f}%',x.strict,x.engineering] for x in stats.query("group=='Full' and iteration==50 and (cohort=='test' or mode=='C_TG')").itertuples()))}

在相同步数上，A 为 04C/F，B 为 04C/C_TG，C 为 05/C_TG。先换接收机，再换轨迹。平均 A−B 为 0.01084446，B−C 为 0.04124926，合计 A−C 为 0.05209372。按总量分别占 20.82% 和 79.18%。该顺序将两项交互留在第二项。优化同时改变了时刻、增益处理和零偏置约束，不能归为单独的时刻效应。逐行恒等式残差小于 1e−13。

{tab('calibration_gain_decomposition','电路 A−B 相对A B−C 相对B A−C 相对A',([f'{x.slot:03d}',f'{x.receiver:.7f}',f'{x.receiver_pct:.2f}%',f'{x.strategy:.7f}',f'{x.strategy_pct:.2f}%',f'{x.total:.7f}',f'{x.total_pct:.2f}%'] for x in decom.itertuples()))}

{pic(11)}

第 1 步的 003、004、005、006 存在负策略收益，保留在[全部配对表](paired_04c_05_comparison.csv)。共同检查点用固定六路集合，第 15 步只有 005，第 40 步只有 001、002、005。工程持平区间为绝对变化不超过 max(1e−6, 0.001×参考 MSE)。全程逐点的主比较见[分组配对](paired_group_summary.csv)。

{tab('iteration_improvement','电路 0→20 0→50 20→50 最佳已验步 终点退化',([f'{i:03d}',*[f'{q.loc[(i,b,e),"improvement_pct"]:.2f}%' for b,e in [(0,20),(0,50),(20,50)]],int(q.loc[(i,0,50),'best_step']),f'{q.loc[(i,0,50),"final_degradation_pct"]:.2f}%'] for i in range(1,7)))}

## 三　电路条件、梯度与接收机

原始 SI 参数、拓扑、模型、频网、物理传播、随机流规则、搜索与量化范围、判决门限均继承 04C。04C 固定 F，05 从原始第 0 步重新优化。自动化版本从 2.1.0 升至 2.4.0，协议仍为 2，CTLE-IND 网表、OCEAN、端口映射及工况相符，因而未宣称软件环境逐字节相同。新增 40711–13 在轨迹和矩阵封存之后才生成，并在两臂共享。

Model C V2 C6 A4、seed 42、epoch 3 保持冻结。56 GBd Gray PAM4 通过周期矩形保持、20 GHz 二阶 Butterworth 和 CTLE 连续级联。每 UI 取 8 点，最终一次判决。P1 为 M3 连续模型，P2 为模型 1,201 点有限频带投影，P3 为对应 Spectre AC。P2、P3 同用实 DC、复数三次插值、80–100 GHz 渐消和周期边界。序列、索引和处理见[协议](protocol.md)。

每次以 40401 的 4,096 个有效符号扫描 73 个位置。每个位置直接计算 a=Σxy/Σy²，禁止去均值，仅接受负增益，偏置严格为零。先取最小校准 MSE 的位置，再在固定分支上通过解析增益与 40402 波形两路求导。最佳及次佳位置、无效原因、能量检查均已保存。无增益裁剪。原 F 和 F_AC0 使用完整精度冻结参数。

共 306 个状态、512 次实际候选重校准、300 次接受、212 次因下降不足拒绝。每次试探按实际投影及 W/L 量化后的电路重算。第 1 步只尝试 0.01。三档连续差分共 945 条，固定分支 Richardson 最大绝对差 1.63×10⁻⁹ 以内。扰动没有改变最优分支。前向误差最大 3.06×10⁻¹² 以内。W/L 网格跳变单独记录。

**只有 005 改变了模型校准位置。** 第 2 步 1.625→1.500 UI，训练损失 0.614669→0.571403，梯度余弦 0.984。第 22 步 1.500→1.375 UI，损失 0.228570→0.223482，梯度范数从 0.191 升到 1.647，方向余弦降为 0.406，次佳差仅 0.002988。两次都无需回退，未观察到来回振荡。局部分支导数正确，跨分支仍可能突变。

{pic(8)}


## 四　增益补偿是否掩盖了物理代价

以下为 05 终点 P3。只调时刻保持原 F 增益和截距，只调增益保持 F 时刻并采用无截距解。后两列为各自重新校准。消融没有进入优化。

{tab('checkpoint_ablation','电路 F 只调时刻 只调增益 C_TG R',([f'{x.slot:03d}',*[f'{y:.7f}' for y in [x.F,x.time_only,x.gain_only,x.C_TG,x.R]]] for x in a0.itertuples()))}

001、002、003、004 和 006 的终点用原时刻重新定增益即可达到 C_TG 的 MSE。005 同时需要重定时和重定增益。PAM4 输入按符号电平归一化，RMS、峰峰值、主抽头与眼高不能直接视为芯片电压。P3 终点幅度和静态工作点如下，RMS 降幅相对各自第 0 步，负数表示增大。

{tab('receiver_transfer','电路 RMS 降幅 |a| 增益dB 共模V 上侧mV 最小VDS余量mV',([f'{x.slot:03d}',f'{x.rms:.4f}',f'{x.rms_drop_pct:.2f}%',f'{x.gain_abs:.3f}',f'{x.gain_db:.2f}',f'{x.vout_cm_v:.4f}',f'{x.upper_mV:.2f}',f'{x.min_margin_mV:.1f}'] for x in u.itertuples()))}

001、002 和 005 的原始 RMS 分别减少 38.53%、41.65%、31.02%，对应 |a| 上升 59.03%、71.48%、45.96%。001 的 6.94 倍为本批终点最高。未发现分母接近零、增益溢出或终点绝对增益触发全组六例的离群判据。理想补偿需求已明显增加，能否在真实噪声、输入范围和带宽下实现尚无证据。

{pic(9)}

## 五　四组关键电路

### 005 的性能反转与代价

P1 初始 1.625 UI，P3 从一开始就选择 1.500 UI。P3 首次观察到 1.375 UI 在第 20 步，实际切换只能定位在 15 至 20 步间。表中功耗、时刻、ISI 和误比特数均为 05。

{tab('receiver_transfer','步数 04C_MSE 05_MSE UI 功耗mW ISI 误比特数',([it,f'{old.loc[it,"mse"]:.7f}',f'{x.mse:.7f}',f'{x.time:.3f}',f'{x.power_mW:.4f}',f'{x.isi:.5f}',int(x.total_errors)] for it,x in five.iterrows()))}

04C 在 15 步达到已验最低值，50 步反弹 5.09%。05 在后续所有已验点继续下降。W 从 2.40 μm 下降到 2.16 μm，全程未到 2.70 μm。每支偏置电流从 1.457 mA 增至 1.500 mA 上限，终点功耗约为 04C 的 2.05 倍。最小眼高由第 15 步的 −0.194 增至 0.637，最小离散眼宽由 0 增至 0.250 UI。第 40 步首次观察到正式组零误码，终点也是 0/98,304，有限 BER=0。其终点 MSE 和 ISI 仍居六路最高，且耗电最大。在加入噪声或限制功耗后仍可能是困难样本。

{pic(16)}

{pic(31)}

### 003 对相位敏感，但改善没有依赖移位

模型和 P3 始终取 1.250 UI。P3 |a| 从 5.322 变为 4.888。起点 MSE 已为 0.014983，ISI 0.002975。终点前后各偏移 0.125 UI 并在该位置重校增益，MSE 为 0.046651 和 0.075822，高于最佳位置的 0.011556。相对 04C，05 终点 28 GHz 增益由 −10.47 变为 −9.68 dB，功耗从 0.6712 增至 0.6994 mW，显示电路路径确有改变。两条轨迹的终点眼高 1.5551→1.5729，离散眼宽均为 0.375 UI，ISI 0.002435→0.002296。起点眼宽有 0.500 UI，优化 MSE 时损失了部分水平裕量。

### 004 和 006 的取舍

在两代轨迹的 P3/C_TG 终点都是 004 的 MSE 更小。05 的 004 与 006 差约 0.000048，超过工程持平带。006 降低约 17.45% 的功耗，但离散眼宽由 004 的 0.375 缩至 0.250 UI。二者与 001 都在跨两代全部已验点的功耗与 MSE 非支配集合中。判别仅依据这两个目标。相位为 28 GHz 主值，群时延由展开相位求导，峰值为扫描网格上的最大值。

{tab('receiver_transfer','代次 电路 主抽头 ISI 低频dB 28GHz_dB 峰值dB 峰频GHz 相位° 群延迟ps',([x.design,f'{x.slot:03d}',f'{x.main:.5f}',f'{x.isi:.6f}',f'{x.low_db:.2f}',f'{x.gain28_db:.2f}',f'{x.peak_db:.2f}',f'{x.peak_hz/1e9:.3f}',f'{x.phase28_deg:.1f}',f'{x.gd28_ps:.3f}'] for x in z.query("iteration==50 and slot in [4,6]").itertuples()))}

004 幅度变化有限，006 相对起点的低频增益降低约 1.64 dB，RMS 降低 13.69%。两者上侧余量都很小，MOS 的 VDS−VDSAT 为正仍不能保证动态摆幅。

006 第 21–50 步 W 和 L 都没有移动。04C 对应两维的梯度平方贡献为 44.47% 和 54.69%，05 为 3.53% 和 10.20%。同期回退数从 101 降至 61，实际步长中位数从 0.000076 增至 0.002163。全程 W/L 实际变化次数分别从 4/6 变成 6/6。其他维度仍能前进，几何格点停滞保留。[参数统计](parameter_comparison.csv)

{pic(28)}

### 001 和 002 的省电来源

偏置分别从 111.35、553.14 μA 降至 100.00、486.66 μA。相对起点功耗下降 10.19%、12.02%，低频增益下降约 2.51、2.86 dB。相对 04C 终点，两者同时获得较低功耗和较低 MSE。原轨迹在工程容差内没有与新终点相同性能的点，不能给出严格等 MSE 的节能率。002 首次观察到正式组 0/98,304 从第 30 步提前到第 20 步。001 的偏置已触及下界，还应检查 11.35 mV 上侧余量和 16.82 dB 补偿需求。[等性能检查](matched_power.csv)

## 六　代理可靠性与校准迁移

05 的 C_TG 下，40 个相邻验证区间中有 39 个方向一致，按工程容差也是 39 个。唯一严格方向分歧在 004 第 5→10 步，P1 改善约 0.000326，P3 约增 0.000004，后者在持平带内。04C 的同模式严格方向一致 40/40。这里评价从一个已验点到下一个已验点的变化，无法验证所有未采样步的真实梯度。

05 在共同第 20、50 步的 C_TG 绝对误差均值分别为 0.001296 和 0.000632，对应 RMSE 为 0.001976 和 0.000720。04C 同接收机终点 MAE 为 0.002196，04C/F 则为 0.000548。因而新增的接收校准并不普遍降低代理误差。终点六例 P1 均低估 P3，其中三例有限频带差与模型差异部分抵消。

{tab('receiver_transfer','电路 P1−P2 P2−P3 e₅₀ e₅₀−e₀ e₅₀−e₂₀ 增益差 直迁代价',([f'{x.slot:03d}',*[f'{y:+.7f}' for y in [x.p1_p2,x.p2_p3,x.e,x.e_minus_0,x.e_minus_20]],f'{x.gain_error_pct:+.3f}%',f'{x.transfer_cost:+.7f}'] for x in u.itertuples()))}

这里 e=P1−P3，e 的差代表变化量预测误差，各点没有累加。05 的 P1/P3 在 43/46 个位置选择相同时刻，04C 为 44/46。05 仅 005 的第 0、1、20 步不同。第 20 步 P1 为 0.232343，同 P1 校准的 P3 为 0.238802，P3 独立校准为 0.227790。共同校准残差约 −0.006459，迁移代价约 +0.011012，两者部分抵消。第 1 步迁移代价约 +0.024335。终点时刻全匹配，绝对增益相对误差均值约 0.306%，最大直迁相对损失约 0.85%。可用于初值，建议在接收端重校。负迁移代价可能来自校准与测试码型不同。

模型与 P3 一致选择六路第 50 步为 05 已验最佳步，选步 regret 均为零。终点模型却把 006 排第一，P3 为 004，按模型选择的额外 MSE 为 0.00004795，约 0.61%。[全步排名](rank_agreement.csv) · [迁移明细](receiver_transfer.csv) · [频响误差](frequency_comparison.csv)

{pic(15)}

## 七　执行验收与下一阶段

Worker 单一实验额度 40，实际新增 40、成功 40、失败 0、未决 0。05 共 46 个验证点，含 6 个历史起点。04C 对照沿用全部 46 个历史点，合计 86 个唯一真实作业。每个点检查 100 kHz 至 100 GHz 共 1,201 个频点，以 (Vop−Vom)/(Vip−Vim) 独立重建。服务端每个结果均报告 SFE-1131 四次、SPECTRE-8059 两次、SPECTRE-8282 两次，接口仅提供代码和计数，无法据此排除所有电路风险。数值和历史 OP 检查通过，动态电气可行性未验收。

10,764 条独立记录全部通过，MSE 最大差 7.08×10⁻¹⁴ 以内，误比特数逐条一致。正式、历史确认、全新确认三组在第 50 步的 05/C_TG 六路均为 0/98,304 bit 每路每组。无法由此推断低至 10⁻⁹ 或 10⁻¹² 的真实 BER。

**建议**　接收端可重校时采用 C_TG 作为主目标，保留 F、F_AC0 作固定部署压力测试，R 检查偏置。若硬件冻结增益，应以 F 验收，不能直接沿用 05 的胜出结论。下一阶段先在 CTLE-IND 上按实际接收机的可调增益、输入噪声和摆幅预算做约束对照。对 005 扫功耗预算，对 001/002 验证幅度下限，对 004/006 做代表性瞬态和负载检查，对 003 做时钟相位裕量检查。先取得真实前端规格再定阈值，不宜按这六个样本倒推通用限制。

[运行说明](README.md) · [自动化记录](automation.md) · [独立复算](validation.md) · [最终参数](final_candidates.csv) · [上传清单](UPLOAD_GUIDE.md)

## 八　图集与数据索引

正式测试流用于图中性能评价。模型曲线覆盖逐步数据，AC 标记只表示实际验证点。图中 RMS 及符号幅度都对应归一化输入。图表来源和摘要见 [figure_sources.csv](figure_sources.csv)。
"""
    for row in fig.itertuples():
        if row.figure not in [2,8,9,11,15,16,28,31,33]:
            report+=f'\n### 图 {row.figure:02d}　{row.title}\n\n{pic(row.figure)}\n'
    write(v/'report_tables.json',sources)
    return report

def webpage(v,md):
    (v/'final_report.md').write_text(md,'utf8',newline='\n')
    content=markdown.markdown(md,extensions=['tables','toc','sane_lists'],extension_configs={'toc':{'slugify':lambda s,sep:'s'+hashlib.sha256(s.encode()).hexdigest()[:8]}})
    assert content.count('<table>')==len(read(v/'report_tables.json'))
    nav=''.join(f'<a href="#{k}">{t}</a>' for k,t in re.findall(r'<h2 id="([^"]+)">([^<]+)</h2>',content))
    data=csv(v/'cross_evaluation.csv',dtype={'design':str},low_memory=False)
    values={}
    for (mode,cohort,it,slot),g in data.groupby(['mode','cohort','iteration','slot']):
        assert len(g)==2
        a0=g.set_index('design').loc['04C'];a1=g.set_index('design').loc['05']
        key=mode+'_'+cohort+'_'+str(it)
        values.setdefault(key,[]).append([f'{slot:03d}',a0.candidate_uid,a0.mse,a1.mse,100*(1-a1.mse/a0.mse),a1.time,a1.gain,a1.power_mW,int(a1.total_errors)])
    assert len(values)==135
    page="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>动态校准与 CTLE 电路优化 | E1-B-05</title><style>
*{box-sizing:border-box}body{margin:auto;background:#f2f6f9;color:#21394d;font:16px/1.85 'Microsoft YaHei',sans-serif}
main{max-width:1140px;margin:20px auto;background:white;padding:clamp(16px,4vw,55px);border-top:5px solid #067b76}
h1{font-size:clamp(24px,3vw,36px);line-height:1.4}h2{font-size:23px;border-top:1px solid #b6cbd7;padding-top:24px;margin-top:50px}
h3{margin-top:2em}a{color:#126694;text-decoration-thickness:1px;text-underline-offset:4px}
img{width:100%;height:auto}table{display:block;overflow:auto;border-collapse:collapse;font-variant-numeric:tabular-nums;margin:1em 0;font-size:14px}
td,th{padding:7px 12px;text-align:right;white-space:nowrap;border-bottom:1px solid #d5dfe6}tr:nth-child(even){background:#f4f8fa}
th{background:#21455c;color:white}section{padding:16px;background:#e9f5f3;border-radius:10px}select{padding:6px;background:white;border:1px solid #649692;margin-right:12px}
nav a{display:inline-block;margin-right:1em;font-size:14px}summary{cursor:pointer}strong{color:#007265}
@media print{body,main{background:white;margin:0;padding:0}table,img{break-inside:avoid}nav,section{display:none}}
</style><main><nav>__NAV__</nav>
<section><strong>P3 配对查询</strong>　<select id="mode"><option>C_TG</option><option>F</option><option>R</option><option>F_AC0</option><option>C_TRANSFER</option></select>
<select id="cohort"><option value="test">正式测试</option><option value="confirm">历史确认</option><option value="fresh">全新确认</option></select>
第 <select id="step"><option selected>50</option><option>40</option><option>30</option><option>20</option><option>15</option><option>10</option><option>5</option><option>1</option><option>0</option></select>步
<table><thead><tr><th>电路</th><th>04C MSE</th><th>05 MSE</th><th>改善</th><th>05 UI</th><th>05 增益</th><th>05 mW</th><th>05 误比特</th></tr></thead>
<tbody id="compare"></tbody></table><small>点击 MSE 查看原始作业收据。每行每组共 98,304 bit。15、40 步只列出实际检查点。</small></section>
__CONTENT__</main><script>
const data=__VALUES__, el=k=>document.getElementById(k)
function update(){
 const key=['mode','cohort','step'].map(k=>el(k).value).join('_')
 el('compare').innerHTML=data[key].map(([s,c,x,y,g,t,a,w,b])=>`<tr><td>${s}</td><td><a href="spectre_receipts/04C/${c}.json">${x.toFixed(7)}</a></td><td><a href="spectre_receipts/05/${c}.json">${y.toFixed(7)}</a></td><td>${g.toFixed(2)}%</td><td>${t.toFixed(3)}</td><td>${a.toFixed(4)}</td><td>${w.toFixed(4)}</td><td>${b}</td></tr>`).join('')
}
for (let k of ['mode','cohort','step'])el(k).onchange=update
update()
</script></html>"""
    page=page.replace('__CONTENT__',content).replace('__NAV__',nav).replace('__VALUES__',json.dumps(values,allow_nan=False))
    (v/'final_report.html').write_text(page,'utf8',newline='\n')
    for x in read(v/'report_tables.json'):
        for n,h in x['files'].items():check(v/n,h)
    blocks=re.findall(r'(?m)^\| .*(?:\n\| .*)+',md)
    assert [hashlib.sha256(x.encode()).hexdigest() for x in blocks]==[x['sha256'] for x in read(v/'report_tables.json')]
    cmd=['node',str(ROOT/'tests/check_05_report.js'),str(v)]
    res=subprocess.run(cmd,capture_output=True,text=True)
    (v/'browser_test.log').write_text(res.stdout+res.stderr,'utf8')
    if res.returncode:raise RuntimeError(res.stderr)
    print(res.stdout,flush=True)

def guide(v):
    local=sorted(OPTIONAL)
    must=sorted(p.name for p in v.iterdir() if p.is_file() and p.name not in OPTIONAL)
    text="""# GitHub 审查清单

尚未执行 git add、commit、push 或打包。保留本地所有文件与历史结果。

## 代码和文档

从仓库根选择 E2E/e1b05.py、E2E/configs/e1b05/formal.json、E2E/docs/e1b05/*.md、E2E/src/e2e/e1b05/*.py、E2E/tests/test_e1b05.py、E2E/tests/test_e1b05_results.py、E2E/tests/check_05_report.js。复用依赖见 source_manifest.csv。独立复算不依赖训练模型、自动化服务、原始 NPZ 或虚拟机。

## 本批复核目录

保留以下文件，另含本清单、FILES.csv、checksums.sha256、figures/*.png 和 spectre_receipts/{04C,05}/*.json。保持相对目录、编码和原始换行。收据仅列作业标识、数值条件和状态，发布前按仓库要求再检查本机路径等信息。

""" + '\n'.join('- '+k for k in must) + """

## 仅留本地

""" + '\n'.join('- '+k for k in local) + """

精简后可用 checkpoint_receivers.csv 完成独立复算。完整时间序列图保留，相关明细 CSV 只在本地。FILES.csv 的 local 表示可省略，optional_local.json 供脚本核查。精简上传时用 python -B recompute.py 校验文件并复算，直接用整目录校验工具会列出已省略的本地项。

排除整个 runs、历史原始回传目录、所有权重、逐轮优化明细、训练批记录、.npz、临时文件、缓存和无关工程。不可发布 PDK、授权信息、私密凭据、虚拟机文件。上传前逐项检查内容、已跟踪和暂存文件、待推送提交及归档，遵循根 AGENTS.md。"""
    (v/'UPLOAD_GUIDE.md').write_text(text,'utf8')

def report(r):
    dest=ROOT/'review/e1b05'/r.name
    dest.parent.mkdir(parents=True,exist_ok=True)
    assert not dest.exists() and not (r/'review_receipt.json').exists()
    v=r/('release_'+uuid.uuid4().hex[:6])
    v.mkdir()
    collect(r,v)
    support(r,v)
    plot(v)
    webpage(v,narrative(v))
    guide(v)
    for x in csv(v/'figure_sources.csv').itertuples():
        check(v/x.file,x.sha256)
        for n,h in zip(x.sources.split('|'),x.source_hashes.split('|'),strict=True):check(v/n,h)
    assert all((v/p).is_file() for p in OPTIONAL)
    save([dict(path=p.relative_to(v).as_posix(),size=p.stat().st_size,sha256=sha(p),
          category='local' if p.name in OPTIONAL else 'review') for p in sorted(v.rglob('*')) if p.is_file()],v/'FILES.csv')
    seal(v)
    verify(v)
    reduced=r/('review_test_'+uuid.uuid4().hex[:6])
    shutil.copytree(v,reduced,ignore=shutil.ignore_patterns(*OPTIONAL))
    for folder in [v,reduced]:
        s=(folder/'final_report.md').read_text('utf8')
        for k in re.findall(r'\]\(([^)]+)\)',s):assert (folder/k).is_file(),k
        subprocess.run(['node',str(ROOT/'tests/check_05_report.js'),str(folder)],check=True)
    subprocess.run([sys.executable,'-B',str(reduced/'recompute.py')],check=True)
    v.rename(dest)
    verify(dest)
    entries=[dict(path=p.relative_to(dest).as_posix(),size=p.stat().st_size,sha256=sha(p)) for p in sorted(dest.rglob('*')) if p.is_file()]
    write(r/'review_receipt.json',dict(run_id=r.name,created=now(),reduced_test=True,files=entries))
    print('Sealed',dest,len(entries),sum(q['size'] for q in entries),flush=True)

