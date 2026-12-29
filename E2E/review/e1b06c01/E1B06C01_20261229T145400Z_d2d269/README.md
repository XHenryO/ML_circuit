# E1-B-06C-01 离线验收与重跑

实验仅限历史 AC、冻结 V2 与行为级通信。无需启动虚拟机。正式报告可双击 final_report.html，HTML 内所有图及样式均内嵌。相邻 CSV 可供进一步核对。所有路径以 E2E 为根。报告文字讨论本批次冻结的数值，改模型或实验设计后需重写解读并重新登记。

## 仅使用 review

在批次目录用 Python 与 NumPy、pandas 运行以下命令。绘图还需 Matplotlib 及一个可用的中文字体。

    python -B recheck.py
    python -B figures.py ../replotted

第一条核验哈希，按配对重复重算每个候选的 MSE、锁定数、错误位数、单步与方向差值、导数外推、B/C 前向和定时项分解、相位误差与名次。仅检查表格和摘要。仅有 review 不能验证任意新参数的频响或重建每次闭环时域样点。第二条命令输出到新目录。不要覆盖封存文件。

## 本地原仓库

使用 E2E 已配置环境。查看已封存批次时只需执行 verify。

    $py = '.\.venv\Scripts\python.exe'
    & $py -B e1b06c01.py verify --run E1B06C01_20261229T145400Z_d2d269

完整复现用新编号。init 创建新目录并打印编号，重试时可以附加 --parent 和原编号。断点恢复从首个尚未封存的阶段开始。

    & $py -B e1b06c01.py init
    $id = '替换为新编号'
    foreach ($s in 'baseline','hard','soft','fd','gradients','steps','closed','analysis','report','verify') {
        & $py -B e1b06c01.py $s --run $id
        if ($LASTEXITCODE -ne 0) { break }
    }

入口逐段写入 status.json、source.json 和 checksums.sha256。封存阶段和已引用代码只读。所有代码及数据版本见 resolved_config.json、source_manifest.csv 和 input_audit.csv。commands.log 留在 runs。full pytest 通过 05 已有的离线历史插件加载早期安装快照，不向仿真队列发请求。

## 读代码的顺序

1. init.py 核四批次和参数映射，baseline.py 复现 06B。feedback.py 直接调用 06B 的 track、synchronize、score。
2. hard.py 的 Bank 管理复频谱与 8 条相关噪声，detector 调用 06B 的判决和投票。roots 对符号变化括区。soft.py 实现平滑概率、开发选择和 PyTorch 鉴相。
3. plant.py 从物理参数生成 M3 的连续读出、增益、噪声和期望损失。autodiff.py 以独立 Torch 计算图生成七维梯度。fd.py 用 SciPy 路径交叉验证。
4. gradients.py 导出分量和开发闭环对照。steps.py 只试一步，沿用 05 实际调用的 04B move 和 search。closed.py 冻结候选再运行，配对原始逐次结果在 runs/本实验/编号/pieces/P路径_哈希前24位/trials.csv。索引为 closed/parts.csv。
5. compare.py、case006.py 与 bench.py 做配对统计、006 回放与独立进程计时。publish.py 整理精简表并把包含空值的命中标志数值化再重算汇总。report.py 生成可移交版本。

## 表格约定

case 形如 05_006_05，design 和 snr 以字符串读取。P2 新点用 candidate 连接 candidate_registry.parameter_hash。origin 和接收表的 case 表示来源起点，真实身份由哈希决定。parameter_perturbations 的 parameter_hash 是更新前，candidate 是更新后。原始七参数和向量顺序为 W、L、RL、RS、CS、Ibias、Lind，单位 m、m、Ω、Ω、F、A、H。使用 float_precision='round_trip' 读 CSV。

AG 表示 A-G。mode=unit 是固定步长，history 是实际搜索，后者 scale=0 仅是分组编码，实际步长看 alpha。percent 为逐点 MSE 下降百分比，pp 为两方法的百分比之差。prediction_hit 用梯度点积，proxy_hit 用实际重新求根的代理损失差。正负方向表 actual 为正侧减负侧，负值表示正侧更好。paired_draws 按噪声重复编号汇总，每行跨三条码型和八初相。统计单元是配对重复或起始电路，不能用全部初相替代独立次数。

runs 内的 proof、diag、check006、compile 和 pending 前缀为本地调试、核验或缓存。正式汇总以 review 为准。源文件和复核材料由 upload_manifest.csv 列明。历史模型、完整运行数据和工作区缓存均不在上传范围。
