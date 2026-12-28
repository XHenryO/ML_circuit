# E1-B-04A　离线验收记录

运行 E1B04A-20261228T101842Z-836aa，2026-12-28 UTC。使用 E2E/.venv 的 Python 3.13.13。固定输入 131 项，提交号、所有序列校验、模型和软件版本详见同编号 review 下的 experiment_manifest.json、inputs.json、model_registry.json 与 resolved_config.json。阶段命令和代码签名见 runs 下的 logs/。所有真实作业尚未执行。

## 检查过程

- 选样前检查历史开发数据与 E1-B-03，封存后按 prepare、predict、export-spectre、verify-offline、report、verify、status 顺序复核。部署候选清单 SHA-256 为 96308d7eeef7ab6fd5ecc300507598420a96b348bc59de06f56adb2ec55c5d9a。A1 的 checksums.sha256 文件摘要为 15dd65447282216b97966c47ae97d05ebace538d07502683c6e69525ca625e34。
- 五个 Shell 文件只作 bash -n。24 份网表各自渲染并回读，24 份 OCEAN 内容仅静态生成与解析。验证 Python 语法、适配器、映射、哈希、重试和恢复。测试夹具与真实数据目录分开，禁止通过测试入口启动 Cadence。
- 预检修复测试脚本的一处未用导入。随后补充了 AC 对照表的逐指标来源与缺测断言，发现夹具改写运行号时遗漏了预测 CSV。保留失败记录 runs/e1b04a/E1B04A-20261228T101842Z-836aa/validation_attempt_f40279/pytest.log 和 logs/errors.log。修正夹具后，A3 还要求候选和仿真 UID 成对一致。正式预测、参数、网表及队列未因夹具调整而改变。
- 最终 pytest 38 项通过、2 项明确排除、无失败和跳过。完整参数和每项结果见复核目录 pytest.log。旧 test_guard_and_tail 使用 10 GHz，test_zero_cursor_retained 使用 40 GHz，本轮排除。未启动无关训练或全信道实验。
- 已用复核包的独立 recompute.py 核对文件、6 个起点、24 份网表、126 项差分、144 行接收机测试和 28824 个频点。相同物理时刻 8/64 SPS 的一个代表检查，周期波形和指定相位的相对误差分别为 1.31e−15 与 5.11e−14。
- 当前状态仅 A1 封存。incoming 为空。Linux 进程锁、PDK 及许可证、真实 Spectre/OCEAN、PSF 读取、AC/OP、MOS 区域编码与功耗等待用户本地验证。部署与回传见 [操作指南](spectre_instructions.md)。

## 解释时需复查的个例

- E1B04A_006_POS 在 F 的正向扰动中对“前向变化减一阶变化”的平方误差贡献为 39.8%。保留所有样本。summary_regular_difficult_full.csv 另给出去除标记起点并集后的描述性对照。
- E1B04A_004_RAND 的一阶估计为 −0.000209，但同一梯度流的 V2 完整前向变化为 +0.001555，三个独立测试流平均 +0.001707。换序列前方向已相反。不能仅凭一阶估计把这个有限步长判为改善。
- E1B04A_005_RAND 的 W 和 L 取整后都回到 BASE 格点，其他五维仍变化，实际方向余弦 0.8821。只有 001 和 003 两组 F 的正负位移满足严格对称条件。其他组按实际位移与梯度点积评价。
- E1B04A_003_POS 的独立重校准使时刻提前 1/8 UI，MSE 变化由正转负。真实 AC 返回后先看 6 个新旧 BASE 的一致性，再复查以上个例与 OP、功耗。F 与 R 结果分别解释，三个测试种子合计仍为六个独立起点。

## 复核入口

~~~powershell
Set-Location D:\git_ML_circuit\E2E
$run = 'E1B04A-20261228T101842Z-836aa'
& .\.venv\Scripts\python.exe e1b04a.py verify --run $run
& .\.venv\Scripts\python.exe e1b04a.py status --run $run
~~~

程序按阶段校验先前输入和代码。操作指南的用户执行命令只在 Cadence 虚拟机上使用。复核目录无需外部模型即可用 Python 3.11+、NumPy 和 pandas 运行 recompute.py。

