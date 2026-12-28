# SpectreClient 使用说明

Windows 需要 Python 3 和 NumPy。把 `Inverse-main/infra/E1-INFRA-03/client` 加入项目模块搜索路径。下面假定当前目录是 Inverse-main。客户端不需要知道 Linux 路径或工具命令。

```python
from pathlib import Path
import sys
sys.path.insert(0, str(Path("infra/E1-INFRA-03/client").resolve()))
from spectre_client import SpectreClient, ServiceError, SimulationFailed, export_results

client = SpectreClient(project=Path.cwd())
print(client.health())
```

以下示例在获得新预算后会产生一次真实仿真。**当前验收预算已用完**。后续其他实验需先由 Linux 本地操作者明确授权并配置新的累计额度。示例参数采用 SI 制。

```python
p = dict(w_finger_m=1.04e-6, l_m=82e-9, rl_ohm=132.1234567890123,
         rs_ohm=848.7514344324911, cs_f=1.337e-13,
         ibias_a=0.00011134714466838067, ind_h=1.2270914412428872e-9)
exp = client.create_experiment("design01", max_simulations=1)
result = client.simulate("design01", p, candidate_id="point01", audit=True)
print(result.job_id, result.power_w, result.numeric_status)
frequency, H = result.frequency_hz, result.H_complex
print(result.circuit_op, result.mos_op["M2"])
client.close_experiment("design01")
```

| 方法 | 约定 |
|---|---|
| health(timeout) | 观察心跳推进后返回 online。status() 是即时快照，可能过期。probe() 重新检查环境，不申请许可证 |
| create_experiment(experiment_id, max_simulations, topology="CTLE-IND") | 只允许已验证的 CTLE-IND，必须提供预算。get_experiment 查询，close_experiment 关闭，忙时拒绝关闭 |
| submit(experiment_id, parameters, candidate_id=None, job_id=None, audit=False) | 仅等待受理回执，不等待仿真。返回 job_id。调用前持久化意图，建议优化器也先保存 job_id |
| simulate(...) | 受理、等待、校验和回收，默认等待上限 1650 秒 |
| simulate_batch(experiment_id, parameters, candidate_ids=None) | 顺序迭代，遇错停止。list_jobs(experiment_id) 返回已受理 ID |
| get_job(job_id) / wait(job_id) | 状态字典及事件，wait 等待终态。超时不取消。cancel_pending 只取消尚未启动的排队任务 |
| get_result(job_id) / recover(job_id) | 校验并返回结果对象，recover 请求重发原始回传文件，不重新仿真 |
| cleanup_status() | 查询最近的清理记录，无远程修改策略入口 |
| export_results([result], 新目录) | 写入标准 frequency.npy、原始 frequency_raw.npy、ac_response.npz 及参数、工作点、验证和映射 CSV。sample_id 使用 job_id |

experiment_id 与 candidate_id 只用 1 至 64 个 ASCII 字母、数字、下划线和连字符，首字符为字母或数字。job_id 可提前用 uuid.uuid4().hex 生成。本地意图默认保存至用户目录下的 .ctle-spectre-client。客户端中断后使用同一 ID 查询，不能靠重新生成 ID 重试。同一参数允许在新候选中有意复测。默认拒绝 mock 服务的结果。

七个键必须齐全，接受有限的 Python int/float，拒绝 bool、额外字段和路径。W 范围 0.3 至 2.7 µm，步长 10 nm。L 范围 30 至 216 nm，步长 1 nm。RL 为 75 至 600 Ω，Rs 为 50 至 1000 Ω，CS 为 10 至 300 fF，偏置为 100 至 1500 µA，电感为 0.2 至 3.6 nH。不裁剪，不改变离散值。更严格的实验约束应由上游另行检查。

结果包含身份、requested_parameters、effective_parameters、参数和网表摘要、status、起止时间、spectre_time、ocean_time、total_time、警告和 PSF 摘要。AC 字段为 frequency_hz、H_real、H_imag、H_complex、gain_db、phase_deg，审计模式另有 raw_ac。circuit_op 采用工程中的小写 SI 名称，输入输出共模按两端均值计算，电源电流为原始 V0 正端电流取反，power_w 等于 VDD 乘供电电流。mos_op 按 M2、M3 返回 vgs、vds、vth、vdsat、id、gm、gds、gmbs、cgs、cgd、cdb、region。保留电容符号，不自行解释 region。

参数不合法会触发 ValueError。ServiceError 包含 reason 和 job_id，标识通信、预算等问题。SimulationFailed 是其子类，应优先捕获，查看异常的 job 字段及 failure_type，例如 SPECTRE、OCEAN、AC_INCOMPLETE、OP_INCOMPLETE 或 INFRASTRUCTURE。不能把故障自动转换成优化损失。

numeric_op_pass 使用独立的基础合理性检查。VDD 及输入共模分别距 0.9 V、0.5 V 不超过 10 µV，功耗为正，输出共模在零与 VDD 加 10 µV 之间，两支路偏置满足相对 1e-4 或绝对 1e-10 A，两管 ID、gm、gds 为正。该字段未复刻完整设计验收。违反上述约束仍可返回技术上成功的结果，electrical_feasibility 保持 NOT_ASSESSED。

## 使用本次实机结果进行只读联调

在导入客户端后执行以下代码即可读取本次 A1 的原始结果。这里不会创建实验、提交任务或增加仿真次数。已验证的原始回传文件仍保留在服务端。

```python
state = client.health()
if state["online"]:
    print(client.get_experiment("E1_INFRA_03_A")["remaining_budget"])
    j = "ff81f65ca561491fadfab72d53237350"
    r = client.get_result(j)
    print(len(r.H_complex), r.power_w, r.electrical_feasibility)
```

正式重启后建议先查 health 和 get_experiment，重新关联持久的 run_id。对于被通信中断的提交，使用本地意图保存的 job_id 复查。若不确定是否受理，保留原记录供核查，切勿自动分配新 ID 重试。

新授权额度按累计计数。当前已分配 2 个实验、3 次额度，剩余 0。今后新增实验需同时满足 Linux 私有配置中的 lifetime_experiments、lifetime_simulations 和 max_per_experiment，保留账本。当前客户端不能远程变更这些配置。
