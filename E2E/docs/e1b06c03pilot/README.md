# E1-B-06C-03-PILOT 复现说明

本次为 Model C V2 有限频带复频响接入行为级动态 R2 接收机的仿真结果，尚未进行新参数的 Spectre 验证。

从 E2E 根目录启动 Windows 项目的 .venv。首次运行 prepare，新建独立运行号并建立或只读复用 E1-SHARED-IND4-v1。重试新建运行时使用 prepare --parent 原批次号。后续显式传入同一 --run，既有封存目录只验证。禁止按修改时间选批次。

```powershell
.\.venv\Scripts\python.exe -B .\e1b06c03pilot.py prepare
# 将上一行输出的批次号填入 $run
foreach ($stage in 'train','ends','middle','analysis','report','verify') {
    .\.venv\Scripts\python.exe -B .\e1b06c03pilot.py $stage --run $run
    if ($LASTEXITCODE -ne 0) { break }
}
```

共享数组与配置见 data/shared/E1-SHARED-IND4-v1。shared_inputs.py 对齐初始参数及原始数据，optimize.py 完成连续方案 C，evaluate.py 用共享输入调用原版信道、时钟、同步和打分，analysis.py 生成配对与分组表，figures.py 生成高清图，report.py 运行全套测试与复核后发布。runs 中保存每轮尝试、每次启动和复核日志。review 保存可展示材料、汇总表和原始绘图数据，仅供本地使用。所有报告和数字均属本次固定条件，禁止凭结果换起点或挑选步数。没有电路仿真和提交入口。

