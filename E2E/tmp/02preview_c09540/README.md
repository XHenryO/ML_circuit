# E1-B-06C-02A · E1B06C02A_20261230T031303Z_bb6e09

## 启动和恢复

Linux 仅在需要检查时执行

```bash
cd /mnt/hgfs/Inverse-main
bash infra/E1-INFRA-08/linux/status.sh
```

若服务未运行且共享目录已经挂载，执行 `bash infra/E1-INFRA-08/linux/start.sh`。已在线时直接复用，不需要另启共享服务。不要启动第二个 Worker。

Windows 在确认准备好进行真实仿真后执行以下两行。中断后原样重用。

```powershell
Set-Location 'D:\git_ML_circuit\E2E'
.\.venv\Scripts\python.exe -B .\e1b06c02a.py simulate --run E1B06C02A_20261230T031303Z_bb6e09 --execute
```

检查 Windows 已落地的结果

```powershell
.\.venv\Scripts\python.exe -B .\e1b06c02a.py status --run E1B06C02A_20261230T031303Z_bb6e09
```

ACCEPTED EXPORTS 16/16 表示全部仿真和提取成功。另看 PHYSICAL VALID，终态失败也可以分析。PENDING 或 INTENT 需用同一个 simulate 命令续收。状态未知时不要创建新 ID。台账冲突须先核查原作业。命令和回执目录在 runs/e1b06c02a/E1B06C02A_20261230T031303Z_bb6e09，其中 spectre/results/<candidate_uid> 保存逐作业原始数据，spectre/events.jsonl 为客户端事件。Linux 原始日志目录按 job_receipt.json 中的 run_id 和 job_id 确定，详见 methods.md。

全批次终态后在同一 PowerShell 环境作一次性后处理

```powershell
.\.venv\Scripts\python.exe -B .\e1b06c02a.py finish --run E1B06C02A_20261230T031303Z_bb6e09
```

正式报告位于 review/e1b06c02a/E1B06C02A_20261230T031303Z_bb6e09/final_report.html。离线报告位于独立的 _offline 目录。运行 `python -B recheck.py` 可从本复核目录检查结果，仅使用 NumPy、pandas、SciPy。FILES.csv 是复核内容索引，upload_manifest.csv 仅列建议范围。两份索引和 checksums.sha256 不递归索引自己。
