# MC-CPLX-02　四拓扑联合拟合数据扩容

[报告](review/scale_20261228T041701_858009Z/report.html) · [摘要](review/scale_20261228T041701_858009Z/executive_summary.md) · [独立复核](review/scale_20261228T041701_858009Z/README.md) · [上传说明](review/scale_20261228T041701_858009Z/UPLOAD_GUIDE.md) · [V3 模型](models/V3/scale_20261228T041701_858009Z/registry.json)

本次主命令记录如下。逐次执行信息见 [日志](review/scale_20261228T041701_858009Z/commands.log)。audit 自动分配新 ID，以下 $id 指历史运行。不要用它启动新拟合。中断后对同一个未冻结 ID 再次调用 fit 可恢复，score 可按已完成文件哈希续算。report 只读已有指标生成报告，改动产物后用 verify 重新封存。新实验可直接执行 python -B run.py all，须保留原仓库依赖。本次报告解释对应本次冻结数据。

~~~powershell
Set-Location D:/git_ML_circuit/demo-Fitting/experiments/MC-CPLX-02
$py='D:/git_ML_circuit/demo/.venv/Scripts/python.exe'
$id='scale_20261228T041701_858009Z'
& $py -B run.py audit
& $py -B run.py baseline $id
& $py -B run.py fit $id
& $py -B run.py score $id
& $py -B run.py stats $id
& $py -B run.py models $id
& $py -B run.py plots $id
& $py -B run.py plots $id --cases
& $py -B run.py report $id
& $py -B run.py verify $id
& $py -B "review/$id/recompute.py" --abc D:/git_ML_circuit/demo/dataset_4abc
~~~
