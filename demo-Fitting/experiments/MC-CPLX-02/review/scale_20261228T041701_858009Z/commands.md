# 本次主要命令

按实际步骤记录。audit 分配新 ID，重跑时用新 ID 替换历史编号。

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
