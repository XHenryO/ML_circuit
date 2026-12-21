from pathlib import Path
import json,pandas as pd
home=Path(__file__).resolve().parents[1]
a=home/'archive/migration'
m=pd.read_csv(home/'migration_manifest.csv')
for n,key in [('retained','retain'),('excluded','drop_pyc')]:m[m.action==key].to_csv(a/(n+'.csv'),index=False)
res=json.loads((a/'after.json').read_text())
assert res==json.loads((a/'before.json').read_text())
lines=['# Model C 项目迁移与验收','',
'2026-12-21 · FITTING-C3A-01。先审计根目录规则、工作区、项目说明、历史入口、依赖及冻结证据。原来两个目录未跟踪，目标目录原先不存在。以本地完整副本为源，先记录映射与哈希，保留源作为回滚点，逐文件复制并复核，最后做独立进程验收。','',
'## 文件去向','',
'共审计 836 个文件、1,742,961,558 字节。原项目的 825 个非缓存文件在新目录保持原 SHA-256，包括 91 个 Git 忽略文件。11 个 Python 字节码没有迁入。203 种同名异内容文件名按拓扑、阶段和用途隔离。已比对两套历史 all_sha256 清单，未改写原始冻结值。','',
'|位置|原件数|用途|','|---|---:|---|',
'|models|4|正式系数，另有按模型拆分的运算及注册入口|',
'|fitting|35|拟合、诊断、候选研究和历史启动源码|',
'|results/forward|689|原始曲线、逐 UID 结果、候选、冻结、数据身份、异常与梯度|',
'|reports/forward|62|推导、原始报告、汇总、图表|',
'|archive|35|阶段归档包、日志及签名|','',
'根目录 migration_manifest.csv 是逐项旧新映射，destination 相对本项目。archive/migration/retained.csv、excluded.csv 分列保留和仅排除缓存，dependencies.json 保存依赖线索。原证据里的旧相对路径保持原样，仅供追溯。两个旧项目根目录均已从仓库移出，仓库内不再保留并列旧项目。自动审批拒绝递归删除及逐文件删除，未给出具体原因。保留仓库外回滚副本 D:/FITTING-C3A-01-rollback-20261221/SD 和 Three，含未迁入的缓存，未永久删除。未清理、提交或推送其他项目。','',
'## 独立验收','',
'迁出前先在原目录用独立模块加载旧实现，再将新 models 单独复制到临时目录，启动隔离解释器。迁出后再次复测，与归档旧预测相对照。下表每项为 500 条设计。旧新差在相同设备计算，设备差比较新 CPU 和 CUDA。梯度对 SI 输入，在 14 条设计和 6 个频点检查。相对差分母下限 10⁻¹²。','',
'|拓扑|全带 RMSE|核心 RMSE|旧新1201最大差|旧新200最大差|旧新梯度最大差|跨设备全带最大差|跨设备梯度最大相对差|','|---|---:|---:|---:|---:|---:|---:|---:|']
for t,v in res.items():
    lines.append('|'+t+'|'+'|'.join(f'{q:.9g}' for q in [v['full_rmse'],v['core_rmse'],v['cpufull']['absmax'],v['cpusub']['absmax'],v['cpugrad']['absmax'],v['devices_full']['absmax'],v['devices_grad']['relmax']])+'|')
lines+=['','CPU 全部单样本与批量预测通过，CUDA 单样本抽 5 条。before.json 和 after.json 含完整绝对和相对差。scripts/verify_forward.py 按映射在隔离临时目录恢复只读必要输入，重放原两套验证器，分别通过 45 和 135 行主统计，见 replay.txt。仅调用新模型时只需 models 与 PyTorch，历史复算还需本地归档数据。','',
'## 新实验的单独证据','',
'archive/first_selection 保留首次量化点积次序差异的运行证据，正式目录使用重跑的三行点积结果。正式代码、输入和系数哈希见 run_metadata、model_registry 和项目版本清单。迁移与新研究的签名分别维护。']
assert m.bytes.sum()==1742961558
(home/'migration_report.md').write_text('\n'.join(lines)+'\n','utf8')
