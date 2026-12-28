# MC-CPLX-01 模型接口

从 MC-CPLX-01 根目录使用 Python。V1 与 V2 始终显式指定，不自动寻找最新模型。以下 run_id 从本次注册表读取。

~~~python
from src.api import load_model
import json, pathlib, torch
registry = pathlib.Path('models/V2/registry.json')
t = 'CTLE-IND'
run_id = 'mc_20261227T160758_297245Z_CTLE-IND_A4_s42'
v1 = load_model(t, 'V1', 'original')
v2 = load_model(t, 'V2', run_id, registry)
x = torch.tensor([[1e-6,80e-9,250.,300.,80e-15,5e-4,1e-9]], dtype=torch.float64, requires_grad=True)
pred = v2(x,[1e5,28e9,1e11])
dx = torch.autograd.grad(pred['H_real'].sum(), x)
~~~

在仅保留四个候选的复核副本中将 registry 指向 selected_models/registry.json。依赖同一仓库 demo-Fitting/models 的未修改 V1 方程及 src/api.py。若仅需复算审核包统计，无需加载模型。

- 输入顺序与单位见 input_schema.json。支持 [D] 或 [B,D]，全部 SI，频率为一维 Hz 数组。V1 注册表键为电路拓扑，模型固定为 SD C8、其他 C6。验证域为历史 100 kHz–100 GHz 及 design.json 采样区域，调用者自行约束新设计的域和工作点。
- 返回 [B,F] 的 H_complex、H_real、H_imag、magnitude_db、phase_deg（主值）。H=(Vout+−Vout−)/(net3−net4)，使用 s=j2πf，角频率 rad/s。实数 float64，复数 complex128。电路输入为 CUDA 张量时同设备推理。无需真实 OP 和参考响应。
- numerator_coefficients 与 denominator_coefficients 按 s 升幂，完整分母已包含时间常数 tau（秒），base_denominator 未包含它。SD 分子/完整分母长度 3/4，其余 4/5。若外部库要求降幂请反转。建议归一化频率、复核状态空间条件数和频响一致性后再级联。长记忆需专查。未修改 M3。
- 实验候选并未替换原有默认模型。哈希校验覆盖系数和模型方程文件。模型目录必须与可信注册表匹配。
