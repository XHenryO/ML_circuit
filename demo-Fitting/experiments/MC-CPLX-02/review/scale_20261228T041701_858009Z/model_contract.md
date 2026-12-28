# V3 正向接口

进入 selected_models 或独立模型目录。需要 Python 与 PyTorch。只接受注册表中的完整模型编号，示例使用固定的 IND 候选。

~~~python
from api_v3 import load_model
predict = load_model('CTLE-IND', 'V3', 'scale_20261228T041701_858009Z_CTLE-IND_G4_P2')
y = predict(circuit_parameters, frequency_hz)
~~~

参数为 [D] 或 [B,D] 的正值实数，频率为 [F] Hz。实际顺序、SI 单位、设计上下界和步长见 [input_schema](selected_models/input_schema.json)。使用者应检查分组合法性与偏置，模型不替代 OP 可行性检查。验证域为开发集参数区域和 100 kHz 到 100 GHz。输入张量可在 CPU 或 CUDA。无需 Spectre 或 OP 标签，内部使用 float64 和 complex128。

H=(Vout+−Vout−)/(net3−net4)，s=j2πf。返回 H_complex、H_real、H_imag、magnitude_db、phase_deg 主值，形状 [B,F]。numerator_coefficients 和 denominator_coefficients 按 s 升幂，后者含 (1+s·tau)，base_denominator 不含该项。tau 单位为秒。SD 分子和完整分母阶数 2 和 3，其余为 3 和 4。保留右半平面零点。Path 长记忆、低增益和抵消区域需额外校核。外部库若使用降幂应反转系数并检查频率缩放。

每个 registry.json 条目锁定模型文件与方程哈希。旧版调用继续用 MC-CPLX-01/src/api.py 的 load_model 和各自显式版本编号，V3 保持同样的参数及返回键。未更改旧注册表。
