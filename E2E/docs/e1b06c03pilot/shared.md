# E1-SHARED-IND4-v1 · 路线一读取说明

本次为 Model C V2 有限频带复频响接入行为级动态 R2 接收机的仿真结果，尚未进行新参数的 Spectre 验证。

数据集仅含共享输入、工况和起点。使用前从此目录运行 python -B load_shared.py。以下例子从 E2E 根目录运行。

```python
from pathlib import Path
import sys, numpy as np
root=Path("data/shared/E1-SHARED-IND4-v1").resolve()
sys.path.insert(0,str(root))
from load_shared import verify, stream, channel
m=verify()  # 可传入组会报告中记录的 checksums.sha256 的 SHA256
for seed in m["test"]:
    bits,x,w=stream(seed)
    c=channel(len(x))
    f=np.load(root/f"{len(x)}_p2_hz.npy")
    for rep in range(8):
        white=w[rep]
        for phase in m["phases"]:
            pass  # 路线一独立实现接收和判决
```

每个种子提供 uint8 双列 bits、float64 PAM4 符号、8 行 float64 原始白噪声，每行长度为符号数的 8 倍。不得重抽或覆盖。时间单位为 UI，数组区间左闭右开。soft 是 40401 校准数据，loss 是 40402 优化数据，两个评价组各用三条独立码型。R2 捕获区间 [80,8272)，稳态 [8272,24656)，保留全部前后保护段。R0 只用校准符号。P1 训练直接积分噪声功率，保存的 loss 白噪声可用于同口径复核。

frequency.npy 是固定 CTLE 网格。按帧长存的 frequency_hz、butterworth 是完整单边 FFT 网格与原信道响应。p2_hz、p2_band 是 100 GHz 内的网格与加窗响应，p2_signal 还包含矩形保持和 8 SPS 缩放，p2_noise 是归一化噪声传递。后二者均未含均衡器。信号和噪声分别乘各自方案的传递函数，噪声仅乘一次 manifest 的 sigma。沿用 e1b06b.signals.signal/noise、controller.json、冻结相位与帧注册。频域参考、参数边界和制造步进分别见 manifest.json 与 bounds.json。两条路线必须分别产生均衡后输出。

