# 后续共享范围

本次仅本地保存。若另行要求上传供外部验收，应按内容复核以下项目，并保持签名文件字节及换行不变。

1. E2E/review/e1b03/E1B03-20261228T073544582710Z-6eb72/ 全目录。包括两级指标、短名单、梯度、精选波形、图表、报告、复算脚本与清单。逐种子表是最终评价记录。完整文件列表见 FILES.csv，另带该表自身和 checksums.sha256。
2. E2E/e1b03.py、E2E/src/e2e/e1b03/*.py、E2E/tests/test_e1b03.py、E2E/configs/e1b03/formal.json 和 E2E/docs/e1b03/。运行事件快照已随复核目录保存。若目标端没有 E2E 公共代码，复现实验还需 experiment_manifest.json.pinned 所列 physical、cascade、接收和信号代码及 E2E 依赖说明。
3. 仅留本地的内容为 E2E/runs/、dependencies/ 模型副本、原始库、其他实验权重、全部 NPZ、缓存、环境、临时产物和中断分片。无需打包。不要整仓提交。
4. 从零重跑需本地取得 inputs.json 全部上游原件，含 demo/dataset 四拓扑历史 4A+4B AC 二进制、索引与 OP，demo-Fitting/models 方程，E1-B-01 固定运行，MC-CPLX-01 指定注册表、API 和完整冻结复核目录，E2E 的固定 V1 依赖、历史 E1-B-02A/B 两个复核目录及正式配置。V2 本地快照可由 audit 从冻结系数构建。GPU 路径复用已有 demo 环境的 CUDA Torch，不要求重新拟合。
