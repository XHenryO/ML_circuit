# E1-B-02 · A-20261228T015103Z-a490fe

从 [中文报告](report.md) 开始。核对 [输入](input_audit.md)、[规则](design.md)、[运行](run_manifest.json) 和 [参数](formal.json)。模型版本、参数顺序及逐输入签名见 model_registry.json 与 sources.json。仅有数值研究，无权重或原始 AC 数据包。原 CSV 使用 UTF-8，UID 整体为键。请保留文件夹结构，避免电子表格覆盖数字。

离线复核在本目录运行 `python -B recompute.py`，需要 NumPy 和 pandas。checksums.sha256 检查原件，其余检查重算关键统计；跨环境另按容差验证数值。post_manifest.json 记录后处理版本。