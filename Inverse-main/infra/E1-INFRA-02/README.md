# E1-INFRA-02

[中文报告](reports/E1-INFRA-02.md) · [10 个 GPT 初审文件](GPT_review/) · [完整离线复核](review/README.md)

一次探测和 24 次 CTLE-IND 参数仿真已结束。会话预算耗尽。不要重投。

- scripts 存 Windows 采集、验证、绘图与隔离测试代码。configs/frozen.json 保留原始 SI 参数、运行顺序、阈值和历史网表身份。
- runs 存采集前指纹、探测、每组证据与持久化状态。finish.json 是最后核查时的会话快照。真实完成时刻以末组 state.json 的 finish_time 为准。
- reports、figures、review 分别存中文报告、图表及独立复算材料。GPT_review 是便于分享的 10 个原样文件，完整证据和代码在 review。
- 原项目根目录下的 start_ctle_vm.sh 供以后在 Linux 使用。本次没有用它重启 Linux。
- 在本目录执行 `python -B review/code/verify.py` 可离线验收。在 Inverse-main 根目录执行 `python -B infra/E1-INFRA-02/scripts/batch.py inspect` 仅检查任务。recover 只回收已存在的请求。run 具有提交能力，受冻结清单、会话、预算及独占提交标记约束。不要清空状态文件或删除提交标记。

本地交付。未创建 ZIP，未提交或推送 GitHub。
