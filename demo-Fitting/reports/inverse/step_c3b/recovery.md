# FITTING-C3B-01 中断恢复补丁

适用于已部署 C3B 的原工程。新增 script/resume_step_c3b.sh 与 script/resume_step_c3b.py。原驱动 SHA-256 为 f29c734274b42d6519244237e6b27a66a698b30f2b1a9022bc9058d7cf5a4716。保持原运行根目录、驱动和冻结记录不变，不删除锁或修改任何 UID。

## Linux 使用方式

共享目录已有上面两个文件时直接使用。如果使用独立 Linux 副本，将 FITTING-C3B-01-resume.zip 放在原 Inverse-main 根目录并执行 unzip -n FITTING-C3B-01-resume.zip。先确认三个旧驱动已退出，使用同一 Linux 账号。不要同时使用老入口或手动恢复脚本。

```bash
cd /mnt/hgfs/Inverse-main
bash script/resume_step_c3b.sh ctle_ind check
bash script/resume_step_c3b.sh ctle_rc check
bash script/resume_step_c3b.sh ctle_path check
```

check 只检查。以下每行单独运行，等待一条完成后再执行下一条。三个新入口也可在不同终端排队，等待提示表示前一拓扑仍占用队列。原入口不使用这把队列锁。

```bash
bash script/resume_step_c3b.sh ctle_ind run
bash script/resume_step_c3b.sh ctle_rc run
bash script/resume_step_c3b.sh ctle_path run
```

恢复程序从已有记录查找第一条未完成 UID，验证执行返回码、日志、PSF、网表、参数、OCN 和冻结身份。确认是 OCEAN 崩溃后，调用原 recover_step_c3b_psf.sh --extract，在 /tmp/s4psf-* 工作副本上仅重做提取。读取并校验 AC/OP 后，原驱动收集提取记录并继续余下仿真。普通 run 会启动余下的 Spectre 任务。恢复失败时保留原始现场，拷贝终端输出并保留本地诊断目录。仅当新日志再次出现明确的崩溃信号，才在一次命令内对该 UID 最多进行 3 次本地提取，间隔 5 秒和 15 秒。其他错误停止，禁止用错误结果替代。

## 现场诊断

截至本次检查，SD 已完成 40/40，IND 26/44 卡在 C3B_067，RC 34/48 卡在 C3B_119，Path 34/45 卡在 C3B_167。三条 execution.json 均 completed、返回 0，spectre.log 均为 0 errors。三份对应的 ocean_console.log 在加载 adexlCore.cxt 后、枚举 PSF 结果之前出现 Virtuoso 内部异常。IND、Path 为 SIGSEGV，RC 为 SIGABRT，含 double free or corruption 和库加载栈。三份 extraction.log 为空，无 AC/DC 提取表。已提交的 134 个样本也出现 CDS.log 锁警告，单凭该警告无法将故障归因于锁。未确定 Cadence 内部崩溃的具体诱因，本补丁提供隔离、限次重试及续跑机制。

原目录均在 dataset/setup/inverse/step_c3b/FITTING-C3B-01/ 下。

- CTLE-IND/_work_tmp/fixed/C3B_067
- CTLE-RC/_work_tmp/fixed/C3B_119
- CTLE-Path/_work_tmp/fixed/CTLE_Work/03_CTLE_MULTI_PATH/C3B_167

若同一 UID 持续失败，请同时保留 Linux 的 /tmp/crashReport_* 日志。现场原日志引用的文件名为 crashReport_122126_100215_IC6.1.8-64b.500.34_minlei_minlei.log、crashReport_122126_100346_IC6.1.8-64b.500.34_minlei_minlei.log、crashReport_122126_100416_IC6.1.8-64b.500.34_minlei_minlei.log，分别对应 IND、RC、Path。

## 离线检查

PASS — Python 3.6 语法、Bash 语法、四拓扑 check、三份 PSF 结构及签名、原参数与 deck、提取文本、已提交记录复核。临时副本测试三个已完成 UID 的 AC/DC 重新收集和重复启动跳过，响应 NPY 哈希不变。模拟现存与后续崩溃、非崩溃停止、重试上限、截断 PSF 拒绝通过。原 2783 个文件与 Git 提交 279781719 内容一致。

NOT_TESTED — Linux 队列锁、真实 OCEAN 提取和后续 Spectre 续跑。未启动 Cadence。
