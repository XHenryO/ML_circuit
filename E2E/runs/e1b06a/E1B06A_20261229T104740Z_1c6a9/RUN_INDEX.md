# E1-B-06A 本地运行索引

正式运行 E1B06A_20261229T104740Z_1c6a9 已通过 verify。用于审查的唯一发布目录为 [review](../../../review/e1b06a/E1B06A_20261229T104740Z_1c6a9/final_report.html)，共 109 个文件，由本地 review_receipt.json 记录摘要。上传筛选仅依据该目录中的 UPLOAD_GUIDE.md 和仓库规则。整个 runs 目录留在本机。

- manifest、baseline、analytic、mc、analysis、validation 是按顺序封存的六个正式阶段，各自带校验清单。commands.log 记录命令与完成时间。
- mc/random_P1.csv、mc/random_P2.csv、mc/random_P3.csv 是完整随机判决记录。mc_parts 仅用于分片缓存。
- check_457ed、verify_b39f55、fulltest_e9819d、plots_3261e5、review_test_91164f 是过程复核、制图预览和精简副本测试工作目录。它们不属于正式发布资料。预览可能包含旧图、占位清单和早期版报告，切勿从这些目录引用结果。

阶段完成记录和正式收据以本目录原始文件为准。
