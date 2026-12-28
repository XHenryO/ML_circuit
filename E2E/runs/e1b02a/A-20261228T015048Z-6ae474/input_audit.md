# E1-B-02 输入核查

Model C V1 / Magnitude-supervised frozen baseline

上游 demo-Fitting/experiments/E1-B-01/runs/run_20261227T142710_073828Z，签名 1b56acb5998388158b84e4917da8eacf3489781a913cc176a887e5ceb7efdf72。逐文件 SHA256 见 sources.json。E2E 独立冻结副本按该签名链逐一核验。

|拓扑|版本|输入/系数/阶数|全部|OP通过|开发测试OP通过|困难|DC极性 +/−|
|---|---|---|---|---|---|---|---|
|SD-CTLE|C8|6/68/3|5000|3804|381|505|0/5000|
|CTLE-IND|C6|7/91/4|5000|3393|340|493|0/5000|
|CTLE-RC|C6|8/91/4|5000|3659|366|498|0/5000|
|CTLE-Path|C6|11/168/4|5000|3857|385|513|4991/9|

原始 ctle-2.5.1 4A/4B 合并包可读，无 LFS 指针。每拓扑 train/val/test 为 4000/500/500。完整 UID、来源、行、样本、SI 参数、OP、划分、频率与频响、系数、根表已交叉核查。沿用历史 Numeric OP 和难度，无缺文件。实部虚部均有限，100 kHz–100 GHz 对数 1201 点。保留物理极性，full_d 已含 τ。模型注册表给出 SI 输入顺序。带外极点仅有模型意义。

SD-CTLE · w_finger_m, l_m, rl_ohm, rs_ohm, cs_f, ibias_a · 880920daabcd31b3ee8ca95032056f0c8df1c21a7adeff1ae2084ec90cda5d50

CTLE-IND · w_finger_m, l_m, rl_ohm, rs_ohm, cs_f, ibias_a, ind_h · 7c1e941c37f379857e7c0a63a71ad32c94d51d0dc070c79a8194cf8a7f0bc13d

CTLE-RC · w_finger_m, l_m, rl_ohm, rs_ohm, cs_f, ibias_a, rlf_ohm, clf_f · 07481cda7c51aee653bd781b71bf898371fc0326957017e9c38cda914934d370

CTLE-Path · w_finger_m, l_m, ws_finger_m, ls_m, rl_ohm, rs_ohm, cs_f, ibias_a, rmul_ohm, cmul_f, ibiass_a · 7152d73e3d7ed7fc16609c37738b77ef0cf9231984af32775c76bd050429cb07