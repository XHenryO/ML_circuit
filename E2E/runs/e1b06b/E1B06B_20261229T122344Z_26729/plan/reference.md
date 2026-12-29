# CDR 依据

- F. A. Musa 与 A. Chan Carusone，2007，[Modeling and Design of Multilevel Bang–Bang CDRs in the Presence of ISI and Noise](https://www.eecg.toronto.edu/~tcc/musa07-tcas1.pdf)，[DOI](https://doi.org/10.1109/TCSI.2007.905536)。据其对噪声、ISI 与多电平检测器的讨论，逐电路实测平均鉴相特性，不把最小 MSE 当作锁点。
- M. Verbeke、G. Torfs 与 P. Rombouts，2021，IEEE TCAS-I 68(1), 469–482，[The Truth About 2-Level Transition Elimination in Bang-Bang PAM-4 CDRs](https://biblio.ugent.be/publication/8693094)，[论文](https://backoffice.biblio.ugent.be/download/8693094/8693101)。筛除不对称跳变会改变偏差及可用信息密度。本实验另做仅以单零门限处理所有过零跳变的对照。仅保留对称过零是本方案的额外取舍。
- Cortiula 等，2025，Electronics 14(10), 1979，[Modeling of Phase-Interpolator-Based Clock and Data Recovery for High-Speed PAM-4 Serial Interfaces](https://www.mdpi.com/2079-9292/14/10/1979)。参照其解串后早晚聚合、比例与积分双通路及频率差对应相位斜坡的处理。这里的离散方程由本实验定义。

已查阅上述原文相关部分。16 UI 块、一个额外块延迟、累加器限制、候选系数、相位码数、频偏范围、噪声带宽和锁定阈值均属本实验建模假设。没有借用工艺、芯片实测或商业规范的参数保证。
