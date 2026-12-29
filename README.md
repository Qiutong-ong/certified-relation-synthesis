# CRS v0.8 Find

[简体中文](#简体中文) · [English](#english) · [下载源码 / Download source](https://github.com/Qiutong-ong/certified-relation-synthesis/releases/latest)

## 简体中文

CRS Find 在存在测量误差和异常读数时，按待判断的数学关系选测点，确定所需读数，并提供可独立核验的结论。

- **测哪里。** 穷举 38,760 个六点方案，在指定载荷网格和单坏值模型下取得曲率最坏误差界的全局最优。
- **测多少次。** 分离与遮蔽条件均成立时，允许 $k$ 个任意坏值、需要 $d$ 个分离位置的族识别任务，自适应最坏读数恰为 $(k+1)d+k$，固定方案为 $(2k+1)d$。例如 $d=9, k=8$ 时为 **89 对 153** 次。[证明](THEOREM59.md)
- **何时能下结论。** 求解器和独立核验器用不同的有理数算法核对可行范围，证据允许相反结论时返回不确定。

| 复测项目 | 优势 |
|---|---|
| 称重传感器曲率选点 | 在同一载荷网格、六点标定、允许一个任意坏值的二次模型下，CRS 的最坏误差放大因子为 **27/13**，较 D-optimal 的 **9** 低 **76.9%** |
| 相同单点故障 | NIST Pontius 两个测量块中，在载荷位置 20 注入 +0.018。CRS 均确认负曲率，D-optimal 均存在正、负两种可行解释 |
| 误差裕量 | 固定判定阈值并允许一个任意坏值，两组共同可容忍的正常读数误差由 **0.000579539** 提高到 **0.000859942**，较均匀选点高 **48.4%** |
| Pt100 表值回放 | BIPM 留出表值残差从正向二次拟合的 **8.222 mK** 降至 **4.071 mK**（MAE）。指标衡量对表值的吻合度 |

用 Python 3.12 运行 `python -S run60.py` 可复现标准库回放。

[复测与原始结果](RETEST.md) · [数据来源](DATA_PROVENANCE.md)

## English

CRS Find chooses measurements for the relationship a user needs to determine, bounds the number of readings under stated conditions, and supplies independently checkable evidence when observations may contain errors or faults.

- **Where to measure.** Exhaustive search over 38,760 six-point designs proves global optimality for the specified load grid and one-fault curvature objective.
- **How many readings.** Under both the separation and masking conditions, the exact worst-case count is $(k+1)d+k$ for adaptive sampling and $(2k+1)d$ for fixed sampling, with $d$ separating locations and $k$ arbitrary faults. At $d=9, k=8$, that is **89 vs 153 readings**. [Proof](THEOREM59.md)
- **When a decision is justified.** The solver and an independent verifier use different exact rational methods. The system reports ambiguity when the evidence admits opposing conclusions.

| Retest | Result |
|---|---|
| Load-cell curvature design | On the same load grid with six readings and one arbitrary faulty value allowed in the quadratic model, CRS achieved a worst-case error amplification factor of **27/13**, **76.9%** below the D-optimal design's **9** |
| Same single-reading fault | With +0.018 injected at load index 20 in either NIST Pontius block, CRS certified negative curvature in both cases. D-optimal admitted both positive and negative explanations |
| Certified error margin | At the fixed decision threshold with one arbitrary fault allowed, the common error limit across both blocks was **0.000859942**, **48.4%** higher than the uniform design’s **0.000579539** |
| Pt100 table replay | Held-out BIPM table residuals fell from **8.222 mK** with a forward quadratic fit to **4.071 mK** (MAE). This metric measures agreement with published table values |

Run `python -S run60.py` with Python 3.12 to reproduce the standard-library replay.

[Retest and raw results](RETEST.md) · [Data provenance](DATA_PROVENANCE.md)
