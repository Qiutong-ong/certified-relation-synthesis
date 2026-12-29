# CRS Find 复测 / Retest

## 曲率设计与独立核验

在 NIST Pontius 的 20 个载荷位置上穷举 38,760 组六点设计。比较对象是固定二次模型允许一个任意坏值时的曲率最坏误差放大因子。CRS 为 27/13，均匀设计为 81/28，D-optimal 为 9。CRS 的因子分别降低 28.2% 和 76.9%。D-optimal 按六点信息矩阵行列式选点，曲率因子则用同一个有理数公式计算。因子描述曲率目标的最坏误差界，计量单位与响应区间宽度不同。

在两个 Pontius 测量块中，使用规定的正常读数响应误差界 0.0005 和曲率判定带，独立核验器为选中方案复核了每块 24 个指定扰动，并验证任意替换单条读数后仍判为负曲率。条件和证明见标定报告。[标定报告](CALIBRATION.md)

## Pt100 表值

用同三个标定位置反算 BIPM 的七条留出表记录。CRS 表值残差 MAE 为 4.071 mK，正向二次拟合为 8.222 mK，降幅 50.5%。该指标仅衡量对规定表值的吻合度。

## English summary

With six readings and one arbitrary faulty value allowed, the exact curvature error amplification factor was 27/13 for CRS, 81/28 for uniform sampling, and 9 for the D-optimal design. This comparison uses the same worst-case curvature criterion. Both NIST Pontius measurement blocks passed the independent single-reading replacement check. The Pt100 replay uses the same three calibration points for both methods and scores agreement with seven held-out BIPM table records.

## Reproduce

```bash
python -m pip install -r requirements-optional.txt
OPENBLAS_NUM_THREADS=1 python retest_find.py
```

The raw output includes the full paired Pt100 instrument simulation with fresh seed 78261, the NIST and CRS comparisons, and the exact curvature checks. [Raw retest results](retest_find.json) · [Instrument simulation protocol](VALIDATION.md)
