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

## 补测 · 相同单点故障下的曲率判定

在相同的 20 个载荷位置中，各方案取六点，对 Pontius 的两组测量分别在载荷序号 20 注入 +0.018 的响应偏移。二次响应模型允许一个任意坏值，其余读数响应误差界为 0.0005。求解器枚举可行顶点，独立核验器消去截距和斜率，两路所得极值逐一以有理数比对。

| 六点方案 | 第一组曲率范围 | 第二组曲率范围 |
|---|---:|---:|
| D-optimal | [−0.0033625, +0.0014476] | [−0.0031775, +0.0013140] |
| 均匀 | [−0.0034574, −0.0021772] | [−0.0033345, −0.0018881] |
| CRS | **[−0.0038038, −0.0023380]** | **[−0.0038449, −0.0023803]** |

D-optimal 在两组上都存在可行的正、负曲率解释。CRS 和均匀六点均可确定为负曲率。CRS 相对均匀选点的优势进一步体现在下述误差预算测试。

## 补测 · 固定判定阈值下的误差裕量

将负曲率判定阈值固定为 −1/980，并保持一个任意坏值的预算。原始六条读数在基准误差下可共同解释。任意替换一条后，每个删一条的候选解释都至少保留四条未经替换的原读数。因此，脚本穷举原六点中的四点子集，并用独立核验器计算这些解释的最大可能曲率。该上界严格低于阈值时，任意单条数值替换都无法让可行解释跨过阈值。反过来，若某个四点可行模型已达到阈值，把其余两点之一的读数替换成该模型的预测值，再将另一条标为异常，就得到一个达到阈值的合法解释。用有理数二分将这一临界值夹在宽度小于 10⁻¹² 的区间内。达到临界值时仍按严格不等式判断。

| 方案 | 第一组正常读数误差临界值 | 第二组正常读数误差临界值 |
|---|---:|---:|
| 均匀 | 0.00064772086 | 0.00057953904 |
| CRS | **0.00089873473** | **0.00085994237** |
| CRS 相对提高 | **38.8%** | **48.4%** |

取两组中的较低临界值，基准误差 0.0005 之上的额外裕量约为 CRS **72%**、均匀六点 **16%**。这些临界值对应指定数据、二次模型和固定阈值。

## 自适应测量次数与可核验性

在族识别定理的分离条件 S 与遮蔽条件 C 同时成立，且固定未知模型的正常示值可逐次联合实现时，对任意有限整数故障预算 $k$，最优固定方案的最坏读数为 $(2k+1)d$，最优自适应方案为 $(k+1)d+k$。其中 $d$ 是定理中的分离位置数。结论仅计族识别读数。S 单独成立时给出上界，C 给出下界。

| 分离位置数 $d$ | 故障预算 $k$ | 最优固定次数 | 最优自适应次数 | 节省 |
|---:|---:|---:|---:|---:|
| 3 | 2 | 15 | 11 | 26.7% |
| 3 | 20 | 123 | 83 | 32.5% |
| 9 | 8 | 153 | 89 | 41.8% |
| 100 | 20 | 4100 | 2120 | 48.3% |

各行是定理推算。节省比例为 $k(d-1)/((2k+1)d)$，当 $k$ 和 $d$ 均趋于无穷时趋近 50%。[完整定理与证明](THEOREM59.md)

同一复测还保留了两个范围明确的结果。38,760 种六点方案的穷举证明 CRS 在所述网格和曲率目标上的全局最优性。在 Pontius 的响应区间实验中，CRS 另一套六点设计的最宽响应区间比均匀选点窄 22.4%，两者均覆盖 20 条留出读数。响应区间和曲率判定分别使用各自的目标和选点，完整对照见 [VALIDATION.md](VALIDATION.md)。

## English · Fault case, certified margins and read counts

On both Pontius measurement blocks, adding 0.018 to the reading at load index 20 made D-optimal sampling ambiguous under the one-fault model. CRS and uniform sampling both retained a negative-curvature decision. The exact solver and independent elimination-based verifier returned identical extrema.

At a fixed decision threshold of −1/980, the common tolerable normal-reading error across the two blocks increased from approximately 0.000579539 for uniform sampling to 0.000859942 for CRS, a **48.4%** increase. This is a certified margin for the specified data, quadratic model and threshold.

Under both the separation and masking conditions, the exact worst-case counts are $(2k+1)d$ for fixed sampling and $(k+1)d+k$ for adaptive sampling. With nine separating locations and eight arbitrary faulty readings, the theorem gives **153 vs 89 readings**. [Theorem and proof](THEOREM59.md)

```bash
python -S evidence_find.py
```

[Exact intervals and margin brackets / 精确区间与误差临界值](evidence_find.json)
