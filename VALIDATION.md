# CRS Find 仪器误差与标定对照

[English summary](#english-summary)

## Pt100 的 4.071 mK 是表值残差

三点方案在 BIPM 指南电阻—温度表的 7 条留出记录上得到 4.071 mK MAE。它衡量反算结果与公布温度的吻合度。表中包含多条三相点读数和比较均值，表值不等同于理想 IEC 解析曲线。这个 MAE 既没有测量链不确定度预算，也不能与 IEC 等级限差直接换算。

## Pt100 仪器情景仿真

使用 IEC 60751 的标称 Callendar–Van Dusen 曲线，以及 AA、A、B 的温度相关限差 `0.10+0.0017|T|`、`0.15+0.002|T|`、`0.30+0.005|T|`（°C）。每类和每条测量链各模拟 1024 台设备，共用 97 个留出温度与配对读数。每台设备的偏置与斜率偏差在标定和使用期间相关，始终受该等级限差约束。标定点预先固定，与模拟设备无关。

仿真加入 0.01 Ω 读数分辨率、独立 ±0.003 Ω 读噪、±0.01 °C 标定参考偏差、0.5–1.0 mA 激励及 2–8 mW/°C 散热系数。四线情景保留最多 2 mΩ 的部署引线变化。变化情景允许 20 mΩ，并将自热温升放大 1.5 倍。0.01 Ω 分辨率参考 Fluke 712B 资料，其余量级和分布是明确的仿真假设。IEC 等级规定限差，仿真自行指定了限差内偏差的结构与分布。这是仪器误差情景仿真，实际测温不确定度仍须用实测数据评估。[仪器资料与表值出处](DATA_PROVENANCE.md)

| 等级与测量链 | IEC 标称 CVD | CRS 三点 | 正向二次三点 | CVD 校正五点 | CVD 校正七点 |
|---|---:|---:|---:|---:|---:|
| AA 四线 | 115.63 | 16.43 | 16.53 | 14.20 | **13.01** |
| A 四线 | 154.66 | 18.12 | 18.23 | 15.36 | **14.18** |
| B 四线 | 330.29 | 33.91 | 33.87 | 30.05 | **27.16** |
| AA 引线和自热变化 | 117.17 | 31.52 | 31.76 | 30.31 | **29.84** |
| A 引线和自热变化 | 152.82 | 31.81 | 32.04 | 29.68 | **29.33** |
| B 引线和自热变化 | 339.33 | 45.46 | 45.53 | 40.06 | **37.89** |

单位为温度 MAE（mK）。IEC 列直接反算未经逐台校正的标称曲线。其余方法各自获得规定的逐台标定观测。对等预算的两种三点法相差不到 0.25 mK，七点方案在六个情景均更低。三点法的独立优势没有在这些情景中得到证实。

## 能证明的最少测量命题

固定已知的低温项 (g(t))，假设扣除该项后的有效响应 (p(t)) 恰为无额外系数约束的二次函数。参照温度节点固定且互异。一次标定读数为 (p(t_i)+g(t_i)+eta_i)。

- **最少节点。** 两个节点时，向二次函数加上任意倍数的 ((t-t_1)(t-t_2)) 不改变这两个读数。三个互异节点的 Vandermonde 矩阵可逆，所以在无噪声、无坏值时三点是该二次族的最少辨识数。
- **有界误差的紧界。** 三点且 (|eta_i|le e_i) 时，目标位置的电阻误差上界恰为 (sum_i |L_i(t)| e_i)，其中 (L_i) 是插值权重。取三个误差分别为权重同号的区间端点即可达到上界。独立盒约束下，给定三点读数后的可行响应区间也恰为插值值加减这个半径。
- **有限网格的最优性。** 以各点统一 0.014 Ω 为例，对 7 个指定温度节点的 35 种三点方案用有理数穷举，最小最大半径为 **0.0187385 Ω**，对应 −40.3004、69.9975 和 155.2482 °C。0.014 Ω 由 0.005 Ω 量化半宽、0.003 Ω 读噪、0.002 Ω 引线预算和 0.004 Ω 参考温度折算预算构成。参考温度折算要求局部斜率不超过 0.4 Ω/°C。这个例子只约束标定时的读数误差。部署变化与非二次模型偏差必须另行入账。
- **反算与坏值。** 若参考曲线在反算区间单调且导数下界为 (m>0)，校准曲线误差、查询端电阻误差与模型偏差的统一上界分别是 (B_c,B_q,B_m)，则区间内已找到的反算解满足温度误差不超过 ((B_c+B_q+B_m)/m)。三点定理不含坏值。无噪声二次族允许一个任意坏值时，五个互异节点足以唯一纠错，因为两个可行解释至少在三个节点重合。四点时两个不同二次式可在两点重合，并各自解释余下两点中的一点。

这些命题针对固定二次族、指定网格与明确误差预算。引线常偏置与曲线截距在读数中可相互吸收，单靠增加同一工况下的测点也无法分别辨识。SECA55 的七点结果针对带仪器窗口和故障预算的候选族判别，须按其原合同复查。这里的三点结果不能取代七点判别，也没有证明 IEC 容差内任意物理传感器都具有三点最优证书。

## 称重传感器的 NIST 二次标定对照

用 NIST Pontius 的第一个测量块标定，第二个块的 20 条读数评估。同一载荷网格，均取六个互异位置。D-optimal 选点穷举 38,760 组来最大化 (det(X^TX))。NIST 路径做二次回归，并反演基于 t 分布的逐点单次 95% 响应预测带。CRS 路径使用既有响应可行域，在 `e=0.0005` 的规定硬界及允许一条异常下比较三种选点。两种区间的保证条件不同。[NIST 标定流程](https://www.itl.nist.gov/div898/handbook/pmd/section6/pmd61a.htm) · [Pontius 数据](https://www.itl.nist.gov/div898/strd/lls/data/LINKS/DATA/Pontius.dat)

| 设计 | NIST 反算覆盖 | NIST 最大载荷区间宽度 | CRS 响应覆盖 | CRS 最大响应区间宽度 |
|---|---:|---:|---:|---:|
| 均匀 | 20/20 | 2217.12 | 20/20 | 0.004461 |
| D-optimal | 19/20 | **1671.98** | 20/20 | **0.002500** |
| CRS 选点 | 20/20 | 2331.37 | 20/20 | 0.003462 |

宽度使用各自的原始量单位，跨列不可直接比较。CRS 相对均匀选点缩窄 22.40% 的结论成立于其响应宽度对照。D-optimal 在同一个 CRS 传播器下还窄约 27.8%，这批留出数据对通用选点优势构成反例。CRS 选点优化的是预设的最坏情形准则，实测留出带宽是另一项指标。

## English summary

The published 4.071 mK is a held-out BIPM table residual. In an instrument-error simulation, three-point calibration produced about 16–45 mK MAE, close to a matched forward quadratic fit. Seven-point calibration improved all six simulated scenarios. On Pontius, D-optimal sampling gave the narrowest held-out response interval when all designs used the same CRS bounded-error propagation. The exact three-point statement applies to a fixed quadratic family with known abscissas and an explicit error budget. It does not establish physical temperature accuracy.

## 复现 / Reproduce

```bash
python -m pip install -r requirements-optional.txt
OPENBLAS_NUM_THREADS=1 python validation_find.py
```

[数值结果 / Numeric results](validation_find.json)
