# CRS v0.8 Find

[简体中文](#简体中文) · [English](#english) · [下载源码 / Download source](https://github.com/Qiutong-ong/certified-relation-synthesis/releases/latest)

## 简体中文

CRS Find 提供 Pt100 阻温曲线反算、称重传感器标定和独立核验。

| 复测项目 | 优势 |
|---|---|
| 称重传感器曲率选点 | 在同一载荷网格、六点标定、允许一个任意坏值的二次模型下，CRS 的最坏误差放大因子为 **27/13**，较 D-optimal 的 **9** 低 **76.9%** |
| 称重传感器独立核验 | 两组 NIST Pontius 数据均验证了任意单条数值替换下的曲率判定，另回放 **48 个**指定扰动案例 |
| Pt100 表值回放 | BIPM 留出表值残差从正向二次拟合的 **8.222 mK** 降至 **4.071 mK**（MAE）。指标衡量对表值的吻合度 |

用 Python 3.12 运行 `python -S run60.py` 可复现标准库回放。

[复测与原始结果](RETEST.md) · [数据来源](DATA_PROVENANCE.md)

## English

CRS Find supports Pt100 resistance-to-temperature inversion, load-cell calibration, and independent verification.

| Retest | Result |
|---|---|
| Load-cell curvature design | On the same load grid with six readings and one arbitrary faulty value allowed in the quadratic model, CRS achieved a worst-case error amplification factor of **27/13**, **76.9%** below the D-optimal design's **9** |
| Independent load-cell verification | Both NIST Pontius measurement blocks retained the same curvature decision under any one reading replacement. The replay also checked **48** specified perturbations |
| Pt100 table replay | Held-out BIPM table residuals fell from **8.222 mK** with a forward quadratic fit to **4.071 mK** (MAE). This metric measures agreement with published table values |

Run `python -S run60.py` with Python 3.12 to reproduce the standard-library replay.

[Retest and raw results](RETEST.md) · [Data provenance](DATA_PROVENANCE.md)
