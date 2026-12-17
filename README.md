# CRS v0.8 Find

[简体中文](#zh) · [English](#en)

<a id="zh"></a>

## 简体中文

从数据中发现可执行的数学关系，用于预测、空间补全和精确检索。

- **预测监测** · 提前估计下一个预测窗口的误差，帮助判断何时需要复查模型。
- **空间补全** · 结合插值与局部关系，从图像或栅格的已知边界重建缺失区域。
- **关系发现与检索** · 导出可执行的符号表达式，并通过误差界减少精确检索所需的计算。

[下载源码](https://github.com/Qiutong-ong/certified-relation-synthesis/archive/refs/tags/v0.8-find.zip) · [同类方法对比](#同类方法对比) · [完整结果与复现](REPORT-SECA50.md)

## 同类方法对比

| 任务 | 对照方法 | Find 表现 |
|---|---|---|
| 预测误差预估 | 七阶岭回归 | 10 条评测序列中赢 8 条，RMSE 平均降低 **9.52%**，PeMS08 降低约 **24%** |
| 建筑照片缺口补全（同图） | 双调和插值 | RMSE 从 0.0888 降至 **0.0821** |
| 花卉照片缺口补全（同图） | 薄板样条 | RMSE 从 0.0236 降至 **0.0235** |

这些数字来自同一评测条件下的对照。地形、跨图迁移及逐数据源结果见[完整报告](REPORT-SECA50.md)。符号回归同类工具 PySR 与 LightGBM 的同划分对照见 [CRS v0.8 基准](https://github.com/Qiutong-ong/certified-relation-synthesis/blob/v0.8/docs/v0.8-benchmarks.md)。

## 开始使用

下载并解压源码，在项目目录运行 `python -m pip install .`。符号关系学习使用 `crs_v05.solve`，本版新增 `crs_v05.adaptive50`、`spatial50` 和 `errorforecast50` 三个模块。

[开发记录](DEVELOPMENT_HISTORY.md) · [数据来源](DATA_PROVENANCE.md) · [Apache-2.0](LICENSE)

<a id="en"></a>

## English

Discover executable mathematical relationships from data for forecasting, spatial inpainting, and exact retrieval.

- **Forecast monitoring.** Estimate errors for the next forecast window to help decide when to review a model.
- **Spatial inpainting.** Combine interpolation with local relationships to reconstruct missing regions from observed boundaries in images or grids.
- **Relation discovery and retrieval.** Export executable symbolic expressions and use error bounds to reduce computation in exact retrieval.

[Download source](https://github.com/Qiutong-ong/certified-relation-synthesis/archive/refs/tags/v0.8-find.zip) · [Benchmark comparison](#benchmark-comparison) · [Full results and reproduction](REPORT-SECA50.md)

### Benchmark comparison

| Task | Baseline | Find results |
|---|---|---|
| Forecast error estimation | Order-7 ridge regression | Lower RMSE on 8 of 10 evaluation sequences, with a **9.52%** average reduction and about **24%** on PeMS08 |
| Building photo inpainting (same image) | Biharmonic interpolation | RMSE fell from 0.0888 to **0.0821** |
| Flower photo inpainting (same image) | Thin-plate spline | RMSE fell from 0.0236 to **0.0235** |

All comparisons use matched evaluation conditions. The [full report](REPORT-SECA50.md) covers terrain, cross-image transfer, and results by data source. The [CRS v0.8 benchmark](https://github.com/Qiutong-ong/certified-relation-synthesis/blob/v0.8/docs/v0.8-benchmarks.md) compares CRS with PySR and LightGBM on shared data splits.

### Getting started

Download and extract the source, then run `python -m pip install .` from the project directory. Use `crs_v05.solve` for symbolic relation discovery. This release adds `crs_v05.adaptive50`, `spatial50`, and `errorforecast50`.

[Development history](DEVELOPMENT_HISTORY.md) · [Data provenance](DATA_PROVENANCE.md) · [Apache-2.0](LICENSE)
