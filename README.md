# CRS v0.8 Find

[简体中文](#简体中文) · [English](#english) · [下载源码 / Download source](https://github.com/Qiutong-ong/certified-relation-synthesis/releases/latest)

## 简体中文

CRS Find 用于传感器标定、误差界计算和独立核验。它支持 Pt100 电阻测温反算、称重传感器曲率判定，以及给定误差预算下的测量位置选择。

| 实测回放 | CRS Find | 同条件对照 |
|---|---:|---:|
| Pt100 三点标定，留出数据的平均绝对误差 | **4.071 mK** | 正向二次拟合 **8.222 mK** |
| 称重传感器，预测区间最大宽度 | **缩小 22.40%** | 均匀六点标定 |

在称重传感器回放中，两种六点设计的区间均覆盖留出的 20 条读数。独立核验还检查了在设定误差界内，任意单条读数被替换时曲率判定是否保持一致。

解压源码后用 Python 3.12 运行以下命令。回放只使用标准库。

```bash
python -S run60.py
```

[标定方法与完整结果](CALIBRATION.md) · [数据来源](DATA_PROVENANCE.md)

## English

CRS Find supports sensor calibration, error bounds, and independent verification. It estimates temperature from Pt100 resistance, classifies load-cell curvature, and selects measurement locations for a given error budget.

| Evaluation on published measurements | CRS Find | Matched baseline |
|---|---:|---:|
| Three-point Pt100 calibration, held-out mean absolute error | **4.071 mK** | **8.222 mK** with a forward quadratic fit |
| Load-cell prediction, maximum interval width | **22.40% narrower** | Uniform six-point calibration |

Both six-point designs covered all 20 held-out load-cell readings. An independent verifier also checks that the curvature decision survives replacement of any one reading under the stated error bound.

Extract the source and run the following with Python 3.12. The replay uses only the standard library.

```bash
python -S run60.py
```

[Calibration methods and full results (Chinese)](CALIBRATION.md) · [Data provenance](DATA_PROVENANCE.md)
