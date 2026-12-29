# CRS v0.8 Find

[简体中文](#简体中文) · [English](#english) · [下载源码 / Download source](https://github.com/Qiutong-ong/certified-relation-synthesis/releases/latest)

## 简体中文

CRS Find 用于传感器标定、误差界计算和独立核验。它支持 Pt100 电阻测温反算、称重传感器曲率判定，以及给定误差预算下的测量位置选择。

| 实测回放 | CRS Find | 同条件对照 |
|---|---:|---:|
| Pt100 三点标定，BIPM 表值回放残差（MAE） | **4.071 mK** | 正向二次拟合 **8.222 mK** |
| 称重传感器，预测区间最大宽度 | **缩小 22.40%** | 均匀六点标定 |

Pt100 的 **4.071 mK** 衡量反算温度与公布表值的吻合程度。实际测温精度须另计传感器偏差、参考温度不确定度、量化、引线和自热。

在称重传感器回放中，表中两种六点设计均覆盖留出的 20 条读数。补做的 D-optimal 设计在相同区间算法下取得了更窄的区间。独立核验还检查了在设定误差界内，任意单条读数被替换时曲率判定是否保持一致。

解压源码后用 Python 3.12 运行以下命令。回放只使用标准库。

```bash
python -S run60.py
```

[仪器误差复核与强基线](VALIDATION.md) · [标定方法与完整结果](CALIBRATION.md) · [数据来源](DATA_PROVENANCE.md)

## English

CRS Find supports sensor calibration, error bounds, and independent verification. It estimates temperature from Pt100 resistance, classifies load-cell curvature, and selects measurement locations for a given error budget.

| Evaluation on published measurements | CRS Find | Matched baseline |
|---|---:|---:|
| Three-point Pt100 calibration, held-out BIPM table residual (MAE) | **4.071 mK** | **8.222 mK** with a forward quadratic fit |
| Load-cell prediction, maximum interval width | **22.40% narrower** | Uniform six-point calibration |

The Pt100 **4.071 mK** value measures agreement with the published table. Physical temperature accuracy also depends on sensor deviation, reference uncertainty, quantization, lead resistance, and self-heating.

Both listed six-point designs covered all 20 held-out load-cell readings. The additional D-optimal design gave a narrower interval under the same bound calculation. An independent verifier also checks that the curvature decision survives replacement of any one reading under the stated error bound.

Extract the source and run the following with Python 3.12. The replay uses only the standard library.

```bash
python -S run60.py
```

[Instrument-error validation and baselines](VALIDATION.md) · [Calibration methods and full results (Chinese)](CALIBRATION.md) · [Data provenance](DATA_PROVENANCE.md)
