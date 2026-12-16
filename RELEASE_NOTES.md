# CRS v0.8

CRS v0.8 brings cross-fold residual search to executable symbolic regression and query-informed coordinate ordering to exact inner-product retrieval. Both build on the existing relation and certificate APIs.

- Yacht, Airfoil and Energy Heating held-out NRMSE improved by 24.1%, 5.9% and 27.8% against the preceding symbolic kernel.
- On Fashion-MNIST, margin-based coordinate ordering reduced query time by 27.3% relative to energy ordering with the same grouped bound. Exact winner indices matched throughout.
- The source includes the benchmark scripts, per-split metrics and a Chinese research report.

[Competitor benchmarks](docs/v0.8-benchmarks.md) · [API and reproduction](FUSION.md) · [中文研究报告](REPORT-SECA3.md)

# CRS v0.5 — Tabular synthesis and recursive certification

CRS v0.5 adds noise-weighted factor recovery, smooth interaction terms and offset calibration from recent observations. On 99 equation tables with 5% label noise, 81 reach R² > 0.999, up from 64. The clean count remains 86. The [scorecard](crs_v05/RESULTS.md) compares PySR and ExtraTrees on shared inputs, including grouped and time-based checks. [Usage and reproduction](crs_v05/README.md) cover the new API and original v0.3 compatibility suite.

# CRS v0.1 — Initial research release

This release introduces observation-driven inverse relation synthesis for products, magnitudes and extrema; order-preserving library initialization; and bounded-error interval certificates. It includes source, frozen learned relations, benchmark records and reproducibility scripts.

In the 1,024-parent six-task benchmark, the inverse backend takes 115.69 ms versus 1,576.75 ms for block caching and 507.36 ms for proportional elimination. All 432 paired admission outcomes agree in the original main experiment; 881 feasible noisy candidates and 9,657 feasible numerical stress candidates are retained. Small-library workloads favor block caching. The results describe the included benchmarks rather than universal performance.

License: Apache-2.0 (project-owned code).
