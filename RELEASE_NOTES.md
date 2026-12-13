# CRS v0.5 — Tabular synthesis and recursive certification

The new crs_v05 package adds empirical expression search over signed and noisy data. A separate compatibility command runs the original v0.3 experiments without changing the archived traces. See [evaluation](crs_v05/RESULTS.md) and [reproduction instructions](crs_v05/README.md). Prediction accuracy is not a certificate of identity or a guarantee under drift.

# CRS v0.1 — Initial research release

This release introduces observation-driven inverse relation synthesis for products, magnitudes and extrema; order-preserving library initialization; and bounded-error interval certificates. It includes source, frozen learned relations, benchmark records and reproducibility scripts.

In the 1,024-parent six-task benchmark, the inverse backend takes 115.69 ms versus 1,576.75 ms for block caching and 507.36 ms for proportional elimination. All 432 paired admission outcomes agree in the original main experiment; 881 feasible noisy candidates and 9,657 feasible numerical stress candidates are retained. Small-library workloads favor block caching. The results describe the included benchmarks rather than universal performance.

License: Apache-2.0 (project-owned code).
