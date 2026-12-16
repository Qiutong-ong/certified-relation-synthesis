# Certified Relation Synthesis · v0.8

CRS learns executable equations from numerical data and uses certified bounds to reduce computation in exact decisions. v0.8 packages the SECA.3 work on residual-driven symbolic search and query-informed exact inner-product retrieval.

- **Symbolic regression.** Export an executable expression with `solve`. Use `solve_residual` to add terms that reduce the incumbent model's residual in both directions across training folds.
- **Certified retrieval.** Learn a coordinate order from historical queries. At query time, partial dot products and remainder bounds eliminate candidates before the survivor set is resolved by the exact decision kernel.
- **Forecasting and relation reuse.** Fit multi-channel forecasts, reuse symbolic relations through `Bank`, and inspect numerical decision receipts.

[Download v0.8](https://github.com/Qiutong-ong/certified-relation-synthesis/releases/tag/v0.8) · [Competitor benchmark](docs/v0.8-benchmarks.md) · [中文研究报告](REPORT-SECA3.md) · [API and reproduction](FUSION.md)

## Results at a glance

Compared with the preceding symbolic kernel, cross-fold residual search reduced median held-out NRMSE by **24.1% on Yacht**, **5.9% on Airfoil** and **27.8% on Energy Heating** across five shared splits. On the Fashion-MNIST exact retrieval task, the learned margin order cut inference time by **27.3%** relative to energy ordering with the same grouped bound. All tested winner indices agreed with the exact reference.

In a fresh matched-split benchmark, v0.8 recorded lower median NRMSE than PySR 2.7.3 on Concrete, Airfoil and Yacht under the stated search budget. It led both comparators on Yacht, while LightGBM 4.7.0 led on Concrete and Airfoil.

The [benchmark report](docs/v0.8-benchmarks.md) gives matched-split PySR and LightGBM results, timing budgets, exact scan baselines and per-split records.

## Quick start

```bash
python -m pip install .
python -m unittest discover -q
```

```python
from crs_v05 import solve_residual
from crs_next import CertifiedArgmax, CoordinateArgmax, coordinate_order

equation = solve_residual(X_train, y_train, X_valid, y_valid)
print(equation.expression)

base = CertifiedArgmax(weights, anchor)
order = coordinate_order(base, historical_queries, objective="margin")
engine = CoordinateArgmax(base, order, prefix=min(240, base.d - 1))
index, receipt = engine.predict(query)
assert base.verify_receipt(query, index, receipt)
```

The retrieval example expects at least two input coordinates. See the [API guide](FUSION.md) for exact scan, validation and configuration examples.

[Data provenance](DATA_PROVENANCE.md) · [Changelog](CHANGELOG.md) · [Development history](DEVELOPMENT_HISTORY.md) · [Apache-2.0](LICENSE)
