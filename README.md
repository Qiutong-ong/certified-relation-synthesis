# Certified Relation Synthesis (CRS)

**v0.5** | Apache-2.0 (project-owned code)

CRS learns executable expressions from numerical examples and certifies recursive products when observation bounds are available.

| Task | Entry point | Output |
|---|---|---|
| Discover equations from a table | `solve(..., mode="auto")` | Formula, coefficients and predictions |
| Model changing operating conditions | `solve(..., mode="stable")` | Smooth transitions and interactions between inputs |
| Adapt to a persistent shift | `calibrate(model, X_recent, y_recent)` | A copy with a checked intercept correction |
| Reuse relations | `Bank` | JSON rules with dependency tracking |
| Certify recursive products | [crs_v03](crs_v03/README_v03.md) | Joint gain intervals, replay checks and local repair |

[中文指南](crs_v05/README.md) · [Full benchmark results](crs_v05/RESULTS.md) · [Reproduce v0.3](crs_v03/README_v03.md)

## Comparison

The table uses the same rows and targets for all methods shown on each line. Higher is better. A dash means the comparison was not run.

| Test | CRS v0.5 | PySR 2.7.3 with extra search | ExtraTrees |
|---|---:|---:|---:|
| Feynman I, NRMSE ≤ 0.0001 | **41/51** | 29/51 | 0/51 |
| Feynman I, R² > 0.999 | **44/51** | 41/51 | 1/51 |
| Feynman I–III, R² > 0.999 | **86/99** | — | 1/99 |
| Same equations with 5% label noise, R² > 0.999 | **81/99** | — | 0/99 |
| Power plant, grouped R² | 0.9465 | 0.9370 | **0.9569** |
| Concrete strength, grouped R² | **0.8578** | 0.7762 | 0.8562 |
| Airfoil noise, grouped R² | 0.7689 | 0.7056 | **0.7761** |
| Simulated heating demand, grouped R² | 0.3268 | −2.5929 | **0.9370** |

PySR searches symbolic expressions. ExtraTrees is a predictive ensemble. CRS exports mathematical expressions and separately supports bounded product certification. The UCI comparison uses seed 71, the split shared by all three methods. The [scorecard](crs_v05/RESULTS.md) also reports averages across two sets of six splits, time transfer, additional data and paired tests. Feynman is a development benchmark. The strict threshold separates the two symbolic solvers more clearly than R² > 0.999.

## Quick start

From the repository root, with NumPy installed:

```python
import numpy as np
from crs_v05 import solve

X = np.random.default_rng(17).normal(size=(500, 3))
y = abs(X[:, 0]) + X[:, 1] * X[:, 2]
model = solve(X[:300], y[:300], X[300:400], y[300:400], mode="stable")
print(model.expression)
print(model.predict(X[400:405]))
```

Run `python -m crs_v05.report` for the complete scorecard. Run `python -m crs_v05.compat` to rebuild the v0.3 experiments in a temporary directory using the original dependencies.

## Archived v0.3 results

Cite v0.3 using its [Zenodo DOI](https://doi.org/10.5281/zenodo.25030647).

CRS v0.3 synthesizes recursive product relations, certifies them with a shared gain model, and reuses earlier observations when a parent relation drifts. It keeps the original inverse-synthesis implementation in the repository root. The v0.3 code, experimental traces and replay audits are in [`crs_v03/`](crs_v03/).

- **Joint precision certificates.** Sparse elimination witnesses with a linear-programming fallback achieved the same 0.002 precision threshold with 13.75 new readings per 36-task stream, compared with 36 for direct calibration. All 4,608 archived certificate checks passed independent LP replay.
- **Recursive synthesis.** Under a finite product grammar, recursive promotion identified 190 of 288 tasks, compared with 62 for a frozen library. Of those 190 tasks, 128 used a newly promoted parent.
- **Versioned repair.** In the controlled single-root drift experiment, active diagnosis and certification across all remaining hypotheses used 5.25 new readings per 36-task stream, on average.

See the [v0.3 research report and reproduction instructions](crs_v03/README_v03.md) for the experiment protocols, costs and full results.

## Original v0.1 implementation

The [v0.1 release](https://github.com/Qiutong-ong/certified-relation-synthesis/releases/tag/v0.1) introduced observation-driven inverse retrieval for products, magnitudes and extrema. Its archived source is available at [DOI 10.5281/zenodo.25029481](https://doi.org/10.5281/zenodo.25029481).

CRS is a research prototype for acquiring reusable executable mathematical relations from observations. It combines typed relation libraries, observation-driven candidate generation, independent validation and relation promotion. Inverse synthesis uses algebraic constraints to retrieve compatible parent pairs before constructing full expressions.

## Contributions

- **Certified relation representation:** executable relations with typed composition, validation and dependencies.
- **Inverse retrieval:** projective angular indexing for products, additive interval indexing for magnitudes, and dominance-aware retrieval for extrema.
- **Bounded-error feasibility:** intersection of scalar intervals gives a necessary and sufficient real-arithmetic feasibility condition for a specified candidate and error bound. This experimental backend is separate from the default admission procedure.
- **Resource-aware execution:** ordered deduplication and block caching for small libraries; inverse search for larger libraries. Previously validated expressions can be serialized and replayed.

## Recorded benchmark results

Six-task streams, two seeds per size, shared fast initialization, milliseconds (median):

| Parent relations | Block cache | Proportional elimination | Inverse synthesis |
|---:|---:|---:|---:|
|64|11.76|10.59|8.37|
|256|131.25|50.87|36.65|
|512|423.35|142.53|53.83|
|1024|1576.75|507.36|115.69|

At 1,024 parents, the ratios are 13.63x and 4.39x. The original small-library 18-task streams favor block caching (17.35 ms versus 42.63 ms). All 432 paired admission outcomes match in the original main experiment; 120/120 accepted inverse relations replay successfully. In 144 bounded-noise trials, all 881 feasible pairs survive retrieval. In 1,200 numerical stress trials, all 9,657 feasible pairs survive. These are finite benchmark results, not general floating-point guarantees. The expanded libraries use constructed kernels; the experiments use OpenCV operators, scikit-image sample patches and simulated noise. At 5% noise only 16/36 true parent pairs are selected by minimum residual. The comparisons are against internal baselines; external program synthesis comparisons remain future work.

## Reproduce v0.1

Use a clean Python 3.13 environment. Commands below run from the repository root. The archived CSVs and logs document the original experiments; scripts overwrite corresponding results. Preserve a separate copy if comparing runs.

```sh
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
python -m pip install -r requirements.txt
python prepare_data.py
python verify.py
python noise.py
python run.py
python fast_init.py
python fair.py
python check_results.py
```

`prepare_data.py` reconstructs the 512 original patches from upstream sample images, which are not bundled. `linear.csv` and `linear_kernels.npz` are frozen learned inputs from the preceding experiment; `python incremental.py` rebuilds them (and writes additional outputs). `scale.py` is a historical comparison with different initialization; use `fair.csv` for the shared-initialization comparison. `inverse_v1.py` preserves the earlier KD-tree backend. See [the detailed Chinese research report](docs/research-report-zh.md) and [data provenance](DATA_PROVENANCE.md).

## Citation and license

Qiutong Meng, Nanjing Forestry University. [ORCID](https://orcid.org/0009-0009-0454-4842). See [CITATION.cff](CITATION.cff) for citation metadata. Project-owned code is distributed under the Apache License 2.0; upstream dependencies and images retain their respective terms. See `LICENSE` and `DATA_PROVENANCE.md`.
