# CRS 0.6-dev8 + SECA.6

## Summary

Two distinct changes: (1) preserve the stable learner's model-selection logic while eliminating redundant gate evaluation and repeated sorting of discrete level pairs; (2) optional residual-driven generation of learned coordinates, expressed using the existing formula language. Default stable and auto paths retain the SECA.5 model-selection semantics; the new structural path is opt-in. No changes to the exact decision certificate code. The complete v0.5 acceptance suite is still unavailable.

## Computational mechanism

For each axis, compute gate values once. Interaction feature p,q is their elementwise product; reuse indexed gate arrays both in screening and in bounded-block sufficient-statistic accumulation. This preserves product arithmetic and eliminates repeated AST evaluation. Repeated design checks encode distinct levels into consecutive integers. For variables i,j, each paired level maps bijectively to `code_i * levels_j + code_j`. A histogram with all bins allocated, including missing cells, replaces lexicographic sorting of each pair of columns. A minimum count of at least three is exactly the original full-factorial coverage criterion. Cache each unordered pair only once. Short-circuit ineligible axes. These optimizations preserve the mathematical calculation; floating-point reductions need not be bit-identical. The comparison below checks held-out error, not universal equivalence of all selected expressions.

## Learning mechanism

A previously fitted formula is a starting point, not a fixed representation. Let Z be training-standardized inputs, r=y−f(Z) be its training residual. Use the training SVD to form a regularized whitening map W (singular directions below 1e−7 relative threshold discarded). In whitened coordinates H=ZW, propose axes from H^T t and extremal eigenvectors of H^T diag(t) H for t equal to centered y and centered r. The signed residual covariance captures candidate directions of unresolved quadratic structure. Map the axes back to input coordinates, normalize, canonicalize sign, and remove near-duplicates. Each learned coordinate is an explicit affine expression; generate its linear, square and absolute-deviation features with train-only quantiles. Fit a ridge correction to residuals, compare fixed ridge and step-size values, export the ordinary Model and evaluate its actual predictions. Require a paired validation improvement exceeding both 3% of incumbent mean loss and one descriptive standard error. Exact-fit incumbent exits early. The incumbent itself was previously selected using validation; this guard is not a statistical certificate, and it does not guarantee generalization. Only training residual labels generate axes; no test labels enter. The structural path can substantially increase expanded expression complexity and has mixed test results. It is optional, not a replacement for the default. No claims of novelty for spectral methods or ridge fitting.

## Benchmark

`python -m crs_next.seca6bench results/seca6_fresh.json V05_SOURCE SECA5_CRS_V05 2`

V05_SOURCE points to source verified by official v0.5 tag hashes in seca5bench.py. The SECA.5 reference was extracted from archive SHA256 a8ef3fd75f1c8a7455e1b8923d9088efac5f7e84cbbd9357189f57342ca4f0c9. Same train, validation and test indices; two interleaved timing repeats, single-threaded BLAS, training and prediction time included, excluding data I/O/imports. 14 packaged real datasets (12 previous datasets, plus Spector and ANES96; binary/ordinal responses treated as numerical targets for comparable NRMSE, not classification accuracy). 42 splits, seeds 1001–1003 except Macrodata's same three chronological cutoffs as SECA.5; Grunfeld held out by firm. Shared datasets and overlapping splits are not independent replications. The implementation was constructed before this run; early observations did not change its normal-input decisions. NRMSE = test RMSE / population test SD. Improvement and degradation use 1e−8 tolerance. Full raw logs and times included.

| Mode | Sum seconds | Wins/ties/losses vs v0.5 stable |
|---|---:|---:|
| v0.5 stable | 7.71314 | — |
| SECA.5 stable | 3.16918 | 0/42/0 |
| SECA.5 adaptive | 3.42076 | 11/30/1 |
| SECA.6 stable | 2.25742 | 0/42/0 |
| SECA.6 adaptive | 2.52360 | 11/30/1 |
| SECA.6 structural | 3.29064 | 13/27/2 |

Stable max absolute NRMSE difference vs v0.5: 2.06e−13. Stable summed speedup: 3.42x vs v0.5 and 1.40x vs SECA.5; 31/42 individually faster vs SECA.5, not all. Structural vs SECA.6 adaptive: 3 wins, 37 ties, 2 losses; it changed five predictions, improved Grunfeld 1001 and Macrodata 812/813, worsened Diabetes 1001/1003. Runtime overhead and expanded expression cost are substantial: the structural mode is not the preferred production default. Adaptive and structural do not have formal distribution-free prediction guarantees.

| Data | Median v0.5 stable ms | SECA.5 stable ms | SECA.6 stable ms |
|---|---:|---:|---:|
| Diabetes | 381.419 | 126.159 | 112.451 |
| Fair | 1134.151 | 469.292 | 291.395 |
| RandHIE | 923.120 | 351.744 | 311.185 |
| ANES96 | 113.703 | 65.568 | 50.627 |

Other cases, including tiny-task timing noise and losses, are included in JSON. No speedup claim on each individual workload. The main cumulative speed gain comes from larger tables.

## Safety, test and reproduction

115 unit tests passed (109 inherited + 6 new). Tests cover rank-deficient learned coordinates, affine export, exact fit preservation, validation guard, exact gate products and missing-cell count equivalence. The synthetic unit cases are implementation checks, not performance evidence. Original native exact argmax and all old certificate and fallback paths remain unchanged. Full formal floating-point verification and full original PMLB/UCI v0.5 data rerun are outstanding; no external PySR competition was run. Structural mode has no persistent cross-task learning and no confirmed net quality breakthrough.

```python
from crs_v05 import solve
m = solve(X_train, y_train, X_val, y_val, mode='stable')
a = solve(X_train, y_train, X_val, y_val, mode='adaptive')
s = solve(X_train, y_train, X_val, y_val, mode='structural')  # experimental
```

`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest discover -q`

`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m crs_next.seca5bench results/seca6_symbolic.json V05_SOURCE symbolic 2`

Symbolic/auto regression on 12 existing fixed splits: v0.5 3.049786 s, SECA.6 3.014087 s; ratio 1.012x; maximum NRMSE difference 0. Recheck, not a new independent panel.
