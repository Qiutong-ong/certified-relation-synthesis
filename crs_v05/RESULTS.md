# CRS v0.5 measured results

Counts refer to tables, not sample rows. NRMSE is test RMSE divided by population standard deviation. Nonfinite predictions fail both thresholds.

| Solver and sample | Tables | NRMSE ≤ 0.0001 | R² > 0.999 | Median R² | Invalid tables |
|---|---:|---:|---:|---:|---:|
| CRS, I | 51 | 41 | 44 | 1.000000 | 0 |
| PySR, I, original | 51 | 25 | 33 | 1.000000 | 2 |
| PySR, I, extended | 51 | 29 | 41 | 1.000000 | 0 |
| CRS, I–III, 0% label noise | 99 | 82 | 86 | 1.000000 | 0 |
| ExtraTrees, I–III, 0% label noise | 99 | 0 | 1 | 0.914400 | 0 |
| CRS, I–III, 5% label noise | 99 | 0 | 64 | 0.999851 | 0 |
| ExtraTrees, I–III, 5% label noise | 99 | 0 | 0 | 0.914413 | 0 |

Additional PySR runs on 26 validation misses. Validation selected the new formula on 18 tables.

## Matched volume I outcomes

| Rule | CRS only | Extended PySR only | Both | Neither | Exact paired p |
|---|---:|---:|---:|---:|---:|
| Strict | 13 | 1 | 28 | 9 | 0.00183 |
| R² > 0.999 | 7 | 4 | 37 | 3 | 0.54883 |

The two-sided sign test counts discordant equations. Related equations can violate independence. These are regression benchmarks, not a prospective random sample. No unit metadata was supplied to either method.

## UCI grouped splits

Mean test R² across six group assignments and individual scores for the first assignment. Seed 71 is the only PySR comparison. Energy is simulated.

| Data | CRS mean | Trees mean | CRS 71 | Trees 71 | PySR 71 |
|---|---:|---:|---:|---:|---:|
| power | 0.9437 | 0.9589 | 0.9437 | 0.9569 | 0.9370 |
| concrete | 0.8339 | 0.8780 | 0.8338 | 0.8562 | 0.7762 |
| airfoil | 0.7448 | 0.8168 | 0.7747 | 0.7761 | 0.7056 |
| energy | 0.0373 | 0.4702 | -0.7174 | 0.9370 | -2.5929 |

## Separate transfer checks

Test R² on 2015 gas turbine measurements or a grouped wine split.

| Target | CRS | ExtraTrees |
|---|---:|---:|
| CO | 0.5985 | 0.5459 |
| NOX | -0.4908 | -0.5387 |
| red | 0.3039 | 0.2556 |
| white | 0.3204 | 0.3446 |
