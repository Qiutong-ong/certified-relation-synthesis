# CRS v0.5 measured results

Counts refer to tables, not sample rows. NRMSE is test RMSE divided by population standard deviation. Nonfinite predictions fail both thresholds.

| Solver and sample | Tables | NRMSE ≤ 0.0001 | R² > 0.999 | Median R² | Invalid tables |
|---|---:|---:|---:|---:|---:|
| CRS, I | 51 | 41 | 44 | 1.000000 | 0 |
| PySR, I, original | 51 | 25 | 33 | 1.000000 | 2 |
| PySR, I, extended | 51 | 29 | 41 | 1.000000 | 0 |
| CRS, I–III, 0% label noise | 99 | 82 | 86 | 1.000000 | 0 |
| ExtraTrees, I–III, 0% label noise | 99 | 0 | 1 | 0.914400 | 0 |
| CRS, I–III, 5% label noise | 99 | 0 | 81 | 0.999914 | 0 |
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
| power | 0.9454 | 0.9589 | 0.9465 | 0.9569 | 0.9370 |
| concrete | 0.8421 | 0.8780 | 0.8578 | 0.8562 | 0.7762 |
| airfoil | 0.8083 | 0.8168 | 0.7689 | 0.7761 | 0.7056 |
| energy | 0.4013 | 0.4702 | 0.3268 | 0.9370 | -2.5929 |

## Separate transfer checks

Test R² on 2015 gas turbine measurements or a grouped wine split.

| Target | CRS | ExtraTrees |
|---|---:|---:|
| CO | 0.5985 | 0.5459 |
| NOX | -0.4908 | -0.5387 |
| red | 0.3039 | 0.2556 |
| white | 0.3335 | 0.3446 |

## Additional generalization checks

Six additional group splits (151–156), two chronological tests and one held-out hull test. Values are test R². Previous refers to commit 92e588c.

| Data | CRS | Previous | ExtraTrees |
|---|---:|---:|---:|
| power | 0.9427 | 0.9416 | 0.9565 |
| concrete | 0.7868 | 0.7692 | 0.8649 |
| airfoil | 0.8282 | 0.7354 | 0.8417 |
| energy | -0.5536 | -1.3734 | 0.3392 |
| bike | -0.6268 | -0.6268 | -0.5602 |
| appliances | -0.2479 | -0.2479 | -1.0360 |
| yacht | 0.9971 | 0.9971 | 0.9957 |

## Offset adaptation on gas turbine data

The same rule uses 2014 labels for both estimators after model selection. Only 2015 is scored. Direct predictions use the original fitted coefficients.

| Target | CRS direct | CRS adjusted | ExtraTrees direct | ExtraTrees adjusted |
|---|---:|---:|---:|---:|
| CO | 0.5985 | 0.5985 | 0.5459 | 0.5459 |
| NOX | -0.4908 | 0.5044 | -0.5387 | 0.5825 |
