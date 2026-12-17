# SECA.8 — persistent conditional innovation (research release)

## Contribution
This release completes the interrupted WIP experiment. The stable and auto paths and exact-decision kernels remain unchanged. `RelationSpace.propose` retains the WIP rank-one fold-local Schur state; `RelationSpace.propose_innovation` is an optional alternative that learns the joint contribution of historical symbolic operands rather than choosing them one at a time. Historical assets retain expressions, not source observations. Explicit `remember` still requires a caller-supplied assessment set; callers must ensure semantic schema correspondence and disjoint source and target data. Neither transfer route is a predictive certificate.

For centered standardized raw design B, history design A, response y, fit n, raw penalty n*alpha and history penalty n*lambda, let G=B'B+n*alpha I, H=G^{-1}B'A, w0=G^{-1}B'y. Elimination yields S=A'A-A'BH and t=A'(y-Bw0). With S=U diag(s) U', the history coefficient is v(lambda)=U diag(1/(s+n*lambda)) U't, and raw coefficient w=w0-Hv. Thus one factorization yields the entire regularization path, including lambda=infinity (raw ridge). Independent fit folds select lambda using held-out squared error, at least two positive folds and a small net gain threshold. External validation labels only score the chosen model; its input values are checked for valid historical operand evaluation. This is empirical model selection, not a prospective guarantee.

The optimized path computes each fold's centered additive moments once. Training moments are the sum of the other blocks. Held-out loss is the quadratic form of the coefficient vector (including the response coefficient -1) in the held-out moment matrix centered at the training mean. The common conditioning transform is algebraically canceled by fold-local scaling. Near-zero or nonfinite moment losses fall back to direct prediction. `moments=False` exposes the independent direct path. This avoids reevaluating all held-out rows at every regularization strength. No novelty claim is made for Schur elimination, ridge paths or additive sufficient statistics.

## Experiment
`python -m crs_next.seca8finalbench results/seca8_final.json` (one BLAS thread). Three seeds 1901–1903; 5 tabular datasets with the same response and 3 pairs of different Digits pixel responses, 24 disjoint source/target splits. The source training, source validation and assessment use 30%, 10%, 10% of rows; target training, validation and test use 20%, 15%, 15%. Three interleaved timings, median per split. Target time includes learning and test prediction, excludes source training and assessment. Equal-weight mean test NRMSE across splits. Historical source training + assessment separately totaled 3.081 seconds. Random splits do not establish temporal/group generalization. This panel differs from the original v0.5 benchmark.

| Target route | Sum seconds | Mean test NRMSE |
|---|---:|---:|
| Stable cold | 2.39711 | .783419 |
| WIP greedy warm | .55031 | .810709 |
| WIP warm without expansion | .23015 | .805683 |
| WIP empty | .27615 | .819216 |
| History calibration | .11317 | .816746 |
| Raw ridge | .00986 | .806842 |
| Joint ridge (raw and history, equal fixed penalty) | .09801 | .796918 |
| Conditional innovation, direct folds | .26223 | .791404 |
| Conditional innovation, moments | .24750 | .791404 |

Moment and direct routes selected identical penalties and achieved identical NRMSE on all 24 splits. The moment implementation is 1.06x faster in aggregate; timing is variable. Innovation vs greedy warm: 2.22x faster and 2.38% lower mean error; 17 better, 2 equal, 5 worse. Vs fixed joint ridge: 0.69% lower mean error, 13 better and 11 worse, but 2.53x slower. Vs cold stable: 9.69x target-only speedup and 1.02% higher mean error (9 better, 15 worse). Vs raw ridge: 14 better, 9 equal, 1 worse; much slower. History used on 15/24 splits. On same-response splits innovation mean NRMSE .78146 vs raw ridge .78190 and stable .79426; on cross-response splits .80798 vs raw ridge .84842 and stable .76536. This is not consistent superiority. First-use total cost including source learning (3.329 seconds) exceeds cold target learning (2.397 seconds); multi-target amortization is not measured. The 15 same-response splits also have a pooled-data comparator, where source data retention is allowed; it is not a comparable memory regime.

The benchmark includes the current WIP implementation, not the earlier interrupted snapshot's incomplete timing output. New code is optional; no claim of overall v0.5 superiority. Original physical equations and industrial datasets not rerun. No GPU evaluation or formal proof of prediction reliability. Existing exact computation files are unchanged.

## Use
```python
from crs_v05 import RelationSpace
space = RelationSpace(['a', 'b'])
# space.remember(source_model, independent_assessment_X, independent_assessment_y, max_error=1.0)
# r = space.propose_innovation(target_X, target_y, validation_X, validation_y)
# r.model.predict(new_X)
```

`results/seca8_final_tests.log` records 134 passing unit tests. New independent tests check joint ridge against explicit refits, fold-moment loss against explicit fold predictions, validation label independence, and empty/invalid histories. The recursive transfer state is also checked against explicit conditional gains. Source archive excludes caches and transient builds.
