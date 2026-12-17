# CRS 0.8.1-dev42 + SECA.50

[Prediction experiments and reproduction](REPORT-SECA50.md). Optional modules in crs_v05 are adaptive50, spatial50 and errorforecast50. Existing defaults unchanged.

# CRS 0.8.1-dev41 + SECA.49

Experimental prediction API in crs_v05.localtransfer.predict. Separate bounded image audit in crs_next.cross49. See [SECA.49 results and assumptions](REPORT-SECA49.md).

# CRS 0.8.1-dev40 + SECA.48

Prediction-focused experiments: source-specific nonlinear response geometry, source-conditioned residual kernels, and contrast-normalized image residual dictionaries. Matched affine ablations and new real target outcomes included. Modest gains in some panels, no general nonlinear accuracy advantage; previous defaults remain unchanged. [Report](REPORT-SECA47.md) · [records](results/seca47/).

# CRS 0.8.1-dev37 + SECA.45

Guarded polynomial quotient compilation: exact substitution identities, query-level residual guard, precompiled rounding margin, joint term-pruning budgets. 31-environment confirmation; 365 tests passed. Optional research path; no general speed advantage over strong chunked static compression. [Report](REPORT-SECA45.md) · [records](results/seca45/).

# CRS 0.8.1-dev36 + SECA.44

Adaptive exact dyadic polynomial ledger and shared multi-tolerance snapshots. 256-source ledgers: 65.64% smaller and 2.56x faster construction; 31 real snapshot-family workloads 2.03x versus dev35 with identical outputs. 359 tests passed; learning defaults unchanged. [Report](REPORT-SECA44.md) · [records](results/seca44/).

# CRS 0.8.1-dev35 + SECA.43

Exact dyadic-integer polynomial ledger, cached rational means, source-domain guarded nonlinear transfer. 31/31 real compilation workloads faster with identical snapshots and query bounds; 33 guarded transfer settings; 354 tests passed. Fixed-lattice ledger increases archival working memory; existing default learning routes unchanged. [Report](REPORT-SECA43.md) · [records](results/seca43/).

# CRS 0.8.1-dev34 + SECA.42

Certified growing polynomial relation basis: exact reversible weighted coefficient ledger, shared monomial execution, box-budgeted centered term elimination, typed coefficient bounds and version-matched full fallback. 52 real settings, 349 tests passed. Optional path; default unchanged. [Report](REPORT-SECA42.md) · [records](results/seca42/).

# CRS 0.8.1-dev33 + SECA.41

Revocable weighted affine banks, nested outward coefficient intervals, target-trained group correction compressed into one affine reference, independent audit integration. 100 real task settings; 2048-source reweighting 7.41x versus vectorized rebuild, 342 tests passed. [Report](REPORT-SECA41.md) · [records](results/seca41/). Optional path, default learning unchanged.

# CRS 0.8.1-dev32 + SECA.40

Incremental equal-weight affine history compilation, optional outward-rounded coefficient and query error bounds, immutable snapshots and explicit scope/port contracts. 26 real prediction settings: 7.96x hot path; 50 cross-fit tasks: 1.25x with unchanged audit selections, prediction differences <=2.89e-15. 335 tests passed. [Report](REPORT-SECA40.md) · [records](results/seca40/). Default learning paths unchanged.

# CRS 0.8.1-dev31 + SECA.39

Certificate zero-gain screening and task-local shared audit prediction. 208 real configurations preserve all audit decisions, lower bounds and predictions. Statistical audit path 5.68x, empirical path 1.09x; strict audit still admits no real-data transfers in this panel. 329/329 tests. [Report](REPORT-SECA39.md) · [records](results/seca39/).

# CRS 0.8.1-dev29 + SECA.37

Optional multi-environment consensus basis and independently audited transfer (`consensus_basis`, `audit_policy`). Reuses typed Evidence/Obligation ledger; empirical claims cannot grant statistical permits. Model snapshots, scope checks and candidate mutation fallback. 317/317 tests; controlled hidden subspace recovery, but no real-data improvement over full-budget dev27 or specialist biharmonic. Default paths unchanged. [Report](REPORT-SECA37.md) · [records](results/seca37/).

# CRS 0.8.1-dev28 + SECA.36

Optional evidence-constrained directional transfer: source-only response basis, groupwise directional gates and hierarchical common-plus-direction adaptation. Controlled partial transfer succeeds; real-image transfer remains marginal against compiled biharmonic, and global scalar transfer remains competitive. Default paths unchanged. [Report](REPORT-SECA36.md) · [records](results/seca36/).

# CRS 0.8.1-dev27 + SECA.35

Optional multi-output reference-conditioned relation geometry and fixed-mask biharmonic compilation. Real spatial/cross-population panel: 21 target settings, 9.03% lower mean NRMSE than pooled kernel ridge, 3.52x inclusive speed; specialist compiled biharmonic remains stronger on second image panel. 304/304 tests. [Report](REPORT-SECA35.md) · [records](results/seca35/).

# CRS 0.8.1-dev26 + SECA.34

Optional additive relation kernel with low-rank spectral transfer (`propose_spectral_transfer`, `resolvent_family`). 112 real target settings preserve configuration and predictions within 5.69e-14 versus independent eigensolves; 1.54x same-objective target speed, 3.07x isolated candidate computation (32/32 faster). Existing defaults unchanged. 296/296 tests. [Report](REPORT-SECA34.md) · [records](results/seca34/).

# CRS 0.8.1-dev25 + SECA.33


SECA.33 adds optional remaining-merit bounded geometry selection (`propose_adaptive_geometry`) and opt-in cross-kernel query sharing (`predict_geometry_family(..., share_query=True)`). Neither is a new default: real task tests did not show consistent end-to-end acceleration. [Report](REPORT-SECA33.md) · [records](results/seca33/).

Task-scoped final-fit sharing and `predict_geometry_family` (exact-state-checked query sharing). See [REPORT-SECA32.md](REPORT-SECA32.md). Existing single-model APIs remain available.

# CRS 0.8.1-dev22 + SECA.30

Maintenance: reuse raw-penalty-dependent held-out law projections, eliminate inactive law solves for infinite penalties, and reassociate observation-side coefficient reconstruction. 108 real targets × two solver paths preserve route/configuration/weight with max prediction difference 4.28e-15. Overall target time essentially unchanged (0.46% lower); controlled kernels improve 1.13x/1.27x/1.05x. 283/283 unit tests. See [report](REPORT-SECA30.md) and [records](results/seca30_anchor.json). No new learning module.

# CRS 0.8.1-dev21 + SECA.29

Maintenance release: shared expression evaluation for non-linear geometry prediction, shared train/query geometry statistics, and elimination of unused law distances and repeated standardization. All four paired geometry paths preserved their selected configurations, weights and predictions on 60 completed real-data settings (240 method pairs); total measured target fit/predict time decreased 1.85%. Controlled shared-law evaluation on real feature rows is 2.09–3.67x faster; isolated distance preparation is approximately unchanged. 280/280 unit tests. The broader real panel timed out after the first 10 streams; only completed records are reported. See [report](REPORT-SECA29.md), [real records](results/seca29_real.json) and [kernel records](results/seca29_kernels.json). No changes to the learning objectives or admission rules.

# CRS 0.8.1-dev20 + SECA.28

Maintenance release: existing observation quotient geometry uses batched local solves, guarded Gram-residual reuse, incremental target Schur blocks, and requested-prefix prediction. Frozen SECA.27 reference and paired replay are included. 276/276 unit tests; 36 real-data splits preserve all acquisition orders and model choices. See [report](REPORT-SECA28.md) and [raw records](results/seca28_optimization.json). Other learning and execution APIs are unchanged.

# CRS 0.8.1-dev19 + SECA.27

Optional observation quotient compiler for partial observation recovery, target-specific greedy Schur elimination, shared prefix innovation prediction, ellipsoid-conditional bounds and independently calibrated joint intervals. 271/271 unit tests. On 18 held-out real-data splits, accuracy improves over random/static acquisition but is comparable to LedoitWolf with the same acquisition rule. Fixed-order 128-prefix photo workload takes 3.29x less combined compile/predict time than separate prefix Cholesky; this is not a general solver ranking. Existing paths unchanged. [Report](REPORT-SECA27.md) · [records](results/seca27_observations.json).

# CRS 0.8.1-dev18 + SECA.26

Full regression audit (265/265 tests after changes), shared fixed-port kernel evaluation, and an experimental fold-local entropy-conditioned port learner (`propose_conditioned`). In 320 real-observation paired settings the learned port does not improve on SECA.25 or the same-size fixed port bank; prior default routes remain unchanged. [Report](REPORT-SECA26.md) · [records](results/seca26_panel.json).

# CRS 0.8.1-dev13 + SECA.21

Experimental cumulative relation geometry: convex mixtures of out-of-fold historical correction directions, a worst-fold residual functional and numerical remaining-objective upper bounds. Three real-observation panels (176 settings each) did not improve upon dev12 consistently; the prior learner remains the recommended path. This version adds optional `propose_geometry`, `placed_functional`, and `fuse_tangent_bounds`. Bounds concern fixed training-fold objectives in exact arithmetic, not future generalization. [Report](REPORT-SECA21.md) · [records](results/seca21/).

# CRS 0.8.1-dev12 + SECA.20

Optional cross-fitted conditional correction contraction. The new learner contracts the history-aware prediction towards a raw model using out-of-fold correction moments, with group-disjoint or expanding-window target folds when requested. It requires training labels only. On 296 real-observation confirmation settings: mean NRMSE 0.798016 vs 0.809923 for dev11, 0.829729 without history, and 0.832886 for ExtraTrees. Batched target learning takes 0.435028 s vs 0.437858 s for dev11 in the replay. Global source-audit evidence is experimental and did not improve confirmation accuracy over neutral evidence; default `evidence=0`. Prior APIs and defaults remain unchanged. [Report](REPORT-SECA20.md) · [records](results/seca20/).

```python
from crs_v05 import propose_conditional
# space: AccuracyLawSpace with independently assessed source laws
# result = propose_conditional(space, X_train, y_train)
# result = propose_conditional(space, X_train, y_train, groups=group_ids)
# result = propose_conditional(space, X_train, y_train, chronological=True)
# result.model.predict(X_test)
```

# CRS 0.8.1-dev11 + SECA.19

Real-observation validation, compiled fold evaluation and symbolic-domain guarding. Optional `compiled_folds=True` batches independent equal-sized folds; unequal folds and near-tie selection fall back to the reference. Optional `guard_domains=True` replaces nonfinite symbolic predictions on individual future rows with a separately fitted raw model. Both switches preserve the existing API defaults. The experimental nonlinear atom transfer and independent target-evidence calibration are also included, but neither establishes a general cross-target advantage. See [report](REPORT-SECA19.md) and [all records](results/seca19/).

```python
# library: AbstractRelationSpace; space: AccuracyLawSpace with assessed source laws
# result = library.propose_compact_joint(space, X_train, y_train, X_val, y_val,
#                                       compiled_folds=True, guard_domains=True)
# result.model.predict(X_test)
```

# CRS 0.8.1-dev10 + SECA.18

Optional compact joint relation solver for repeated low-label targets. Whole assessed laws form a separate regularized direction space; raw and law regularization paths share a spectral calculation. On 96 real-observation target tasks (27–32 fit labels per task), mean NRMSE is 0.870181 vs dev9 0.933534, target-only cumulative time is 0.255565 vs 3.015455 s, and shared historical preparation plus target time is 2.897766 vs 5.657656 s. The cold same-kernel baseline is faster (0.126447 s) with mean NRMSE 0.889885; cross-target transfer remains weak. The broader conditional-pivot learner is experimental and did not beat dev9 in the general natural-data panel. Existing APIs and defaults are preserved. [Report](REPORT-SECA18.md) · [records](results/seca18/).

```python
# library: AbstractRelationSpace; space: AccuracyLawSpace, with assessed source laws
# result = library.propose_compact_joint(space, X_train, y_train, X_val, y_val)
# prediction = result.model.predict(X_test)
```

# CRS 0.8.1-dev9 + SECA.17

Optional separable relation solver compilation: derive two-port product/quotient moment search from assessed abstract laws, reuse equivalent quotient/product source forms, and assess a shortlisted model on disjoint training rows before falling back to the existing learner. See [report](REPORT-SECA17.md) and [records](results/seca17/). All existing APIs remain available.

```python
# lib: AbstractRelationSpace; space: AccuracyLawSpace
# result = lib.propose_separable(space, X_train, y_train, X_val, y_val)
```

# CRS 0.8.1-dev8 + SECA.16 (audited research candidate)

This maintenance round strengthens admission guards, preserves typed expression identity, reuses duplicate source-template analysis, and replays the previous abstraction benchmarks. Existing learning and exact-decision APIs are retained. See [audit report](REPORT-SECA16.md) and [independent checks](results/seca16_audit.json).

## Earlier development results

## SECA.13：候选关系收缩与共享条件算子

`AccuracyLawSpace.propose_accuracy` 默认启用分块候选评分、共享条件矩阵与选中列重放，保留 `reference=True` 运行 SECA.12 原路径。35组自然任务的累计目标拟合及预测耗时降低45.6%，选定配置全部一致。详见 [REPORT-SECA13.md](REPORT-SECA13.md)。

SECA.12 introduces **AccuracyLawSpace**, an opt-in conditional residual spectral learning path with fold-local candidate generation, joint ridge fitting and paired cross-fold selection. On 35 new natural-data task splits it reduces mean test NRMSE 2.36% versus SECA.11 frozen-law transfer and 3.28% versus SECA.11 direct growth. On controlled multi-relation tasks it reduces error substantially, at increased training cost. Existing default paths are unchanged. [Technical report](REPORT-SECA12.md) · [confirmation](results/seca12_confirm.json) · [controlled](results/seca12_control.json).

```python
from crs_v05 import AccuracyLawSpace
space = AccuracyLawSpace(['a', 'b'])
# result = space.propose_accuracy(X_train, y_train, X_val, y_val)
# result.model.predict(X_test)
```

SECA.11 introduces **GrowthLawSpace**: residual-contracted multiplicative relation discovery, rank-one residual correction, and independent-task admission of incremental symbolic directions. The same-score screening kernel is 6.97–20.69x faster than blocked explicit pair materialization in nine controlled kernel cases. Six controlled ten-task streams recover six hidden product pairs; the full workflow is approximately 1.90x faster than fixed quadratic ridge with lower mean future error. In 21 natural-target streams, only four candidates pass independent admission; mean future NRMSE decreases 0.33% but complete workflow time increases 2.70x. This is opt-in research code; existing defaults and native exact-decision APIs remain unchanged. [Technical report](REPORT-SECA11.md) · [kernel](results/seca11_kernel_final.json) · [natural streams](results/seca11_stream_final.json) · [controlled streams](results/seca11_controlled.json).

```python
from crs_v05 import GrowthLawSpace
space = GrowthLawSpace(['a', 'b'])
# p = space.propose_growth(X_train, y_train, X_val, y_val)
# if p.candidate is not None:
#     a = space.confirm_growth(p.candidate, X2_train, y2_train, X2_assess, y2_assess)
# r = space.propose_quotient(X3_train, y3_train, X3_val, y3_val)
```

# CRS 0.8.1-dev2 + SECA.10 (research candidate)

SECA.10 introduces **QuotientLawSpace**, an opt-in rank-compressed law learner that transports the original fold-standardized ridge penalty into the reduced coefficient space. In 18 controlled redundant-library cases using real covariates and constructed source/target labels, target learning and prediction are 1.85x faster in aggregate (2.57x for 32 laws of rank four); maximum test prediction difference is 5.26e-13. Small natural-target streams do not activate the quotient and retain the prior solver. The experimental residual-direction learner is also retained, but is not a default replacement. Existing exact decision and symbolic solver APIs remain unchanged. [Report (Chinese)](REPORT-SECA10.md) · [controlled records](results/seca10_quotient_stress.json) · [kernel ablation](results/seca10_kernel.json) · [natural-task streams](results/seca10_quotient_stream.json).

```python
from crs_v05 import QuotientLawSpace
space = QuotientLawSpace(['a', 'b'], capacity=128, law_capacity=32)
# space.remember(source_model, X_assessment, y_assessment, max_error=1.)
# rank = space.prepare()  # optional eager compilation
# result = space.propose_quotient(X_train, y_train, X_val, y_val)
# predictions = result.model.predict(X_test)
```

# Prior development version: CRS 0.8.1-dev1 + SECA.9

SECA.9 adds **LawSpace**, a persistent source-law coefficient space and shared expression DAG. On 24 paired target tasks it is 2.34x faster than SECA.8 innovation with 0.18% higher mean NRMSE; on 60 separate target tasks across 12 streams it is 2.71x faster with 0.32% higher mean NRMSE. Including source discovery and admission, the latter full workflow costs 7.1% less than SECA.8. Existing solver and exact-decision routes remain unchanged. See [technical report (Chinese)](REPORT-SECA9.md), [paired records](results/seca9.json) and [stream records](results/seca9_stream.json).

```python
from crs_v05 import LawSpace
space = LawSpace(['a', 'b'])
# space.remember(source_model, X_assessment, y_assessment, max_error=1.)
# result = space.propose_law(X_train, y_train, X_val, y_val)
# predictions = result.model.predict(X_test)
```

# CRS 0.6-dev8 + SECA.8

SECA.8 adds an experimental persistent relation space, fold-local Schur updates, and joint conditional spectral transfer with additive fold moments. Stable and auto solver routes remain unchanged. New target-only benchmarks show improved speed and mean error versus the earlier greedy transfer learner, but no consistent superiority to simple joint ridge or cold stable learning. See [SECA.8 report](REPORT-SECA8.md) and [paired records](results/seca8_final.json).

## Prior version: SECA.7

SECA.7 compresses repeated observations, reuses the nested learner's orthogonal factor, and computes pairwise interaction scores from shared moments. On the final 51 paired real-data splits, stable NRMSE matches v0.5 and SECA.6; summed training + prediction is 3.49x faster than v0.5 and 1.06x faster than SECA.6. The experimental `mode="compact"` does not improve on the adaptive learner and is not the default. Existing exact decision certificates are unchanged.

[SECA.7 report](REPORT-SECA7.md) · [paired records](results/seca7_real.json) · [symbolic records](results/seca7_symbolic.json)

SECA.6 reuses gate evaluations across interaction learning and counts repeated settings from cached integer codes. The default stable solver matched the verified v0.5 on 42 paired real-data splits with 3.42x summed speedup (1.40x versus SECA.5). Optional `mode="structural"` learns new projection expressions from training residuals; held-out results remain mixed. Existing exact decision certificates are unchanged. Full v0.5 acceptance remains pending.

[SECA.6 report](REPORT-SECA6.md) · [paired records](results/seca6_fresh.json) · [symbolic records](results/seca6_symbolic.json)

SECA.5 adds incremental residual-moment learning, nested orthogonal fitting, shared expression evaluation, and optional cross-fold reliability adaptation. On 51 paired real-data splits, the stable solver matched the verified v0.5 test NRMSE and reduced summed training + prediction time by 64.8%; the adaptive mode improved 9, tied 39, and regressed on 3. Full v0.5 benchmark acceptance remains pending.

[SECA.5 learning report and reproduction instructions](REPORT-SECA5.md) · [learning records](results/seca5_learning.json) · [additional records](results/seca5_confirm.json) · [symbolic comparison](results/seca5_symbolic.json)

SECA.4 adds a fused native decision kernel, query-sensitive certified FP32 error bounds, local FP64 refinement, and wall-clock-gated execution planning. Exact dyadic fallback, first-index ties and the original APIs are preserved.

[SECA.4 report and reproduction instructions](REPORT-SECA4.md) · [benchmark records](results/seca4_native.json)

```python
import numpy as np
from crs_next import CertifiedArgmax, NativeFullArgmax, NativeCoordinateArgmax, TimedCoordinateArgmax, coordinate_order

base = CertifiedArgmax(weights, np.zeros(weights.shape[1]), quotient=False)
# Fast certified full scan, suitable for batches and unstructured input.
engine = NativeFullArgmax(base)
results = engine.predict_batch(queries)  # list of (winner_index, DecisionReceipt)
# Optional learned coordinate screening; only choose it if wall-clock supports it.
order = coordinate_order(base, history, objective="energy")
screen = NativeCoordinateArgmax(base, order, prefix=prefix)
winner, receipt = screen.predict(query)
valid, checked_rows = screen.verify_screened(query, winner, receipt)
# Historical validation selects a plan only if expected lifetime pays its tuning cost.
planner = TimedCoordinateArgmax(base, history, validation, prefixes=(prefix,), lifetime=10000)
```

Native code is compiled lazily with a local C++17 compiler (`CXX`, default `c++`). No binary is shipped. If compilation is unavailable, the original certified Python execution remains available. The receipt guarantee is the real dot-product argmax of finite binary32 inputs under the stated IEEE arithmetic assumptions, not an assertion about future predictive accuracy.

---

# CRS dev8 + SECA.1 fusion (experimental)

See [FUSION.md](FUSION.md) for the integrated APIs, real-data results and limitations. The original dev8 execution path remains the default. This release adds optional counterexample refinement and cost-gated, immutable certified representation growth. No separate SECA automata code is bundled.

---

# CRS 0.6-dev8 — certificate-focused polish

**Dev8** extends residual obligations with task-invariant quotient compilation, certified FP32/FP64/exact-integer decision refinement, immutable numeric snapshots, and receipt replay. See [REPORT-dev8.md](REPORT-dev8.md) for the proof sketch, limitations, audit, reproducible ablations and related work. Original historical benchmarks below remain historical. New results: `results/polish_dev8.csv`, `results/cancellation_dev8.csv`, `results/dev8_source_inventory.csv`.

# CRS · 0.6.0.dev6

CRS 从数值样本学习可执行关系，可将这些关系编译成连续输入的 CPU 内核，或为离散扫描生成查找表。二分类风险模块单独接收概率与组标识，支持外部分类器。动力学模块将状态增量导出为相同的 Model 表达式。

[本轮实验结果](REPORT.md) · [逐次记录](results) · [表格合成与 CLI](crs_v05/README.md) · [数据来源](DATA_PROVENANCE.md)

## dev6 分提前量关系编译（可选）

在 dev5 的共享时间映射、局部残差和周期模板基础上，按目标通道与 24 步提前量划分关系块。验证数据先用于原模型权重选择，再分成两个时间段独立检查关系块的预测增益。只编译在两个时段均有至少 0.5% MSE 降幅且各有至少 48 个有效目标的块；推理时仅取保留的跨通道特征。默认接口仍为 dev5，适合已有生产调用。新模式须显式开启。

```python
from crs_next import PanelForecast

model = PanelForecast(period=24, weekly=True, relation_gate=True)
model.fit(train, validation)  # 验证至少 672 行；训练仍须满足原周期模板要求
path = model.forecast(history, 96, origins=origins)
print(model.core.lead_gate.sum(), model.core.lead_gate.size)
```

`LeadRelationWide` 为直接接口，`RelationWide` 为整通道筛选消融。两者使用 8192 行分块的共享岭统计量累积。直接 96 步预测为当前实验支持的口径；短块递归可运行，但未进行预测质量验证，不能将直接预测的审查结果当作递归保证。筛选是经验性的，验证后的分布变化可能使关系失效。冻结计划不得配合原地改写模型参数使用。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -q
python -m crs_next.leadbench
python -m crs_next.leadbench --stress
python -m crs_next.grambench full
python -m crs_next.grambench 8192
python -m crs_next.relationbench  # 补充周均值岭回归及 LightGBM 比较
```

真实单通道补充实验使用 statsmodels 的 Victoria 电力负荷测试数据（需安装 statsmodels，若安装包没有该 fixture 则跳过），原五组多通道数据需要联网下载。可按原数据流程运行 `python -m crs_next.realbench pems04 phase_lead`；将 pems04 替换成 pems08、electricity、traffic、beijing 即可。`phase_coarse` 为整通道筛选对照。dev5 已有记录通过 `python -m crs_next.check_real` 核验；本轮没有重跑原五组原始数据。完整实验及限制见 [dev6 报告](REPORT.md)，历史结果见 [dev5](REPORT-dev5.md)。

## dev5 高维多步预测

按等间隔连续采样，输入为时间 × 通道。例中 x 为小时级原始数值矩阵，至少 2000 行，通道顺序固定，缺失需先按历史填补，移除训练期恒定列。时间序号从训练首行 0 开始。五分钟数据设置 period=288 并准备至少 8064 行训练记录。历史版本见 [dev4](REPORT-dev4.md)。

```python
import numpy as np
from crs_next import PanelForecast

def forecast(x):
    a, b = int(len(x)*.6), int(len(x)*.8)
    model = PanelForecast(period=24, weekly=True).fit(x[:a], x[a:b])
    t = np.arange(b, len(x)-23, 24)
    model.calibrate(x[t[:,None]+np.arange(-336,0)],
                    x[t[:,None]+np.arange(24)], origins=t)
    history = x[-336:][None]
    bounds = model.interval(history, origins=[len(x)])  # 24 步下界、点估计、上界
    path = model.forecast(history, 96, block=24, origins=[len(x)])
    return bounds, path
```

校准须提供真实历史结果，缺失位置可传 mask。样本不足的通道或步长返回无限区间。默认 weekly=False 使用 Wide。周模板至少需要四个完整周。示例只返回静态区间，按完整反馈调整宽度见 crs_next/applicationbench.py。

在解压后的 CRS 目录运行。最后一条命令会下载校验数据至 ../real11，重算并覆盖本轮结果。只查看已有记录时运行 check_real 即可，无需数据。

```bash
python -m pip install -r crs_next/requirements.txt
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -m unittest discover -q
python -m crs_next.check_real
python -m crs_next.check_real --reproduce
```

## dev4 单独校准的预测前缀

新模块面向已经知道未来动作序列的离线预测。参考数据、校准数据、最终测试数据必须相互独立。输入为 NumPy 数组，B 指轨迹条数，D 指状态维度，L 指历史动作数，H 指未来动作数。

```python
from crs_next import Horizon, Replay, FrontierPlanner, transport

def prepare(law, training_states, reference, calibration):
    # training_states [N,D], reference 为状态 [B,T+1,D] 和动作 [B,T]
    engine = Horizon(law, training_states)
    replay = Replay(engine, *reference, pairs=8)
    planner = FrontierPlanner(replay, native=False)
    # 校准用观测 [B,L+1,D]、过去动作 [B,L]、未来动作 [B,H]、真值 [B,H,D]
    planner.calibrate(*calibration, tolerance=.15, alpha=.1)
    return planner

def issued(planner, observations, past, future):
    paths, lengths = planner.predict(observations, past, future)
    return [row[:n] for row, n in zip(paths, lengths)]
```

law 由 Trajectory 拟合。Linux 配备 g++ 时可选择 native=True。模型与执行后端应在校准前冻结。每个实例仅接受一次校准。拒绝步为 NaN，长度可以为零。模型分布改变后，先用独立的新轨迹执行 `updated, losses = transport(law, new_episodes)`，再用新模型构建 Horizon、Replay 和 FrontierPlanner，另取新数据重新校准。没有独立参考模型时可以用 `Replay.from_model(engine, updated)`。此时只有起点扰动探测，需自行复测。参数迁移仅支持显式 Trajectory。

**使用边界。** dev4 的评分需要完整动作计划及整段模拟。它不能节省被拒绝前缀之后的模拟成本。需要按预算逐步停算时，仍可使用下方 dev3 的 Planner。旧版实验见 [dev3](REPORT-dev3.md)、[dev2](REPORT-dev2.md) 和 [dev1](REPORT-dev1.md)。

## dev3 可控时域预测

给定训练好的 Trajectory、训练状态矩阵、独立校准历史和新观测，返回预测值、分数、每条轨迹可用步数和实际计算量。

```python
from crs_next import Horizon, Planner

def predict(law, training_states, calibration, request):
    engine = Horizon(law, training_states)
    planner = Planner(engine, native=False)
    obs, previous_actions, controls, truth = calibration
    gate = planner.calibrate(engine.estimate(obs, previous_actions),
                             controls, truth, tolerance=.15, alpha=.10)
    obs, previous_actions, controls = request
    start = engine.estimate(obs, previous_actions)
    budget = max(len(controls), controls.size // 2)
    return planner.predict(start, controls, gate=gate, budget=budget)
```

输入为 NumPy 数组。training_states 是 N×D，历史观测 B×(T+1)×D，历史动作 B×T，未来动作 B×H，校准真值 B×H×D。T 至少为 2。校准和请求批大小可以不同。仅使用每行返回长度以内的预测，其余步为 NaN。预算按主轨迹步计，每步还包含 2D 次探测。仅预算模式不具备风险校准性质。每次更换模型、状态定义、时域、数据分布或执行后端都应重新校准。重复调用时复用已冻结的校准结果，避免反复选阈值。native=True 在 Linux 使用 g++，要求没有回退到 World 的 Trajectory，其他情况用 Python 后端。Horizon.forecast 仅用于重现开发实验。

## 安装与最小示例

在 Linux、Python 3.12、GCC 14 上验证。核心依赖为 NumPy 与 SciPy，Continuous 需要本机 g++，编译结果仅在当前进程使用。

```bash
python -m pip install .
```

```python
import numpy as np
from crs_next import Model, Continuous

model = Model([("*", 0, 1), ("*", 0, 2)], np.array([1., 2.]), 0., 0.)
kernel = Continuous(model, 3, column=True)
print(kernel.predict([[2., 3., 4.]]))  # [22.]
```

也可以用 `solve(X, y, V, v, mode="stable")` 训练后传给 Continuous。频繁调用时复用编译对象。浮点重排可能放大消减误差，尤其在病态公式中，部署前应在目标域校验。对连续计算以外的工作负载可用 `Grid(model, axes).predict(codes)`。

## 含噪轨迹与表格回归

```python
from crs_next import Trajectory, robust_solve

def forecast(episodes, initial, future_actions):
    law = Trajectory(episodes)  # episodes 是 (states[T+1,D], actions[T]) 列表
    return law.rollout(initial, future_actions)  # [B,D] 和 [B,H] 产生 [B,H,D]

def forecast_with_history(episodes, history, past_actions, scale, future_actions):
    law = Trajectory(episodes, angles=(0,))  # 示例中第 0 列为弧度角
    start = law.condition(history, past_actions, scale)
    return law.rollout(start, future_actions)
```

每条轨迹独立，按顺序留出后 20% 轨迹选式。每步一个标量动作。至少 10 条轨迹，前 80% 合计至少 120 次转移。历史观测形状为 [B,L+1,D]，对应动作 [B,L]，scale 为训练观测各列的正标准差。普通表格可调用 `robust_solve(X, y, V, v)` 返回 Model，或用 `repair(X, y)` 得到修正标签及各行的修正权重。请保留原始标签供审计。边界模块 `EventGuard(law, calibration_episodes)` 需要独立的高精度校准记录，适合存在重复精确重置的系统。

## 风险接口

```python
from crs_next import LadderGate

def select(p_cal, g_cal, p_audit, g_audit, y_audit, p_new, g_new, version):
    gate = LadderGate(p_cal, g_cal, version)
    steps, passed = gate.audit(p_audit, g_audit, y_audit, limit=.15, alpha=.05)
    accepted, reasons = gate.apply(p_new, g_new, version)
    return accepted, reasons, steps, gate.trace
```

三个数据段须分离，分类器在校准前冻结。传入正类概率和整数分组。同一版本标识应绑定模型、预处理和组定义。每个实例只允许审计一次。拒绝项需要额外复核资源。要求硬性复核预算时可使用 Router.route，但它没有 LadderGate 的固定阈值统计性质。

## 复现实验

在项目根目录执行。下载脚本需 curl，向上一级目录的 uci05、riskdata 写入经过 SHA-256 核对的原始数据。实验重写同名 CSV，请先保存现有副本。

```bash
python -m pip install -r crs_next/requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -m unittest discover -q
python -m crs_next.frontierbench
python -m crs_next.shiftbench
python -m crs_next.transferbench
python -m crs_next.check_frontier
# 以下为历史实验
python -m crs_next.planbench
python -m crs_next.jointbench
python -m crs_next.check_plans
# 复现早期开发对照与历史实验
python -m crs_next.horizonbench
python -m crs_next.download
python -m crs_next.noisebench
python -m crs_next.historybench
python -m crs_next.eventbench
python -m crs_next.tablebench
python -m crs_next.summary
# 上一轮的独立对照，见 REPORT-dev1.md
python -m crs_next.riskbench
python -c 'from crs_next.riskbench import run; run(dev=True); run(shift=True)'
python -m crs_next.continuousbench
python -m crs_next.worldbench
```

保留 crs_v05 的表格接口及既有成绩记录。新项目只安装 crs_v05 和 crs_next 两个包。Apache-2.0，详见 LICENSE 和 NOTICE。

## Dev7: Residual Obligation Calculus (opt-in)

See [REPORT-dev7.md](REPORT-dev7.md) for the mathematical claims, assumptions,
measurements and limitations. Historical defaults are unchanged.

```python
from crs_next import CertifiedArgmax, CertifiedWide, Evidence
# weights [vocab, hidden], historical_queries [n, hidden], finite float32
engine = CertifiedArgmax.from_queries(weights, historical_queries, rank=8)
index, receipt = engine.predict(query)
# Exact real argmax of float32 inputs, earliest index on ties.
assert receipt.obligation.kind == Evidence.EXACT
# A fitted PeriodicWide or LeadRelationWide:
wide = CertifiedWide(fitted_model)
point, receipt = wide.predict(history, origins, horizon=96, tolerance=0.05)
assert receipt.obligation.bound <= 0.05  # relative to wide.full, not future truth
```

`Obligation`, `compose`, and `audit_fixed_policy` retain distinct deterministic,
statistical and empirical semantics. The declarations assume trusted producers;
they are not a general theorem prover. No recursive forecast certification.
Run the new tests and benchmarks using the commands in REPORT-dev7.md.

## SECA.14 · Experimental structural abstraction (0.8.1-dev6)

`crs_v05.AbstractRelationSpace` learns ordered operator templates from independently assessed source expressions. Target template ports bind raw inputs or previously learned relation expressions. Fold-local comparative admission preserves the existing SECA.13 path when abstraction is unsupported. See [REPORT-SECA14.md](REPORT-SECA14.md) for reproducible experiments, costs and limitations. The new route is opt-in.

## SECA.15 · Property-guided relation orbits (0.8.1-dev7)

AbstractRelationSpace now infers structural port-permutation symmetries and
conservative signed identities, enumerates distinct structural orbits and
shares task-local row-wise expression values and unchanged fold-local scores.
The original regularization and candidate multiplicity are retained for
signed identities. Use `reference=True` for the SECA.14 path, or
`legacy_budget=True` for the same enumeration budget semantics. See
[REPORT-SECA15.md](REPORT-SECA15.md) for measurements and limitations.

## SECA.22 · Observation-space relation splitting (0.8.1-dev14)
`crs_v05.propose_split` uses an observation-side ridge residual factorization
when the fit is sufficiently wide. `SplitLawSpace` supports explicitly mapped
local source laws in schemas of up to 1024 inputs; legacy search limits remain.
The default conditional learner is unchanged. See [REPORT-SECA22.md](REPORT-SECA22.md)
for mathematical derivation, real photo patch measurements and incomplete tests.

## SECA.23 · Relation-induced observation geometry (0.8.1-dev15)

`from crs_v05 import propose_metric` exposes an optional nonlinear observation-space learner. It reuses the existing conditional split solver's fold predictions, and tests normalized raw and symbolic-law embedding kernels against its anchor. Training-fold selection and prediction-domain fallback remain explicit. The original symbolic learner and `propose_split` are unchanged by default. The nonlinear model retains normalized **target training** reference rows for kernel replay; the historical relation library remains symbolic. See [REPORT-SECA23.md](REPORT-SECA23.md).

### SECA.24 / 0.8.1-dev16 (experimental)

`from crs_v05 import propose_position`: position-conditioned correction of SECA.23 geometry. Modes `local` (relaxed global candidate + local evidence), `guarded` (SECA.23 candidate + stricter local/uniform evidence comparison), `global` (relaxed global comparator), and `pure` (geometry only). `propose_metric` is unchanged and remains the recommended stable route. See `REPORT-SECA24.md` for all panels and caveats; no blanket accuracy improvement is claimed.

### SECA.25 / 0.8.1-dev17 (experimental)

`from crs_v05 import propose_placed`: relation-conditioned tensor product kernel with a normalized two-port sigmoid partition per historical law. `localized=False` is a constant-gate control with the same candidate count; `include_placed=False` reproduces the SECA.23 candidate set. Existing defaults are unchanged. See [REPORT-SECA25.md](REPORT-SECA25.md) for exact-arithmetic PSD and pullback metric derivation, paired real-data experiments and limitations.

### SECA.31 — task-scoped relation geometry IR
`from crs_v05 import propose_geometry_family` runs multiple existing geometry
families for one training task with shared anchor and fold computation. Individual
admission rules remain unchanged. See `REPORT-SECA31.md` for paired timings and
validation limits. Single-method requests retain the existing path.

### SECA.38 — cross-fitted evidence composition (0.8.1-dev30, experimental)
`fit_crossfit_policy` trains complementary frozen members and audits each on its
own independent held-out fold. `alpha=None` is empirical only. Bounded iid
statistical mode offers a fixed-mixture paired-gain betting lower confidence
bound (`method='betting'`) or the earlier Hoeffding audit. Deterministic mean
and randomized mixture are different risk contracts; the mean requires a
baseline-disagreement correction (zero if baseline snapshots are identical).
Do not refit audited members or transfer statistical claims to unseen domains.
The original default solvers are unchanged. See [REPORT-SECA38.md](REPORT-SECA38.md).

### SECA.46: optional fused polynomial execution

`compile_basis_execution(snapshot)` creates an immutable Horner/packed-feature
execution plan. `compile_dependency_execution(plan)` keeps the existing
row-wise quotient guard and fallback, using native execution where available.
Both accept the original `scope` and expose `predict_checked` with an independent
interval enclosure of the actual output. Native C++17 compilation is lazy and
optional; the NumPy fallback remains available. The default solvers are unchanged.
See [REPORT-SECA46.md](REPORT-SECA46.md) for reproducible matched timing and limits.

## SECA.48 — cross-environment predictive-gain ledger

Optional research API (no change to default solver): `learn_gain_ledger` fits a
source-only bank of affine, quadratic and radial relations. Each source
environment is held out when measuring how a relation improves prediction after
few-label adaptation. `fit_gain_predictors` returns matched ablations,
source-informed convex portfolios, and output-direction portfolios. Weighted
affine terms compile to a single matrix, quadratic terms to a tensor when
affordable, and radial terms to one shared anchor bank. The target residual solve
is cached. `audit_gain_predictors` offers the existing bounded-gain betting
certificate on an independently supplied audit set, preserving the baseline
when evidence is insufficient. The learning-stage gain ledger is empirical.
See REPORT-SECA48.md and results/seca48 for real-data results, limitations,
compilation replay and tests. Run benchmarks with scikit-learn installed.
