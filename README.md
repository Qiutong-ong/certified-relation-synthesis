# Certified Relation Synthesis (CRS)

**v0.1 — initial research release preparation** | Python 3.13 | Apache-2.0 (project-owned code)

CRS is a research prototype for acquiring reusable executable mathematical relations from observations. It combines typed relation libraries, observation-driven candidate generation, independent validation and relation promotion. Inverse synthesis uses algebraic constraints to retrieve compatible parent pairs before constructing full expressions.

## Contributions

- Certified relation representation: executable relations with typed composition, validation and dependencies.
- Inverse retrieval: projective angular indexing for products, additive interval indexing for magnitudes, and dominance-aware retrieval for extrema.
- Bounded-error feasibility: intersection of scalar intervals gives a necessary and sufficient real-arithmetic feasibility condition for a specified candidate and error bound.
- Resource-aware execution: ordered deduplication, block caching, inverse search and replay of previously validated expressions.

## Recorded benchmarks

Six-task streams, two seeds per size, shared fast initialization, milliseconds (median):

| Parent relations | Block cache | Proportional elimination | Inverse synthesis |
|---:|---:|---:|---:|
|64|11.76|10.59|8.37|
|256|131.25|50.87|36.65|
|512|423.35|142.53|53.83|
|1024|1576.75|507.36|115.69|

At 1,024 parents the ratios are 13.63x and 4.39x. The original small-library streams favor block caching. All 432 paired admission outcomes match in the original main experiment; 120/120 accepted inverse relations replay successfully. In 144 bounded-noise trials all 881 feasible pairs survive retrieval. In 1,200 numerical stress trials all 9,657 feasible pairs survive. These are finite benchmark results against internal baselines; expanded libraries use constructed kernels. At 5% noise only 16/36 true parent pairs are selected by minimum residual.

## Release status

The full reproducibility package is being staged. The DOI will be added after the completed release is archived by Zenodo.

Author: Qiutong Meng, Nanjing Forestry University. [ORCID](https://orcid.org/0009-0009-0454-4842). See CITATION.cff.
