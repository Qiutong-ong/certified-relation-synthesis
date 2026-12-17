# Historical WIP note (superseded by REPORT-SECA8.md)

# SECA.8 research snapshot (unfinished)

This archive preserves the current working tree based on SECA.7. The package metadata is intentionally unchanged from SECA.7; this is not a formal SECA.8 release.

Changes: experimental persistent relation space (`crs_v05/continual.py`), independent tests (`crs_v05/test_continual.py`), and avoidance of duplicate direction generation in `structure.py` when the two targets are identical. The existing default solver is preserved.

The saved test log (`results/seca8_tests.log`) records 128 passing tests. Preliminary transfer measurements and their reproduction script are in `results/seca8_transfer.json`, `results/seca8_transfer.log` and `crs_next/seca8bench.py`. The preliminary experiment does not establish consistent superiority to simple historical-model calibration or other baselines. Recurring-state optimization and full release acceptance are unfinished. No new performance claim is made by packaging this snapshot.
