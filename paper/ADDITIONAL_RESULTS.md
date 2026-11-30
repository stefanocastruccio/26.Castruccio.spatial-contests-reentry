# Additional results

Results that the Supporting Information refers to but does not print. The tables are generated LaTeX files in
`paper/tables/`; the numbers below are copied from them.

## Full rankings on SIC97, SIC2004, MODIS and simulated MODIS

Every published entry and the best 2026 entry of each family, relative to the original winner (or the best published
entry where no winner was named), on a logarithmic axis labeled in percent. Gray lines ending in a tick: published
entries; colored lines ending in a marker: the best 2026 entry of each family, with the configuration selected on the
training data. Scores are RMSE, except MAE for SIC2004. Written by `paper/make_rank_figs.py`; the score of every
predictor is in `results_best/<dataset>/metrics.csv`.

![SIC97](figs/rank_sic97.png)
![SIC2004, routine and emergency](figs/rank_sic2004.png)
![MODIS](figs/rank_heaton.png)
![Simulated MODIS](figs/rank_heatonsim.png)

## MODIS: block-bootstrap intervals and the number of blocks

Table: `paper/tables/bootblocks.tex` (written by `paper/make_diagnostics.py`).

Marginal 95% interval of kriging with external drift (KED) relative to the SPDE approach, and paired 95% interval of
the graph network with masked labels (GCN-L) relative to KED, with 10, 25, 50 and 100 k-means blocks (100,000
resamples each). Every interval of KED against the SPDE approach covers zero; the paired interval of GCN-L against KED
excludes zero with 10, 50 and 100 blocks but not with 25, so the Supporting Information calls both comparisons
involving GCN-L borderline.

## Search spaces of the tuned predictors

Table: `paper/tables/spaces.tex` (written by `paper/make_tables_si.py`). Each tuned predictor is scored on its default
configuration (in bold in the table) and nineteen random draws from these values, the tabular foundation models on the
twelve combinations of their two settings plus the default.

## Precipitation pilot: secondary block-bootstrap intervals

Table: `paper/tables/cerra_days.tex` (written by `paper/make_cerra_fig.py` from `data/cerra_pilot/scores_ext.json` and
`scores_ext_qs.json`). The RMSE and CRPS ratios of Supporting Information Table S6, on the 983 test days of 2021-2025,
with the design's secondary intervals: 10 k-means blocks of cells per test day (9,830 blocks), resampled with
replacement, and the ratio of a method's score on the resample to the reference's score on the test set (10,000
resamples). They ignore the pairing of method and reference and are wider than the primary intervals of the paper.
