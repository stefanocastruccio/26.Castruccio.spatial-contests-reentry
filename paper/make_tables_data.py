"""Published competition scores used by make_tables.py and make_leaderboard_fig.py."""
# Heaton et al. (2019, JABES 24:398-425), Table 3 of the journal version (p. 418; 12 rows): published competition scores on the same 42,740 test pixels
# (MAE, RMSE, CRPS, coverage of 95% intervals, run time in minutes, cores)
HEATON = [("FRK", 1.96, 2.44, 1.44, 0.79, 2.32, 1), ("Gapfill", 1.33, 1.86, 1.17, 0.36, 1.39, 40),
          ("LatticeKrig", 1.22, 1.68, 0.87, 0.96, 27.92, 1), ("LAGP", 1.65, 2.08, 1.17, 0.83, 2.27, 40),
          ("Metakriging", 2.08, 2.50, 1.44, 0.89, 2888.52, 30), ("MRA", 1.33, 1.85, 0.94, 0.92, 15.61, 1),
          ("NNGP", 1.21, 1.64, 0.85, 0.95, 2.06, 10),
          ("Partition", 1.41, 1.80, 1.02, 0.86, 79.98, 55), ("Predictive process", 2.15, 2.64, 1.55, 0.83, 160.24, 10),
          ("SPDE", 1.10, 1.53, 0.83, 0.97, 120.33, 2), ("Tapering", 1.87, 2.45, 1.32, 0.93, 133.26, 1),
          ("Periodic embedding", 1.29, 1.79, 0.91, 0.93, 9.81, 1)]
