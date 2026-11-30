"""Check that datasets 2 and 3 of KAUST2 sub-competition 3b are not independent replicates (Supporting Information S1.2):
row-by-row correlation of their solution columns (3b-solutions.csv: z1, z2 = dataset 1; z3, z4 = dataset 2; z5, z6 =
dataset 3) and the share of test locations the two datasets have in common.
The 3b data are too large for the repository (DATA.md); usage, with the organizers' 3b files in DIR:
    python3 tools/kaust3b_corr.py DIR      -> results_archive/kaust3b_solution_corr.csv"""
import os, sys
import numpy as np, pandas as pd

D = sys.argv[1]
S = pd.read_csv(os.path.join(D, "3b-solutions.csv"))
xy2, xy3 = (pd.read_csv(os.path.join(D, f"3b_{k}_test.csv"))[["x", "y"]] for k in (2, 3))
same = float((xy2.round(6).values == xy3.round(6).values).all(1).mean())
rows = [{"variable": f"Z{v}", "corr_3b2_3b3": float(np.corrcoef(S[f"z{2 + v}"], S[f"z{4 + v}"])[0, 1]),
         "share_same_location": same} for v in (1, 2)]
out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results_archive", "kaust3b_solution_corr.csv")
pd.DataFrame(rows).to_csv(out, index=False, float_format="%.4f"); print(pd.DataFrame(rows).to_string(index=False)); print(out)
