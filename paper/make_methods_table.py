"""Table of the methods and predictors (main text, Section 3): paper/tables/methods.tex.

One row per method; a method run on several inputs or in several versions gives several predictors, each tuned and
scored on its own. The labels are the display names of protocol.yaml, used in the other tables and in the figures; the
number of leaderboards each predictor enters comes from models.EXCLUDE.

usage: cd paper && python3 make_methods_table.py
"""
import os, sys
import yaml

H = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(H, "..")
sys.path.insert(0, ROOT)
import models as Mod

BOARDS = ["sic97", "sic2004", "sic2004e", "heaton", "heatonsim", "kaust1a1", "kaust1a2", "kaust3a1z1", "kaust3a1z2",
          "kaust3a2z1", "kaust3a2z2"] + [f"kaust21g{i:02d}" for i in Mod.K1B] + ["kaust21ng1", "kaust21ng2"]
FAMILY = {"Baselines": "Baselines", "Kriging & GPs": "Kriging and GPs", "Tree-based": "Tree-based",
          "Neural networks": "Neural networks", "Generative": "Generative", "Graph NNs": "Graph NNs",
          "Foundation models": "Foundation models"}
# method: (label, description, predictor classes)
METHODS = [
    ("IDW", "inverse distance weighting", ["IDW"]),
    ("Linear trend", "linear trend by least squares", ["LinearTrend"]),
    ("Ordinary kriging", "ordinary kriging", ["OrdinaryKriging"]),
    ("Regression kriging", "least-squares trend, kriged residuals", ["RegressionKriging"]),
    ("KED", "kriging with external drift", ["UniversalKriging"]),
    ("GP", "Gaussian process, anisotropic Mat\\'ern", ["GaussianProcess"]),
    ("Vecchia GP", "Gaussian process, Vecchia approximation", ["VecchiaGP"]),
    ("deepspat", "deep compositional spatial model (deepspat)", ["DeepSpat"]),
    ("Random forest", "random forest", ["RandomForest"]),
    ("RFsp", "random forest on distances to the data", ["RFsp"]),
    ("RF + kriging", "random forest, kriged residuals", ["RFResidualKriging"]),
    ("Gradient boosting", "gradient-boosted trees (LightGBM)", ["GradientBoosting"]),
    ("NN", "fully connected neural network", ["CoordMLP", "CoordCovMLP", "TrendCoordMLP"]),
    ("DeepKriging", "DeepKriging", ["DeepKrigingCoordsOnly", "DeepKriging", "TrendDeepKriging",
                                    "DeepKrigingPaperCoordsOnly", "DeepKrigingPaper", "TrendDeepKrigingPaper"]),
    ("NN-GLS", "network mean, nearest-neighbor GP covariance", ["NNGLS"]),
    ("Neural process", "local transformer neural process", ["NeuralProcess"]),
    ("Diffusion", "conditional denoising diffusion", ["Diffusion"]),
    ("Flow matching", "conditional flow matching", ["FlowMatching"]),
    ("GCN", "graph convolutional network", ["GCN"]),
    ("GCN-L", "GCN with masked observed values as input", ["GCNLabel"]),
    ("TabPFN", "TabPFN v2", ["TabPFN"]),
    ("TabPFN-3.5", "TabPFN-3.5", ["TabPFN35"]),
    ("TabICL", "TabICL v2", ["TabICL"]),
    ("GeoCLIP", "GeoCLIP encoder + network", ["GeoCLIPOnly"]),
    ("SatCLIP", "SatCLIP encoder + network", ["SatCLIPMLP"]),
]

P = {e["class"]: e for e in yaml.safe_load(open(os.path.join(ROOT, "protocol.yaml")))["entrants"]}
used = [c for _, _, cs in METHODS for c in cs]
assert sorted(used) == sorted(P), set(used) ^ set(P)  # every predictor of the protocol, once
nboards = {c: sum(c not in Mod.EXCLUDE.get(k, set()) for k in BOARDS) for c in P}

rows, prev = [], None
for label, desc, cs in METHODS:
    fam = FAMILY[P[cs[0]]["family"]]
    assert all(FAMILY[P[c]["family"]] == fam for c in cs)
    if len(cs) > 1:
        desc += f" ({len(cs)} predictors)"
    if prev is not None and fam != prev:
        rows[-1] += r" \midrule"
    rows.append(f"{fam if fam != prev else ''} & {label} & {desc} \\\\")
    prev = fam
part = sorted({(P[c]["display"], nboards[c]) for c in P if nboards[c] < len(BOARDS)}, key=lambda x: (-x[1], x[0]))
assert part == [("deepspat", 18), ("DeepKriging-P-cov", 7), ("DeepKriging-cov", 7), ("NN-cov", 7),
                ("GeoCLIP", 2), ("SatCLIP", 2)], part  # the caption below states these
n_methods, n_pred = len(METHODS), len(P)
cap = (r"The methods and their labels. Each gives one predictor, except the neural network (NN, NN-cov, Trend + NN: on "
       r"the coordinates, with the covariates and on trend residuals) and DeepKriging (the same three inputs, with our "
       r"coarser basis or the authors', DeepKriging-P). All are entered on the twenty-nine leaderboards, except deepspat "
       r"(eighteen; it failed on the others), the three predictors with covariates (the seven leaderboards with a covariate) "
       r"and GeoCLIP and SatCLIP, which need real longitudes and latitudes (MODIS and its simulated version).")
out = [r"\begin{table}[!t]\centering\footnotesize\setlength{\tabcolsep}{4pt}",
       r"\caption{" + cap + r"\label{tab:methods}}",
       r"\begin{tabular*}{0.8\textwidth}{@{\extracolsep\fill}lll@{}}\toprule",
       r"Family & Label & Method \\ \midrule", *rows, r"\midrule",
       rf"\multicolumn{{3}}{{l}}{{Total: {n_methods} methods, {n_pred} predictors}} \\ \bottomrule",
       r"\end{tabular*}", r"\end{table}"]
open(os.path.join(H, "tables", "methods.tex"), "w").write("\n".join(out) + "\n")
print(f"tables/methods.tex: {n_methods} methods, {n_pred} predictors")
