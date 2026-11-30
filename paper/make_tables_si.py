"""Leaderboard tables of the Supporting Information for the two KAUST competitions (Tables S1 and S2, one row per
leaderboard) and the search spaces (in the repository only, paper/ADDITIONAL_RESULTS.md); the scores of every predictor are in results_best/<key>/metrics.csv. Called at the end of
make_tables.py (same RESULTS_DIR argument); writes kaust.tex, kaust1.tex and spaces.tex (SIC97, SIC2004 and MODIS are figures: make_rank_figs.py)."""
from fmtpct import rel as _relpct, pct as _pct
import os, sys
import pandas as pd

H = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(H, ".."); D = os.path.join(ROOT, "data")
sys.path.insert(0, ROOT); sys.path.insert(0, H)
import models as Mod
from tierank import tie_rank
from make_tables_data import HEATON

R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results_best")
OUT = os.path.join(H, "tables")
SHORT = {k: v.replace("&", r"\&") for k, v in Mod.SHORT_BY_NAME.items()}
FAM = Mod.FAMILY_BY_NAME
FAMS = ["Kriging & GPs", "Tree-based", "Neural networks", "Generative", "Graph NNs", "Foundation models"]
REPO = r" The score of every predictor is in \texttt{results\_best/<key>/metrics.csv} in the repository."
TRUE = {b["dataset"]: b.get("true_model_rmse") for b in __import__("yaml").safe_load(open(os.path.join(ROOT, "protocol.yaml")))["leaderboards"]}


def ours(ds):
    """Our entries on a leaderboard (protocol entrants that apply, holdout scheme), with native CRPS and coverage."""
    ok = {c.name for c in Mod.ALL_MODELS if Mod.applies(c, ds)}
    M = pd.read_csv(os.path.join(R, ds, "metrics.csv")); M = M[M.model.isin(ok) & (M.scheme == "holdout") & M.RMSE_mean.notna()]
    U = pd.read_csv(os.path.join(R, ds, "uq_metrics.csv")); U = U[(U.track == "native") & (U.scheme == "holdout")].set_index("model")
    return M.assign(fam=M.model.map(FAM), CRPS=M.model.map(U.CRPS), Cov=M.model.map(U.Cov90))


def pct(v, w):
    return _relpct(v, w)


def esc(s): return str(s).replace("&", r"\&").replace("_", r"\_").replace("/", r"/\allowbreak{}").replace("-", r"-\allowbreak{}")


def fam_best(M, col):
    return [(f, M[M.fam == f].sort_values(col).iloc[0]) for f in FAMS if (M.fam == f).any()]


# ------------------------------------------------------------------ KAUST2 1a/3a and KAUST1 (Tables S1, S2): one row per leaderboard
def per_board(rows, fname, label, cap, true_col, params=None):
    T = [r"\begin{table}[!t]\centering\footnotesize\setlength{\tabcolsep}{" + ("1.8" if params else "3") + "pt}", r"\caption{" + cap + " Team names are shortened to the part before any parenthesis." + REPO + "}", label,
         r"\begin{tabular}{l" + ("rrr" if params else "") + r">{\raggedright\arraybackslash}p{" + ("2.3" if params else "3.4") + r"cm}" + ("r" if true_col else "") + r"lrrrr}\toprule",
         r" & " + (r"\multicolumn{3}{c}{Field} & " if params else "") + r"Original & " + (r"True & " if true_col else "") + r"\multicolumn{3}{c}{Our best entry} & "
         r"Best kriging/GP & Best other \\" + ((r" \cmidrule(lr){2-4}\cmidrule(lr){7-9}" if params else r" \cmidrule(lr){4-6}") if true_col
                                                                    else r" \cmidrule(lr){3-5}"),
         r"Leaderboard & " + (r"$\nu$ & Range & Nugget & " if params else "") + r"winner & " + (r"model & " if true_col else "") + r"Model & vs winner & Rank & vs winner & vs winner \\ \midrule"]
    for lab, ds, ent in rows:
        M = ours(ds); pub = [e[1] for e in ent]; wn, wv = min(ent, key=lambda e: e[1])
        wn = wn.split("(")[0].strip() or wn  # team name without the method description in parentheses
        b = M.sort_values("RMSE_mean").iloc[0]; k = M[M.fam == "Kriging & GPs"].sort_values("RMSE_mean").iloc[0]
        o = M[~M.fam.isin(["Kriging & GPs", "Baselines"])].sort_values("RMSE_mean").iloc[0]
        tm = TRUE.get(ds)
        T.append(f"{lab} & " + ((" & ".join(params.get(lab, ("--", "--", "--"))) + " & ") if params else "") + f"{esc(wn)} & " + ((f"{pct(tm, wv)} & " if tm else "-- & ") if true_col else "") +
                 f"{SHORT[b.model]} & {pct(b.RMSE_mean, wv)} & {tie_rank(b.RMSE_mean, pub, ds)}/{len(pub) + 1} & "
                 f"{pct(k.RMSE_mean, wv)} & {pct(o.RMSE_mean, wv)} \\\\")
    T += [r"\bottomrule\end{tabular}\end{table}"]
    open(os.path.join(OUT, fname), "w").write("\n".join(T) + "\n")


L1, L3 = (pd.read_csv(os.path.join(D, "kaust", f"leaderboard_{k}.csv")) for k in ("1a", "3a"))
rows = [(f"{k[:2]}-{k[2]}", f"kaust{k}", [(r.team, r[k]) for _, r in L1.iterrows()]) for k in ("1a1", "1a2")]
rows += [(f"{k[:2]}-{k[2]} $Z_{k[4]}$", f"kaust{k}", [(r.team, r[k]) for _, r in L3.iterrows()]) for k in ("3a1z1", "3a1z2", "3a2z1", "3a2z2")]
per_board(rows, "kaust.tex", r"\label{tab:kaust}",
          r"Second KAUST competition \citep{abdulah2022}, sub-competitions 1a (11 teams) and 3a (6 teams): 90{,}000 training and "
          r"10{,}000 test locations in 1a, 45{,}000 and 5{,}000 in 3a, where the other variable of the pair is the optional "
          r"covariate. Columns, relative to the original winner's RMSE: the organizers' prediction with the true model and "
          r"parameters (where published), our best entry, our best kriging or Gaussian process entry and our best entry of any "
          r"other family (baselines excluded), with the rank among the published teams (`=' marks a tie, main text Section~3).", True)
K1B, K2A = (pd.read_csv(os.path.join(D, "kaust2021", f"leaderboard_{k}.csv")) for k in ("1b", "2a"))
rows = [(f"G{i}", f"kaust21g{i:02d}", [(r.submission, r[f"dataset{i:02d}"]) for _, r in K1B.iterrows()]) for i in Mod.K1B]
rows += [(f"NG{i}", f"kaust21ng{i}", [(r.submission, r[f"dataset0{i}"]) for _, r in K2A.iterrows()]) for i in (1, 2)]
PAR = {}
for line in open(os.path.join(D, "kaust2021", "README.md")):
    c = [x.strip() for x in line.strip().strip("|").split("|")]
    if len(c) >= 7 and c[0][:1] == "G" and c[0].split()[0][1:].isdigit():
        PAR[c[0].split()[0]] = (c[4], c[6], c[5])  # smoothness, effective range, nugget
per_board(rows, "kaust1.tex", r"\label{tab:kaust1}",
          r"First KAUST competition \citep{huang2021}: the sixteen Gaussian fields of 1b (31 submissions) and the two "
          r"non-Gaussian fields of 2a (23 submissions), 90{,}000 training and 10{,}000 test locations each. Columns, relative to the "
          r"original winner's RMSE (the lowest-RMSE submission on each field): the organizers' prediction with the true model "
          r"and parameters (1b), our best entry, our best kriging or Gaussian process entry and our best entry of any other "
          r"family (baselines excluded), with the rank among the submissions "
          r"(`=' marks a tie, main text Section~3). Field parameters of 1b (organizers' design; variance 1.5): Mat\'ern "
          r"smoothness $\nu$, effective range (distance at which the correlation falls to 5\%) and nugget variance.", True, PAR)


# ------------------------------------------------------------------ search spaces (Supporting Information Section S4.2; table in the repository only): from tune.SPACE, defaults from models.py
def search_space_table():
    import tune as T
    import yaml
    ent = yaml.safe_load(open(os.path.join(ROOT, "protocol.yaml")))["entrants"]
    def fmt(v):
        if isinstance(v, bool): return "yes" if v else "no"
        if v is None: return "auto"
        if isinstance(v, (list, tuple)): return "(" + ",".join(fmt(x) for x in v) + ")"
        if isinstance(v, float): return "1/3" if abs(v - 1 / 3) < 1e-9 else f"{v:g}".replace("e-0", "e-")
        return str(v).replace("_", r"\_")
    L = [r"\setlength{\LTcapwidth}{\textwidth}\footnotesize", r"\begin{longtable}{>{\raggedright\arraybackslash}p{3.0cm}>{\raggedright\arraybackslash}p{12.6cm}}",
         r"\caption{Search spaces of the tuned predictors (setting names as in the code: \texttt{nmax}, neighbors used by local "
         r"kriging; \texttt{vmodel}, variogram family; \texttt{context}, size of the conditioning set of the foundation models; "
         r"\texttt{n\_estimators}, ensemble members; \texttt{hidden}, \texttt{dropout}, \texttt{lr}, \texttt{wd}, hidden layer widths, "
         r"dropout rate, learning rate and weight decay of a network; \texttt{lr\_large}, learning rate on the large datasets; "
         r"\texttt{tree\_mult}, multiplier of the number of trees; \texttt{theta\_mult}, \texttt{res\_override}, "
         r"\texttt{min\_levels}, \texttt{max\_levels}, bandwidth (multiple of the knot spacing), resolutions and number of "
         r"levels of the DeepKriging basis; \texttt{n\_lags}, "
         r"\texttt{cutoff\_frac}, the empirical variogram). Each "
         r"predictor is scored on its default configuration (in bold) and nineteen random draws from these values, the tabular "
         r"foundation models on the twelve combinations of their two settings plus the default. Linear trend has no settings and "
         r"is not tuned.}\label{tab:spaces}\\",
         r"\toprule Predictor & Settings and values \\ \midrule\endfirsthead",
         r"\toprule Predictor & Settings and values \\ \midrule\endhead", r"\bottomrule\endfoot"]
    for e in ent:
        c = e["class"]; sp = T.SPACE.get(c)
        if not sp or e.get("tuned") is False: continue
        cls = getattr(Mod, c)
        parts = []
        for k, vals in sp.items():
            has, d = hasattr(cls, k), getattr(cls, k, None)
            if d is None and cls.__name__ == "TabICL" and k == "n_estimators": d = 8  # None = the package default, 8 in TabICL 2.2
            vs = [rf"\textbf{{{fmt(v)}}}" if (has and v == d) else fmt(v) for v in vals]  # a default of None ("auto") is bold too
            parts.append(rf"\texttt{{{k.replace('_', chr(92) + '_')}}}: " + ", ".join(vs))
        L.append(f"{SHORT.get(cls.name, cls.name)} & " + "; ".join(parts) + r" \\")
    L.append(r"\end{longtable}\normalsize")
    open(os.path.join(OUT, "spaces.tex"), "w").write("\n".join(L) + "\n")


search_space_table()
