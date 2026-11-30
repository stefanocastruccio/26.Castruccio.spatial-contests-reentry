"""Blind choices between alternative runs of the same entrant, by inner cross-validation score on the training data only
(protocol.yaml blind_choices). Run after tools/merge_fullinfo.py and before `make best`.

For each leaderboard and entrant, the candidates are its current tuning (results_tuned/<board>) and, where they exist:
  - SIC97 without elevation:            results_tuned/sic97n                      (models.WITHOUT)
  - random instead of local context:    results_tuned_ctxrandom/<board> and /<full-information key>
  - deepspat learning-rate scale:       results_tuned_lr<rate>/<board>, /<covariate-free key>, /<full-information key>
  - deepspat full tuning (20 configurations at the scale chosen per key on the CRC): results_dspilot/<key>, same keys
The candidate with the lowest inner-CV score (same folds, same configurations) replaces the entrant's tuning record and
holdout cache under results_tuned/<board>; the replaced files are kept in results_alternatives/<board>/. A log of every
choice is written to results_tuned/<board>/choices.json.

usage: python3 tools/merge_choices.py ROOT [board ...]
"""
import glob, json, os, shutil, sys
import numpy as np

H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, H)
from models import FULL, WITHOUT, K1B

ROOT = os.path.abspath(sys.argv[1])
BOARDS = sys.argv[2:] or (["sic97", "sic2004", "sic2004e", "heaton", "heatonsim", "kaust1a1", "kaust1a2",
                          "kaust3a1z1", "kaust3a1z2", "kaust3a2z1", "kaust3a2z2", "kaust21ng1", "kaust21ng2"] + [f"kaust21g{i:02d}" for i in K1B])
INV_FULL = {b: f for f, b in FULL.items()}
INV_WITHOUT = {b: w for w, b in WITHOUT.items()}
CTX = ("TabPFN", "TabPFN35", "TabICL")
RATES = [os.path.basename(d)[len("results_tuned_lr"):] for d in glob.glob(os.path.join(ROOT, "results_tuned_lr*"))]


def inner(rdir, key, m):
    f = os.path.join(ROOT, rdir, key, "tuning", f"{m}__holdout_0_0.json")
    if not os.path.exists(f) or not os.path.exists(os.path.join(ROOT, rdir, key, "cache", f"{m}__holdout_0_0.csv")):
        return None
    s = [x for x in json.load(open(f))["scores"] if x is not None and np.isfinite(x)]
    return min(s) if s else None


for board in BOARDS:
    if os.path.exists(os.path.join(ROOT, "results_tuned", board, "choices.json")) and os.environ.get("FORCE") != "1":
        # a second run would compare the entry with a copy of itself (the replaced record is already in
        # results_alternatives) and overwrite the log; restore results_tuned/<board> first, or set FORCE=1
        print(board, "already merged (choices.json exists); skipped"); continue
    keys = [board] + [k for k in (INV_FULL.get(board), INV_WITHOUT.get(board)) if k]
    cur = os.path.join(ROOT, "results_tuned", board)
    models = {os.path.basename(f).split("__")[0] for f in glob.glob(os.path.join(cur, "tuning", "*__holdout_0_0.json"))}
    models |= {"DeepSpat"} if RATES else set()
    log = []
    for m in sorted(models):
        cands = [("results_tuned", board)]
        if board in INV_WITHOUT: cands.append(("results_tuned", INV_WITHOUT[board]))
        if m in CTX: cands += [("results_tuned_ctxrandom", k) for k in keys]
        if m == "DeepSpat": cands = [(f"results_tuned_lr{r}", k) for r in RATES for k in keys] + [("results_dspilot", k) for k in keys]
        scored = [(inner(r, k, m), r, k) for r, k in cands]
        scored = [t for t in scored if t[0] is not None]
        if not scored: continue
        best = min(scored, key=lambda t: t[0])
        log.append(dict(model=m, chosen=f"{best[1]}/{best[2]}", inner=best[0],
                        candidates={f"{r}/{k}": s for s, r, k in scored}))
        if (best[1], best[2]) == ("results_tuned", board): continue
        arc = os.path.join(ROOT, "results_alternatives", board)
        for sub in ("tuning", "cache"):
            os.makedirs(os.path.join(arc, sub), exist_ok=True); os.makedirs(os.path.join(cur, sub), exist_ok=True)
            for f in glob.glob(os.path.join(cur, sub, f"{m}__holdout_0_0.*")):
                shutil.move(f, os.path.join(arc, sub, os.path.basename(f)))
            for f in glob.glob(os.path.join(ROOT, best[1], best[2], sub, f"{m}__holdout_0_0.*")):
                shutil.copy2(f, os.path.join(cur, sub, os.path.basename(f)))
    json.dump(log, open(os.path.join(cur, "choices.json"), "w"), indent=1)
    changed = [l for l in log if l["chosen"] != f"results_tuned/{board}"]
    print(f"{board}: {len(log)} entrants checked; changed: " + (", ".join(f"{l['model']} -> {l['chosen']}" for l in changed) or "none"))
