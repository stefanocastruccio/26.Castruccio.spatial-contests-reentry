"""Rank of a 2026 score among the published entries, with ties marked '=' (main text, Section 3):
a tie if the score, rounded to the published precision, equals a published score (rank of that entry), or, where the winner
already scores below the organizers' true-model prediction (KAUST1 1b, KAUST2 3a-2), if the score is below the winner by
less than the winner's distance below that prediction (rank =1). Scores and entries in the same raw units; sc converts to
display units, in which the published precision is stated."""
import os, yaml

_P = yaml.safe_load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "protocol.yaml")))
BOARDS = {b["dataset"]: b for b in _P["leaderboards"]}


def tie_rank(v, ent, ds, sc=1.0):
    ent = sorted(ent); r = 1 + sum(e < v for e in ent)
    b = BOARDS.get(ds, {}); prec = b.get("published_precision"); tm = b.get("true_model_rmse")
    w = ent[0]
    if tm is not None and w < tm and v < w and (w - v) < (tm - w):
        return "=1"
    if prec is not None and prec <= 4:  # published to a fixed number of decimals
        for e in ent:
            if round(v * sc, prec) == round(e * sc, prec):
                return f"={1 + sum(x < e for x in ent)}"
    elif prec is not None:  # published to the digits of each value (KAUST1 assessment sheet): compare at those digits
        for e in ent:
            n = len(f"{e:.12g}".split("e")[0].replace(".", "").replace("-", "").lstrip("0"))  # significant digits as published
            if float(f"{v:.{n}g}") == float(f"{e:.{n}g}"):
                return f"={1 + sum(x < e for x in ent)}"
    return str(r)
