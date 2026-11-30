"""One rule for the percentages printed in the tables: one decimal from 1%, two decimals from 0.1%, and one significant
digit below that (so that a difference of a few millionths of a percent is not printed as zero); a true minus sign."""
import math


def pct(x, sign=True, unit=True):
    """x in per cent."""
    if x == 0 or not math.isfinite(x): s = "0" if x == 0 else "--"
    else:
        a = abs(x)
        d = 1 if a >= 1 else 2 if a >= 0.1 else -math.floor(math.log10(a))
        s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    s = s.replace("-", "$-$")
    return s + (r"\%" if unit and s != "--" else "")


def rel(v, w, **kw):
    return pct(100 * (v / w - 1), **kw)


def board_order(label):
    """Sort key putting leaderboard labels in the order of Figure S2: real data and simulated MODIS, the 1b fields G1-G16,
    NG1-NG2, then the second KAUST competition."""
    import re
    l = label.replace("KAUST1 1b ", "").replace("KAUST1 2a ", "").replace("KAUST2 ", "")
    head = ["SIC97", "SIC2004 routine", "SIC2004 emergency", "MODIS", "MODIS simulated"]
    if l in head: return (0, head.index(l))
    m = re.fullmatch(r"G(\d+)", l)
    if m: return (1, int(m.group(1)))
    m = re.fullmatch(r"NG(\d)", l)
    if m: return (2, int(m.group(1)))
    return (3, l)
