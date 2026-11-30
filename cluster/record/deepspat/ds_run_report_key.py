"""Print the inner-CV table of a finished deepspat key (results_dspilot/<key>/tuning)."""
import json, ast, sys, math
D = "$HOME/geo_setup/dspilot/results_dspilot"
for k in sys.argv[1:]:
    d = json.load(open(f"{D}/{k}/tuning/DeepSpat__holdout_0_0.json")); c = d["configs"]; c = ast.literal_eval(c) if isinstance(c, str) else c
    s = d["scores"]; err = d["errors"]; err = ast.literal_eval(err) if isinstance(err, str) else err
    ok = sorted([i for i in range(len(s)) if s[i] != math.inf], key=lambda i: s[i])
    ch = c[d["best"]]; desc = lambda x: "default" if not x else f"{x['arch']} r={x['r']} m={x['m']} nsteps={x['nsteps']}"
    print(f"KEY {k} metric={d['metric']} chosen=#{d['best']} {desc(ch)} ({s[d['best']]:.4g}) default={s[0]:.4g} n_ok={len(ok)}")
    print(f"  | rank | # | arch | r | m | nsteps | inner {d['metric']} |\n  |---|---|---|---|---|---|---|")
    for r, i in enumerate(ok, 1):
        x = c[i]; print(f"  | {r} | {i} | {x.get('arch','default')} | {x.get('r','')} | {x.get('m','')} | {x.get('nsteps','')} | {s[i]:.4g} |")
    bad = [i for i in range(len(s)) if s[i] == math.inf]
    print("  NOT USED:", "; ".join(f"#{i} {desc(c[i])}: {'cap' if 'cap' in str(err[i]) else str(err[i])[:60]}" for i in bad))
