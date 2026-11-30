"""Deviation 2: sampler choice on VALIDATION days only. For one trained checkpoint, the validation RMSE (all validation
days, both tasks, 8 samples) of each sampler variant: DDIM steps {50, 250} x x0 clip {1.2 x archive max (as run),
archive 99.99% quantile of land z} x aggregation {mean, median}. usage: valgrid.py MODE [nosk]  (env CKPT optional)"""
import json, os, sys, numpy as np, torch
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "diffusion_scale.py")).read()
exec(src[:src.index('CK = os.environ.get("CKPT"')])
CK = os.environ.get("CKPT", f"{OUT}/diffusion_{TAG}_ema.pt")
ema = Net(cin=4 + USE_SK).to(dev); ema.load_state_dict(torch.load(CK)); ema.eval()
zl = (np.log1p(Ftr) / S)[:, landR]; CL = {"max1.2": 1.2 * float(zl.max()), "q0.9999": float(np.quantile(zl, 0.9999))}; del zl
res = {}
for steps in (50, 250):
    for cn, cv in CL.items():
        for agg in ("mean", "median"):
            DDIM, ZMAX, AGG = steps, cv, agg; torch.manual_seed(3); v = {}
            for task in TASKS:
                p, y = predict(ema, V, vdays, task, 8); v[task] = float(np.sqrt(np.mean(np.concatenate([(a - b) ** 2 for a, b in zip(p, y)]))))
            k = f"ddim{steps}_{cn}_{agg}"; res[k] = dict(val=v, mean=float(np.mean(list(v.values()))))
            print(TAG, k, {t: round(x, 3) for t, x in v.items()}, round(res[k]["mean"], 3), flush=True)
json.dump(res, open(f"{OUT}/valgrid_{TAG}.json", "w"), indent=1)
