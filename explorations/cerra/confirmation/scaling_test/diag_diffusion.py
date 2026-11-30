"""Diagnosis of the diffusion sampler on VALIDATION days only (2018 Alpine days, or the source's 2009 days): per-sample
errors, outliers, mean vs median of samples. Loads a trained checkpoint; trains nothing; never touches test days.
usage: diag_diffusion.py MODE [nosk]"""
import os, sys, numpy as np, torch
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "diffusion_scale.py")).read()
exec(src[:src.index("net = Net(")])
CK = f"{OUT}/diffusion_{TAG}_ema.pt"
ema = Net(cin=4 + USE_SK).to(dev); ema.load_state_dict(torch.load(CK)); ema.eval(); torch.manual_seed(5)
G, days = V, vdays[:8]; LAND = torch.from_numpy(pad(G["land"].astype(np.float32))).to(dev)
for task in TASKS:
    ws = [masks(G, d, task) for d in days]; c = cond([G["tp"][d] for d in days], ws, G)
    smp = []
    for _ in range(8):
        smp.append(sample(ema, c, 1, LAND))
    smp = np.stack(smp)                                              # (8, ndays, ny, nx) mm
    y = np.concatenate([G["tp"][d][w] for d, w in zip(days, ws)])
    get = lambda f: np.concatenate([f[i][w] for i, w in enumerate(ws)])
    per = [float(np.sqrt(np.mean((get(s) - y) ** 2))) for s in smp]
    mean, med = get(smp.mean(0)), get(np.median(smp, 0))
    allv = np.concatenate([get(s) for s in smp])
    print(f"{TAG} {task}: truth max {y.max():.1f} mm; per-sample RMSE {np.round(per, 1).tolist()}", flush=True)
    print(f"   RMSE of mean {np.sqrt(np.mean((mean - y) ** 2)):.2f}, of median {np.sqrt(np.mean((med - y) ** 2)):.2f}; "
          f"sample max {allv.max():.0f} mm; cells > 200 mm {np.mean(allv > 200):.4f}; > truth max {np.mean(allv > y.max()):.4f}", flush=True)
    for i, d in enumerate(days):
        e = np.sqrt(np.mean((smp[:, i][:, ws[i]] - G['tp'][d][ws[i]]) ** 2, axis=1))
        print(f"   day {d}: per-sample RMSE {np.round(e, 1).tolist()}", flush=True)
