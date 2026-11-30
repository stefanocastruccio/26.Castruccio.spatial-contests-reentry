"""Addendum B: 32 samples per test day from the selected diffusion checkpoint (seed 2), stored per withheld cell."""
import numpy as np, torch
src = open("diffusion.py").read(); exec(src[:src.index("net = Net().to(dev)")])   # definitions only, no training
model = Net().to(dev); model.load_state_dict(torch.load(f"{OUT}/diffusion_ema.pt", map_location=dev)); model.eval()
torch.manual_seed(2)


@torch.no_grad()
def one(c):
    ts = torch.linspace(T - 1, 0, DDIM, device=dev).long(); x = torch.randn(len(c), PY, PX, device=dev)
    for i, t in enumerate(ts):
        e = model(torch.cat([x[:, None], c], 1), t.repeat(len(c))); a = ab[t]
        x0 = (((x - (1 - a).sqrt() * e) / a.sqrt()) * LAND).clamp(0, ZMAX); e = (x - a.sqrt() * x0) / (1 - a).sqrt()
        an = ab[ts[i + 1]] if i + 1 < len(ts) else torch.tensor(1.0, device=dev)
        sig = ((1 - an) / (1 - a) * (1 - a / an)).clamp(min=0).sqrt()
        x = an.sqrt() * x0 + (1 - an - sig ** 2).clamp(min=0).sqrt() * e + sig * torch.randn_like(x)
    return torch.expm1(x * S).clamp(min=0)[:, :ny, :nx].cpu().numpy()


for task in TASKS:
    ws = [masks(D, d, task) for d in td]; M = [[] for _ in td]
    for k in range(0, len(td), 12):
        c = cond(td[k:k + 12], ws[k:k + 12])
        for _ in range(NT):
            P = one(c)
            for i in range(len(P)): M[k + i].append(P[i][ws[k + i]])
    save_obj(f"{OUT}/members_diffusion_{task}.npy", [np.sort(np.stack(m, 1), 1) for m in M]); print(task, "done", flush=True)
