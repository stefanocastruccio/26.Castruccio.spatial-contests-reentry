"""Addendum A method 8: conditional DDPM trained on the 2015-2017 archive (DESIGN.md). One GPU.
Env (smoke test only): EPOCHS, EVERY, NVAL_SAMPLES, NTEST_SAMPLES, NDAYS."""
import json, math, os, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn
from common_sparse import load, split_ids, masks, OUT, TASKS, save_obj
from archive_feats import Archive

dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0); rng = np.random.default_rng(0)
EPOCHS = int(os.environ.get("EPOCHS", "300")); EVERY = int(os.environ.get("EVERY", "25"))
NV = int(os.environ.get("NVAL_SAMPLES", "8")); NT = int(os.environ.get("NTEST_SAMPLES", "32"))
T, DDIM, BS, SHRINK = 1000, 50, 16, 0.1

D = load(); tr, va, vd, td = split_ids(D)
if "NDAYS" in os.environ: vd, td = vd[:int(os.environ["NDAYS"])], td[:int(os.environ["NDAYS"])]
land = D["land"]; ny, nx = land.shape; PY, PX = 80, 120; cells = np.flatnonzero(land.ravel())
A = Archive(D, tr)
S = float(np.log1p(D["tp"][tr][:, land]).std())                                   # archive land sd of log(1 + mm)
Zall = np.log1p(D["tp"]).astype(np.float32) / S
ZMAX = 1.2 * float(Zall[tr][:, land].max())                                      # x0 clip during sampling
elev = ((D["z"] - D["z"][land].mean()) / D["z"][land].std()).astype(np.float32)
Cg = torch.tensor(A.C, dtype=torch.float64, device=dev); dCg = torch.tensor(A.dC, dtype=torch.float64, device=dev)
mug = torch.tensor(A.mu, dtype=torch.float64, device=dev)


def pad(a):
    out = np.zeros(a.shape[:-2] + (PY, PX), np.float32); out[..., :ny, :nx] = a; return out


def sk_field(d, w):
    """Archive simple kriging (shrinkage SHRINK) from the observed land cells of day d (w: withheld mask), in z units."""
    wl = w.ravel()[cells]; o = torch.tensor(np.flatnonzero(~wl), device=dev)
    y = torch.tensor(D["tp"][d].ravel()[cells][~wl], dtype=torch.float64, device=dev)
    Aoo = (1 - SHRINK) * Cg[o][:, o]; Aoo[range(len(o)), range(len(o))] = dCg[o]
    al = torch.linalg.solve(Aoo + 1e-6 * torch.eye(len(o), device=dev, dtype=torch.float64), y - mug[o])
    p = (mug + (1 - SHRINK) * Cg[:, o] @ al).clamp(min=0); p[o] = y
    f = np.zeros(ny * nx, np.float32); f[cells] = (torch.log1p(p) / S).float().cpu().numpy(); return f.reshape(ny, nx)


def cond(days, ws):
    obs = np.stack([np.where(~w & land, Zall[d], 0) for d, w in zip(days, ws)])
    mk = np.stack([(~w & land).astype(np.float32) for w in ws])
    sk = np.stack([sk_field(d, w) for d, w in zip(days, ws)])
    c = np.stack([obs, mk, np.broadcast_to(elev, obs.shape), sk], 1)
    return torch.from_numpy(pad(c)).to(dev)


# ---- denoiser: U-Net, base 64, 3 levels, sinusoidal time embedding
def temb(t, dim=128):
    h = dim // 2; f = torch.exp(-math.log(10000) * torch.arange(h, device=t.device) / h)
    a = t.float()[:, None] * f[None]; return torch.cat([a.sin(), a.cos()], 1)


class RB(nn.Module):
    def __init__(s, i, o, td=256):
        super().__init__()
        s.n1, s.c1 = nn.GroupNorm(8, i), nn.Conv2d(i, o, 3, padding=1)
        s.t = nn.Linear(td, o); s.n2, s.c2 = nn.GroupNorm(8, o), nn.Conv2d(o, o, 3, padding=1)
        s.sk = nn.Conv2d(i, o, 1) if i != o else nn.Identity()

    def forward(s, x, te):
        h = s.c1(Fn.silu(s.n1(x))) + s.t(te)[:, :, None, None]
        return s.c2(Fn.silu(s.n2(h))) + s.sk(x)


class Net(nn.Module):
    def __init__(s, c=64, cin=5):
        super().__init__()
        s.te = nn.Sequential(nn.Linear(128, 256), nn.SiLU(), nn.Linear(256, 256)); s.inp = nn.Conv2d(cin, c, 3, padding=1)
        s.e1, s.e2, s.e3 = RB(c, c), RB(c, 2 * c), RB(2 * c, 4 * c); s.m1, s.m2 = RB(4 * c, 4 * c), RB(4 * c, 4 * c)
        s.d3, s.d2, s.d1 = RB(8 * c, 2 * c), RB(4 * c, c), RB(2 * c, c)
        s.out = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, 1, 3, padding=1))

    def forward(s, x, t):
        te = s.te(temb(t)); h = s.inp(x)
        e1 = s.e1(h, te); e2 = s.e2(Fn.avg_pool2d(e1, 2), te); e3 = s.e3(Fn.avg_pool2d(e2, 2), te)
        m = s.m2(s.m1(e3, te), te)
        d3 = s.d3(torch.cat([m, e3], 1), te)
        d2 = s.d2(torch.cat([Fn.interpolate(d3, scale_factor=2), e2], 1), te)
        d1 = s.d1(torch.cat([Fn.interpolate(d2, scale_factor=2), e1], 1), te)
        return s.out(d1)[:, 0]


# ---- cosine schedule
st = torch.arange(T + 1, dtype=torch.float64) / T
ab = torch.cos((st + 0.008) / 1.008 * math.pi / 2) ** 2; ab = (ab / ab[0])[1:].clamp(1e-5, 1).float().to(dev)
LAND = torch.from_numpy(pad(land.astype(np.float32))).to(dev)


@torch.no_grad()
def sample(model, c, n):
    """Ancestral DDIM sampling (eta 1, DDIM steps; Deviation 1): mean over n samples, in mm, (len(c), ny, nx).
    At each step the predicted clean field is set to zero off land, clipped to [0, ZMAX], and epsilon recomputed."""
    acc = torch.zeros(len(c), PY, PX, device=dev); ts = torch.linspace(T - 1, 0, DDIM, device=dev).long()
    for _ in range(n):
        x = torch.randn(len(c), PY, PX, device=dev)
        for i, t in enumerate(ts):
            e = model(torch.cat([x[:, None], c], 1), t.repeat(len(c))); a = ab[t]
            x0 = (((x - (1 - a).sqrt() * e) / a.sqrt()) * LAND).clamp(0, ZMAX); e = (x - a.sqrt() * x0) / (1 - a).sqrt()
            an = ab[ts[i + 1]] if i + 1 < len(ts) else torch.tensor(1.0, device=dev)
            sig = ((1 - an) / (1 - a) * (1 - a / an)).clamp(min=0).sqrt()
            x = an.sqrt() * x0 + (1 - an - sig ** 2).clamp(min=0).sqrt() * e + sig * torch.randn_like(x)
        acc += torch.expm1(x * S).clamp(min=0)
    return (acc / n)[:, :ny, :nx].cpu().numpy()


def predict(model, days, task, n):
    ws = [masks(D, d, task) for d in days]; out = []
    for k in range(0, len(days), 12):
        P = sample(model, cond(days[k:k + 12], ws[k:k + 12]), n)
        out += [P[i][ws[k + i]] for i in range(len(P))]
    return out, [D["tp"][d][w] for d, w in zip(days, ws)]


def train_mask():
    return masks(D, 10_000_000 + int(rng.integers(1e9)), "sparse2" if rng.random() < 0.5 else "sparse05")


net = Net().to(dev); ema = Net().to(dev); ema.load_state_dict(net.state_dict()); ema.requires_grad_(False)
opt = torch.optim.AdamW(net.parameters(), 2e-4, weight_decay=1e-4)
X0 = torch.from_numpy(pad(np.stack([np.where(land, Zall[d], 0) for d in tr]))).to(dev)
best, log, t0 = np.inf, [], time.time()
print(f"device {dev}; S {S:.4f}; train days {len(tr)}; params {sum(p.numel() for p in net.parameters()) / 1e6:.1f}M", flush=True)
for ep in range(1, EPOCHS + 1):
    perm = rng.permutation(len(tr)); tot = 0.0
    for k in range(0, len(perm), BS):
        idx = perm[k:k + BS]; c = cond(tr[idx], [train_mask() for _ in idx]); x0 = X0[idx]
        t = torch.randint(0, T, (len(idx),), device=dev); eps = torch.randn_like(x0); a = ab[t][:, None, None]
        xt = a.sqrt() * x0 + (1 - a).sqrt() * eps
        loss = (((net(torch.cat([xt[:, None], c], 1), t) - eps) ** 2) * LAND).sum() / (LAND.sum() * len(idx))
        opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss.detach()) * len(idx)
        with torch.no_grad():
            for pe, pn in zip(ema.parameters(), net.parameters()): pe.mul_(0.999).add_(pn, alpha=0.001)
    if ep % EVERY == 0 or ep == EPOCHS:
        ema.eval(); v = {}
        for task in TASKS:
            p, y = predict(ema, vd, task, NV); v[task] = float(np.sqrt(np.mean(np.concatenate([(a - b) ** 2 for a, b in zip(p, y)]))))
        vm = float(np.mean(list(v.values())))
        log.append(dict(epoch=ep, train_loss=tot / len(tr), val_rmse=v, val_mean=vm))
        print(f"epoch {ep} loss {tot / len(tr):.4f} val {v} mean {vm:.3f} {time.time() - t0:.0f}s", flush=True)
        if vm < best or not os.path.exists(f"{OUT}/diffusion_ema.pt"): best = min(best, vm); torch.save(ema.state_dict(), f"{OUT}/diffusion_ema.pt")
json.dump(log, open(f"{OUT}/diffusion_val.json", "w"), indent=1)
ema.load_state_dict(torch.load(f"{OUT}/diffusion_ema.pt")); ema.eval(); torch.manual_seed(1)
for task in TASKS:
    p, _ = predict(ema, td, task, NT); save_obj(f"{OUT}/pred_diffusion_{task}.npy", p)
print("done, best val mean RMSE", best, f"{time.time() - t0:.0f}s", flush=True)
