"""Part S method S5 (archive A12/A28, with the archive-SK channel), control Z0 (A28 without it) and Part Z method Z1
(zero-shot: trained on a source region without the SK channel), DESIGN.md. Network, schedule, loss, optimiser, EMA and
sampler copied unchanged from ../sparse_test/diffusion.py; training length fixed at STEPS optimiser steps.
usage: diffusion_scale.py A12|A28 [nosk] | carpathians|pyrenees      Env (smoke test only): STEPS, EVERY, NVAL_SAMPLES,
NTEST_SAMPLES, NDAYS."""
import json, math, os, sys, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn
from common_scale import load, split_ids, masks, OUT, TASKS, save_obj, alpine_archive, source, source_split
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sparse_test"))
from archive_feats import Archive

dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0); rng = np.random.default_rng(0)
STEPS_ENV, EVERY_ENV = os.environ.get("STEPS"), os.environ.get("EVERY")
NV = int(os.environ.get("NVAL_SAMPLES", "8")); NT = int(os.environ.get("NTEST_SAMPLES", "32"))
T, BS, SHRINK = 1000, 16, 0.1
DDIM = int(os.environ.get("DDIM", "250")); CLIPQ = os.environ.get("CLIPQ", "0.9999"); AGG = os.environ.get("AGG", "mean")
MODE = sys.argv[1]; ZS = MODE in ("carpathians", "pyrenees"); USE_SK = not ZS and "nosk" not in sys.argv[2:]
TAG = MODE + ("" if USE_SK else "_nosk")

D = load(); tr, va, vd, td = split_ids(D)                                   # Alpine data: test days and masks
if "NDAYS" in os.environ: vd, td = vd[:int(os.environ["NDAYS"])], td[:int(os.environ["NDAYS"])]
ny, nx = D["land"].shape; PY, PX = 80, 120
if ZS:   # training region = the source; validation on its 2009 days
    R = source(MODE); rtr, rvd = source_split(R)
    if "NDAYS" in os.environ: rvd = rvd[:int(os.environ["NDAYS"])]
    Ftr = R["tp"][rtr]; V = R; vdays = rvd
else:    # training region = the Alps, archive MODE; validation on the 2018 days as in the sparse test
    R = D; Ftr = alpine_archive(D, tr, MODE); V = D; vdays = vd
landR = R["land"]
STEPS = int(STEPS_ENV) if STEPS_ENV else 300 * int(np.ceil(len(Ftr) / BS)); EVERY = int(EVERY_ENV) if EVERY_ENV else STEPS // 12
S = float(np.log1p(Ftr[:, landR]).std())                                          # training-archive land sd of log(1 + mm)
ZMAX = 1.2 * float((np.log1p(Ftr) / S)[:, landR].max()) if not CLIPQ else float(np.quantile((np.log1p(Ftr) / S)[:, landR], float(CLIPQ)))
def zfield(tp): return (np.log1p(tp) / S).astype(np.float32)
def elev_of(G): return ((G["z"] - G["z"][G["land"]].mean()) / G["z"][G["land"]].std()).astype(np.float32)
if USE_SK:
    A = Archive(dict(tp=Ftr, land=landR), np.arange(len(Ftr))); cellsR = np.flatnonzero(landR.ravel())
    Cg = torch.tensor(A.C, dtype=torch.float64, device=dev); dCg = torch.tensor(A.dC, dtype=torch.float64, device=dev)
    mug = torch.tensor(A.mu, dtype=torch.float64, device=dev)


def pad(a):
    out = np.zeros(a.shape[:-2] + (PY, PX), np.float32); out[..., :ny, :nx] = a; return out


def sk_field(tp, w):
    """Archive simple kriging (shrinkage SHRINK) from the observed land cells of field tp (w: withheld mask), z units."""
    wl = w.ravel()[cellsR]; o = torch.tensor(np.flatnonzero(~wl), device=dev)
    y = torch.tensor(tp.ravel()[cellsR][~wl], dtype=torch.float64, device=dev)
    Aoo = (1 - SHRINK) * Cg[o][:, o]; Aoo[range(len(o)), range(len(o))] = dCg[o]
    al = torch.linalg.solve(Aoo + 1e-6 * torch.eye(len(o), device=dev, dtype=torch.float64), y - mug[o])
    p = (mug + (1 - SHRINK) * Cg[:, o] @ al).clamp(min=0); p[o] = y
    f = np.zeros(ny * nx, np.float32); f[cellsR] = (torch.log1p(p) / S).float().cpu().numpy(); return f.reshape(ny, nx)


def cond(fields, ws, G):
    """Conditioning channels for fields (list of mm arrays) of region G (land, z) with withheld masks ws."""
    land = G["land"]; el = elev_of(G)
    obs = np.stack([np.where(~w & land, zfield(f), 0) for f, w in zip(fields, ws)])
    mk = np.stack([(~w & land).astype(np.float32) for w in ws])
    ch = [obs, mk, np.broadcast_to(el, obs.shape)]
    if USE_SK: ch.append(np.stack([sk_field(f, w) for f, w in zip(fields, ws)]))
    return torch.from_numpy(pad(np.stack(ch, 1))).to(dev)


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
LANDR = torch.from_numpy(pad(landR.astype(np.float32))).to(dev)


@torch.no_grad()
def sample(model, c, n, LAND):
    """Ancestral DDIM sampling (eta 1) as ../sparse_test/diffusion.py; LAND = land mask of the region predicted."""
    acc = []; ts = torch.linspace(T - 1, 0, DDIM, device=dev).long()
    for _ in range(n):
        x = torch.randn(len(c), PY, PX, device=dev)
        for i, t in enumerate(ts):
            e = model(torch.cat([x[:, None], c], 1), t.repeat(len(c))); a = ab[t]
            x0 = (((x - (1 - a).sqrt() * e) / a.sqrt()) * LAND).clamp(0, ZMAX); e = (x - a.sqrt() * x0) / (1 - a).sqrt()
            an = ab[ts[i + 1]] if i + 1 < len(ts) else torch.tensor(1.0, device=dev)
            sig = ((1 - an) / (1 - a) * (1 - a / an)).clamp(min=0).sqrt()
            x = an.sqrt() * x0 + (1 - an - sig ** 2).clamp(min=0).sqrt() * e + sig * torch.randn_like(x)
        acc.append(torch.expm1(x * S).clamp(min=0))
    acc = torch.stack(acc); out = acc.mean(0) if AGG == "mean" else acc.median(0).values
    return out[:, :ny, :nx].cpu().numpy()


def predict(model, G, days, task, n):
    ws = [masks(G, d, task) for d in days]; out = []; LAND = torch.from_numpy(pad(G["land"].astype(np.float32))).to(dev)
    for k in range(0, len(days), 12):
        P = sample(model, cond([G["tp"][d] for d in days[k:k + 12]], ws[k:k + 12], G), n, LAND)
        out += [P[i][ws[k + i]] for i in range(len(P))]
    return out, [G["tp"][d][w] for d, w in zip(days, ws)]


def train_mask():
    return masks(R, 10_000_000 + int(rng.integers(1e9)), "sparse2" if rng.random() < 0.5 else "sparse05")


CK = os.environ.get("CKPT", f"{OUT}/diffusion_{TAG}_ema.pt")
if os.environ.get("PREDICT_ONLY"):  # Deviation 2: re-predict the test days from the stored checkpoint with the chosen sampler
    ema = Net(cin=4 + USE_SK).to(dev); ema.load_state_dict(torch.load(CK)); ema.eval(); torch.manual_seed(1)
    LA = torch.from_numpy(pad(D["land"].astype(np.float32))).to(dev); suf = os.environ["PREDICT_ONLY"]
    for task in TASKS:   # NT samples per day (point = mean or median per AGG; all samples kept as members, Addendum P)
        ws = [masks(D, d, task) for d in td]; P, M = [], []
        for k in range(0, len(td), 12):
            c = cond([D["tp"][d] for d in td[k:k + 12]], ws[k:k + 12], D)
            sm = np.stack([sample(ema, c, 1, LA) for _ in range(NT)])          # (NT, n, ny, nx)
            pt = sm.mean(0) if AGG == "mean" else np.median(sm, 0)
            for i in range(sm.shape[1]):
                P.append(pt[i][ws[k + i]]); M.append(np.sort(sm[:, i][:, ws[k + i]].T, 1))
        save_obj(f"{OUT}/pred_diffusion_{TAG}{suf}_{task}.npy", P); save_obj(f"{OUT}/members_diffusion_{TAG}{suf}_{task}.npy", M)
    print("done predict-only", flush=True); sys.exit()
net = Net(cin=4 + USE_SK).to(dev); ema = Net(cin=4 + USE_SK).to(dev); ema.load_state_dict(net.state_dict()); ema.requires_grad_(False)
opt = torch.optim.AdamW(net.parameters(), 2e-4, weight_decay=1e-4)
X0 = torch.from_numpy(pad(np.stack([np.where(landR, zfield(f), 0) for f in Ftr]))).to(dev)
best, log, t0, step, tot, ntot = np.inf, [], time.time(), 0, 0.0, 0
print(f"{TAG}: device {dev}; S {S:.4f}; train days {len(Ftr)}; steps {STEPS}; params {sum(p.numel() for p in net.parameters()) / 1e6:.1f}M", flush=True)
while step < STEPS:
    perm = rng.permutation(len(Ftr))
    for k in range(0, len(perm), BS):
        if step >= STEPS: break
        idx = perm[k:k + BS]; c = cond([Ftr[i] for i in idx], [train_mask() for _ in idx], R); x0 = X0[idx]
        t = torch.randint(0, T, (len(idx),), device=dev); eps = torch.randn_like(x0); a = ab[t][:, None, None]
        xt = a.sqrt() * x0 + (1 - a).sqrt() * eps
        loss = (((net(torch.cat([xt[:, None], c], 1), t) - eps) ** 2) * LANDR).sum() / (LANDR.sum() * len(idx))
        opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss.detach()) * len(idx); ntot += len(idx); step += 1
        with torch.no_grad():
            for pe, pn in zip(ema.parameters(), net.parameters()): pe.mul_(0.999).add_(pn, alpha=0.001)
        if step % EVERY == 0 or step == STEPS:
            ema.eval(); v = {}
            for task in TASKS:
                p, y = predict(ema, V, vdays, task, NV); v[task] = float(np.sqrt(np.mean(np.concatenate([(a_ - b_) ** 2 for a_, b_ in zip(p, y)]))))
            vm = float(np.mean(list(v.values())))
            log.append(dict(step=step, train_loss=tot / ntot, val_rmse=v, val_mean=vm)); tot, ntot = 0.0, 0
            print(f"step {step} loss {log[-1]['train_loss']:.4f} val {v} mean {vm:.3f} {time.time() - t0:.0f}s", flush=True)
            if vm < best or not os.path.exists(CK): best = min(best, vm); torch.save(ema.state_dict(), CK)
json.dump(log, open(f"{OUT}/diffusion_{TAG}_val.json", "w"), indent=1)
ema.load_state_dict(torch.load(CK)); ema.eval(); torch.manual_seed(1)
LA = torch.from_numpy(pad(D["land"].astype(np.float32))).to(dev)
for task in TASKS:   # NT samples per test day: point = mean of the samples; all samples kept as members
    ws = [masks(D, d, task) for d in td]; P, M = [], []
    for k in range(0, len(td), 12):
        c = cond([D["tp"][d] for d in td[k:k + 12]], ws[k:k + 12], D)
        sm = np.stack([sample(ema, c, 1, LA) for _ in range(NT)])
        for i in range(sm.shape[1]): P.append(sm[:, i].mean(0)[ws[k + i]]); M.append(np.sort(sm[:, i][:, ws[k + i]].T, 1))
    save_obj(f"{OUT}/pred_diffusion_{TAG}_{task}.npy", P); save_obj(f"{OUT}/members_diffusion_{TAG}_{task}.npy", M)
print("done, best val mean RMSE", best, f"{time.time() - t0:.0f}s", flush=True)
