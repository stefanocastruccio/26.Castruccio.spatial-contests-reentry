"""Method 4: U-Net inpainting (architecture, inputs, loss, optimiser and early stopping as ../archive_test/unet.py),
trained on 2015-2017 with sparse masks only; early stopping on the 2018 validation days of both tasks."""
import time, numpy as np, torch, torch.nn as nn
from common_sparse import load, split_ids, masks, OUT, TASKS, save_obj

import os; torch.set_num_threads(int(os.environ.get("THREADS", "4"))); torch.manual_seed(0); rng = np.random.default_rng(0)
D = load(); tr, va, vd, td = split_ids(D)
land = D["land"]; tp = D["tp"]; ny, nx = land.shape; PY, PX = 80, 120
zs = (D["z"] - D["z"][land].mean()) / D["z"][land].std()


def pad(a):
    out = np.zeros(a.shape[:-2] + (PY, PX), np.float32); out[..., :ny, :nx] = a; return out


def batch(days, ms):
    x = np.stack([np.where(m | ~land, 0, np.log1p(tp[d])) for d, m in zip(days, ms)])
    mk = np.stack([(m | ~land).astype(np.float32) for m in ms])
    zz = np.broadcast_to(zs, x.shape)
    X = torch.from_numpy(pad(np.stack([x, mk, zz], 1)))
    Y = torch.from_numpy(pad(tp[days])); W = torch.from_numpy(pad(np.stack(ms).astype(np.float32)))
    return X, Y, W


def train_mask(d):
    return masks(D, 10_000_000 + int(rng.integers(1e9)), "sparse2" if rng.random() < 0.5 else "sparse05")


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GELU(), nn.Conv2d(o, o, 3, padding=1), nn.GELU())


class UNet(nn.Module):
    def __init__(s, c=32):
        super().__init__()
        s.e1, s.e2, s.e3 = block(3, c), block(c, 2 * c), block(2 * c, 4 * c)
        s.b = block(4 * c, 4 * c)
        s.u3, s.d3 = nn.ConvTranspose2d(4 * c, 4 * c, 2, 2), block(8 * c, 2 * c)
        s.u2, s.d2 = nn.ConvTranspose2d(2 * c, 2 * c, 2, 2), block(4 * c, c)
        s.u1, s.d1 = nn.ConvTranspose2d(c, c, 2, 2), block(2 * c, c)
        s.out = nn.Conv2d(c, 1, 1); s.p = nn.MaxPool2d(2)

    def forward(s, x):
        e1 = s.e1(x); e2 = s.e2(s.p(e1)); e3 = s.e3(s.p(e2)); b = s.b(s.p(e3))
        d3 = s.d3(torch.cat([s.u3(b), e3], 1)); d2 = s.d2(torch.cat([s.u2(d3), e2], 1)); d1 = s.d1(torch.cat([s.u1(d2), e1], 1))
        return torch.expm1(torch.nn.functional.softplus(s.out(d1)[:, 0]))  # mm, nonnegative


net = UNet(); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
VX = [batch(vd, [masks(D, d, t) for d in vd]) for t in TASKS]


def val_loss():
    net.eval(); s = 0.0
    with torch.no_grad():
        for X, Y, W in VX:
            s += float((((net(X) - Y) ** 2) * W).sum() / W.sum())
    net.train(); return s / len(VX)


best, bad, t0, EPOCHS, PATIENCE = np.inf, 0, time.time(), int(os.environ.get("EPOCHS", "80")), 10  # EPOCHS env: smoke test only
for ep in range(EPOCHS):
    perm = rng.permutation(tr)
    for k in range(0, len(perm), 16):
        days = perm[k:k + 16]; X, Y, W = batch(days, [train_mask(d) for d in days])
        loss = (((net(X) - Y) ** 2) * W).sum() / W.sum()
        opt.zero_grad(); loss.backward(); opt.step()
    v = val_loss(); print(f"epoch {ep} val {v:.3f} {time.time() - t0:.0f}s", flush=True)
    if v < best: best, bad = v, 0; torch.save(net.state_dict(), f"{OUT}/unet.pt")
    else:
        bad += 1
        if bad >= PATIENCE: break
net.load_state_dict(torch.load(f"{OUT}/unet.pt")); net.eval()
with torch.no_grad():
    for t in TASKS:
        ms = [masks(D, d, t) for d in td]; X, _, _ = batch(td, ms)
        P = net(X).numpy()[:, :ny, :nx]
        save_obj(f"{OUT}/pred_unet_{t}.npy", [np.maximum(P[i][ms[i]], 0) for i in range(len(td))])
print("done, best val", best, flush=True)
