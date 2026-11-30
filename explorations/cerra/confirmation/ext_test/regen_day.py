"""regenerate the 32 coherent diffusion samples of one test day / task / model exactly as the scored ext_test run
(../full_test/diffusion_scale.py PREDICT_ONLY: torch seed 1 once, tasks in order, batches of 12 days, NT calls of sample()).
The torch stream before the day's batch is replayed: by default only its random draws (same shapes and order, no network
evaluations; FULL=1 runs the earlier batches in full instead). usage: regen_day.py MODEL TASK DATE OUTFILE"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); FULL_DIR = os.path.join(HERE, "..", "full_test")
model_name, TASK, DATE, OUTF = sys.argv[1:5]
os.environ["SCALE_OUT"] = os.path.join(HERE, "out"); os.environ["TEST_DAYS"] = "wet2021_2025"
sys.argv = ["diffusion_scale.py"] + model_name.split("_")[:1] + (["nosk"] if model_name.endswith("_nosk") and model_name.split("_")[0] not in ("carpathians", "pyrenees") else [])
sys.path.insert(0, FULL_DIR); os.chdir(FULL_DIR)
src = open("diffusion_scale.py").read(); exec(src[:src.index("CK = os.environ.get(")])
CK = os.path.join(FULL_DIR, "out", f"diffusion_{TAG}_ema.pt")
ema = Net(cin=4 + USE_SK).to(dev); ema.load_state_dict(torch.load(CK)); ema.eval(); torch.manual_seed(1)
LA = torch.from_numpy(pad(D["land"].astype(np.float32))).to(dev); ts = torch.linspace(T - 1, 0, DDIM, device=dev).long()
pos = int(np.flatnonzero([D["dates"][d] == DATE for d in td])[0]); kb = (pos // 12) * 12; FULLRUN = os.environ.get("FULL")
print(TAG, TASK, DATE, "position", pos, "batch start", kb, "full replay" if FULLRUN else "draw-only replay", flush=True)


def samples_of_batch(c):  # sample() with n = 1, called NT times, keeping each sample (sample() returns their mean for n=1)
    out = []
    for _ in range(NT): out.append(sample(ema, c, 1, LA))
    return np.stack(out)                                                     # (NT, b, ny, nx)


with torch.no_grad():
    for task in TASKS:
        ws = [masks(D, d, task) for d in td]
        for k in range(0, len(td), 12):
            b = len(td[k:k + 12])
            if task == TASK and k == kb:
                sm = samples_of_batch(cond([D["tp"][d] for d in td[k:k + 12]], ws[k:k + 12], D))
                i = pos - k; w = ws[pos]; smp = sm[:, i][:, w]                # (NT, n_withheld) in sample order
                cells = np.flatnonzero(D["land"].ravel()); obs = ~w.ravel()[cells]
                stored = np.asarray(np.load(f"{os.environ['SCALE_OUT']}/members_diffusion_{TAG}_{TASK}.npy", allow_pickle=True)[pos], float)
                diff = float(np.abs(np.sort(smp.T, 1) - stored).max()); print("max |sorted regenerated - stored|", diff, flush=True)
                np.savez_compressed(OUTF, date=DATE, day_index=int(td[pos]), cells=cells, obs=obs, samples=smp.astype(np.float32),
                                    check_max_abs_diff=diff)
                sys.exit(0)
            if FULLRUN: samples_of_batch(cond([D["tp"][d] for d in td[k:k + 12]], ws[k:k + 12], D)); continue
            for _ in range(NT):                                               # the draws sample() makes, same shapes and order
                x = torch.randn(b, PY, PX, device=dev)
                for _t in ts: torch.randn_like(x)
