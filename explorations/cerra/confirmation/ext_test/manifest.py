"""Deviation D3 (DESIGN.md): the prediction files are not committed (about 70 GB); instead, before scoring,
  python3 manifest.py make    makes every out/pred_*.npy and out/members_*.npy read-only and writes predictions_sha256.txt
                              (sha256, size, path; committed before any score), refusing if any expected file is missing or empty
  python3 manifest.py verify  recomputes every checksum and exits 1 on any mismatch or unlisted prediction file; score_all.sh
                              runs it before every scoring script."""
import glob, hashlib, os, stat, sys
H = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(H, "out"); MAN = os.path.join(H, "predictions_sha256.txt")
files = sorted(glob.glob(os.path.join(OUT, "pred_*.npy")) + glob.glob(os.path.join(OUT, "members_*.npy")))
def sha(f):
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""): h.update(b)
    return h.hexdigest()
if sys.argv[1] == "make":
    bad = [f for f in files if os.path.getsize(f) == 0]
    if bad or not any("diffusion_A30_sparse" in f for f in files) or not any("diffusion_A30_nosk" in f for f in files):
        sys.exit(f"manifest.py: empty or missing prediction files ({bad[:5]}); nothing written")
    for f in files: os.chmod(f, os.stat(f).st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    with open(MAN, "w") as m:
        for f in files: m.write(f"{sha(f)}  {os.path.getsize(f)}  out/{os.path.basename(f)}\n")
    print(f"{len(files)} files read-only and listed in {MAN}")
else:
    L = [l.split() for l in open(MAN)]; listed = {p for _, _, p in L}
    extra = [f for f in files if f"out/{os.path.basename(f)}" not in listed]
    bad = [p for s, n, p in L if not os.path.exists(os.path.join(H, p)) or os.path.getsize(os.path.join(H, p)) != int(n) or sha(os.path.join(H, p)) != s]
    if extra or bad: sys.exit(f"manifest.py verify FAILED: unlisted {extra}, mismatched {bad}")
    print(f"manifest.py verify: {len(L)} files, all checksums match")
