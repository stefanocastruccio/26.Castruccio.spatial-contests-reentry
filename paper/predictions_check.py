"""Stop a prediction-based script cleanly when the per-location predictions (release v1.0 download) are absent,
so that it never overwrites committed tables or figures with partial results."""
import glob, os, sys


def require(root, script):
    if not glob.glob(os.path.join(root, "heaton", "cache", "*.csv")):
        sys.exit(f"{script}: no per-location predictions under {root}/heaton/cache. Unpack the release v1.0 download into "
                 "the repository root and run `make best` first (README.md, L1); committed outputs left unchanged.")
