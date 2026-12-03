"""Pick the strongest checkpoint from an archive by (win - loss) vs every scripted style.
Usage: python select_best.py checkpoints/history [--every 4] [--out checkpoints/best.pt]
"""
import argparse, glob, os, shutil
import numpy as np
from train import Policy, evaluate

ap = argparse.ArgumentParser()
ap.add_argument("folder")
ap.add_argument("--every", type=int, default=4, help="evaluate every k-th checkpoint (plus the last)")
ap.add_argument("--episodes", type=int, default=400)
ap.add_argument("--out", default="checkpoints/best.pt")
args = ap.parse_args()

files = sorted(glob.glob(os.path.join(args.folder, "*.pt")))
cands = files[::args.every] + ([files[-1]] if files and files[-1] not in files[::args.every] else [])
best, best_score = None, -9
for f in cands:
    ev = evaluate(Policy.load(f), episodes=args.episodes, seed=777)
    score = np.mean([w - l for w, l in ev.values()])
    print(f"{os.path.basename(f)}  margin {score:+.3f}  " +
          "  ".join(f"{k} {w:.2f}/{l:.2f}" for k, (w, l) in ev.items()), flush=True)
    if score > best_score:
        best, best_score = f, score
shutil.copy(best, args.out)
print(f"BEST {os.path.basename(best)} margin {best_score:+.3f} -> {args.out}")
