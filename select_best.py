"""Pick the best checkpoint from an archive by (win - loss) vs every scripted style plus human-likeness.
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
ap.add_argument("--human-weight", type=float, default=1.0,
                help="score = margin + w * humanlike/100 (0 = wins only); 10 humanlike points = 0.1 margin at w=1")
args = ap.parse_args()

files = sorted(glob.glob(os.path.join(args.folder, "*.pt")))
cands = files[::args.every] + ([files[-1]] if files and files[-1] not in files[::args.every] else [])
best, best_score = None, -9
for f in cands:
    ev = evaluate(Policy.load(f), episodes=args.episodes, seed=777)
    # sparring partner: human-like opponents count double, robotic aimbots once
    wts = [1.0 if k.startswith("R") else 4.0 if k == "user" else 2.0 for k in ev]   # user clone = the real target
    margin = np.average([w - l for w, l in ev.values()], weights=wts)
    hl = 0.0
    if args.human_weight:
        import humanlike
        hl, _ = humanlike.score(humanlike.collect_multi(lambda: Policy.load(f), n=100, ticks=800))
    score = margin + args.human_weight * hl / 100
    print(f"{os.path.basename(f)}  score {score:+.3f}  margin {margin:+.3f}  human {hl:.0f}  " +
          "  ".join(f"{k} {w:.2f}/{l:.2f}" for k, (w, l) in ev.items()), flush=True)
    if score > best_score:
        best, best_score = f, score
shutil.copy(best, args.out)
print(f"BEST {os.path.basename(best)} score {best_score:+.3f} -> {args.out}")
