#!/bin/bash
# Point 5: restart training with the corrected (vanilla 1.21.11) physics.
# Resumes from the current main model; sword mode, human-like control.
# Usage: bash train_long.sh [steps] [out_dir]   (default 2e8 steps ~ 2 h on 4 CPU cores)
set -e
cd "$(dirname "$0")"
STEPS=${1:-2e8}
OUT=${2:-checkpoints_p5}
RESUME=model/pvp_bot_human.pt
[ -f "$OUT/latest.pt" ] && RESUME="$OUT/latest.pt"
python3 train.py --mode hybrid --human --resume "$RESUME" --bc-steps 0 \
  --envs 256 --steps "$STEPS" --lr 1.5e-4 --ent-coef 0.005 --ent-final 0.002 \
  --out "$OUT" 2>&1 | tee -a "$OUT.log"
