"""Export a policy's weights for the browser game (docs/game/weights.bin, float32 little-endian)."""
import sys, numpy as np
from train import Policy
sd = Policy.load(sys.argv[1] if len(sys.argv) > 1 else "model/pvp_bot_human.pt").state_dict()
parts = [sd[k] for k in ("body.0.weight", "body.0.bias", "body.2.weight", "body.2.bias", "pi.weight", "pi.bias")]
np.concatenate([p.numpy().astype("<f4").ravel() for p in parts]).tofile("docs/game/weights.bin")
print("exported")
