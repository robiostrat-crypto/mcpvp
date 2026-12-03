"""Scripted opponents with different play styles (curriculum, league anchors, benchmarks)."""
import numpy as np
from env import YAW_DELTAS, I, latest

STYLES = ["aggro", "kiter", "jumper", "spammer", "strafer"]


def _aim(ang, noise):
    return np.abs(YAW_DELTAS[None, :] + (ang + noise)[:, None]).argmin(1)


def scripted(obs, rng, skill=1.0, style="aggro"):
    """obs: stacked observations (uses the latest frame). Returns raw actions (n, 6).
    Styles:
      aggro   - sprint in, hit on full charge
      kiter   - back off while on cooldown, rush in when charged
      jumper  - jump constantly to land crits
      spammer - 1.8 habit: clicks every tick regardless of cooldown
      strafer - circle-strafes around the opponent
    skill in [0,1]: lower = aim noise and sloppier timing."""
    o = latest(obs)
    n = len(o)
    dist = o[:, I["dist"]] * 10
    ang = np.arctan2(o[:, I["sin_ang"]], o[:, I["cos_ang"]])
    cd = o[:, I["my_cd"]]
    a = np.zeros((n, 6), np.int64)
    a[:, 5] = _aim(ang, rng.normal(0, (1 - skill) * 0.5, n))
    a[:, 0] = 2
    a[:, 1] = np.where(rng.random(n) < 0.3, rng.integers(0, 3, n), 1)
    a[:, 3] = 1
    near = dist < 3.2
    charged = cd >= (0.95 if skill > 0.5 else rng.uniform(0.3, 1.0, n))
    a[:, 4] = (near & charged).astype(np.int64)
    # wall/obstacle ahead -> jump
    ahead = o[:, I["terrain17"]] * 2  # forward 1, right 0
    a[:, 2] = (ahead > 0.4).astype(np.int64)

    if style == "aggro":
        a[:, 2] |= (near & (rng.random(n) < 0.1 * skill)).astype(np.int64)
    elif style == "kiter":
        back = (cd < 0.7) & (dist < 4)
        a[:, 0] = np.where(back, 0, 2)
        a[:, 3] = np.where(back, 0, 1)
    elif style == "jumper":
        a[:, 2] = (dist < 5).astype(np.int64)
        a[:, 3] = np.where(near, 0, 1)  # sprint off so the hit can crit
        falling = (o[:, I["my_ground"]] < 0.5) & (o[:, I["my_vy"]] < 0)
        a[:, 4] = (near & charged & (falling | (dist < 2.0))).astype(np.int64)
    elif style == "spammer":
        a[:, 4] = (dist < 4).astype(np.int64)
    elif style == "strafer":
        side = np.where((np.arange(n) + (rng.random(n) < 0.02)) % 2 == 0, 0, 2)
        a[:, 1] = np.where(dist < 5, side, 1)
        a[:, 0] = np.where(dist < 2.5, 1, 2)
    # good players w-tap: release sprint for the tick right after a swing so it can restart
    if skill > 0.5 and style != "spammer":
        a[:, 3] = np.where(cd < 0.1, 0, a[:, 3])
    return a
