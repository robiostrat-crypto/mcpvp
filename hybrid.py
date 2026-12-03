"""Hybrid controller: rules handle aiming and click timing, RL picks tactics.

RL action (MultiDiscrete HYB_NVEC):
  0 forward  {back, none, fwd}
  1 strafe   {left, none, right}
  2 jump     {no, yes}
  3 sprint   {no, yes}           (RL learns w-tap by toggling this)
  4 strike   {hold, hit at <=2.8, hit at <=2.95, hit at <=3.1 blocks, crit only (charged + falling)}
             distance = eye to opponent hitbox, like the server; overreaching misses and wastes the cooldown
Rules: yaw always tracks the opponent; the click is sent only when the opponent is
in reach and the crosshair is on them, so the agent never wastes swings.
"""
import numpy as np
from env import YAW_DELTAS, HALF_WIDTH, HEIGHT, EYE, I, latest

STRIKE_REACH = np.array([0.0, 2.8, 2.95, 3.1, 2.95])  # per strike option (0 = hold)

HYB_NVEC = [3, 3, 2, 2, 5]
CHARGED = 0.95


def to_raw(obs, h):
    """obs: (n, OBS_DIM) egocentric obs; h: (n, 5) hybrid actions -> (n, 6) raw actions."""
    o = latest(obs)
    n = len(o)
    dist = o[:, I["dist"]] * 10
    ang = np.arctan2(o[:, I["sin_ang"]], o[:, I["cos_ang"]])  # 0 = opponent straight ahead
    cd = o[:, I["my_cd"]]
    falling = (o[:, I["my_ground"]] < 0.5) & (o[:, I["my_vy"]] < 0)
    raw = np.zeros((n, 6), np.int64)
    raw[:, :4] = h[:, :4]
    # aim: pick yaw delta closest to turning onto the opponent (turn right = negative yaw delta)
    raw[:, 5] = np.abs(YAW_DELTAS[None, :] + ang[:, None]).argmin(1)
    # after this tick's turn, will the crosshair be on them?
    resid = np.abs(ang + YAW_DELTAS[raw[:, 5]])
    aimed = resid <= np.arctan2(HALF_WIDTH, np.maximum(dist, 0.5))
    dy = o[:, I["dy"]] * 2                                  # opponent feet minus my feet
    hgap = np.maximum(dist - HALF_WIDTH, 0)
    vgap = np.maximum(np.maximum(dy - EYE, EYE - (dy + HEIGHT)), 0)
    reach = np.hypot(hgap, vgap)
    strike = h[:, 4]
    charged = cd >= CHARGED
    in_reach = reach <= STRIKE_REACH[strike]
    want = (strike > 0) & charged & ((strike != 4) | falling)
    raw[:, 4] = (want & aimed & in_reach).astype(np.int64)
    return raw
