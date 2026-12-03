"""Humanizer: turns the policy's tactical (hybrid) actions into human-like inputs.

Replaces the robotic rule layer (instant reaction, perfect aim, frame-perfect clicks) with:
  reaction   decisions are made on what was seen REACT ticks ago (150-250 ms, drawn per
             episode), on top of ping; own cooldown is tracked from own clicks (no double clicks)
  mouse      smooth turning toward the (delayed) opponent, capped at ~320 deg/s, with a slowly
             drifting aim offset (~3 deg) and small tremor
  clicks     after the conditions are met, wait a random 0-3 ticks; sometimes click a bit early
             (charge >= 0.8) and sometimes whiff on purpose like players do
Output: float actions (n, 7): columns 0-5 like the env's raw actions, column 6 = yaw delta (rad)
that overrides the discrete yaw.
"""
import numpy as np
from env import I, latest, FRAME_DIM, FRAMES, OBS_DIM, HALF_WIDTH, HEIGHT, EYE, SWORD_COOLDOWN
from hybrid import STRIKE_REACH

REACT = (3, 5)                 # ticks
MAX_TURN = np.deg2rad(16.0)    # per tick (= 320 deg/s)
AIM_GAIN = 0.45
SMOOTH = 0.55
OFFSET_DECAY = 0.04
OFFSET_NOISE = np.deg2rad(0.75)
TREMOR = np.deg2rad(0.3)
EXTRA_WAIT = 4                 # 0..3 ticks
P_EARLY = 0.05
P_WHIFF = 0.008
L = 8
MIN_GAP = 2                    # ticks between any two key changes (fingers are not that fast)
MIN_HOLD = 3                   # ticks a movement key stays as it is before it can change

# difficulty levels for sparring (play.py --level); "keskmine" = what the policy was trained with
LEVELS = {
    "kerge":    dict(react=(5, 7), max_turn=11.0, aim_gain=0.35, offset_noise=1.3, tremor=0.5,
                     extra_wait=7, p_early=0.10, p_whiff=0.03),
    "keskmine": dict(react=REACT, max_turn=16.0, aim_gain=AIM_GAIN, offset_noise=0.75, tremor=0.3,
                     extra_wait=EXTRA_WAIT, p_early=P_EARLY, p_whiff=P_WHIFF),
    "raske":    dict(react=(2, 4), max_turn=20.0, aim_gain=0.55, offset_noise=0.45, tremor=0.2,
                     extra_wait=2, p_early=0.03, p_whiff=0.0),
}

LEVELS["pro"] = dict(react=(2, 3), max_turn=22.0, aim_gain=0.6, offset_noise=0.35, tremor=0.15,
                     extra_wait=2, p_early=0.02, p_whiff=0.0)   # top human player, still no aimbot
LEVELS["algaja"] = dict(react=(7, 9), max_turn=8.0, aim_gain=0.28, offset_noise=2.0, tremor=0.7,
                        extra_wait=10, p_early=0.15, p_whiff=0.06)
# continuous difficulty 0..1 for adaptive sparring: anchors at these points, linear in between
# strongest sparring level (above 100). Tuned in the sim (wins 75% vs raske, 80% vs keskmine): a higher
# aim gain or a faster reaction than this made the policy WEAKER (overshoot / not the delay it was trained on).
LEVELS["tipp"] = dict(react=(2, 4), max_turn=20.0, aim_gain=0.45, offset_noise=0.25, tremor=0.2,
                      extra_wait=1, p_early=0.03, p_whiff=0.0)
# faster reaction (50-150 ms): only for a policy fine-tuned at this level (pipeline.py stage 2)
LEVELS["kiire"] = dict(react=(1, 3), max_turn=22.0, aim_gain=0.45, offset_noise=0.2, tremor=0.15,
                       extra_wait=1, p_early=0.02, p_whiff=0.0)
_ANCHORS = [(0.0, "algaja"), (0.25, "kerge"), (0.5, "keskmine"), (1.0, "raske"), (1.5, "tipp"), (2.0, "kiire")]
MAX_LEVEL = 2.0


def level_params(level):
    """level: a LEVELS name or a number in [0, 1] (0 = beginner, 0.5 = trained level, 1 = hard)."""
    if isinstance(level, str):
        return LEVELS[level]
    x = float(np.clip(level, 0, MAX_LEVEL))
    for (x0, a), (x1, b) in zip(_ANCHORS, _ANCHORS[1:]):
        if x <= x1:
            t = (x - x0) / (x1 - x0)
            pa, pb = LEVELS[a], LEVELS[b]
            mix = lambda u, v: u + (v - u) * t
            out = {k: mix(pa[k], pb[k]) for k in pa if k != "react"}
            out["react"] = (int(round(mix(pa["react"][0], pb["react"][0]))), int(round(mix(pa["react"][1], pb["react"][1]))))
            out["extra_wait"] = max(1, int(round(out["extra_wait"])))
            return out
    return LEVELS["raske"]


class Humanizer:
    def set_level(self, level):
        """Change difficulty on the fly (adaptive sparring); keeps the mouse/click state."""
        p = level_params(level)
        self.react = p["react"]; self.max_turn = np.deg2rad(p["max_turn"]); self.aim_gain = p["aim_gain"]
        self.offset_noise = np.deg2rad(p["offset_noise"]); self.tremor = np.deg2rad(p["tremor"])
        self.extra_wait = p["extra_wait"]; self.p_early = p["p_early"]; self.p_whiff = p["p_whiff"]

    def __init__(self, n, seed=None, level="keskmine"):
        p = level_params(level)
        self.react = p["react"]; self.max_turn = np.deg2rad(p["max_turn"]); self.aim_gain = p["aim_gain"]
        self.offset_noise = np.deg2rad(p["offset_noise"]); self.tremor = np.deg2rad(p["tremor"])
        self.extra_wait = p["extra_wait"]; self.p_early = p["p_early"]; self.p_whiff = p["p_whiff"]
        self.n = n
        self.rng = np.random.default_rng(seed)
        self.buf = None
        self.ptr = 0
        self.R = self.rng.integers(self.react[0], self.react[1] + 1, n)
        self.rate = np.zeros(n)
        self.offset = np.zeros(n)
        self.wait = np.full(n, -1)
        self.since_click = np.full(n, 99.0)
        self.turns = np.zeros((L, n))   # own recent yaw deltas (the brain knows its own mouse moves)
        self.last_h = None
        self.keys = np.array([[1, 1, 0, 0]] * n, np.float64)   # fwd, strafe, jump, sprint as pressed
        self.key_t = np.full((n, 4), 99)
        self.any_t = np.full(n, 99)

    def _fresh(self, obs):
        """Env/bridge start an episode with all stacked frames identical."""
        f = obs.reshape(self.n, FRAMES, FRAME_DIM)
        return np.all(np.abs(f[:, 0] - f[:, -1]) < 1e-6, axis=1)

    def observe(self, obs):
        """Store the newest observation and return the one the 'brain' acts on (REACT ticks old)."""
        if self.buf is None:
            self.buf = np.repeat(obs[None], L, 0)
        self.ptr = (self.ptr + 1) % L
        self.buf[self.ptr] = obs
        fresh = self._fresh(obs)
        if fresh.any():
            self.buf[:, fresh] = obs[fresh]
            self.R[fresh] = self.rng.integers(self.react[0], self.react[1] + 1, fresh.sum())
            self.rate[fresh] = 0; self.offset[fresh] = 0
            self.wait[fresh] = -1; self.since_click[fresh] = 99
            self.turns[:, fresh] = 0
            self.keys[fresh] = [1, 1, 0, 0]; self.key_t[fresh] = 99; self.any_t[fresh] = 99
        return self.buf[(self.ptr - self.R) % L, np.arange(self.n)]

    def to_raw(self, x, h):
        """x: delayed obs from observe(); h: hybrid actions (n, 5). Returns float actions (n, 7)."""
        n, r = self.n, self.rng
        self.last_h = h
        o = latest(x)
        # predictive tracking: extrapolate the delayed view by the reaction time using the
        # opponent's (seen) motion relative to mine, like human smooth pursuit does.
        # Unexpected changes (direction switches) still only show up after the delay.
        rel_f = o[:, I["df"]] * 10 + (o[:, I["op_vf"]] - o[:, I["my_vf"]]) / 3 * self.R
        rel_r = o[:, I["dr"]] * 10 + (o[:, I["op_vr"]] - o[:, I["my_vr"]]) / 3 * self.R
        dist = np.hypot(rel_f, rel_r)
        ang = np.arctan2(rel_r, rel_f)
        dy = o[:, I["dy"]] * 2

        # the delayed view is relative to where I looked R ticks ago: add my mouse moves since then
        k = np.arange(L)[:, None]
        mask = k < self.R[None, :]
        moved = (self.turns[(self.ptr - k) % L, np.arange(n)[None, :]] * mask).sum(0)
        resid = ang + moved                  # estimated current angle to the opponent
        # mouse: drifting aim point + smooth, speed-limited turning
        self.offset += -OFFSET_DECAY * self.offset + r.normal(0, self.offset_noise, n)
        need = -resid + self.offset
        cmd = np.clip(self.aim_gain * need, -self.max_turn, self.max_turn)
        self.rate = SMOOTH * self.rate + (1 - SMOOTH) * cmd
        yaw = np.clip(self.rate + r.normal(0, self.tremor, n), -self.max_turn, self.max_turn)

        # clicks
        self.since_click += 1
        charge = np.minimum((self.since_click + 0.5) / SWORD_COOLDOWN, 1.0)
        reach = np.hypot(np.maximum(dist - HALF_WIDTH, 0),
                         np.maximum(np.maximum(dy - EYE, EYE - (dy + HEIGHT)), 0))
        strike = h[:, 4]
        falling = (o[:, I["my_ground"]] < 0.5) & (o[:, I["my_vy"]] < 0)
        aimed = np.abs(resid + yaw) <= np.arctan2(HALF_WIDTH + 0.1, np.maximum(dist, 0.5)) + np.deg2rad(1.5)
        want = (strike > 0) & ((strike != 4) | falling) & (reach <= STRIKE_REACH[strike]) & aimed
        ready = want & (charge >= 0.95)
        start = ready & (self.wait < 0)
        self.wait[start] = r.integers(0, self.extra_wait, start.sum())
        click = ready & (self.wait == 0)
        self.wait = np.where(ready & (self.wait > 0), self.wait - 1, self.wait)
        early = want & (charge >= 0.8) & (charge < 0.95) & (r.random(n) < self.p_early)
        whiff = (dist < 4.5) & (charge >= 0.9) & (r.random(n) < self.p_whiff)
        click = click | early | whiff
        self.wait[click | ~ready] = -1
        self.since_click[click] = 0

        self.turns[self.ptr] = yaw
        out = np.zeros((n, 7), np.float64)
        # keys: a pressed/released key stays so for at least MIN_HOLD ticks (no 1-tick taps)
        self.key_t += 1; self.any_t += 1
        change = (h[:, :4] != self.keys) & (self.key_t >= MIN_HOLD) & (self.any_t >= MIN_GAP)[:, None]
        # one finger at a time: only the first wanted change this tick (fwd > strafe > jump > sprint)
        change &= np.cumsum(change, 1) == 1
        self.any_t[change.any(1)] = 0
        self.keys = np.where(change, h[:, :4], self.keys)
        self.key_t[change] = 0
        out[:, :4] = self.keys
        out[:, 4] = click
        out[:, 5] = 4          # neutral discrete yaw; column 6 overrides it
        out[:, 6] = yaw
        return out
