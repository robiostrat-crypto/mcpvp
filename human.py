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


class Humanizer:
    def __init__(self, n, seed=None):
        self.n = n
        self.rng = np.random.default_rng(seed)
        self.buf = None
        self.ptr = 0
        self.R = self.rng.integers(REACT[0], REACT[1] + 1, n)
        self.rate = np.zeros(n)
        self.offset = np.zeros(n)
        self.wait = np.full(n, -1)
        self.since_click = np.full(n, 99.0)
        self.turns = np.zeros((L, n))   # own recent yaw deltas (the brain knows its own mouse moves)
        self.last_h = None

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
            self.R[fresh] = self.rng.integers(REACT[0], REACT[1] + 1, fresh.sum())
            self.rate[fresh] = 0; self.offset[fresh] = 0
            self.wait[fresh] = -1; self.since_click[fresh] = 99
            self.turns[:, fresh] = 0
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
        self.offset += -OFFSET_DECAY * self.offset + r.normal(0, OFFSET_NOISE, n)
        need = -resid + self.offset
        cmd = np.clip(AIM_GAIN * need, -MAX_TURN, MAX_TURN)
        self.rate = SMOOTH * self.rate + (1 - SMOOTH) * cmd
        yaw = np.clip(self.rate + r.normal(0, TREMOR, n), -MAX_TURN, MAX_TURN)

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
        self.wait[start] = r.integers(0, EXTRA_WAIT, start.sum())
        click = ready & (self.wait == 0)
        self.wait = np.where(ready & (self.wait > 0), self.wait - 1, self.wait)
        early = want & (charge >= 0.8) & (charge < 0.95) & (r.random(n) < P_EARLY)
        whiff = (dist < 4.5) & (charge >= 0.9) & (r.random(n) < P_WHIFF)
        click = click | early | whiff
        self.wait[click | ~ready] = -1
        self.since_click[click] = 0

        self.turns[self.ptr] = yaw
        out = np.zeros((n, 7), np.float64)
        out[:, :4] = h[:, :4]
        out[:, 4] = click
        out[:, 5] = 4          # neutral discrete yaw; column 6 overrides it
        out[:, 6] = yaw
        return out
