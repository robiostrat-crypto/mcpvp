"""Batched 1v1 Minecraft PvP simulator (1.9+ combat, diamond sword + full diamond armor, no enchants).

All N arenas are stepped at once with numpy. Index [:, 0] / [:, 1] = player 0 / 1.
Units follow vanilla: blocks, ticks (20/s), velocities in blocks/tick.
Yaw convention matches Mineflayer: facing vector = (-sin(yaw), -cos(yaw)) in (x, z).

Sim-to-real features:
  * observations only contain what a real client can see (opponent cooldown is
    inferred from their last swing animation, hurt from the hurt animation,
    opponent HP is hidden in half of the episodes)
  * per-arena latency: opponent state is seen 0-4 ticks late (ping + interpolation),
    plus position/velocity noise; hits are judged on the attacker's lagged view
  * per-arena physics randomization (knockback strength, reach)
  * terrain: random 1-2 block high obstacles, walls around the arena
  * frame stacking (last FRAMES observations) so the policy has short-term memory
"""
import os
import numpy as np

# --- vanilla-ish constants ---
GROUND_FRICTION = 0.546          # 0.6 * 0.91
AIR_FRICTION = 0.91
GROUND_ACCEL = 0.1
AIR_ACCEL = 0.02
SPRINT_MULT = 1.3
JUMP_VEL = 0.42
GRAVITY = 0.08
DRAG_Y = 0.98
STEP_HEIGHT = 0.6
EYE = 1.62
HEIGHT = 1.8
HALF_WIDTH = 0.3
SWORD_DMG = 7.0
SWORD_COOLDOWN = 12.5            # ticks for full charge (attack speed 1.6)
HURT_TICKS = 10
KB_BASE = 0.4
KB_SPRINT = 0.5
ARENA = 12                       # interior is [-ARENA, ARENA) in x and z
WALL_H = 4
MAX_HP = 20.0
# full diamond armor, no enchantments (both players)
ARMOR = 20.0
TOUGHNESS = 8.0
REGEN_FAST_TICKS = 10           # saturation > 0, full food: +1 HP every 10 ticks
REGEN_SLOW_TICKS = 80           # saturation == 0, food >= 18: +1 HP every 80 ticks
SAT_PER_HP = 1.5                # 6 exhaustion per healed HP
MAX_SAT = 20.0
SERVER_REACH_SLACK = 1.0      # server-side reach tolerance beyond the client's 3 blocks

# --- sim-to-real randomization ---
# Ping per player per episode, uniform PING_MIN..PING_MAX ms. Effects (like the real game):
#  * you see the opponent (ping_me + ping_op)/2 + INTERP_TICKS late (+ small jitter)
#  * your click reaches the server ping_me/2 later; the server then checks distance on its state
#  * knockback reaches your client ping_me/2 after the server applied the hit
PING_MIN, PING_MAX = 30.0, 200.0      # PING_MAX also normalizes the my_ping feature: keep it fixed
# sampled range (env SIM_PING="lo,hi"), e.g. "0,120" for LAN/localhost sparring
PING_LO, PING_HI = (float(x) for x in os.environ.get("SIM_PING", f"{PING_MIN},{PING_MAX}").split(","))
INTERP_TICKS = 1.0
JUMP_COST = float(os.environ.get("JUMP_COST", "0"))  # reward per jump of the agent (player 0)
# Own looking/movement is client-side in Minecraft (instant on your own screen), and the client
# judges aim on its own (lagged) view of the opponent, so latency is modelled as observation lag
# only. Delaying own actions makes delayed-actuation aim oscillate, which real clients don't do.
MAX_ACT_DELAY = 0
POS_NOISE = 0.03
VEL_NOISE = 0.015
HIST = 8
FRAMES = 4

# action space: MultiDiscrete
YAW_DELTAS = np.deg2rad(np.array([-40, -15, -5, -1.5, 0, 1.5, 5, 15, 40], dtype=np.float32))
ACTION_NVEC = [3, 3, 2, 2, 2, len(YAW_DELTAS)]  # fwd, strafe, jump, sprint, attack, yaw
NOOP = np.array([1, 1, 0, 0, 0, 4])

# single-frame observation layout (shared with the Mineflayer bridge)
TERRAIN_OFFS = np.array([(f, r) for f in (-2, -1, 0, 1, 2) for r in (-2, -1, 0, 1, 2)], np.float32)
FEATURES = [
    "df", "dr", "dy", "dist", "sin_ang", "cos_ang",
    "my_vf", "my_vr", "my_vy", "op_vf", "op_vr", "op_vy",
    "my_hp", "op_hp", "op_hp_known",
    "my_cd", "op_cd",
    "my_ground", "op_ground", "my_sprint", "op_sprint",
    "my_hurt", "op_hurt", "op_look_sin", "op_look_cos", "my_sat", "my_ping",
] + [f"terrain{i}" for i in range(len(TERRAIN_OFFS))]
I = {k: i for i, k in enumerate(FEATURES)}
FRAME_DIM = len(FEATURES)
OBS_DIM = FRAME_DIM * FRAMES


def armor_reduce(dmg, armor=ARMOR, toughness=TOUGHNESS):
    """Vanilla 1.9+ armor formula."""
    eff_armor = np.clip(armor - 4 * dmg / (toughness + 8), armor / 5, 20)
    return dmg * (1 - eff_armor / 25)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def latest(obs):
    """Most recent frame of a stacked observation."""
    return obs[..., -FRAME_DIM:]


def build_frame(my_pos, my_vel, my_yaw, my_hp, my_cd, my_ground, my_sprint, my_hurt,
                op_pos, op_vel, op_yaw, op_hp, op_hp_known, op_cd, op_ground, op_sprint, op_hurt,
                terrain_rel, my_sat=None, my_ping=None):
    """Single observation frame from what a client sees. All args are arrays with leading dim n.
    cd = attack charge in [0,1]; hurt = remaining hurt animation in [0,1];
    terrain_rel = (n, 25) ground height minus my feet y at TERRAIN_OFFS (forward, right);
    my_sat = own food saturation (client knows it)."""
    if my_sat is None:
        my_sat = np.zeros(len(my_pos), np.float32)
    if my_ping is None:
        my_ping = np.full(len(my_pos), 50.0, np.float32)
    d = op_pos - my_pos
    s, c = np.sin(my_yaw), np.cos(my_yaw)

    def local(v):
        return -s * v[:, 0] - c * v[:, 2], c * v[:, 0] - s * v[:, 2]

    df, dr = local(d)
    dist = np.sqrt(d[:, 0] ** 2 + d[:, 2] ** 2)
    ang = np.arctan2(dr, df)
    mvf, mvr = local(my_vel)
    ovf, ovr = local(op_vel)
    op_rel = wrap(op_yaw - np.arctan2(d[:, 0], d[:, 2]))
    cols = [
        df / 10, dr / 10, d[:, 1] / 2, dist / 10, np.sin(ang), np.cos(ang),
        mvf * 3, mvr * 3, my_vel[:, 1] * 2, ovf * 3, ovr * 3, op_vel[:, 1] * 2,
        my_hp / MAX_HP, op_hp * op_hp_known / MAX_HP, op_hp_known,
        my_cd, op_cd, my_ground, op_ground, my_sprint, op_sprint,
        my_hurt, op_hurt, np.sin(op_rel), np.cos(op_rel), my_sat / MAX_SAT, my_ping / PING_MAX,
    ]
    out = np.concatenate([np.stack(cols, 1), np.clip(terrain_rel, -2, 2) / 2], 1)
    return out.astype(np.float32)


def make_terrain_bank(k, rng):
    """k random heightmaps of shape (2*ARENA+2)^2, including the wall border."""
    G = 2 * ARENA + 2
    bank = np.zeros((k, G, G), np.float32)
    for m in range(k):
        h = bank[m]
        if rng.random() > 0.25:  # 25% flat arenas
            for _ in range(rng.integers(3, 12)):
                x, z = rng.integers(1, G - 1, 2)
                w, l = rng.integers(1, 5, 2)
                h[x:x + w, z:z + l] = 2 if rng.random() < 0.15 else 1
        h[0, :] = h[-1, :] = h[:, 0] = h[:, -1] = WALL_H
    return bank


class PvPEnv:
    def __init__(self, n, max_ticks=1200, seed=0, randomize=True, terrain=True):
        self.n = n
        self.max_ticks = max_ticks
        self.randomize = randomize
        self.rng = np.random.default_rng(seed)
        self.bank = make_terrain_bank(256 if terrain else 1, self.rng)
        if not terrain:
            self.bank[:, 1:-1, 1:-1] = 0
        G = self.bank.shape[1]
        self.H = np.zeros((n, G, G), np.float32)
        self.ar = np.arange(n)
        shp = (n, 2)
        self.pos = np.zeros((n, 2, 3), np.float32)
        self.vel = np.zeros((n, 2, 3), np.float32)
        self.yaw = np.zeros(shp, np.float32)
        self.hp = np.zeros(shp, np.float32)
        self.ground = np.ones(shp, bool)
        self.sprint = np.zeros(shp, bool)
        self.fell = np.zeros(shp, bool)          # vanilla fallDistance > 0: moved down since leaving the ground
        self.sprint_lock = np.zeros(shp, bool)   # after a sprint hit, sprint must be re-pressed (w-tap)
        self.sat = np.zeros(shp, np.float32)
        self.regen_t = np.zeros(shp, np.int32)
        self.since_atk = np.zeros(shp, np.float32)   # since the swing reached the server
        self.since_cmd = np.zeros(shp, np.float32)   # since the client clicked (own cooldown display)
        self.hurt = np.zeros(shp, np.int32)
        self.last_dmg = np.zeros(shp, np.float32)
        self.t = np.zeros(n, np.int32)
        # randomization
        self.obs_lag = np.zeros(shp, np.int64)
        self.ping = np.full(shp, 50.0, np.float32)
        self.lag_base = np.zeros(shp, np.float32)
        self.up = np.zeros(shp, np.int64)       # client -> server delay (ticks)
        self.down = np.zeros(shp, np.int64)     # server -> client delay (ticks)
        self.tick = 0
        self.aq_valid = np.zeros((HIST, n, 2), bool)      # pending attacks per attacker
        self.aq_charge = np.zeros((HIST, n, 2), np.float32)
        self.aq_crit = np.zeros((HIST, n, 2), bool)
        self.aq_sprint = np.zeros((HIST, n, 2), bool)
        self.kbq_flag = np.zeros((HIST, n, 2), bool)      # pending knockback per victim
        self.kbq = np.zeros((HIST, n, 2, 3), np.float32)  # velocity (x, y, z) the packet sets
        self.act_delay = np.zeros(shp, np.int64)
        self.hp_known = np.ones(n, np.float32)
        self.kb_mult = np.ones(n, np.float32)
        self.reach = np.full(n, 3.0, np.float32)
        # history buffers (opponent state as seen with lag; delayed actions)
        self.ptr = 0
        self.h_pos = np.zeros((HIST, n, 2, 3), np.float32)
        self.h_vel = np.zeros((HIST, n, 2, 3), np.float32)
        self.h_yaw = np.zeros((HIST, n, 2), np.float32)
        self.h_misc = np.zeros((HIST, n, 2, 5), np.float32)  # hp, cd, ground, sprint, hurt
        self.a_buf = np.tile(NOOP, (HIST, n, 2, 1))
        self.stack = np.zeros((n, 2, FRAMES, FRAME_DIM), np.float32)
        self.hit_log = {}
        self.reset_idx(self.ar)

    # ------------------------------------------------------------------ helpers
    def height_at(self, x, z, env_idx=None):
        """Ground height at world (x, z); x,z arrays broadcastable with env index."""
        G = self.H.shape[1]
        i = np.clip(np.floor(x + ARENA + 1).astype(np.int64), 0, G - 1)
        j = np.clip(np.floor(z + ARENA + 1).astype(np.int64), 0, G - 1)
        e = self.ar if env_idx is None else env_idx
        if x.ndim == 2:
            e = e[:, None]
        return self.H[e, i, j]

    def charge(self, p=None):
        sa = self.since_atk if p is None else self.since_atk[:, p]
        return np.minimum((sa + 0.5) / SWORD_COOLDOWN, 1.0)

    def _record(self, idx=None):
        """Push current true state into the history ring (all slots for fresh envs)."""
        misc = np.stack([self.hp, self.charge(), self.ground, self.sprint, self.hurt / HURT_TICKS], -1)
        if idx is None:
            self.ptr = (self.ptr + 1) % HIST
            self.h_pos[self.ptr], self.h_vel[self.ptr] = self.pos, self.vel
            self.h_yaw[self.ptr], self.h_misc[self.ptr] = self.yaw, misc
        else:
            self.h_pos[:, idx], self.h_vel[:, idx] = self.pos[idx], self.vel[idx]
            self.h_yaw[:, idx], self.h_misc[:, idx] = self.yaw[idx], misc[idx]

    def _frame(self, me):
        op = 1 - me
        slot = (self.ptr - self.obs_lag[:, me]) % HIST
        o_pos = self.h_pos[slot, self.ar, op].copy()
        o_vel = self.h_vel[slot, self.ar, op].copy()
        o_yaw = self.h_yaw[slot, self.ar, op]
        o_misc = self.h_misc[slot, self.ar, op]
        if self.randomize:
            o_pos += self.rng.normal(0, POS_NOISE, o_pos.shape).astype(np.float32)
            o_vel += self.rng.normal(0, VEL_NOISE, o_vel.shape).astype(np.float32)
        my = self.pos[:, me]
        s, c = np.sin(self.yaw[:, me]), np.cos(self.yaw[:, me])
        f, r = TERRAIN_OFFS[:, 0], TERRAIN_OFFS[:, 1]
        tx = my[:, 0:1] + (-s[:, None] * f + c[:, None] * r)
        tz = my[:, 2:3] + (-c[:, None] * f - s[:, None] * r)
        terr = self.height_at(tx, tz) - my[:, 1:2]
        return build_frame(
            my, self.vel[:, me], self.yaw[:, me], self.hp[:, me],
            np.minimum((self.since_cmd[:, me] + 0.5) / SWORD_COOLDOWN, 1.0),
            self.ground[:, me], self.sprint[:, me], self.hurt[:, me] / HURT_TICKS,
            o_pos, o_vel, o_yaw, o_misc[:, 0], self.hp_known, o_misc[:, 1], o_misc[:, 2],
            o_misc[:, 3], o_misc[:, 4], terr, self.sat[:, me], self.ping[:, me])

    def _push_frames(self, fresh=None):
        for me in (0, 1):
            fr = self._frame(me)
            self.stack[:, me, :-1] = self.stack[:, me, 1:]
            self.stack[:, me, -1] = fr
            if fresh is not None and len(fresh):
                self.stack[fresh, me] = fr[fresh, None]

    def obs(self, me):
        return self.stack[:, me].reshape(self.n, OBS_DIM)

    # ------------------------------------------------------------------ reset
    def reset_idx(self, idx):
        k = len(idx)
        if k == 0:
            return
        r = self.rng
        self.H[idx] = self.bank[r.integers(len(self.bank), size=k)]
        center = r.uniform(-5, 5, (k, 2))
        ang = r.uniform(-np.pi, np.pi, k)
        sep = r.uniform(4, 10, k) / 2
        off = np.stack([np.cos(ang), np.sin(ang)], 1) * sep[:, None]
        for p, xy in ((0, center + off), (1, center - off)):
            y = self.height_at(xy[:, 0], xy[:, 1], idx)
            self.pos[idx, p] = np.stack([xy[:, 0], y, xy[:, 1]], 1)
        self.vel[idx] = 0
        self.yaw[idx] = r.uniform(-np.pi, np.pi, (k, 2))
        self.hp[idx] = MAX_HP
        self.ground[idx] = True
        self.sprint[idx] = False
        self.sprint_lock[idx] = False
        self.fell[idx] = False
        self.sat[idx] = r.uniform(0, 10, (k, 2)) if self.randomize else 5.0
        self.regen_t[idx] = 0
        self.since_atk[idx] = SWORD_COOLDOWN
        self.since_cmd[idx] = SWORD_COOLDOWN
        self.hurt[idx] = 0
        self.last_dmg[idx] = 0
        self.t[idx] = 0
        if self.randomize:
            self.ping[idx] = r.uniform(PING_LO, PING_HI, (k, 2))
            self.act_delay[idx] = r.integers(0, MAX_ACT_DELAY + 1, (k, 2))
            self.hp_known[idx] = r.random(k) < 0.5
            self.kb_mult[idx] = r.uniform(0.85, 1.15, k)
            self.reach[idx] = r.uniform(2.85, 3.0, k)
        self.a_buf[:, idx] = NOOP
        pg = self.ping[idx]
        self.lag_base[idx] = pg.sum(1, keepdims=True) / 2 / 50 + INTERP_TICKS
        self.obs_lag[idx] = np.clip(np.round(self.lag_base[idx]), 0, HIST - 2)
        self.up[idx] = np.round(pg / 2 / 50)
        self.down[idx] = np.round(pg / 2 / 50)
        self.aq_valid[:, idx] = False
        self.kbq_flag[:, idx] = False
        self._record(idx)
        if not hasattr(self, "_init_done"):
            self._init_done = True
            self._push_frames(fresh=self.ar)

    # ------------------------------------------------------------------ step
    def step(self, a0, a1):
        """a0, a1: int arrays (n, 6), or float (n, 7) where column 6 is a continuous yaw delta
        in radians overriding the discrete yaw (NaN = use the discrete one; see human.py).
        Returns obs0, obs1, rew0, done, info."""
        yaw_ov = np.full((self.n, 2), np.nan)
        for p, a in enumerate((a0, a1)):
            if a.shape[1] > 6:
                yaw_ov[:, p] = a[:, 6]
        a0, a1 = a0[:, :6].astype(np.int64), a1[:, :6].astype(np.int64)
        aptr = (self.ptr + 1) % HIST
        self.a_buf[aptr] = np.stack([a0, a1], 1)
        # the client tracks its own cooldown from the moment it clicks, not when the server gets it
        self.since_cmd = np.where(self.a_buf[aptr, :, :, 4] == 1, 0, self.since_cmd)
        acts = self.a_buf[(aptr - self.act_delay) % HIST, self.ar[:, None], [0, 1]]  # (n, 2, 6)

        fwd = acts[..., 0] - 1
        strafe = acts[..., 1] - 1
        jump = acts[..., 2] == 1
        self._jumped0 = jump[:, 0] & self.ground[:, 0]   # agent starts a jump this tick (for JUMP_COST)
        want_sprint = acts[..., 3] == 1
        attack = acts[..., 4] == 1
        self.yaw = wrap(self.yaw + np.where(np.isnan(yaw_ov), YAW_DELTAS[acts[..., 5]], yaw_ov))
        # releasing sprint or W for a tick clears the lock set by a sprint hit (= w-tap / sprint reset)
        self.sprint_lock &= want_sprint & (fwd > 0)
        self.sprint = want_sprint & (fwd > 0) & ~self.sprint_lock

        hp_before = self.hp.copy()
        self.hit_log = {}
        self.tick += 1
        if self.randomize:  # per-tick jitter of how late the opponent is seen
            jit = self.rng.uniform(-0.7, 0.7, self.lag_base.shape)
            self.obs_lag = np.clip(np.round(self.lag_base + jit), 0, HIST - 2).astype(np.int64)
        for a, b in ((0, 1), (1, 0)):
            self._click(a, b, attack[:, a])
        first = self.rng.random() < 0.5  # random resolution order for simultaneous hits
        for a, b in ((0, 1), (1, 0)) if first else ((1, 0), (0, 1)):
            self._server_hit(a, b)
        self._apply_knockback()

        # vanilla LivingEntity.tickMovement/travel order: tiny velocities are zeroed, jump() runs, then travel()
        # picks acceleration AND friction from onGround at the START of the tick (so the jump tick and the tick a
        # grounded player takes knockback use ground friction 0.546, the landing tick uses air friction 0.91)
        self.vel[..., [0, 2]] = np.where(np.abs(self.vel[..., [0, 2]]) < 0.003, 0, self.vel[..., [0, 2]])
        g0 = self.ground.copy()
        # movement input in world frame: the client scales WASD by 0.98, THEN normalizes to length <= 1, so one key
        # gives 0.98 but a diagonal gives exactly 1 (0.7071 per axis). Checked against games.jsonl: diagonal
        # acceleration is 0.1/sqrt(2) per axis on the ground (0.026/sqrt(2) sprinting in the air), not 0.098/sqrt(2).
        s, c = np.sin(self.yaw), np.cos(self.yaw)
        ix = fwd * -s + strafe * c
        iz = fwd * -c + strafe * -s
        norm = np.maximum(0.98 * np.sqrt(ix ** 2 + iz ** 2), 1.0) / 0.98
        accel = np.where(g0, GROUND_ACCEL, AIR_ACCEL) * np.where(self.sprint, SPRINT_MULT, 1.0)
        self.vel[..., 0] += ix / norm * accel
        self.vel[..., 2] += iz / norm * accel

        j = jump & self.ground
        self.vel[..., 1] = np.where(j, JUMP_VEL, self.vel[..., 1])
        boost = j & self.sprint
        self.vel[..., 0] += np.where(boost, -s * 0.2, 0)
        self.vel[..., 2] += np.where(boost, -c * 0.2, 0)

        # horizontal movement with terrain collision (point collider, step height 0.6)
        for ax in (0, 2):
            new = self.pos.copy()
            new[..., ax] += self.vel[..., ax]
            h = self.height_at(new[..., 0], new[..., 2])
            blocked = h > self.pos[..., 1] + STEP_HEIGHT
            self.pos[..., ax] = np.where(blocked, self.pos[..., ax], new[..., ax])
            self.vel[..., ax] = np.where(blocked, 0, self.vel[..., ax])
        floor = self.height_at(self.pos[..., 0], self.pos[..., 2])
        # stepping up small ledges while grounded
        step_up = self.ground & (floor > self.pos[..., 1]) & (floor <= self.pos[..., 1] + STEP_HEIGHT)
        self.pos[..., 1] = np.where(step_up, floor, self.pos[..., 1])
        y0 = self.pos[..., 1].copy()
        self.pos[..., 1] += self.vel[..., 1]
        landed = self.pos[..., 1] <= floor
        self.pos[..., 1] = np.maximum(self.pos[..., 1], floor)
        self.ground = landed
        self.fell = ~landed & (self.fell | (self.pos[..., 1] < y0))
        fr = np.where(g0, GROUND_FRICTION, AIR_FRICTION)
        self.vel[..., 0] *= fr
        self.vel[..., 2] *= fr
        self.vel[..., 1] = np.where(landed, 0, (self.vel[..., 1] - GRAVITY) * DRAG_Y)

        # player-player separation
        d = self.pos[:, 1] - self.pos[:, 0]
        dh = np.sqrt(d[:, 0] ** 2 + d[:, 2] ** 2) + 1e-6
        overlap = np.maximum(0.6 - dh, 0) * (np.abs(d[:, 1]) < HEIGHT)
        push = (overlap / 2 / dh)[:, None]
        self.pos[:, 0, [0, 2]] -= d[:, [0, 2]] * push
        self.pos[:, 1, [0, 2]] += d[:, [0, 2]] * push

        self.since_atk += 1
        self.since_cmd += 1
        self.hurt = np.maximum(self.hurt - 1, 0)
        # natural regeneration (food assumed full): fast while saturation lasts, then slow
        self.regen_t += 1
        fast = self.sat > 0
        due = (self.hp < MAX_HP) & (self.hp > 0) & np.where(fast, self.regen_t >= REGEN_FAST_TICKS,
                                                             self.regen_t >= REGEN_SLOW_TICKS)
        self.hp = np.where(due, np.minimum(self.hp + 1, MAX_HP), self.hp)
        self.sat = np.where(due & fast, np.maximum(self.sat - SAT_PER_HP, 0), self.sat)
        self.regen_t = np.where(due | (self.hp >= MAX_HP), 0, self.regen_t)
        self.t += 1

        dmg = hp_before - self.hp
        dead = self.hp <= 0
        done = dead.any(1) | (self.t >= self.max_ticks)
        win0 = dead[:, 1] & ~dead[:, 0]
        win1 = dead[:, 0] & ~dead[:, 1]
        rew0 = (dmg[:, 1] - dmg[:, 0]) / MAX_HP + win0.astype(np.float32) - win1
        # real players combo a target that is always in the air; the sim's bots can't, so jumping is priced in
        rew0 = rew0 - JUMP_COST * self._jumped0
        info = {"win0": win0, "win1": win1, "dmg": dmg, "done": done}

        self._record()
        idx = np.nonzero(done)[0]
        self.reset_idx(idx)
        self._push_frames(fresh=idx)
        return self.obs(0), self.obs(1), rew0.astype(np.float32), done, info

    def _click(self, a, b, pressed):
        """Client side of player a's swing: aim and reach are judged on what a SEES (the
        lagged opponent). A valid click is queued and reaches the server ping/2 later."""
        self.hit_log[a] = dict(swing=pressed, hit=np.zeros(self.n, bool), crit=np.zeros(self.n, bool),
                               charge=np.zeros(self.n, np.float32), sprint=np.zeros(self.n, bool))
        if not pressed.any():
            return
        charge = self.charge(a)
        self.since_atk[:, a] = np.where(pressed, 0, self.since_atk[:, a])
        pa = self.pos[:, a]
        seen = self.h_pos[(self.ptr - self.obs_lag[:, a]) % HIST, self.ar, b]
        eye = pa + np.array([0, EYE, 0], np.float32)
        half = np.array([HALF_WIDTH, 0, HALF_WIDTH], np.float32)
        top = np.array([HALF_WIDTH, HEIGHT, HALF_WIDTH], np.float32)
        seen_dist = np.linalg.norm(np.clip(eye, seen - half, seen + top) - eye, axis=1)
        ds = seen - pa
        dsh = np.sqrt(ds[:, 0] ** 2 + ds[:, 2] ** 2) + 1e-6
        target_yaw = np.arctan2(-ds[:, 0], -ds[:, 2])
        aim_ok = np.abs(wrap(target_yaw - self.yaw[:, a])) <= np.arctan2(HALF_WIDTH + 0.05, dsh)
        valid = pressed & aim_ok & (seen_dist <= self.reach)
        slot = (self.tick + self.up[:, a]) % HIST
        e = self.ar[valid]
        self.aq_valid[slot[valid], e, a] = True
        self.aq_charge[slot[valid], e, a] = charge[valid]
        # vanilla: cooldown > 0.9, fallDistance > 0, not on ground, not sprinting. fallDistance > 0 means the player
        # has moved DOWN at least once since leaving the ground: on the apex tick vy < 0 but nothing has fallen yet.
        # games.jsonl: all 85 crits of the bot matched this; vy < 0 alone would have given 28 false crits.
        crit = (charge > 0.9) & ~self.ground[:, a] & self.fell[:, a] & ~self.sprint[:, a]
        self.aq_crit[slot[valid], e, a] = crit[valid]
        self.aq_sprint[slot[valid], e, a] = (self.sprint[:, a] & (charge > 0.9))[valid]

    def _server_hit(self, a, b):
        """Server side: attacks from a arriving this tick. The server only checks distance
        (leniently) on its own, current positions; knockback is sent to b's client."""
        slot = self.tick % HIST
        due = self.aq_valid[slot, :, a].copy()
        self.aq_valid[slot, :, a] = False
        if not due.any():
            return
        charge = self.aq_charge[slot, :, a]
        crit = self.aq_crit[slot, :, a] & due
        pa, pb = self.pos[:, a], self.pos[:, b]
        eye = pa + np.array([0, EYE, 0], np.float32)
        half = np.array([HALF_WIDTH, 0, HALF_WIDTH], np.float32)
        top = np.array([HALF_WIDTH, HEIGHT, HALF_WIDTH], np.float32)
        true_dist = np.linalg.norm(np.clip(eye, pb - half, pb + top) - eye, axis=1)
        hit = due & (true_dist <= self.reach + SERVER_REACH_SLACK)
        sprint_kb = hit & self.aq_sprint[slot, :, a]
        log = self.hit_log[a]
        log["hit"] |= hit; log["crit"] |= hit & crit
        log["charge"] = np.where(hit, charge, log["charge"])
        if not hit.any():
            return

        dmg = SWORD_DMG * (0.2 + 0.8 * charge ** 2) * np.where(crit, 1.5, 1.0)
        invul = self.hurt[:, b] > 0
        eff = np.where(invul, np.maximum(dmg - self.last_dmg[:, b], 0), dmg)
        fresh = hit & ~invul
        landed = hit & (eff > 0)
        # i-frames compare raw damage; armor is applied to what gets through
        self.hp[:, b] = np.where(landed, self.hp[:, b] - armor_reduce(eff), self.hp[:, b])
        self.last_dmg[:, b] = np.where(fresh, dmg, np.where(landed, np.maximum(dmg, self.last_dmg[:, b]),
                                                              self.last_dmg[:, b]))
        self.hurt[:, b] = np.where(fresh, HURT_TICKS, self.hurt[:, b])

        d = pb - pa
        dh = np.sqrt(d[:, 0] ** 2 + d[:, 2] ** 2) + 1e-6
        k = self.kb_mult
        sprint_kb &= fresh
        log["sprint"] |= sprint_kb
        sa, ca = np.sin(self.yaw[:, a]), np.cos(self.yaw[:, a])
        # Vanilla 1.21 LivingEntity.takeKnockback(s, dir): v = (v.x/2, onGround ? min(0.4, v.y/2 + s) : v.y, v.z/2)
        # + s * dir. damage() calls it with s=0.4 away from the attacker, then PlayerEntity.attack calls it again
        # with s=0.5 along the attacker's facing for a sprint hit (cooldown > 0.9).
        # v and onGround are the SERVER's view of b. Vertical: the last movement b's client sent (position delta
        # of the tick that reached the server); checked against games.jsonl to ~0.003.
        # Horizontal: 0. The server never copies a player's walking into its velocity, and the previous knockback
        # has decayed by the next fresh hit (>= 10 ticks). Checked on a vanilla 1.21.11 server (realserver/,
        # 2026-12-09): ~300 hits, walking/sprinting/strafing victims all got exactly 0.4 (0.7 sprint) away.
        srv = (self.ptr - self.up[:, b]) % HIST
        v = self.h_pos[srv, self.ar, b] - self.h_pos[(srv - 1) % HIST, self.ar, b]
        v[:, 0] = 0.0
        v[:, 2] = 0.0
        g = self.h_misc[srv, self.ar, b, 2] > 0.5

        def take_kb(v, s, dx, dz):
            vy = np.where(g, np.minimum(0.4, v[:, 1] / 2 + s), v[:, 1])
            return np.stack([v[:, 0] / 2 + s * dx, vy, v[:, 2] / 2 + s * dz], 1)

        v = take_kb(v, KB_BASE * k, d[:, 0] / dh, d[:, 2] / dh)
        v = np.where(sprint_kb[:, None], take_kb(v, KB_SPRINT * k, -sa, -ca), v)
        kslot = (self.tick + self.down[:, b]) % HIST
        e = self.ar[fresh]
        self.kbq_flag[kslot[fresh], e, b] = True
        self.kbq[kslot[fresh], e, b] = v[fresh]
        self.vel[:, a, 0] *= np.where(sprint_kb, 0.6, 1.0)
        self.vel[:, a, 2] *= np.where(sprint_kb, 0.6, 1.0)
        self.sprint[:, a] &= ~sprint_kb
        self.sprint_lock[:, a] |= sprint_kb

    def _apply_knockback(self):
        """Knockback velocity packets arriving at each client this tick: the client's velocity is replaced."""
        slot = self.tick % HIST
        f = self.kbq_flag[slot]
        if not f.any():
            return
        self.vel[...] = np.where(f[..., None], self.kbq[slot], self.vel)
        self.kbq_flag[slot] = False
