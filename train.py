"""PPO self-play training with an Elo-rated league.

Opponents per arena (re-drawn each episode):
  - scripted bots: 5 styles x 2 skill levels (fixed anchors in the league)
  - frozen snapshots of the agent, picked by prioritized fictitious self-play
    (snapshots the agent tends to lose to are picked more often)
Usage:
  python train.py --steps 40e6                 # hybrid (default)
  python train.py --mode raw --steps 40e6      # pure RL, policy also aims and clicks
"""
import argparse, copy, json, os, time
import numpy as np
import torch
import torch.nn as nn
from env import PvPEnv, OBS_DIM, ACTION_NVEC, I as OBS_I, latest
from bots import scripted, STYLES
import hybrid
from human import Humanizer

torch.set_num_threads(int(os.environ.get("TORCH_THREADS", os.cpu_count())))


def pick_device(name="auto"):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch, "xpu") and torch.xpu.is_available():  # Intel Arc (e.g. MSI Claw)
        return torch.device("xpu")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
MODES = {"raw": (ACTION_NVEC, None), "hybrid": (hybrid.HYB_NVEC, hybrid.to_raw)}
BOT_IDS = [f"{s}@{k}" for s in STYLES for k in (1.0, 0.4)]
ANCHOR = "aggro@1.0"
# human-like scripted opponents (Teacher techniques through the Humanizer), used for human policies
HB_VARIANTS = ["rush", "strafe", "stap", "wtap", "crit", "mix", "combo", "user"]
HB_IDS = [f"h_{v}" for v in HB_VARIANTS]
# stronger opponents for human policies: robotic scripted aimbots (perfect aim, instant clicks)
# and the frozen robotic RL model; human-like bots use the "raske" (hard) humanizer
ROBO_STYLES = ["aggro", "strafer", "jumper"]
# a ladder of aim skill (0.6 / 0.8 = aim noise ~11 / ~6 deg, 1.0 = perfect) so there is always
# an opponent the agent can just about beat
# robotic opponents are not human-like (instant reactions), so by default they are only used in
# evaluation as a yardstick; TRAIN_ROBO=1 adds the 60/80 % rungs to training again
ROBO = [(s, k) for s in ROBO_STYLES for k in (0.6, 0.8)] if os.environ.get("TRAIN_ROBO", "0") == "1" else []
ROBO_IDS = [f"r_{s}" if k == 1.0 else f"r_{s}{int(k * 100)}" for s, k in ROBO]
PRO_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model", "pvp_bot.pt")
# fair strong opponents: the strong robotic RL tactics, but played through a human-limited
# mouse/reaction model at top-player level ("pro": ~100-150 ms reaction, small aim error)
# (tested: through the humanizer this model only wins ~5% vs the agent, so it is not used as an opponent)
PRO_IDS = []
# perfect-aim opponents are kept for evaluation only; training uses human-limited opponents,
# the imprecise aimbot rungs (60/80 %) and above all self-play
TRAIN_ROBO = os.environ.get("TRAIN_ROBO100", "0") == "1"
HB_LEVEL = os.environ.get("HB_LEVEL", "raske")
USER_SHARE = float(os.environ.get("USER_SHARE", "0.3"))
# USER_NN=path: the user clone (h_user) moves like the real player (network trained on games.jsonl by
# user_clone.py); aim and clicks stay human-like scripted (the network alone aims too badly: it lost 100%)
USER_NN = os.environ.get("USER_NN", "")
USER_LEVEL = os.environ.get("USER_LEVEL", "tipp")  # tested: "kiire" made the clone weaker (83% bot wins vs 50% at tipp)
AGENT_LEVEL = os.environ.get("AGENT_LEVEL", "keskmine")  # humanizer level of the agent, its snapshots and the exploiter
# style matching (constrained RL): in combat range (< 4 blocks) push the agent's key-hold rates to the rates of
# real players. Each rate gets a Lagrange multiplier that grows while the rate is above target (and goes negative
# = bonus while below), so the rates converge to the targets without hand-tuned costs.
# STYLE_TARGETS="jump,back,strafe,swap,sprint" overrides the targets.
STYLE_MATCH = os.environ.get("STYLE_MATCH", "0") == "1"
# jump / back / strafe = share of combat ticks with the key held, swap = strafe direction changes per combat tick
# (0.05 = 1/s), sprint = share of landed hits that are sprint hits (w-tap / sprint reset)
STYLE_NAMES = ["jump", "back", "strafe", "swap", "sprint"]
STYLE_TGT = np.array([float(x) for x in os.environ.get("STYLE_TARGETS", "0.18,0.11,0.70,0.075,0.75").split(",")])
# human bands (same as humanlike.py): no pressure inside the band, the multiplier decays to 0 there.
# A single target made the rates oscillate around it (strafe 22% -> 73% -> 58% -> 89%).
# real-player strategy (good 1.9+ sword players): press forward after hits (back 10-30 %), w-tap most hits
# (sprint hits 50-85 %), switch strafe direction 1-2x per second, jump only for crits / jump resets
# 2026-12-04: tightened to the user's REAL games (realcompare.py, 29 rounds, the user won all of them): the user
# stays grounded and w-taps (sprint hits 72 %, crits 24 %, strafe 60 %, walking back 6 %); the bot jumped for crits
# (crits 47 %, airborne 80 %) and got comboed. Key-hold rates map to the measured ones via the bot's own real
# games (back key 30 % -> 13 % measured, strafe key 49 % -> 39 %), hence back <= 18 %, strafe >= 55 %.
STYLE_LO = np.array([0.08, 0.04, 0.55, 0.05, 0.60])
STYLE_HI = np.array([0.28, 0.18, 0.85, 0.11, 0.90])
STYLE_LR = 0.001
STYLE_MAX = np.array([0.01, 0.01, 0.01, 0.05, 0.03])  # swap / sprint are rare events: larger bonus per event


class Policy(nn.Module):
    def __init__(self, mode="hybrid", hidden=256, shared=True, human=False):
        super().__init__()
        self.mode, self.shared, self.human = mode, shared, human
        self._hz = None
        self.nvec, self.mapper = MODES[mode]
        self.body = nn.Sequential(nn.Linear(OBS_DIM, hidden), nn.Tanh(),
                                  nn.Linear(hidden, hidden), nn.Tanh())
        self.pi = nn.Linear(hidden, sum(self.nvec))
        if shared:  # value head on the same trunk: ~half the compute per PPO update
            self.v_head = nn.Linear(hidden, 1)
        else:
            self.v_net = nn.Sequential(nn.Linear(OBS_DIM, hidden), nn.Tanh(),
                                       nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def v(self, x):
        return self.v_head(self.body(x)) if self.shared else self.v_net(x)

    def act_value(self, x):
        h = self.body(x)
        ds = [torch.distributions.Categorical(logits=l) for l in self.pi(h).split(self.nvec, -1)]
        a = torch.stack([d.sample() for d in ds], -1)
        logp = sum(d.log_prob(a[..., i]) for i, d in enumerate(ds))
        v = self.v_head(h) if self.shared else self.v_net(x)
        return a, logp, v.squeeze(-1)
        nn.init.orthogonal_(self.pi.weight, 0.01)
        nn.init.zeros_(self.pi.bias)

    def dists(self, x):
        logits = self.pi(self.body(x)).split(self.nvec, -1)
        return [torch.distributions.Categorical(logits=l) for l in logits]

    def act(self, x, greedy=False):
        ds = self.dists(x)
        a = torch.stack([d.probs.argmax(-1) if greedy else d.sample() for d in ds], -1)
        return a, sum(d.log_prob(a[..., i]) for i, d in enumerate(ds))

    def evaluate(self, x, a):
        h = self.body(x)
        ds = [torch.distributions.Categorical(logits=l) for l in self.pi(h).split(self.nvec, -1)]
        logp = sum(d.log_prob(a[..., i]) for i, d in enumerate(ds))
        v = self.v_head(h) if self.shared else self.v_net(x)
        return logp, sum(d.entropy() for d in ds), v.squeeze(-1)

    def env_action(self, obs, greedy=False):
        """numpy obs -> numpy env actions. Hybrid: rule layer; human: stateful Humanizer
        (reaction delay, mouse model, click timing) -> float actions with continuous yaw.
        For a human policy always pass the full batch of arenas, in the same order each tick."""
        dev = self.pi.weight.device
        if self.human:
            if self._hz is None or self._hz.n != len(obs):
                self._hz = Humanizer(len(obs), level=getattr(self, "level", AGENT_LEVEL))
            obs = self._hz.observe(obs)
        with torch.inference_mode():
            a = self.act(torch.from_numpy(obs).to(dev), greedy)[0].cpu().numpy()
        if self.human:
            return self._hz.to_raw(obs, a)
        return self.mapper(obs, a) if self.mapper else a

    def save(self, path):
        torch.save({"mode": self.mode, "shared": self.shared, "human": self.human, "obs_dim": OBS_DIM,
                    "state": self.state_dict()}, path)

    @staticmethod
    def load(path):
        ck = torch.load(path, map_location="cpu")
        if ck.get("obs_dim") != OBS_DIM:
            raise ValueError(f"{path} was trained with a different observation layout")
        state = ck["state"]
        if any(k.startswith("v.") for k in state):  # older checkpoints: separate value net named "v"
            state = {k.replace("v.", "v_net.", 1) if k.startswith("v.") else k: t for k, t in state.items()}
        net = Policy(ck["mode"], shared=ck.get("shared", False), human=ck.get("human", False))
        net.load_state_dict(state); net.eval()
        return net


class Elo:
    def __init__(self, k=16, anchor=ANCHOR):
        self.k, self.r, self.anchor = k, {"agent": 1000.0}, anchor

    def get(self, name):
        return self.r.setdefault(name, 1000.0)

    def expected(self, a, b):
        return 1 / (1 + 10 ** ((self.get(b) - self.get(a)) / 400))

    def update(self, opp, score):
        e = self.expected("agent", opp)
        self.r["agent"] += self.k * (score - e)
        if opp != self.anchor:
            self.r[opp] -= self.k * (score - e)


class League:
    """Holds snapshots + scripted bots, assigns opponents per arena, tracks Elo."""
    def __init__(self, n, rng, mode, max_snaps=30, shared=True, human=False, exploit_target=None,
                 exploiter_path=None):
        self.n, self.rng, self.mode, self.max_snaps = n, rng, mode, max_snaps
        self.snaps = {}               # name -> state_dict
        self.net = Policy(mode, shared=shared, human=human)
        self.cur_snap = None
        self.human = human
        self.bot_ids = HB_IDS + ROBO_IDS + PRO_IDS if human else BOT_IDS
        self.pro = Policy.load(PRO_PATH) if human and PRO_IDS else None
        self.pro_h = None
        if human and PRO_IDS:
            self.pro_h = Policy.load(PRO_PATH); self.pro_h.human = True; self.pro_h.level = "pro"
        # exploiter league (AlphaStar-style):
        #   exploit mode: this run IS an exploiter; its only opponent is the main agent (frozen copy,
        #   reloaded whenever the main run saves) and it learns to find and abuse its weaknesses
        #   main mode: the exploiter's latest checkpoint is one more opponent the main agent must beat
        self.exploit = exploit_target
        self.files = {}                 # role -> [path, mtime, net]
        if exploit_target:
            self.bot_ids = ["target"]
            self.files["target"] = [exploit_target, None, None]
        if exploiter_path:
            self.bot_ids = self.bot_ids + ["exploiter"]
            self.files["exploiter"] = [exploiter_path, None, None]
        self.refresh()
        self.elo = Elo(anchor=self.bot_ids[0])
        for b in self.bot_ids:
            self.elo.get(b)
        self.opp = np.zeros(n, np.int64)  # opponent per arena: 0..len(bot_ids)-1 = bot, SNAP = snapshot
        self.SNAP = len(self.bot_ids)
        self.hb = HumanBots(n, rng) if human else None
        self.p_bot = 1.0
        self.user_nn = None
        if human and USER_NN and os.path.exists(USER_NN):
            from user_clone import UserClone
            self.user_nn = UserClone(USER_NN)
            print(f"user clone moves with {USER_NN}", flush=True)

    def add_snapshot(self, name, state):
        self.snaps[name] = copy.deepcopy(state)
        self.elo.r[name] = self.elo.r["agent"]
        if len(self.snaps) > self.max_snaps:  # drop the weakest old snapshot
            worst = min(list(self.snaps)[:-5], key=self.elo.get)
            del self.snaps[worst]
        self.p_bot = 0.4

    def refresh(self):
        """(Re)load the target / exploiter weights when their checkpoint file changed."""
        for role, f in self.files.items():
            try:
                m = os.path.getmtime(f[0])
            except OSError:
                continue
            if m == f[1]:
                continue
            try:
                new = Policy.load(f[0])
            except Exception:
                continue  # file being written; try next update
            if f[2] is None:
                f[2] = new
            else:
                f[2].load_state_dict(new.state_dict())   # keep the humanizer state
            f[1] = m

    def teach_weight(self, name):
        """How much the agent can learn from this opponent. p = agent's expected win rate (Elo).
        p(1-p) peaks at even matches (most informative games); (1-p)^2 keeps some pressure from
        opponents it still loses to; the floor keeps every opponent in rotation (no forgetting)."""
        p = self.elo.expected("agent", name)
        w = p * (1 - p) + 0.15 * (1 - p) ** 2 + 0.02
        # nearly hopeless opponents (agent wins < 10 %): the games are almost all losses with little to learn
        # from (r_jumper80 at 3 % got the MOST weight of all bots) -> scale down, keep 1/4 so nothing is forgotten
        if p < 0.1:
            w *= max(p / 0.1, 0.25)
        return w

    def pick_snapshot(self):
        """Pick the snapshot to play against this update, by how much it teaches."""
        if not self.snaps:
            return
        names = list(self.snaps)
        w = np.array([self.teach_weight(s) for s in names])
        w[-1] += w.sum() * 0.5  # keep plenty of games vs the most recent self
        self.cur_snap = names[self.rng.choice(len(names), p=w / w.sum())]
        self.net.load_state_dict(self.snaps[self.cur_snap])

    def mix(self):
        """Opponent distribution: bots and the current snapshot weighted by teach_weight.
        Self-play keeps at least ~30% of the games once snapshots exist."""
        w = np.array([self.teach_weight(b) for b in self.bot_ids])
        if "exploiter" in self.files and self.files["exploiter"][2] is None:
            w[self.bot_ids.index("exploiter")] = 0
        elif "exploiter" in self.files:
            w[self.bot_ids.index("exploiter")] = max(w[self.bot_ids.index("exploiter")], 0.3 * w.sum())
        hb = np.array([b in HB_IDS for b in self.bot_ids])
        if hb.any() and w[hb].sum() < 0.5 * w.sum():   # keep human-like bots >= half of the non-self-play games
            w[hb] *= (w[~hb].sum()) / max(w[hb].sum(), 1e-9)
        if "h_user" in self.bot_ids:   # the user clone (real games) gets >= USER_SHARE of the non-self-play games
            u = self.bot_ids.index("h_user"); rest = w.sum() - w[u]
            w[u] = max(w[u], USER_SHARE / (1 - USER_SHARE) * rest)
        w = w / w.sum()
        if self.cur_snap is None:
            return w
        ws = 0.5   # self-play: the strongest fair (human-limited) opponent there is
        return np.append(w * (1 - ws), ws)

    def assign(self, idx):
        p = self.mix()
        code = self.rng.choice(len(p), size=len(idx), p=p)
        bot = np.where(code < len(self.bot_ids), code, 0)
        use_bot = code < len(self.bot_ids)
        self.opp[idx] = np.where(use_bot, bot, self.SNAP)
        if self.hb is not None:
            self.hb.set(idx, np.where(use_bot & (bot < len(HB_IDS)), bot, 0))

    def name(self, code):
        return self.cur_snap if code == self.SNAP else self.bot_ids[code]

    def act(self, obs):
        a = np.zeros((self.n, 7))
        a[:, 6] = np.nan
        is_snap = self.opp == self.SNAP
        if self.net.human and self.cur_snap is not None:
            a[is_snap] = self.net.env_action(obs)[is_snap]  # humanizer needs the full batch
        elif is_snap.any():
            a[is_snap, :6] = self.net.env_action(obs[is_snap])
        if self.exploit:
            return self.files["target"][2].env_action(obs, greedy=True)
        if "exploiter" in self.files and self.files["exploiter"][2] is not None:
            xa = self.files["exploiter"][2].env_action(obs, greedy=True)   # full batch (stateful)
            m = self.opp == self.bot_ids.index("exploiter")
            a[m] = xa[m]
            is_snap = is_snap | m
        if self.hb is not None:
            hb = self.hb.act(obs)  # full batch (stateful)
            m = ~is_snap & (self.opp < len(HB_IDS))
            a[m] = hb[m]
            if self.user_nn is not None and "h_user" in self.bot_ids:
                mu = ~is_snap & (self.opp == self.bot_ids.index("h_user"))
                if mu.any():
                    c = self.user_nn.env_action(obs[mu])
                    a[mu, :4] = c[:, :4]
                    a[mu, 3] = np.where(c[:, 0] == 2, c[:, 3], 0)
            for j, (st, sk) in enumerate(ROBO):
                m = self.opp == len(HB_IDS) + j
                if m.any():
                    a[m, :6] = scripted(obs[m], self.rng, sk, st); a[m, 6] = np.nan
            m = (self.opp == len(HB_IDS) + len(ROBO_IDS)) & (self.pro is not None)
            if m.any():
                a[m, :6] = self.pro.env_action(obs[m], greedy=True); a[m, 6] = np.nan
            if self.pro_h is not None:
                ph = self.pro_h.env_action(obs, greedy=True)   # full batch: the humanizer is stateful
                m = self.opp == len(HB_IDS) + len(ROBO_IDS) + 1
                a[m] = ph[m]
            return a
        for code in np.unique(self.opp[~is_snap]):
            m = self.opp == code
            style, skill = BOT_IDS[code].split("@")
            a[m, :6] = scripted(obs[m], self.rng, float(skill), style)
        return a

    def after_step(self, env, done):
        if self.hb is not None:
            self.hb.update(env, done)

    def record(self, idx, win, loss):
        for i in idx:
            self.elo.update(self.name(self.opp[i]), 1.0 if win[i] else 0.0 if loss[i] else 0.5)


class Teacher:
    """Hand-written techniques for the imitation warm start. Each arena gets a random
    combination per episode, so the cloned policy has every technique in its repertoire
    (and enough entropy) for RL to find out which ones actually win:
      strafe      - strafe near the opponent, switch direction every 8-20 ticks
      s-tap       - back + no sprint for 3 ticks after a landed hit
      w-tap       - release sprint for 1-2 ticks after a swing (re-enables sprint knockback)
      jump reset  - sprint-jump when the opponent is charged and about to hit (less knockback)
      crit        - jump near the opponent, sprint off, crit-only strikes
    Base behaviour: sprint at the opponent, strike at 2.95 blocks, jump obstacles.
    """
    FLAGS = {"strafe": 0.5, "stap": 0.5, "wtap": 0.6, "jreset": 0.4, "crit": 0.25, "combo": 0.0, "user": 0.0}

    def __init__(self, n, rng):
        self.n, self.rng = n, rng
        self.f = {k: np.zeros(n, bool) for k in self.FLAGS}
        self._draw(np.arange(n))
        self.side = rng.choice([0, 2], n)
        self.timer = rng.integers(8, 21, n)
        self.since_hit = np.full(n, 99)
        self.since_swing = np.full(n, 99)
        self.wtap_len = rng.integers(1, 3, n)
        self._uside = None

    def _draw(self, idx):
        for k, p in self.FLAGS.items():
            self.f[k][idx] = self.rng.random(len(idx)) < p

    def act(self, obs):
        from env import I, latest
        o = latest(obs)
        n, f = self.n, self.f
        dist = o[:, I["dist"]] * 10
        near = dist < 4.5
        h = np.zeros((n, len(hybrid.HYB_NVEC)), np.int64)
        h[:, 0], h[:, 1], h[:, 3], h[:, 4] = 2, 1, 1, 2
        self.timer -= 1
        flip = self.timer <= 0
        self.side[flip] = 2 - self.side[flip]
        self.timer[flip] = self.rng.integers(8, 21, flip.sum())
        st = f["strafe"] & near
        h[st, 1] = self.side[st]
        wt = f["wtap"] & (self.since_swing < self.wtap_len)
        h[wt, 3] = 0
        tap = f["stap"] & (self.since_hit < 3)
        h[tap, 0], h[tap, 3] = 0, 0
        grounded = o[:, I["my_ground"]] > 0.5
        jr = f["jreset"] & grounded & (o[:, I["op_cd"]] >= 0.95) & (dist < 3.4) & (o[:, I["op_look_cos"]] > 0.9)
        h[jr, 0], h[jr, 2], h[jr, 3] = 2, 1, 1
        cr = f["crit"] & near
        h[cr, 2], h[cr, 3], h[cr, 4] = 1, 0, 4
        # combo (like real players vs a jumping bot, 2026-12-03 games): stay grounded, keep walking in after
        # every hit with a 1-tick w-tap so each hit is a sprint hit, strafe, strike at full charge.
        # A target that jumps around gets knocked far in the air and can't answer -> long combos.
        co = f["combo"]
        h[co, 0], h[co, 2], h[co, 3], h[co, 4] = 2, 0, 1, 2
        h[co & near, 1] = self.side[co & near]
        h[co & (self.since_swing < 1), 3] = 0
        # user clone (the user's real games 2026-12-04, realcompare): grounded, sprint hit on ~72% of hits
        # (w-tap), strafe ~60% of the time near, direction change ~0.7/s, rarely backs off, crit ~24%
        us = f["user"]
        if us.any():
            r = self.rng.random(n)
            h[us, 0], h[us, 2], h[us, 3], h[us, 4] = 2, 0, 1, 2
            if self._uside is None:
                self._uside = self.rng.choice([0, 2], n); self._utimer = self.rng.integers(20, 50, n)
                self._ustrafe = self.rng.random(n) < 0.6
            self._utimer -= 1
            fl = self._utimer <= 0
            self._uside[fl] = 2 - self._uside[fl]
            self._ustrafe[fl] = self.rng.random(fl.sum()) < 0.6
            self._utimer[fl] = self.rng.integers(20, 50, fl.sum())
            m = us & near & self._ustrafe
            h[m, 1] = self._uside[m]
            h[us & (self.since_swing < 1) & (r < 0.75), 3] = 0          # w-tap
            h[us & (self.since_hit < 2) & (r < 0.06), 0] = 0            # rare back-off
            cr = us & near & (o[:, I["my_cd"]] > 0.8) & (r < 0.012)     # occasional crit jump
            h[cr, 2], h[cr, 3] = 1, 0
        h[:, 2] |= o[:, I["terrain17"]] * 2 > 0.4
        return h

    def update(self, env, done, player=0, redraw=True):
        hl = env.hit_log.get(player)
        self.since_hit += 1
        self.since_swing += 1
        if hl is not None:
            self.since_hit[hl["hit"]] = 0
            self.since_swing[hl["swing"]] = 0
        idx = np.nonzero(done)[0]
        if redraw:
            self._draw(idx)
        self.since_hit[idx] = 99
        self.since_swing[idx] = 99


class HumanBots:
    """Human-like scripted opponents for player 1: a Teacher technique set per arena,
    executed through a Humanizer (same reaction / mouse / click limits as the agent)."""
    def __init__(self, n, rng):
        self.t = Teacher(n, rng)
        self.hz = Humanizer(n, seed=int(rng.integers(1 << 30)), level=HB_LEVEL)
        # the user clone plays with the user's real reaction (~164 ms with no bot pipeline lag) and aim
        self.hz_u = Humanizer(n, seed=int(rng.integers(1 << 30)), level=USER_LEVEL)
        self.is_user = np.zeros(n, bool)
        self.rng = rng

    def set(self, idx, variant_codes):
        for k in self.t.f:
            self.t.f[k][idx] = False
        for i, v in zip(idx, variant_codes):
            name = HB_VARIANTS[v]
            self.is_user[i] = name == "user"
            if name == "mix":
                for k, p in Teacher.FLAGS.items():
                    self.t.f[k][i] = self.rng.random() < p
            elif name != "rush":
                self.t.f[name][i] = True

    def act(self, obs):
        x = self.hz.observe(obs)
        if not self.is_user.any():
            return self.hz.to_raw(x, self.t.act(x))
        xu = self.hz_u.observe(obs)
        xc = x.copy(); xc[self.is_user] = xu[self.is_user]
        h = self.t.act(xc)                      # one Teacher step (it keeps per-tick timers)
        out = self.hz.to_raw(x, h)
        ou = self.hz_u.to_raw(xu, h)
        out[self.is_user] = ou[self.is_user]
        return out

    def update(self, env, done):
        self.t.update(env, done, player=1, redraw=False)


def behavior_clone(net, dev, steps, envs=1024, seed=7, bc_ent=0.05):
    """Warm start: imitate the mixed Teacher on states visited while fighting scripted bots."""
    rng = np.random.default_rng(seed)
    env = PvPEnv(envs, seed=seed)
    teacher = Teacher(envs, rng)
    hz = Humanizer(envs, seed=seed) if net.human else None
    o0, o1 = env.obs(0), env.obs(1)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    for it in range(steps):
        xo = hz.observe(o0) if hz else o0
        a = teacher.act(xo)
        x = torch.from_numpy(xo).to(dev)
        logp, ent, _ = net.evaluate(x, torch.from_numpy(a).to(dev))
        # entropy bonus keeps the cloned policy stochastic so RL can still explore
        loss = -logp.mean() - bc_ent * ent.mean()
        opt.zero_grad(); loss.backward(); opt.step()
        style = STYLES[it % len(STYLES)]
        # mostly follow the teacher, sometimes the current policy, so states off the teacher path are covered
        if rng.random() >= 0.7:
            with torch.no_grad():
                a = net.act(x)[0].cpu().numpy()
        act = hz.to_raw(xo, a) if hz else hybrid.to_raw(o0, a)
        o0, o1, _, d, _ = env.step(act, scripted(o1, rng, 1.0, style))
        teacher.update(env, d)
        if it % 200 == 0:
            print(f"  BC {it}/{steps} nll {-logp.mean().item():.3f} ent {ent.mean().item():.2f}", flush=True)


def evaluate(policy, episodes=300, seed=123, greedy=True):
    """Win/loss vs every strong scripted style (human-like bots for a human policy)."""
    out = {}
    if policy.human:
        for v, name in enumerate(HB_VARIANTS):
            rng = np.random.default_rng(seed)
            env = PvPEnv(300, seed=seed)
            hb = HumanBots(300, rng)
            hb.set(np.arange(300), np.full(300, v))
            policy._hz = None
            o0, o1 = env.obs(0), env.obs(1)
            w = l = dn = 0
            while dn < episodes:
                o0, o1, _, d, info = env.step(policy.env_action(o0, greedy), hb.act(o1))
                hb.update(env, d)
                w += info["win0"].sum(); l += info["win1"].sum(); dn += d.sum()
            out[name] = (w / dn, l / dn)
        for style, sk in [(s_, 1.0) for s_ in ROBO_STYLES] + [("aggro", 0.8), ("aggro", 0.6)]:
            rng = np.random.default_rng(seed)
            env = PvPEnv(300, seed=seed)
            policy._hz = None
            o0, o1 = env.obs(0), env.obs(1)
            w = l = dn = 0
            while dn < episodes:
                o0, o1, _, d, info = env.step(policy.env_action(o0, greedy), scripted(o1, rng, sk, style))
                w += info["win0"].sum(); l += info["win1"].sum(); dn += d.sum()
            out["R" + style + ("" if sk == 1.0 else str(int(sk * 100)))] = (w / dn, l / dn)
        if False:
            pro = Policy.load(PRO_PATH); pro.human = True; pro.level = "pro"
            env = PvPEnv(300, seed=seed); policy._hz = None
            o0, o1 = env.obs(0), env.obs(1)
            w = l = dn = 0
            while dn < episodes:
                o0, o1, _, d, info = env.step(policy.env_action(o0, greedy), pro.env_action(o1, True))
                w += info["win0"].sum(); l += info["win1"].sum(); dn += d.sum()
            out["PROhuman"] = (w / dn, l / dn)
        return out
    for style in STYLES:
        rng = np.random.default_rng(seed)
        env = PvPEnv(300, seed=seed)
        o0, o1 = env.obs(0), env.obs(1)
        w = l = dn = 0
        while dn < episodes:
            o0, o1, _, d, info = env.step(policy.env_action(o0, greedy), scripted(o1, rng, 1.0, style))
            w += info["win0"].sum(); l += info["win1"].sum(); dn += d.sum()
        out[style] = (w / dn, l / dn)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=float, default=40e6)
    p.add_argument("--mode", choices=list(MODES), default="hybrid")
    p.add_argument("--human", action="store_true", help="human-like control (reaction, mouse, click timing)")
    p.add_argument("--envs", type=int, default=1024)
    p.add_argument("--device", default="auto", help="auto, cpu, cuda, xpu, mps")
    p.add_argument("--horizon", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--ent-final", type=float, default=None, help="anneal entropy coef linearly to this value")
    p.add_argument("--bc-steps", type=int, default=1500, help="imitation warm-start steps (hybrid only, 0 = off)")
    p.add_argument("--minibatch", type=int, default=8192)
    p.add_argument("--separate-value", action="store_true", help="separate critic network (slower)")
    p.add_argument("--snapshot-every", type=int, default=25, help="updates between league snapshots")
    p.add_argument("--eval-every", type=int, default=150)
    p.add_argument("--out", default="checkpoints")
    p.add_argument("--resume", default=None)
    p.add_argument("--no-randomize", action="store_true", help="disable latency/noise/physics randomization")
    p.add_argument("--no-terrain", action="store_true")
    p.add_argument("--exploit", default=None, help="exploiter run: the main agent's checkpoint to beat")
    p.add_argument("--opp-exploiter", default=None, help="main run: exploiter checkpoint to add as opponent")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rng = np.random.default_rng(0)
    env = PvPEnv(args.envs, seed=1, randomize=not args.no_randomize, terrain=not args.no_terrain)
    dev = pick_device(args.device)
    print(f"device: {dev}", flush=True)
    net = Policy.load(args.resume) if args.resume else Policy(args.mode, shared=not args.separate_value,
                                                              human=args.human)
    print(f"human-like control: {net.human}", flush=True)
    net.to(dev).train()
    if args.bc_steps and net.mode == "hybrid" and not args.resume:
        behavior_clone(net, dev, args.bc_steps)
        ev = evaluate(net)
        print("  EVAL after BC " + "  ".join(f"{k} {w:.2f}/{l:.2f}" for k, (w, l) in ev.items()), flush=True)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, eps=1e-5)
    league = League(args.envs, rng, net.mode, shared=net.shared, human=net.human,
                    exploit_target=args.exploit, exploiter_path=args.opp_exploiter)
    league.net.to(dev)
    league.assign(np.arange(args.envs))
    gamma, lam, clip, epochs, mb = 0.995, 0.95, 0.2, args.epochs, args.minibatch

    N, T, A = args.envs, args.horizon, len(net.nvec)
    o0, o1 = env.obs(0), env.obs(1)
    hz = Humanizer(N, seed=11) if net.human else None
    xn = hz.observe(o0) if hz else o0      # what the policy acts on (delayed for human control)
    total_updates = int(args.steps // (N * T))
    t0, steps = time.time(), 0
    ep_ret, ep_rets, wins, losses, eps_done = np.zeros(N), [], 0, 0, 0

    st_lam = np.zeros(len(STYLE_NAMES))
    lam_path = os.path.join(args.out, "style_lambda.json")
    if STYLE_MATCH and os.path.exists(lam_path):
        st_lam = np.array(json.load(open(lam_path)))
    st_prev = np.ones(N, np.int64)
    for upd in range(1, total_updates + 1):
        st_sum, st_n = np.zeros(len(STYLE_NAMES)), np.zeros(len(STYLE_NAMES))
        opt.param_groups[0]["lr"] = args.lr * (1 - (upd - 1) / total_updates)
        frac = (upd - 1) / total_updates
        ent_coef = args.ent_coef if args.ent_final is None else args.ent_coef + (args.ent_final - args.ent_coef) * frac
        league.pick_snapshot()
        if upd % 5 == 0:
            league.refresh()

        B_o = torch.zeros(T, N, OBS_DIM, device=dev); B_a = torch.zeros(T, N, A, dtype=torch.long, device=dev)
        B_lp, B_r, B_d, B_v = (torch.zeros(T, N, device=dev) for _ in range(4))
        for t in range(T):
            x = torch.from_numpy(xn).to(dev)
            with torch.inference_mode():
                a, lp, v = net.act_value(x)
            an = a.cpu().numpy()
            if hz:
                act0 = hz.to_raw(xn, an)
            else:
                act0 = net.mapper(o0, an) if net.mapper else an
            if STYLE_MATCH:
                h = hz.last_h if hz else an
                near = latest(o0)[:, OBS_I["dist"]] * 10 < 4
                swap = (h[:, 1] != 1) & (st_prev != 1) & (h[:, 1] != st_prev)
                st_prev = h[:, 1].copy()
                ind = np.stack([h[:, 2] == 1, h[:, 0] == 0, h[:, 1] != 1, swap], 1).astype(np.float32)
                st_sum[:4] += ind[near].sum(0); st_n[:4] += int(near.sum())
                style_cost = ((ind - STYLE_TGT[:4]) @ st_lam[:4]) * near
            o0, o1, r, d, info = env.step(act0, league.act(o1))
            if STYLE_MATCH:
                hl = env.hit_log.get(0)
                if hl is not None:   # sprint hits: bonus while below target (multiplier sign is flipped)
                    hit = hl["hit"].astype(bool)
                    st_sum[4] += hl["sprint"][hit].sum(); st_n[4] += hit.sum()
                    style_cost = style_cost - st_lam[4] * hit * (hl["sprint"].astype(np.float32) - STYLE_TGT[4]) * 10
                r = r - style_cost.astype(r.dtype)
            xn = hz.observe(o0) if hz else o0
            B_o[t], B_a[t], B_lp[t], B_v[t] = x, a, lp, v
            B_r[t] = torch.from_numpy(r).to(dev); B_d[t] = torch.from_numpy(d.astype(np.float32)).to(dev)
            ep_ret += r
            if d.any():
                idx = np.nonzero(d)[0]
                ep_rets.extend(ep_ret[idx]); ep_ret[idx] = 0
                wins += info["win0"].sum(); losses += info["win1"].sum(); eps_done += len(idx)
            league.after_step(env, d)
            if d.any():
                league.record(idx, info["win0"], info["win1"])
                league.assign(idx)
        steps += N * T
        if STYLE_MATCH and st_n.min() > 0:
            rate = st_sum / st_n
            err = np.where(rate > STYLE_HI, rate - STYLE_HI, np.where(rate < STYLE_LO, rate - STYLE_LO, 0.0))
            err[3] *= 10    # swap is a per-tick event rate (target 0.05): scale like the others
            err[4] *= -1    # sprint share: multiplier grows while BELOW target
            inside = err == 0
            st_lam = np.where(inside, st_lam * 0.97, st_lam + STYLE_LR * err)
            st_lam = np.clip(st_lam, -STYLE_MAX, STYLE_MAX)
            if upd % 10 == 0:
                print("  STYLE " + "  ".join(f"{k} {v:.2f}/{t:.2f} l{l:+.4f}" for k, v, t, l in
                                            zip(STYLE_NAMES, rate, STYLE_TGT, st_lam)), flush=True)
                json.dump(st_lam.tolist(), open(lam_path, "w"))

        with torch.no_grad():
            nv = net.v(torch.from_numpy(xn).to(dev)).squeeze(-1)
        adv = torch.zeros(T, N, device=dev); last = torch.zeros(N, device=dev)
        for t in reversed(range(T)):
            nxt = nv if t == T - 1 else B_v[t + 1]
            nd = 1 - B_d[t]
            last = B_r[t] + gamma * nxt * nd - B_v[t] + gamma * lam * nd * last
            adv[t] = last
        ret = adv + B_v

        fo, fa, flp, fadv, fret = (z.reshape(T * N, *z.shape[2:]) for z in (B_o, B_a, B_lp, adv, ret))
        for _ in range(epochs):
            perm = torch.randperm(T * N, device=dev)
            for s in range(0, T * N, mb):
                i = perm[s:s + mb]
                lp, ent, v = net.evaluate(fo[i], fa[i])
                ratio = (lp - flp[i]).exp()
                ad = (fadv[i] - fadv[i].mean()) / (fadv[i].std() + 1e-8)
                pl = -torch.min(ratio * ad, ratio.clamp(1 - clip, 1 + clip) * ad).mean()
                vl = 0.5 * (v - fret[i]).pow(2).mean()
                loss = pl + 0.5 * vl - ent_coef * ent.mean()
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5); opt.step()

        if upd % args.snapshot_every == 0:
            if not args.exploit:
                league.add_snapshot(f"snap{upd}", {k: v.cpu() for k, v in net.state_dict().items()})
            net.save(f"{args.out}/latest.pt")
            json.dump(league.elo.r, open(f"{args.out}/elo.json", "w"), indent=1)
        if upd % 10 == 0:
            sps = steps / (time.time() - t0)
            snap_elo = f"{league.elo.get(league.cur_snap):.0f}" if league.cur_snap else "-"
            print(f"upd {upd}/{total_updates} {steps/1e6:.1f}M sps {sps:,.0f} "
                  f"ret {np.mean(ep_rets[-500:]):+.3f} win {wins/max(eps_done,1):.2f} "
                  f"loss {losses/max(eps_done,1):.2f} ent {ent.mean():.2f} "
                  f"ELO agent {league.elo.r['agent']:.0f} (snap {league.cur_snap}={snap_elo})", flush=True)
            wins = losses = eps_done = 0
        if upd % args.eval_every == 0 or upd == total_updates:
            ev = evaluate(net)
            print("  EVAL " + "  ".join(f"{k} {w:.2f}/{l:.2f}" for k, (w, l) in ev.items())
                  + f"  | mean win {np.mean([w for w, _ in ev.values()]):.2f}", flush=True)
            mx = league.mix()
            names = league.bot_ids + ([league.cur_snap] if len(mx) > len(league.bot_ids) else [])
            print("  MIX " + "  ".join(f"{n} {p:.2f}" for n, p in sorted(zip(names, mx), key=lambda t: -t[1])), flush=True)
            print("  WINP " + "  ".join(f"{n} {league.elo.expected('agent', n):.2f}" for n in names), flush=True)
    net.save(f"{args.out}/final.pt")
    json.dump(league.elo.r, open(f"{args.out}/elo.json", "w"), indent=1)


if __name__ == "__main__":
    main()
