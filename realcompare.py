"""Compare the bot with a REAL player from recorded games (play.py --log games.jsonl).

Every logged tick holds both sides (my = bot, op = the human), so the same measurements are made for both
from positions, velocities, yaw and the hit/swing events. Nothing here uses the bot's own inputs, so the two
columns are measured the same way.

  python realcompare.py games.jsonl                 # table: you vs bot, per metric + similarity
  python realcompare.py games.jsonl --disc          # + classifier test: can a network tell bot from human?
  python realcompare.py --fake sim.jsonl            # write a test log from the simulator (bot vs human-like bot)

Classifier test: 2-second clips of each side are cut into feature sequences and a small network is trained to
say "bot" or "human" (split by round, so it can't memorise a round). Test accuracy 50 % = can't tell them apart,
100 % = obviously a bot. It also prints which single features give the bot away most.
"""
import argparse, json, math
import numpy as np

REACH, COMBAT = 3.0, 4.0


def load(path):
    """-> list of rounds; each round is a list of tick dicts {state, action}."""
    games = {}
    for line in open(path):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        s = r.get("state")
        if s and "my" in s and "op" in s:
            games.setdefault(r.get("game", 0), []).append(r)
    rounds = []
    for recs in games.values():
        rounds += split_rounds(recs)
    return rounds


def split_rounds(recs):
    rounds, cur, prev = [], [], None
    for r in recs:
        s = r["state"]
        if prev is not None:
            jump = max(np.linalg.norm(np.subtract(s["my"]["pos"], prev["my"]["pos"])),
                       np.linalg.norm(np.subtract(s["op"]["pos"], prev["op"]["pos"])))
            healed = s["my"]["hp"] > prev["my"]["hp"] + 4 or s["op"]["hp"] > prev["op"]["hp"] + 4
            if jump > 4 or healed:        # respawn / teleport / new round
                if len(cur) > 100: rounds.append(cur)
                cur = []
        cur.append(r)
        prev = s
    if len(cur) > 100: rounds.append(cur)
    return rounds


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def side_arrays(rnd, who):
    """Per-tick arrays for one side ('my' = bot, 'op' = human) of one round."""
    other = "op" if who == "my" else "my"
    S = [t["state"] for t in rnd]
    pos = np.array([s[who]["pos"] for s in S], float); opos = np.array([s[other]["pos"] for s in S], float)
    vel = np.array([s[who]["vel"] for s in S], float)
    yaw = np.array([s[who]["yaw"] for s in S], float)
    ground = np.array([s[who].get("ground", 1) for s in S], float)
    sprint = np.array([s[who].get("sprint", 0) for s in S], float)
    ev = [s.get("ev", {}) for s in S]
    if who == "my":
        swing = np.array([t["action"][4] == 1 if t.get("action") else 0 for t in rnd], float)
        hit = np.array([e.get("me_hit_op", 0) for e in ev], float)
        hurt = np.array([e.get("op_hit_me", 0) for e in ev], float)
    else:
        swing = np.array([e.get("op_swing", 0) for e in ev], float)
        hit = np.array([e.get("op_hit_me", 0) for e in ev], float)
        hurt = np.array([e.get("me_hit_op", 0) for e in ev], float)
    d = opos - pos
    dist = np.hypot(d[:, 0], d[:, 2])
    want = np.arctan2(-d[:, 0], -d[:, 2])                    # Mineflayer yaw: 0 faces -Z
    aim = wrap(yaw - want)
    dyaw = np.concatenate([[0], wrap(np.diff(yaw))])
    u = np.stack([d[:, 0], d[:, 2]], 1) / np.maximum(dist, 1e-6)[:, None]
    radial = vel[:, 0] * u[:, 0] + vel[:, 2] * u[:, 1]       # + = towards the opponent
    lateral = vel[:, 0] * -u[:, 1] + vel[:, 2] * u[:, 0]
    since_hurt = np.full(len(S), 99.0)
    c = 99
    for i in range(len(S)):
        c = 0 if hurt[i] else c + 1
        since_hurt[i] = c
    return dict(dist=dist, aim=aim, dyaw=dyaw, radial=radial, lateral=lateral, vy=vel[:, 1], ground=ground,
                sprint=sprint, swing=swing, hit=hit, hurt=hurt, since_hurt=since_hurt)


def metrics(rounds, who):
    acc = {k: [] for k in ["aim", "turn", "air", "back", "strafe", "swap", "click_dt", "react"]}
    n_combat = swings = hits = sprint_hits = crits = revs = 0
    for rnd in rounds:
        a = side_arrays(rnd, who)
        cb = a["dist"] < COMBAT
        free = cb & (a["since_hurt"] > 10)               # not flying from knockback
        n_combat += cb.sum()
        acc["aim"] += list(np.degrees(np.abs(a["aim"][cb])))
        acc["turn"] += list(np.degrees(np.abs(a["dyaw"][cb])) * 20)
        acc["air"] += list(1 - a["ground"][cb])
        acc["back"] += list((a["radial"][free] < -0.05).astype(float))
        side = np.where(a["lateral"] > 0.05, 1, np.where(a["lateral"] < -0.05, -1, 0))
        acc["strafe"] += list((side[free] != 0).astype(float))
        nz = np.nonzero(free & (side != 0))[0]
        acc["swap"].append((np.sum(np.diff(side[nz]) != 0), free.sum()))
        sg = np.sign(a["dyaw"])
        prev = 0; r = 0
        for i in np.nonzero(cb)[0]:
            if sg[i] != 0:
                if prev != 0 and sg[i] != prev: r += 1
                prev = sg[i]
        revs += r
        sw = np.nonzero(a["swing"] > 0)[0]
        swings += ((a["swing"] > 0) & cb).sum()
        dts = np.diff(sw); acc["click_dt"] += list(dts[(dts > 0) & (dts <= 40)])
        # state at the strike: the bot's own hit event arrives ~2 ticks after its click (server round trip),
        # so use its last click (<= 4 ticks before); the human's hit event arrives on the strike tick
        hi = np.nonzero(a["hit"] > 0)[0]
        at = hi
        if who == "my":
            at = np.array([next((k for k in range(i, max(i - 5, -1), -1) if a["swing"][k] > 0), i) for i in hi], int)
        prev = np.maximum(at - 1, 0)
        hits += len(hi)
        sprint_hits += int(((a["sprint"][at] > 0) | (a["sprint"][prev] > 0)).sum())
        crits += int(((a["ground"][at] == 0) & (a["vy"][at] < 0)).sum())
        # reaction: opponent comes into reach (after >= 10 ticks out of it) -> first swing
        inr = a["dist"] < REACH
        i = 10
        while i < len(inr):
            if inr[i] and not inr[i - 10:i].any():
                j = next((k for k in range(i, min(i + 30, len(inr))) if a["swing"][k] > 0), None)
                if j is not None: acc["react"].append(j - i)
                i += 10
            i += 1
    secs = max(n_combat, 1) / 20
    sw_ev, sw_n = (sum(x for x, _ in acc["swap"]), sum(y for _, y in acc["swap"])) if acc["swap"] else (0, 1)
    m = lambda x: float(np.mean(x)) if len(x) else float("nan")
    return {
        "sihtimise viga (°)": float(np.median(acc["aim"])) if acc["aim"] else float("nan"),
        "pööramise kiirus p99 (°/s)": float(np.percentile(acc["turn"], 99)) if acc["turn"] else float("nan"),
        "sihtimise värin (/s)": revs / secs,
        "õhus võitluses (%)": 100 * m(acc["air"]),
        "tagasi liikumine (%)": 100 * m(acc["back"]),
        "strafe (%)": 100 * m(acc["strafe"]),
        "strafe vahetus (/s)": sw_ev / max(sw_n, 1) * 20,
        "klikid sekundis": swings / secs,
        "kliki vahe std (ms)": 50 * float(np.std(acc["click_dt"])) if acc["click_dt"] else float("nan"),
        "täpsus (%)": 100 * hits / max(swings, 1),
        "sprindilöök (%)": 100 * sprint_hits / max(hits, 1),
        "kriitiline löök (%)": 100 * crits / max(hits, 1),
        "reaktsioon (ms)": 50 * m(acc["react"]),
        "võitlusaeg (s)": secs,
    }


def similarity(h, b):
    """0-100 per metric: 100 = same as the human, 0 = off by as much as the human value itself (or more)."""
    out = {}
    for k in h:
        if k == "võitlusaeg (s)" or not np.isfinite(h[k]) or not np.isfinite(b[k]): continue
        scale = max(abs(h[k]), 1.0)
        out[k] = float(np.clip(1 - abs(b[k] - h[k]) / scale, 0, 1) * 100)
    return out


FEATS = ["dist", "aim", "dyaw", "radial", "lateral", "vy", "ground", "sprint", "swing", "hit", "since_hurt"]


def clips(rounds, who, L=40):
    X, G = [], []
    for gi, rnd in enumerate(rounds):
        a = side_arrays(rnd, who)
        f = np.stack([a["dist"] / 5, a["aim"], a["dyaw"] * 5, a["radial"] * 3, a["lateral"] * 3, a["vy"] * 2,
                      a["ground"], a["sprint"], a["swing"], a["hit"], np.minimum(a["since_hurt"], 20) / 20], 1)
        for s in range(0, len(f) - L, L // 2):
            if (a["dist"][s:s + L] < COMBAT).mean() > 0.5:   # combat clips only
                X.append(f[s:s + L]); G.append(gi)
    return np.array(X, np.float32), np.array(G)


def discriminate(rounds, epochs=60, seed=0):
    import torch, torch.nn as nn
    Xb, Gb = clips(rounds, "my"); Xh, Gh = clips(rounds, "op")
    if len(Xb) < 20 or len(Xh) < 20:
        print("liiga vähe võitlusklippe klassifitseerija jaoks (vaja vähemalt ~20 kummalgi)"); return
    X = np.concatenate([Xb, Xh]); y = np.concatenate([np.ones(len(Xb)), np.zeros(len(Xh))]).astype(np.float32)
    G = np.concatenate([Gb, Gh])
    rng = np.random.default_rng(seed)
    rounds_ids = np.unique(G); rng.shuffle(rounds_ids)
    test_r = set(rounds_ids[: max(1, len(rounds_ids) // 4)])
    te = np.array([g in test_r for g in G]); tr = ~te
    if te.sum() < 10 or tr.sum() < 10:
        idx = rng.permutation(len(X)); te = np.zeros(len(X), bool); te[idx[: len(X) // 4]] = True; tr = ~te
    torch.manual_seed(seed)
    L, F = X.shape[1], X.shape[2]
    net = nn.Sequential(nn.Conv1d(F, 32, 5), nn.ReLU(), nn.Conv1d(32, 32, 5), nn.ReLU(),
                        nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(32, 1))
    opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X).transpose(1, 2); yt = torch.from_numpy(y)
    w = torch.tensor(len(Xh) / len(Xb))   # balance classes
    for _ in range(epochs):
        for b in np.array_split(rng.permutation(np.nonzero(tr)[0]), max(1, tr.sum() // 64)):
            p = net(Xt[b]).squeeze(1)
            loss = nn.functional.binary_cross_entropy_with_logits(p, yt[b], pos_weight=w)
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        p = torch.sigmoid(net(Xt[te]).squeeze(1)).numpy()
    yt_ = y[te]
    acc = 0.5 * (((p > 0.5) & (yt_ == 1)).sum() / max((yt_ == 1).sum(), 1) +
                 ((p <= 0.5) & (yt_ == 0)).sum() / max((yt_ == 0).sum(), 1))
    print(f"\nKLASSIFITSEERIJA: eristab boti inimesest {100 * acc:.0f}% täpsusega "
          f"(50% = ei erista, 100% = selgelt bot)   [{tr.sum()} treening- / {te.sum()} testklippi]")
    # which feature gives it away: accuracy drop when that feature is shuffled across clips
    base = acc; drops = []
    for fi, name in enumerate(FEATS):
        Xs = X[te].copy(); Xs[:, :, fi] = Xs[rng.permutation(len(Xs)), :, fi]
        with torch.no_grad():
            ps = torch.sigmoid(net(torch.from_numpy(Xs).transpose(1, 2)).squeeze(1)).numpy()
        a2 = 0.5 * (((ps > 0.5) & (yt_ == 1)).sum() / max((yt_ == 1).sum(), 1) +
                    ((ps <= 0.5) & (yt_ == 0)).sum() / max((yt_ == 0).sum(), 1))
        drops.append((base - a2, name))
    drops.sort(reverse=True)
    print("  kõige rohkem reedab boti: " + ", ".join(f"{n} (-{100 * d:.0f}%)" for d, n in drops[:4] if d > 0.01))
    return acc


def fake_log(path, ckpt="model/pvp_bot_human.pt", n=8, ticks=3000):
    """Simulator test log in the play.py schema: the policy as 'my', a human-like scripted bot as 'op'."""
    from env import PvPEnv
    from train import Policy, HumanBots
    env = PvPEnv(n, seed=9); net = Policy.load(ckpt)
    hb = HumanBots(n, np.random.default_rng(9))
    o0, o1 = env.obs(0), env.obs(1)
    with open(path, "w") as f:
        for _ in range(ticks):
            a0 = net.env_action(o0, greedy=True); a1 = hb.act(o1)
            pre_swing = a0[:, 4].copy()
            o0, o1, _, d, _ = env.step(a0, a1)
            hl0, hl1 = env.hit_log.get(0), env.hit_log.get(1)
            for i in range(n):
                P = lambda k: dict(pos=[float(v) for v in env.pos[i, k]], vel=[float(v) for v in env.vel[i, k]],
                                   yaw=float(env.yaw[i, k]), hp=float(env.hp[i, k]),
                                   ground=int(env.ground[i, k]), sprint=int(env.sprint[i, k]))
                ev = dict(me_hit_op=int(hl0["hit"][i]) if hl0 is not None else 0,
                          op_hit_me=int(hl1["hit"][i]) if hl1 is not None else 0,
                          op_swing=int(hl1["swing"][i]) if hl1 is not None else 0)
                f.write(json.dumps({"game": i, "state": dict(my=P(0), op=P(1), ev=ev),
                                    "action": [0, 0, 0, 0, int(pre_swing[i] == 1), 0]}) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("log", nargs="?", default="games.jsonl")
    ap.add_argument("--disc", action="store_true")
    ap.add_argument("--fake", default=None, help="write a simulator test log to this path and exit")
    ap.add_argument("--ckpt", default="model/pvp_bot_human.pt")
    args = ap.parse_args()
    if args.fake:
        fake_log(args.fake, args.ckpt); print("kirjutatud", args.fake); raise SystemExit
    rounds = load(args.log)
    print(f"{len(rounds)} roundi, {sum(map(len, rounds))} tikki")
    h, b = metrics(rounds, "op"), metrics(rounds, "my")
    sim = similarity(h, b)
    print(f"\n  {'mõõdik':28s} {'sina':>9s} {'bot':>9s}  sarnasus")
    for k in h:
        s = f"{sim[k]:5.0f}/100" if k in sim else ""
        print(f"  {k:28s} {h[k]:9.1f} {b[k]:9.1f}  {s}")
    print(f"\nSARNASUS SINUGA: {np.mean(list(sim.values())):.0f}/100")
    if args.disc:
        discriminate(rounds)
