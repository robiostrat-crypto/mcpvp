"""Measure which PvP techniques a policy actually uses.
Usage: python techniques.py checkpoints/latest.pt [--style aggro]

Counted in combat range (< 4 blocks) on the agent's hybrid actions:
  strafe      - strafe key held (left/right)
  strafe swap - strafe direction changes (unpredictable movement)
  s-tap       - back key pressed within 6 ticks after landing a hit (makes space)
  w-tap       - sprint/forward released within 6 ticks after a hit and pressed again
                before the next hit (sprint reset)
  jump        - jump pressed; crit = share of hits that were critical
  hold        - strike option 'hold' while charged and in reach (waiting on purpose)
"""
import argparse
import numpy as np
from env import PvPEnv, I, latest
from bots import scripted
from train import Policy
import hybrid


def measure(net, style, n=200, ticks=1500, seed=3):
    rng = np.random.default_rng(seed)
    env = PvPEnv(n, seed=seed)
    o0, o1 = env.obs(0), env.obs(1)
    since_hit = np.full(n, 99)
    tapped_s = np.zeros(n, bool)
    released = np.zeros(n, bool)
    prev_strafe = np.ones(n, np.int64)
    c = dict(combat=0, strafe=0, swap=0, back=0, jump=0, hits=0, crit=0, sprint_hit=0,
             s_tap=0, w_tap=0, hold=0, charged_in_reach=0, reach=np.zeros(5))
    for _ in range(ticks):
        o = latest(o0)
        dist = o[:, I["dist"]] * 10
        if net.human:
            raw = net.env_action(o0, greedy=True)
            h = net._hz.last_h
        else:
            with __import__("torch").inference_mode():
                h = net.act(__import__("torch").from_numpy(o0), greedy=True)[0].numpy()
            raw = hybrid.to_raw(o0, h)
        near = dist < 4
        c["combat"] += near.sum()
        c["strafe"] += (near & (h[:, 1] != 1)).sum()
        c["swap"] += (near & (h[:, 1] != 1) & (prev_strafe != 1) & (h[:, 1] != prev_strafe)).sum()
        c["back"] += (near & (h[:, 0] == 0)).sum()
        c["jump"] += (near & (h[:, 2] == 1)).sum()
        charged = o[:, I["my_cd"]] >= 0.95
        cir = near & charged & (dist < 3.2)
        c["charged_in_reach"] += cir.sum()
        c["hold"] += (cir & (h[:, 4] == 0)).sum()
        np.add.at(c["reach"], h[near, 4], 1)
        prev_strafe = h[:, 1]

        # s-tap / w-tap bookkeeping relative to the last landed hit
        after = since_hit <= 6
        tapped_s |= after & (h[:, 0] == 0)
        released |= after & ((h[:, 3] == 0) | (h[:, 0] != 2))

        o0, o1, _, d, info = env.step(raw, scripted(o1, rng, 1.0, style))
        hl = env.hit_log.get(0)
        since_hit += 1
        if hl is not None:
            hit = hl["hit"]
            c["hits"] += hit.sum(); c["crit"] += hl["crit"].sum(); c["sprint_hit"] += hl["sprint"].sum()
            # a hit closes the window of the previous hit
            c["s_tap"] += (hit & tapped_s & (since_hit < 99)).sum()
            c["w_tap"] += (hit & released & hl["sprint"] & (since_hit < 99)).sum()
            since_hit[hit] = 0
            tapped_s[hit] = False
            released[hit] = False
        since_hit[d] = 99
    return c


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--style", default="aggro")
    args = ap.parse_args()
    net = Policy.load(args.ckpt)
    c = measure(net, args.style)
    cb, hits = max(c["combat"], 1), max(c["hits"], 1)
    pct = lambda x: f"{100 * x:5.1f}%"
    print(f"vs {args.style}: {c['hits']} lööki, {cb} võitlustickki")
    print(f"  strafe (külgsamm hoitud)       {pct(c['strafe'] / cb)} võitlusajast")
    print(f"  strafe suuna vahetus           {c['swap'] / cb * 20:.2f} korda sekundis")
    print(f"  tagasi (S) võitluses           {pct(c['back'] / cb)} võitlusajast")
    print(f"  s-tap pärast lööki             {pct(c['s_tap'] / hits)} löökidest")
    print(f"  w-tap (sprint reset)           {pct(c['w_tap'] / hits)} löökidest")
    print(f"  sprindilöök                    {pct(c['sprint_hit'] / hits)} löökidest")
    print(f"  hüpe võitluses                 {pct(c['jump'] / cb)} võitlusajast")
    print(f"  kriitiline löök                {pct(c['crit'] / hits)} löökidest")
    print(f"  ootab meelega (laetud+ulatus)  {pct(c['hold'] / max(c['charged_in_reach'], 1))}")
    r = c["reach"] / max(c["reach"].sum(), 1)
    print(f"  löögivalik: hoia {pct(r[0])}  2.8 {pct(r[1])}  2.95 {pct(r[2])}  3.1 {pct(r[3])}  ainult-crit {pct(r[4])}")
