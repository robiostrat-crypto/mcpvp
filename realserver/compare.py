"""Compare a real-server duel log (realserver/duel.js) with what env.py computes for the same hits.

  python realserver/compare.py realserver/duel.jsonl

For every hit of SimA on SimB it checks against the SERVER's answer:
  - knockback: the entity_velocity packet B got vs env.py's takeKnockback on B's server velocity (horizontal 0,
    vertical = last position delta B sent, + its onGround flag), base 0.4 away from A, +0.5 along A's facing on a sprint hit;
  - damage: B's health drop vs SWORD_DMG * (0.2 + 0.8 c^2) * (1.5 if crit), armor applied, i-frames;
  - crit: the server's crit particles vs env.py's rule (charge > 0.9, in the air, fell, not sprinting).
Mineflayer's own movement physics is NOT vanilla, so movement is not compared here (games.jsonl covers it).
"""
import json, math, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from env import SWORD_DMG, SWORD_COOLDOWN, KB_BASE, KB_SPRINT, armor_reduce  # noqa: E402


def take_kb(v, s, dx, dz, g):
    vy = min(0.4, v[1] / 2 + s) if g else v[1]
    return np.array([v[0] / 2 + s * dx, vy, v[2] / 2 + s * dz])


def trials(path):
    cur, key = [], None
    for line in open(path):
        r = json.loads(line)
        k = r["trial"]["i"]
        if key is not None and k != key:
            yield cur
            cur = []
        key = k
        cur.append(r)
    if cur:
        yield cur


def main(path):
    rows = defaultdict(list)
    n_hits = 0
    for recs in trials(path):
        T = recs[0]["trial"]
        hp = 20.0
        last_dmg, hurt_until = 0.0, -1
        hit_idx = [i for i, r in enumerate(recs) if r["atk"]]
        for j, i in enumerate(hit_idx):
            r = recs[i]
            atk = r["atk"]
            n_hits += 1
            charge = min((atk["charge_ticks"] + 0.5) / SWORD_COOLDOWN, 1.0)
            # the client attacks before it moves in a tick (env.py: _click before movement), so the server judges
            # the crit on the previous tick's movement; duel.js logs A after this tick's move -> use the record before
            pa = recs[i - 1]["A"] if i else r["A"]
            crit_sim = charge > 0.9 and not pa["g"] and pa["fell"] and not atk["sprint"]
            # events that followed this hit (until the next hit, max 6 ticks)
            end = hit_idx[j + 1] if j + 1 < len(hit_idx) else len(recs)
            win = recs[i:min(end, i + 6)]
            evB = [e for w in win for e in w["evB"]]
            evA = [e for w in win for e in w["evA"]]
            # only knockback that came with damage (players pushing each other also send velocity packets)
            kbs, hit_seen = [], False
            for w in win:
                hit_seen |= any(e["type"] == "dmg_event" for e in w["evB"])
                kbs += [e for e in w["evB"] if e["type"] == "kb" and hit_seen]
            crit_real = any(e["type"] == "crit_fx" for e in evA + evB)
            # health drop of the hit (first drop; a hit inside i-frames lowers health without a damage event)
            hp_before, dmg_real = r["B"]["hp"], 0.0
            for e in evB:
                if e["type"] == "hp":
                    if e["hp"] < hp_before - 1e-3:
                        dmg_real = hp_before - e["hp"]
                        break
                    hp_before = e["hp"]
            # sim damage with i-frames (hurt 10 ticks after a fresh hit)
            dmg = SWORD_DMG * (0.2 + 0.8 * charge ** 2) * (1.5 if crit_sim else 1.0)
            invul = r["tick"] < hurt_until
            eff = max(dmg - last_dmg, 0) if invul else dmg
            dmg_sim = armor_reduce(eff) if eff > 0 else 0.0
            if not invul:
                last_dmg, hurt_until = dmg, r["tick"] + 10
            elif eff > 0:
                last_dmg = max(dmg, last_dmg)
            tag = ("2nd" if j else "1st") + ("/sprint" if atk["sprint"] else "") + ("/crit" if crit_real else "") + \
                  ("/iframe" if invul else "")
            rows["dmg"].append((tag, dmg_real, dmg_sim))
            rows["crit"].append((tag, crit_real, crit_sim, atk))
            if kbs and not invul:
                k = kbs[0]
                if k["srv_d"] is None:
                    continue
                a, b = np.array(r["A"]["pos"]), np.array(r["B"]["pos"])
                d = b - a
                dh = math.hypot(d[0], d[2]) + 1e-6
                yaw = r["A"]["yaw"]
                # env.py: horizontal server velocity 0, vertical = last movement the client sent
                v = take_kb(np.array([0.0, k["srv_d"][1], 0.0]), KB_BASE, d[0] / dh, d[2] / dh, k["srv_g"])
                if atk["sprint"] and charge > 0.9:
                    v = take_kb(v, KB_SPRINT, -math.sin(yaw), -math.cos(yaw), k["srv_g"])
                rows["kb"].append((tag, np.array(k["v"]), v, T["b_mode"]))

    print(f"hits: {n_hits}")
    kb = rows["kb"]
    if kb:
        real = np.array([x[1] for x in kb]); sim = np.array([x[2] for x in kb])
        err = sim - real
        print(f"\nKNOCKBACK ({len(kb)} packets)  real |h| mean {np.hypot(real[:, 0], real[:, 2]).mean():.3f}"
              f"  sim {np.hypot(sim[:, 0], sim[:, 2]).mean():.3f}")
        print(f"  abs error  x {np.abs(err[:, 0]).mean():.4f}  y {np.abs(err[:, 1]).mean():.4f}  z {np.abs(err[:, 2]).mean():.4f}"
              f"   (median h {np.median(np.hypot(err[:, 0], err[:, 2])):.4f})")
        for grp in sorted({x[0] for x in kb} | {"b:" + x[3] for x in kb}):
            sel = [i for i, x in enumerate(kb) if x[0] == grp or "b:" + x[3] == grp]
            e = err[sel]
            print(f"  {grp:22s} n={len(sel):4d}  |err| h {np.hypot(e[:, 0], e[:, 2]).mean():.4f}  y {np.abs(e[:, 1]).mean():.4f}"
                  f"   real h {np.hypot(real[sel, 0], real[sel, 2]).mean():.3f} y {real[sel, 1].mean():.3f}")
        worst = np.argsort(-np.abs(err).sum(1))[:5]
        print("  worst:", *[f"\n    {kb[i][0]} {kb[i][3]} real {np.round(real[i], 3)} sim {np.round(sim[i], 3)}" for i in worst])
    dm = rows["dmg"]
    if dm:
        e = np.array([x[1] - x[2] for x in dm])
        print(f"\nDAMAGE ({len(dm)} hits)  mean |real - sim| {np.abs(e).mean():.3f} HP, exact (<0.05) {np.mean(np.abs(e) < 0.05):.0%}")
        for grp in sorted({x[0] for x in dm}):
            sel = [i for i, x in enumerate(dm) if x[0] == grp]
            print(f"  {grp:22s} n={len(sel):4d}  real {np.mean([dm[i][1] for i in sel]):.2f}  sim {np.mean([dm[i][2] for i in sel]):.2f}"
                  f"  |err| {np.abs(e[sel]).mean():.3f}")
    cr = rows["crit"]
    if cr:
        agree = np.mean([x[1] == x[2] for x in cr])
        fp = sum(1 for x in cr if x[2] and not x[1]); fn = sum(1 for x in cr if x[1] and not x[2])
        print(f"\nCRIT  agreement {agree:.1%}  (sim crit, server not: {fp}; server crit, sim not: {fn}; server crits {sum(x[1] for x in cr)})")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "realserver/duel.jsonl")
