"""Human-likeness score 0-100 for a policy, from its behaviour in the simulator.
Usage: python humanlike.py checkpoints/final.pt [--style aggro]

Each metric is mapped to 0-100 (100 = inside the typical human range) and the score is
their mean. The human ranges are rough reference values for average-to-good PvP players,
NOT fitted to recorded human data, so treat the number as an indicator, not a measurement.

  reaction    decision delay from "opponent (as seen) enters reach while charged" to the
              swing.  human ~3-6 ticks (150-300 ms)          bot: rules fire instantly
  aim error   median angle between crosshair and the opponent you see, in combat.
              human ~3-8 deg while tracking a strafing target
  aim speed   99th percentile turn speed. human close-range tracking rarely > ~360 deg/s
  aim jitter  turn direction reversals per second. human mouse motion is smooth (< ~4/s)
  click std   standard deviation of the time between consecutive swings in combat.
              human >= ~2 ticks (100 ms); a perfectly regular 13-tick rhythm is robotic
  accuracy    hits / swings. human ~50-80 %
  inputs      movement key changes per second. human <= ~8/s
  -- behaviour details (100 inside the human band, falling to 0 outside it) --
  react std   reaction-time spread; humans are inconsistent (>= ~1.5 ticks)
  jump        share of combat time with jump held              human ~15-40 %
  back        share of combat time walking back (S)            human ~10-30 %
  strafe      share of combat time strafing (A/D)              human ~40-75 %
  strafe swap strafe direction changes per second              human ~1-2.2/s
  sprint hit  hits landed while sprinting (w-tap / sprint reset) human ~50-85 %
  crit        critical hits                                    human ~10-60 %
  cps         swings per second in combat                      human ~1.3-4/s
  reach       share of hits from > 2.9 blocks (max reach is 3) human <= ~35 %
  still       share of combat time standing still              human <= ~12 %
  combo       mean length of hit streaks (hits in a row without being hit) human ~1-3
"""
import argparse
import numpy as np
import torch
from env import PvPEnv, I, latest, YAW_DELTAS, HALF_WIDTH, EYE, HEIGHT
from bots import scripted
from train import Policy


def lin(x, bad, good):
    """0 at `bad`, 100 at `good` (either direction), clipped."""
    return float(np.clip((x - bad) / (good - bad), 0, 1) * 100)


def band(x, lo, hi, slack):
    """100 inside [lo, hi], linearly down to 0 at `slack` outside it."""
    d = max(lo - x, x - hi, 0)
    return float(np.clip(1 - d / slack, 0, 1) * 100)


def collect(net, style, n=200, ticks=1500, seed=4):
    rng = np.random.default_rng(seed)
    env = PvPEnv(n, seed=seed)
    o0, o1 = env.obs(0), env.obs(1)
    aim_err, turn, reversals, combat_ticks = [], [], 0, 0
    key_changes = 0
    prev_raw = None
    prev_turn = np.zeros(n)
    ready_since = np.full(n, -1)      # tick when "in reach & charged" started, -1 = not ready
    reactions = []
    last_swing = np.full(n, -1)
    intervals = []
    swings = hits = 0
    jump = back = strafe = swaps = 0
    prev_side = np.ones(n, np.int64)
    sprint_hits = crits = far_hits = 0
    still = 0
    streak = np.zeros(n, int); streaks = []
    for t in range(ticks):
        o = latest(o0)
        dist = o[:, I["dist"]] * 10
        ang = np.arctan2(o[:, I["sin_ang"]], o[:, I["cos_ang"]])
        dy = o[:, I["dy"]] * 2
        reach = np.hypot(np.maximum(dist - HALF_WIDTH, 0),
                         np.maximum(np.maximum(dy - EYE, EYE - (dy + HEIGHT)), 0))
        combat = dist < 4
        raw = net.env_action(o0, greedy=True)
        h = getattr(getattr(net, "_hz", None), "last_h", None)
        if h is not None:
            jump += (combat & (h[:, 2] == 1)).sum()
            back += (combat & (h[:, 0] == 0)).sum()
            strafe += (combat & (h[:, 1] != 1)).sum()
            swaps += (combat & (h[:, 1] != 1) & (prev_side != 1) & (h[:, 1] != prev_side)).sum()
            prev_side = h[:, 1].copy()
        yaw_d = raw[:, 6] if raw.shape[1] > 6 else YAW_DELTAS[raw[:, 5].astype(np.int64)]

        combat_ticks += combat.sum()
        aim_err.extend(np.degrees(np.abs(ang[combat])))
        turn.extend(np.degrees(np.abs(yaw_d[combat])) * 20)
        rev = combat & (np.sign(yaw_d) * np.sign(prev_turn) < 0)
        reversals += rev.sum()
        prev_turn = np.where(yaw_d != 0, yaw_d, prev_turn)
        if prev_raw is not None:
            key_changes += ((raw[:, :4] != prev_raw[:, :4]).sum(1) * combat).sum()
        prev_raw = raw

        ready = (reach <= 3.0) & (o[:, I["my_cd"]] >= 0.95)
        start = ready & (ready_since < 0)
        ready_since[start] = t
        ready_since[~ready] = -1
        sw = raw[:, 4] == 1
        fired = sw & (ready_since >= 0)
        reactions.extend(t - ready_since[fired])
        ready_since[sw] = -1
        cs = sw & combat & (last_swing >= 0)
        intervals.extend(t - last_swing[cs])
        last_swing[sw] = t

        o0, o1, _, d, _ = env.step(raw, scripted(o1, rng, 1.0, style))
        hl = env.hit_log.get(0)
        if hl is not None:
            swings += hl["swing"].sum(); hits += hl["hit"].sum()
            sprint_hits += hl["sprint"].sum(); crits += hl["crit"].sum()
            far_hits += (hl["hit"] & (reach > 2.9)).sum()
            streak += hl["hit"]
        hl1 = env.hit_log.get(1)
        if hl1 is not None:
            broke = hl1["hit"] & (streak > 0)
            streaks.extend(streak[broke]); streak[hl1["hit"]] = 0
        still += (combat & (np.hypot(env.vel[:, 0, 0], env.vel[:, 0, 2]) < 0.02)).sum()
        last_swing[d] = -1; ready_since[d] = -1; prev_turn[d] = 0
        streaks.extend(streak[d & (streak > 0)]); streak[d] = 0
    intervals = np.array([i for i in intervals if i <= 40])  # same exchange only
    secs = combat_ticks / 20
    return dict(
        reaction=float(np.mean(reactions)) if reactions else 0.0,
        aim_err=float(np.median(aim_err)),
        aim_speed=float(np.percentile(turn, 99)),
        jitter=reversals / secs,
        click_std=float(intervals.std()) if len(intervals) else 0.0,
        accuracy=hits / max(swings, 1),
        inputs=key_changes / secs,
        react_std=float(np.std(reactions)) if reactions else 0.0,
        react_min=float(np.percentile(reactions, 5)) if reactions else 0.0,
        jump=jump / max(combat_ticks, 1), back=back / max(combat_ticks, 1),
        strafe=strafe / max(combat_ticks, 1), swaps=swaps / secs,
        sprint_hit=sprint_hits / max(hits, 1), crit=crits / max(hits, 1),
        cps=swings / secs, far=far_hits / max(hits, 1),
        still=still / max(combat_ticks, 1),
        combo=float(np.mean(list(streaks) + list(streak[streak > 0]))) if (len(streaks) or (streak > 0).any()) else 0.0,
    )


def collect_multi(load, styles=("aggro", "strafer"), **kw):
    """Average the measurements over several opponent styles; load() returns a fresh policy."""
    ms = [collect(load(), st, **kw) for st in styles]
    return {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}


def score(m):
    parts = {
        "reaktsioon":       (lin(m["reaction"], 0, 3), f"{m['reaction'] * 50:.0f} ms"),
        "sihtimise viga":   (lin(m["aim_err"], 0, 3), f"{m['aim_err']:.1f}°"),
        "pööramise kiirus": (lin(m["aim_speed"], 900, 360), f"{m['aim_speed']:.0f}°/s"),
        "sihtimise värin":  (lin(m["jitter"], 12, 4), f"{m['jitter']:.1f}/s"),
        "kliki rütm (std)": (lin(m["click_std"], 0, 2), f"{m['click_std'] * 50:.0f} ms"),
        "täpsus":           (lin(m["accuracy"], 1.0, 0.8), f"{m['accuracy'] * 100:.0f}%"),
        "klahvivahetused":  (lin(m["inputs"], 20, 8), f"{m['inputs']:.1f}/s"),
        "reaktsiooni kõikumine": (lin(m["react_std"], 0, 1.5), f"{m['react_std'] * 50:.0f} ms"),
        # bands from the user's real games (see train.py STYLE_LO/HI)
        "hüpe võitluses":   (band(m["jump"], 0.08, 0.28, 0.3), f"{m['jump'] * 100:.0f}%"),
        "tagasi (S)":       (band(m["back"], 0.04, 0.18, 0.3), f"{m['back'] * 100:.0f}%"),
        "strafe":           (band(m["strafe"], 0.55, 0.85, 0.3), f"{m['strafe'] * 100:.0f}%"),
        "strafe vahetus":   (band(m["swaps"], 1.0, 2.2, 0.8), f"{m['swaps']:.2f}/s"),
        "sprindilöök":      (band(m["sprint_hit"], 0.60, 0.90, 0.4), f"{m['sprint_hit'] * 100:.0f}%"),
        "kriitiline löök":  (band(m["crit"], 0.1, 0.35, 0.3), f"{m['crit'] * 100:.0f}%"),
        "klikid sekundis":  (band(m["cps"], 1.3, 4.0, 1.5), f"{m['cps']:.1f}/s"),
        "kauged löögid":    (band(m["far"], 0.0, 0.35, 0.3), f"{m['far'] * 100:.0f}%"),
        "seisab paigal":    (band(m["still"], 0.0, 0.12, 0.2), f"{m['still'] * 100:.0f}%"),
        "kombo pikkus":     (band(m["combo"], 1.0, 3.0, 2.0), f"{m['combo']:.1f} lööki"),
    }
    return np.mean([p[0] for p in parts.values()]), parts


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--style", default="both", help="aggro, strafer, ... or both (= aggro + strafer averaged)")
    args = ap.parse_args()
    if args.style == "both":
        total, parts = score(collect_multi(lambda: Policy.load(args.ckpt)))
    else:
        total, parts = score(collect(Policy.load(args.ckpt), args.style))
    for k, (sc, val) in parts.items():
        print(f"  {k:22s} {val:>9s}   {sc:5.0f}/100")
    print(f"INIMLIKKUS: {total:.0f}/100")
