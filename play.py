"""Run a trained policy in a real Minecraft server through Mineflayer.

  python play.py checkpoints/final.pt --host localhost --port 25565 --name RLBot [--target Steve]
  python play.py scripted:aggro --name Dummy       # scripted bot, for testing the bridge

The Node process (bridge/bot.js) streams the observable state every tick; this script
turns it into the same observation the simulator produces (incl. frame stacking),
runs the policy and sends the raw action back.
"""
import argparse, json, math, os, subprocess, sys, time
import numpy as np
from env import build_frame, FRAMES, FRAME_DIM, OBS_DIM

HERE = os.path.dirname(os.path.abspath(__file__))


def frame_from_state(st):
    m, o = st["my"], st["op"]
    a = lambda v: np.asarray([v], np.float32)
    return build_frame(
        a(m["pos"]), a(m["vel"]), a(m["yaw"]), a(m["hp"]), a(m["cd"]), a(m["ground"]),
        a(m["sprint"]), a(m["hurt"]),
        a(o["pos"]), a(o["vel"]), a(o["yaw"]), a(o["hp"]), a(o["hp_known"]), a(o["cd"]),
        a(o["ground"]), a(o["sprint"]), a(o["hurt"]),
        np.asarray([st["terrain"]], np.float32), a(m.get("sat", 0.0)), a(m.get("ping", 50.0)))[0]


REACH = 3.0          # vanilla entity interaction range (eye -> hitbox)
HALF_W = 0.3


def can_hit(st, act):
    """Would this click land right now? Vanilla: crosshair ray from the eye must hit the opponent's hitbox
    within 3 blocks. Uses the current (not reaction-delayed) state and the yaw after this tick's turn."""
    m, o = st["my"], st["op"]
    dx, dz = o["pos"][0] - m["pos"][0], o["pos"][2] - m["pos"][2]
    d = math.hypot(dx, dz)
    if d - HALF_W > REACH - 0.05: return False
    yaw = m["yaw"] + (act[6] if len(act) > 6 else 0.0)
    want = math.atan2(-dx, -dz)                        # Mineflayer yaw: 0 faces -Z
    err = abs((yaw - want + math.pi) % (2 * math.pi) - math.pi)
    return err <= math.atan2(HALF_W + 0.05, max(d, 0.5))


def make_policy(spec, sample=False, level="keskmine"):
    if spec.startswith("scripted"):
        from bots import scripted
        style = spec.split(":")[1] if ":" in spec else "aggro"
        rng = np.random.default_rng()
        return lambda obs: scripted(obs, rng, 1.0, style)
    from train import Policy
    net = Policy.load(spec)
    net.level = level
    print(f"loaded {spec} (mode {net.mode})", file=sys.stderr)
    f = lambda obs: net.env_action(obs, greedy=not sample)
    f.net = net
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("policy", help="checkpoint path or scripted:<style>")
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", default="25565")
    ap.add_argument("--name", default="RLBot")
    ap.add_argument("--target", default=None, help="player name to fight (default: nearest)")
    ap.add_argument("--auth", default="offline", help="offline or microsoft")
    ap.add_argument("--version", default=None, help="force MC version (default: auto)")
    ap.add_argument("--sample", action="store_true", help="sample actions instead of taking the most likely one")
    ap.add_argument("--log", default=None, help="write per-tick states to this jsonl file")
    ap.add_argument("--level", default="auto",
                    help="auto (adapts so you win ~50%%), algaja/kerge/keskmine/raske, or a number 0..1")
    ap.add_argument("--coach", action="store_true",
                    help="analyse YOUR play each round: tips in chat + coach_report.html")
    ap.add_argument("--coach-chat", default="whisper", choices=["whisper", "chat", "off"])
    ap.add_argument("--client", default="mineflayer", choices=["mineflayer", "mod"],
                    help="mod = the bot plays in a real Minecraft client (start it with python botclient/launch.py)")
    ap.add_argument("--mod-port", type=int, default=5007)
    args = ap.parse_args()

    state_path = os.path.join(HERE, "sparring_level.json")
    adaptive = args.level == "auto"
    if adaptive:
        # "max" = the level the model was fine-tuned for; above it the policy gets weaker, not stronger
        max_level = 1.5
        try:
            st = json.load(open(state_path)); level = float(st["level"]); max_level = float(st.get("max", 1.5))
        except (OSError, ValueError, KeyError): level = 0.3
        level = min(level, max_level)
    else:
        try: level = float(args.level)
        except ValueError: level = args.level
    policy = make_policy(args.policy, args.sample, level)
    net = getattr(policy, "net", None)
    rounds = 0
    coach = None
    if args.coach:
        import coach as C
        coach = C.Coach(args.target)
    cmd = ["node", os.path.join(HERE, "bridge", "bot.js"), "--host", args.host, "--port", args.port,
           "--name", args.name, "--auth", args.auth]
    if args.target: cmd += ["--target", args.target]
    if args.version: cmd += ["--version", args.version]
    if args.client == "mod":  # real Minecraft client (botclient/launch.py) instead of Mineflayer
        cmd = [sys.executable, os.path.join(HERE, "bridge", "mod_link.py"), "--mod-port", str(args.mod_port)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    logf = open(args.log, "a") if args.log else None  # append: restarts must not wipe recorded games

    stack = None
    last_bad = None
    ticks, t0 = 0, time.time()
    for line in proc.stdout:
        msg = json.loads(line)
        if msg.get("event") == "round_end":
            if adaptive and net is not None:
                # bot won -> easier, you won -> harder; big steps first, then fine-tune
                rounds += 1
                step = 0.08 if rounds <= 6 else 0.04
                level = float(np.clip(level + (step if msg["winner"] == "op" else -step), 0, max_level))  # >1 = above "raske"
                net.level = level
                if net._hz is not None: net._hz.set_level(level)
                json.dump({"level": level, "max": max_level}, open(state_path, "w"))
                print(f"[play] adaptive difficulty -> {level:.2f}", file=sys.stderr, flush=True)
            if coach:
                r = coach.finish(msg["winner"])
                if r:
                    r["level"] = level if isinstance(level, float) else None
                    r["level100"] = round(level * 100) if isinstance(level, float) else None
                    C.print_report(r)
                    C.save_round(r)
                    if args.coach_chat != "off":
                        for l in C.chat_lines(r):
                            proc.stdin.write(json.dumps({"chat": l, "whisper": args.coach_chat == "whisper"}) + "\n")
                        proc.stdin.flush()
            continue
        if msg.get("event") == "reset":
            stack = None
            continue
        if coach:
            coach.update(msg)
        fr = frame_from_state(msg)
        if not np.isfinite(fr).all():  # e.g. a field the server did not send yet
            from env import FEATURES
            bad = [FEATURES[i] for i in np.nonzero(~np.isfinite(fr))[0]]
            if bad != last_bad:
                print(f"[play] non-finite observation fields replaced with 0: {bad}", file=sys.stderr, flush=True)
                last_bad = bad
            fr = np.nan_to_num(fr, nan=0.0, posinf=0.0, neginf=0.0)
        stack = np.tile(fr, (FRAMES, 1)) if stack is None else np.vstack([stack[1:], fr])
        obs = stack.reshape(1, OBS_DIM)
        hz = getattr(net, "_hz", None) if net is not None else None
        sc_before = float(hz.since_click[0]) if hz is not None and hz.since_click is not None else None
        act = policy(obs)[0]
        msg_act = [int(x) for x in act[:6]] + ([float(act[6])] if len(act) > 6 else [])
        policy_click = msg_act[4]
        if msg_act[4] == 1 and not can_hit(msg, msg_act):
            # the click would hit air (the brain decided on a ~150 ms old view and you moved): a player sees
            # the miss coming and holds the click, so keep the charge instead of wasting the cooldown
            msg_act[4] = 0
            if sc_before is not None: hz.since_click[0] = sc_before + 1
        proc.stdin.write(json.dumps(msg_act) + "\n")
        proc.stdin.flush()
        if logf:
            logf.write(json.dumps({"state": msg, "action": msg_act, "policy_click": policy_click}) + "\n")
        ticks += 1
        if ticks % 200 == 0:
            print(f"[play] {ticks} ticks, {ticks/(time.time()-t0):.1f} ticks/s, "
                  f"hp {msg['my']['hp']:.1f} vs {msg['op']['hp']:.1f} "
                  f"dist {np.linalg.norm(np.subtract(msg['op']['pos'], msg['my']['pos'])):.1f}",
                  file=sys.stderr, flush=True)
    proc.wait()


if __name__ == "__main__":
    main()

