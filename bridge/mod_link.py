"""Drop-in replacement for bridge/bot.js that drives a REAL Minecraft client (Fabric pvpbot mod, botclient/).

Same stdin/stdout protocol as bot.js (play.py does not notice the difference):
  stdout: one state JSON per tick {my, op, terrain, ev} + events {"event": "reset"|"round_end"}
  stdin : action [fwd, strafe, jump, sprint, attack, yawIdx, yawDelta] or {"chat": ..., "whisper": bool}
The mod sends its state every client tick and waits <=40 ms for the action (lockstep).
Angles: the mod uses "sim" yaw (rad, = MC yaw + 90 deg), bot.js/the policy use Mineflayer yaw (= pi - MC yaw).
"""
import json, math, os, socket, struct, sys, time

PORT = int(sys.argv[sys.argv.index("--mod-port") + 1]) if "--mod-port" in sys.argv else 5007
YAW_DELTAS = [math.radians(d) for d in (-40, -15, -5, -1.5, 0, 1.5, 5, 15, 40)]
OFFS = [(f, r) for f in (-2, -1, 0, 1, 2) for r in (-2, -1, 0, 1, 2)]
SWORD_CD = 12.5
log = lambda *m: print("[mod]", *m, file=sys.stderr, flush=True)
wrap = lambda a: (a + math.pi) % (2 * math.pi) - math.pi
mf_yaw = lambda sim: wrap(1.5 * math.pi - sim)   # sim yaw -> Mineflayer yaw


def rcon(cmds, pw="pvpbot"):  # coach messages: the client cannot chat from here, the server can
    try:
        s = socket.create_connection(("localhost", 25575), timeout=2)
        def pkt(i, t, body):
            b = struct.pack("<ii", i, t) + body.encode() + b"\0\0"
            s.sendall(struct.pack("<i", len(b)) + b); s.recv(4096)
        pkt(1, 3, pw)
        for c in cmds: pkt(2, 2, c)
        s.close()
    except OSError as e:
        log("rcon", e)


def connect():
    while True:
        try:
            s = socket.create_connection(("127.0.0.1", PORT), timeout=5)
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            s.settimeout(None)
            log("connected to the bot client on port", PORT)
            return s
        except OSError:
            log("waiting for the bot client (python botclient/launch.py) ...")
            time.sleep(3)


sock = connect()
rf = sock.makefile("r", encoding="utf-8")
send_mod = lambda m: sock.sendall((json.dumps(m) + "\n").encode())
send_mod({"cmd": "config", "player": "", "human": False})
out = lambda m: (sys.stdout.write(json.dumps(m) + "\n"), sys.stdout.flush())

pitch = 0.0
prev = dict(my_hurt=0, op_hurt=0, dead=False, op_dead=False, op_name=None)
since_atk = SWORD_CD


def read_action():
    """Read stdin until an action array arrives; chat lines go to the opponent via RCON."""
    while True:
        line = sys.stdin.readline()
        if not line: sys.exit(0)
        try: m = json.loads(line)
        except ValueError: continue
        if isinstance(m, list): return m
        if isinstance(m, dict) and isinstance(m.get("chat"), str):
            txt = json.dumps({"text": "[RLBot] " + m["chat"], "color": "aqua"})
            who = prev["op_name"] if m.get("whisper") and prev["op_name"] else "@a"
            rcon([f"tellraw {who} {txt}"])


for line in rf:
    try: msg = json.loads(line)
    except ValueError: continue
    a = msg.get("a") or {}
    me, op = a.get("self"), a.get("enemy")
    if not me: continue
    if msg.get("fresh"): out({"event": "reset"})
    dead = bool(me.get("dead"))
    if dead and not prev["dead"]: out({"event": "round_end", "winner": "op"})
    op_dead = bool(msg.get("player_dead"))
    if op_dead and not prev["op_dead"]: out({"event": "round_end", "winner": "me"})
    if not dead and prev["dead"]: out({"event": "reset"})  # respawned
    prev["dead"], prev["op_dead"] = dead, op_dead
    if op is None or dead:
        if prev["op_name"] is not None: out({"event": "reset"})
        prev["op_name"] = None
        send_mod({"action": [0] * 9})
        continue
    if op.get("name") != prev["op_name"]:
        prev["op_name"] = op.get("name"); out({"event": "reset"})

    yaw = mf_yaw(me["yaw"])
    px, py, pz = me["pos"]
    # terrain: 5x5 points around me in my facing frame (bot.js groundHeight), from the mod's 11x11 column tops
    grid = me.get("grid", {})
    h = grid.get("h") if isinstance(grid, dict) else grid
    cx, cz = math.floor(px), math.floor(pz)
    s, c = math.sin(yaw), math.cos(yaw)
    terrain = []
    for f, r in OFFS:
        x, z = px - s * f + c * r, pz - c * f - s * r
        i, j = math.floor(x) - cx + 5, math.floor(z) - cz + 5
        top = h[i][j] if h and 0 <= i < len(h) and 0 <= j < len(h[i]) else py - 3
        terrain.append(max(-3.0, min(4.0, top - py)) if top > math.floor(py) - 4 else -3.0)

    my_hurt, op_hurt = int(me.get("hurt", 0)), int(op.get("hurt", 0))
    ev = {"op_swing": 1 if op.get("since", 99) == 0 else 0,
          "op_hit_me": 1 if my_hurt > prev["my_hurt"] else 0,
          "me_hit_op": 1 if op_hurt > prev["op_hurt"] else 0}
    prev["my_hurt"], prev["op_hurt"] = my_hurt, op_hurt
    hp = op.get("hp")
    out({
        "my": {"pos": me["pos"], "vel": me["vel"], "yaw": yaw, "hp": me["hp"], "cd": me.get("cd", 1.0),
               "ground": 1 if me.get("on_ground") else 0, "sprint": 1 if me.get("sprinting") else 0,
               "hurt": my_hurt / 10, "sat": me.get("sat", 5.0),
               "ping": float(msg.get("ping", 50))},
        "op": {"pos": op["pos"], "vel": op["vel"], "yaw": mf_yaw(op["yaw"]), "pitch": op.get("pitch", 0.0),
               "name": op.get("name"), "hp": hp or 0, "hp_known": 1 if hp else 0, "cd": op.get("cd", 1.0),
               "ground": 1 if op.get("on_ground") else 0, "sprint": 1 if op.get("sprinting") else 0,
               "hurt": op_hurt / 10},
        "terrain": terrain, "ev": ev})

    act = read_action()
    fwd, strafe, jump, sprint, attack, yaw_idx = (int(x) for x in act[:6])
    human = len(act) > 6 and isinstance(act[6], (int, float)) and math.isfinite(act[6])
    d_mf = act[6] if human else YAW_DELTAS[yaw_idx]
    # pitch: a rule tracks the opponent's chest (as in bot.js), smooth + a little noise in human mode
    ox, oy, oz = op["pos"]
    tgt = math.atan2(oy + 1.0 - (py + 1.62), math.hypot(ox - px, oz - pz))
    cur = me.get("pitch", 0.0)
    pitch = cur + 0.3 * (tgt - cur) + (os.urandom(1)[0] / 255 - 0.5) * 0.02 if human else tgt
    mod_act = [{2: 1, 0: 2}.get(fwd, 0), {2: 1, 0: 2}.get(strafe, 0), jump, 1 if sprint and fwd == 2 else 0,
               4, 4, attack, 0, 0]
    send_mod({"action": mod_act, "turn": [-d_mf, pitch - cur]})
