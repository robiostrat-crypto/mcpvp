"""Local improvement pipeline (runs in the background on the user's PC).

Stage 1 (already running): fine-tune at humanizer level "tipp" -> checkpoints_tipp
Stage 2: fine-tune at level "kiire" (faster reaction) with LAN ping 0-120 ms -> checkpoints_kiire
After each stage: pick the best archived checkpoint by a head-to-head vs the current model (same level for
both, so only the policy differs) + the human-bot eval; the sparring model is replaced only if it is better.
"""
import glob, json, os, shutil, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
MODEL = "model/pvp_bot_human.pt"
log = lambda *m: print(time.strftime("%H:%M"), *m, flush=True)


def running(pattern):
    out = subprocess.run(["powershell", "-NoProfile", "-Command",
                          f"(Get-CimInstance Win32_Process -Filter \"name='python.exe'\" | ? {{ $_.CommandLine -match '{pattern}' }}).Count"],
                         capture_output=True, text=True).stdout.strip()
    return out not in ("", "0")


def train_alive(logf):
    """Training writes a line every few seconds; quiet for 3 min = finished (or died)."""
    return os.path.exists(logf) and time.time() - os.path.getmtime(logf) < 180


def archive_while(out, logf, every=300):
    hist = os.path.join(out, "history"); os.makedirs(hist, exist_ok=True)
    last = 0
    time.sleep(60)
    while train_alive(logf):
        p = os.path.join(out, "latest.pt")
        if os.path.exists(p) and os.path.getmtime(p) != last and time.time() - last > every:
            last = os.path.getmtime(p)
            shutil.copy(p, os.path.join(hist, time.strftime("%m%d_%H%M%S") + ".pt"))
        time.sleep(30)
    f = os.path.join(out, "final.pt")
    if os.path.exists(f): shutil.copy(f, os.path.join(hist, "zz_final.pt"))


def duel(a_path, b_path, level, games=600, seed=11, level_b=None):
    from train import Policy
    from env import PvPEnv
    a = Policy.load(a_path); a.level = level; a._hz = None
    b = Policy.load(b_path); b.level = level_b or level; b._hz = None
    env = PvPEnv(300, seed=seed); o0, o1 = env.obs(0), env.obs(1); w = l = dn = 0
    while dn < games:
        o0, o1, _, d, info = env.step(a.env_action(o0, True), b.env_action(o1, True))
        w += info["win0"].sum(); l += info["win1"].sum(); dn += d.sum()
    return float(w / dn), float(l / dn)


def pick(out, level, ref_level=None):
    """ref_level: the level the current model plays at (its own best), so a new level must really be better."""
    files = sorted(glob.glob(os.path.join(out, "history", "*.pt")))
    cands = files[-6:]  # the end of the run (lowest entropy, most trained)
    best, best_s = None, 0.0
    for f in cands:
        w, l = duel(f, MODEL, level, level_b=ref_level)
        log(f"{os.path.basename(f)} @{level} vs current model @{ref_level or level}: {w:.2f}/{l:.2f}")
        if w - l > best_s: best, best_s = f, w - l
    if best is None:
        log("no checkpoint beats the current model -> keep it"); return False
    from train import Policy, evaluate
    import human  # human-bot check: must stay >= 90 % on average
    os.environ["AGENT_LEVEL"] = level
    net = Policy.load(best); net.level = level
    ev = evaluate(net, episodes=300)
    hb = np.mean([w for k, (w, l) in ev.items() if not k.startswith("R")])
    log("eval", {k: round(w, 2) for k, (w, l) in ev.items()}, "human-bots", round(hb, 3))
    if hb < 0.9:
        log("worse vs human bots -> keep the current model"); return False
    os.makedirs("model/old", exist_ok=True)
    shutil.copy(MODEL, f"model/old/pvp_bot_human_{time.strftime('%m%d_%H%M')}.pt")
    shutil.copy(best, MODEL)
    log("NEW MODEL", best, "margin", round(best_s, 3))
    return True


def train(out, level, steps, ping=None, **extra):
    env = dict(os.environ, AGENT_LEVEL=level, HB_LEVEL=level, TRAIN_ROBO="1", TORCH_THREADS="3", **extra)
    if ping: env["SIM_PING"] = ping
    cmd = [sys.executable, "train.py", "--human", "--resume", MODEL, "--device", "cuda", "--steps", str(steps),
           "--lr", "1e-4", "--ent-coef", "0.003", "--ent-final", "0.002", "--bc-steps", "0",
           "--eval-every", "200", "--out", out]
    subprocess.Popen(cmd, env=env, stdout=open(f"train_{os.path.basename(out)}.log", "w"), stderr=subprocess.STDOUT)
    time.sleep(20)


def restart_bot(level):
    """Set the sparring level for the new model. The user starts the bot (start_bot.bat) themselves:
    never open Minecraft from here (user, 2026-12-03)."""
    json.dump({"level": level, "max": level}, open("sparring_level.json", "w"))
    log("sparring level set to", level, "(takes effect at the next start_bot.bat)")


if __name__ == "__main__":
    if "--stage2-only" not in sys.argv:
        log("stage 1: waiting for checkpoints_tipp")
        archive_while("checkpoints_tipp", "train_tipp.log")
        if pick("checkpoints_tipp", "tipp"): restart_bot(1.5)
        log("stage 2: level kiire, ping 0-120")
        train("checkpoints_kiire", "kiire", 150e6, ping="0,120")
    if "--stage4" in sys.argv:
        # stage 4: vanilla friction order fix (sprint-jumping was ~60% too fast in the air, measured against
        # games.jsonl) -> retrain at tipp so only the physics changes; no jump cost needed
        log("stage 4: tipp, ping 0-120, vanilla jump friction")
        train("checkpoints_v4", "tipp", 100e6, ping="0,120")
        archive_while("checkpoints_v4", "train_checkpoints_v4.log")
        if pick("checkpoints_v4", "tipp"): restart_bot(1.5)
        log("done"); sys.exit()
    if "--stage3" in sys.argv:
        # stage 3: vanilla sprint knockback fix + combo opponent + jump cost (the bot jumped ~90% of the time and
        # got comboed in the air by the user); faster reaction and LAN ping as in stage 2
        log("stage 3: kiire, ping 0-120, JUMP_COST 0.01, combo bots")
        train("checkpoints_v3", "kiire", 150e6, ping="0,120", JUMP_COST="0.01")
        archive_while("checkpoints_v3", "train_checkpoints_v3.log")
        if pick("checkpoints_v3", "kiire", ref_level="tipp"): restart_bot(2.0)
        log("done"); sys.exit()
    archive_while("checkpoints_kiire", "train_checkpoints_kiire.log")
    if pick("checkpoints_kiire", "kiire", ref_level="tipp"): restart_bot(2.0)
    log("done")
