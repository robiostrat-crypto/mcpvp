"""Collect training progress from the logs into progress.json (for the live web page)."""
import json, re, os, time, glob
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = [("Põhitreening", "train_human.log", 0.0), ("Jätkutreening", "train_h2.log", None)] + \
    [(f"Tugevad vastased {i + 1}", os.path.basename(p), None) for i, p in enumerate(sorted(glob.glob(os.path.join(HERE, "train_h3_*.log"))))] + \
    [("Uus füüsika (punkt 5)", "checkpoints_p5.log", None), ("Uus füüsika 2", "checkpoints_p6.log", None), ("GitHub treening", "checkpoints_gh.log", None)]

style_last = {}
TEST_ONLY = {"Raggro", "Rstrafer", "Rjumper", "PROhuman"}


def parse(path):
    upd, evals = [], []
    if not os.path.exists(path): return upd, evals
    last_steps = 0
    for line in open(path):
        m = re.match(r"upd (\d+)/(\d+) ([\d.]+)M sps ([\d,]+) ret (\S+) win (\S+) loss (\S+) ent (\S+) ELO agent (\d+)", line)
        if m:
            u, tot, st, sps, ret, w, l, ent, elo = m.groups()
            last_steps = float(st)
            upd.append(dict(u=int(u), tot=int(tot), steps=float(st), sps=int(sps.replace(",", "")),
                            win=float(w), loss=float(l), ent=float(ent), elo=int(elo)))
        elif "EVAL" in line:
            per = {k: float(w) for k, w, _ in re.findall(r"(\w+) ([\d.]+)/([\d.]+)", line)}
            perl = {k: [float(w), float(l)] for k, w, l in re.findall(r"(\w+) ([\d.]+)/([\d.]+)", line)}
            # the web page shows only opponents the bot trains against (perfect-aim aimbots are test-only)
            per = {k: v for k, v in per.items() if k not in TEST_ONLY}
            perl = {k: v for k, v in perl.items() if k not in TEST_ONLY}
            mean = float(np.mean(list(per.values()))) if per else None
            evals.append(dict(steps=last_steps, mean=mean, per=per, perl=perl))
        elif line.startswith("  MIX "):
            mix = dict(re.findall(r"(\S+) ([\d.]+)", line[6:]))
            if evals: evals[-1]["mix"] = {k: float(v) for k, v in mix.items()}
        elif line.startswith("  STYLE "):
            st = re.findall(r"(\w+) ([\d.]+)/([\d.]+) l([+-][\d.]+)", line)
            if st: style_last[path] = {k: float(v) for k, v, _, _ in st}
        elif line.startswith("  WINP "):
            if evals: evals[-1]["winp"] = {k: float(v) for k, v in re.findall(r"(\S+) ([\d.]+)", line[7:])}
    return upd, evals

out = dict(updated=time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), runs=[])
offset = 0.0
for name, log, _ in RUNS:
    upd, evals = parse(os.path.join(HERE, log))
    if not upd: continue
    last = upd[-1]
    running = (time.time() - os.path.getmtime(os.path.join(HERE, log))) < 120 and last["u"] < last["tot"]
    total_steps = last["steps"] / last["u"] * last["tot"]
    eta = (total_steps - last["steps"]) * 1e6 / max(last["sps"], 1) / 60
    m = re.match(r"train_h3_(\d{8})\.log", log)
    if m:  # 2 h segments: end = start + 120 min
        import calendar
        t0 = calendar.timegm(time.strptime(time.strftime("%Y") + m.group(1), "%Y%m%d%H%M"))
        eta = max(0.0, (t0 + 7200 - time.time()) / 60)
        if running: total_steps = last["steps"] + eta * 60 * last["sps"] / 1e6
    out["runs"].append(dict(
        name=name, running=running, steps=last["steps"], total=round(total_steps, 1), sps=last["sps"],
        eta_min=round(eta, 1) if running else 0,
        sps_x=0, elo=last["elo"], ent=last["ent"],
        curve=[dict(s=round(offset + e["steps"], 1), w=e["mean"]) for e in evals if e["mean"] is not None],
        elo_curve=[dict(s=round(offset + x["steps"], 1), e=x["elo"]) for x in upd[::10]],
        last_eval=evals[-1]["per"] if evals else {},
        opponents=evals[-1].get("perl", {}) if evals else {},
        mix=next((e["mix"] for e in reversed(evals) if "mix" in e), {}),
        winp=next((e["winp"] for e in reversed(evals) if "winp" in e), {}),
        train_win=last["win"], train_loss=last["loss"]))
    offset += last["steps"]
xs = sorted(glob.glob(os.path.join(HERE, "train_x_*.log")))
if xs:
    xu, _ = parse(xs[-1])
    if xu:
        out["exploiter"] = dict(steps=xu[-1]["steps"], win=xu[-1]["win"], loss=xu[-1]["loss"], sps=xu[-1]["sps"])
        if out["runs"] and out["runs"][-1]["running"] and time.time() - os.path.getmtime(xs[-1]) < 120:
            out["runs"][-1]["sps_x"] = xu[-1]["sps"]
if out["runs"]:
    out["style"] = style_last.get(os.path.join(HERE, [l for n, l, _ in RUNS if n == out["runs"][-1]["name"]][0]), {})
bs = os.path.join(HERE, "bot_stats.json")
if os.path.exists(bs):
    out["bot_stats"] = json.load(open(bs))
hl = os.path.join(HERE, "humanlike_final.txt")
if os.path.exists(hl):
    out["final"] = open(hl).read()[-3000:]
json.dump(out, open(os.path.join(HERE, "progress.json"), "w"))
print(json.dumps({k: v for k, v in out.items() if k != "runs"})[:200], [(r["name"], r["steps"], r["running"], r["eta_min"]) for r in out["runs"]])
