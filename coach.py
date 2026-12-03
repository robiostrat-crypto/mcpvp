"""PvP coach: watches YOUR play while you fight the bot and tells you what to improve.

Fed by play.py with every tick the bridge sends (the bot sees you as "op"). After each round
(someone dies) it prints a report, whispers the top tips to you in game, appends the round to
coach_history.json and rewrites coach_report.html (all rounds + your progress over time).

  python coach.py report            # rebuild the HTML report from coach_history.json
  python coach.py report --last 20  # only the last 20 rounds

Everything is measured from what the bot's client sees, so values are approximate
(positions are ~1 ping old, velocities come from position changes).
"""
import json, math, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
HISTORY = os.path.join(HERE, "coach_history.json")
REPORT = os.path.join(HERE, "coach_report.html")
COOLDOWN = 12.5
COMBAT = 4.5          # blocks: "in a fight"
EXCHANGE_GAP = 40     # ticks without hits -> new exchange


def facing(yaw):
    # mineflayer convention: yaw 0 looks to -z, increases counter-clockwise
    return np.array([-math.sin(yaw), -math.cos(yaw)])


class Coach:
    def __init__(self, name=None):
        self.name = name
        self.reset()

    def reset(self):
        self.t = 0
        self.prev = None
        self.c = dict(ticks=0, combat=0, swings=0, early=0, hits=0, crit=0, sprint_hits=0,
                      wtap_ok=0, wtap_chances=0, strafe=0, still=0, aim_err=[], hit_dist=[],
                      bot_hit_dist=[], bot_hits=0, combos_taken=0, max_combo_taken=0,
                      jump_reset=0, jump_reset_chances=0, exchanges=0, first_hit=0,
                      dmg_taken=0.0, dmg_dealt=0.0, too_far=0, falls=0)
        self.since_swing = 99
        self.since_hit = 99            # since YOUR last hit
        self.since_bot_hit = 99
        self.sprint_released = False   # sprint let go since your last hit
        self.streak = 0                # bot hits in a row
        self.pending_jr = -1           # ticks left to jump after being hit
        self.last_any_hit = 99
        self.prev_hp = None

    def update(self, st):
        m, o, ev = st["my"], st["op"], st.get("ev", {})
        c = self.c
        self.t += 1; c["ticks"] += 1
        self.since_swing += 1; self.since_hit += 1; self.since_bot_hit += 1; self.last_any_hit += 1
        if o.get("name"): self.name = o["name"]
        mp, op = np.array(m["pos"]), np.array(o["pos"])
        d = op[[0, 2]] - mp[[0, 2]]           # from bot to you
        dist = float(np.hypot(*d))
        u = d / max(dist, 1e-6)
        vel = np.array(o["vel"])
        hv = vel[[0, 2]]
        lateral = abs(hv[0] * -u[1] + hv[1] * u[0])   # your sideways speed around the bot
        in_combat = dist < COMBAT
        falling = (not o["ground"]) and vel[1] < -0.01

        if in_combat:
            c["combat"] += 1
            c["strafe"] += lateral > 0.08
            c["still"] += np.hypot(*hv) < 0.03
            ang = math.degrees(math.acos(np.clip(facing(o["yaw"]) @ -u, -1, 1)))
            c["aim_err"].append(ang)
        elif dist < 8 and self.last_any_hit < EXCHANGE_GAP:
            c["too_far"] += 1
        if not o["sprint"] and self.since_hit < 12:
            self.sprint_released = True

        if ev.get("op_swing"):
            c["swings"] += 1
            if self.since_swing < COOLDOWN * 0.85:
                c["early"] += 1
            self.since_swing = 0

        if ev.get("op_hit_me"):                 # you hit the bot
            if self.last_any_hit >= EXCHANGE_GAP:
                c["exchanges"] += 1; c["first_hit"] += 1
            c["hits"] += 1
            c["hit_dist"].append(dist)
            if falling and not o["sprint"]:
                c["crit"] += 1
            if o["sprint"]:
                c["sprint_hits"] += 1
            if self.since_hit < 30:             # a follow-up hit: did you reset sprint before it?
                c["wtap_chances"] += 1
                c["wtap_ok"] += self.sprint_released and o["sprint"]
            self.sprint_released = False
            self.since_hit = 0; self.last_any_hit = 0
            self.streak = 0
        if ev.get("me_hit_op"):                 # the bot hit you
            if self.last_any_hit >= EXCHANGE_GAP:
                c["exchanges"] += 1
            c["bot_hits"] += 1
            c["bot_hit_dist"].append(dist)
            self.streak += 1
            if self.streak == 3: c["combos_taken"] += 1
            c["max_combo_taken"] = max(c["max_combo_taken"], self.streak)
            self.since_bot_hit = 0; self.last_any_hit = 0
            if o["ground"]:
                c["jump_reset_chances"] += 1
                self.pending_jr = 4
        if self.pending_jr >= 0:
            if vel[1] > 0.25:
                c["jump_reset"] += 1; self.pending_jr = -1
            else:
                self.pending_jr -= 1

        if self.prev_hp is not None:              # damage you did = bot's hp loss
            c["dmg_dealt"] += max(self.prev_hp - m["hp"], 0)
        self.prev_hp = m["hp"]

    # ------------------------------------------------------------------ report
    def finish(self, winner):
        c = self.c
        if c["hits"] + c["bot_hits"] == 0:
            self.reset(); return None
        r = summarize(c)
        r.update(time=time.strftime("%Y-%m-%d %H:%M"), winner=winner, player=self.name)
        self.reset()
        return r


def summarize(c):
    pct = lambda a, b: round(100 * a / b, 1) if b else None
    med = lambda x: round(float(np.median(x)), 2) if len(x) else None
    return dict(
        seconds=round(c["ticks"] / 20, 1),
        hits=c["hits"], bot_hits=c["bot_hits"],
        accuracy=pct(c["hits"], c["swings"]),
        spam=pct(c["early"], c["swings"]),
        crit=pct(c["crit"], c["hits"]),
        sprint_hits=pct(c["sprint_hits"], c["hits"]),
        wtap=pct(c["wtap_ok"], c["wtap_chances"]),
        strafe=pct(c["strafe"], c["combat"]),
        still=pct(c["still"], c["combat"]),
        aim_err=med(c["aim_err"]),
        reach=med(c["hit_dist"]), bot_reach=med(c["bot_hit_dist"]),
        first_hit=pct(c["first_hit"], c["exchanges"]),
        combos_taken=c["combos_taken"], max_combo_taken=c["max_combo_taken"],
        jump_reset=pct(c["jump_reset"], c["jump_reset_chances"]),
        too_far=pct(c["too_far"], max(c["ticks"], 1)),
        dmg_dealt=round(c["dmg_dealt"], 1),
    )


# (metric, test that marks a weakness, severity weight, title, how to fix)
RULES = [
    ("accuracy", lambda v: v < 60, lambda v: (60 - v) / 20, "Mööda löömine",
     "Sa lööd palju mööda. Hoia ristkülik vastase keha keskel ja löö alles siis, kui ta on "
     "~3 ploki kaugusel. Treeni aimi: strafe'i ümber vastase ja hoia hiir pidevalt tema peal."),
    ("spam", lambda v: v > 25, lambda v: (v - 25) / 15, "Klikkide spämmimine",
     "Klikid enne, kui mõõk on laetud (1.9+ cooldown ~0,6 s). Poolik löök teeb vähe kahju. "
     "Oota, kuni mõõga riba on täis, ja löö siis üks kord korralikult."),
    ("wtap", lambda v: v < 40, lambda v: (40 - v) / 20, "Ei tee W-tappi",
     "Pärast lööki lase W (või sprint) korraks lahti ja vajuta uuesti. Nii saad iga löögiga "
     "sprindi tagasilöögi ja vastane lendab kaugemale, sina saad kombo."),
    ("sprint_hits", lambda v: v < 40, lambda v: (40 - v) / 20, "Vähe sprindilööke",
     "Enamik su lööke on ilma sprindita. Sprindilöök lükkab vastase kaugemale. Jookse sisse "
     "sprindiga ja löö esimene löök sprindis."),
    ("strafe", lambda v: v < 35, lambda v: (35 - v) / 15, "Liigud sirgjooneliselt",
     "Sa tuled vastasele otse peale ja oled kerge sihtmärk. Hoia A või D all ja vaheta suunda "
     "iga 0,5–1 s järel, nii et ring liigub vastase ümber."),
    ("still", lambda v: v > 15, lambda v: (v - 15) / 10, "Seisad paigal",
     "Võitluses seisad sageli paigal. Ole kogu aeg liikumises (strafe, sisse-välja)."),
    ("aim_err", lambda v: v > 12, lambda v: (v - 12) / 8, "Sihtimine laiali",
     "Su vaade on võitluses keskmiselt vastasest kaugel. Langeta veidi hiire tundlikkust ja "
     "jälgi vastast sujuvalt, mitte tõmblustega."),
    ("first_hit", lambda v: v < 45, lambda v: (45 - v) / 20, "Kaotad esimese löögi",
     "Bot saab vahetuse esimese löögi enamasti tema. Tule sisse sprindiga ja diagonaalis "
     "(W+A või W+D) ning löö kohe, kui ta ulatusse jõuab — esimene löök annab kombo."),
    ("reach_gap", lambda v: v > 0.25, lambda v: v / 0.3, "Lööd liiga lähedalt",
     "Bot lööb sind kaugemalt kui sina teda. Ära kõnni talle kaissu: löö ~2,8–3 ploki pealt "
     "ja tee pärast lööki S-tap (korraks S), et vahemaa säiliks."),
    ("combos_taken", lambda v: v >= 2, lambda v: v / 2, "Jääd kombosse",
     "Bot lööb sind mitu korda järjest. Kui saad löögi, strafe kohe külje peale ja tee "
     "jump reset (hüppa samal hetkel, kui löök tuleb), siis lendad vähem tagasi."),
    ("jump_reset", lambda v: v < 20, lambda v: (20 - v) / 20 * 0.7, "Ei tee jump resetti",
     "Kui sind lüüakse, hüppa täpselt löögi hetkel. See vähendab tagasilööki ja aitab "
     "kombost välja tulla."),
    ("crit", lambda v: v < 8, lambda v: 0.4, "Kriitilisi lööke pole",
     "Kriitiline löök (hüppa ja löö kukkumise ajal, ilma sprindita) teeb 1,5× kahju. "
     "Kasuta seda, kui vastane on ees ja ei saa sind kohe lüüa."),
]


# concrete practice drill per weakness ("what to train")
DRILLS = {
    "accuracy": "Harjutus: 5 raundi järjest löö ainult siis, kui rist on boti keha peal. Eesmärk: täpsus üle 65%.",
    "spam": "Harjutus: loe peas \"üks-kaks\" iga löögi vahel (~0,6 s). Eesmärk: spämm alla 15%.",
    "wtap": "Harjutus: kerge tasemel lase pärast IGAT lööki W korraks lahti. Eesmärk: w-tap üle 50%.",
    "sprint_hits": "Harjutus: alusta iga vahetust sprindiga (Ctrl+W) ja löö kohe, kui jõuad ulatusse.",
    "strafe": "Harjutus: hoia võitluses alati A või D all ja vaheta suunda iga löögi järel. Eesmärk: strafe üle 45%.",
    "still": "Harjutus: ära lase võitluses kunagi kõiki liikumisklahve lahti.",
    "aim_err": "Harjutus: 2 minutit lihtsalt jälgi strafe'ivat botti ristiga, löömata. Langeta tundlikkust.",
    "first_hit": "Harjutus: tule sisse diagonaalis (W+A/W+D) sprindiga ja löö esimesena ~3 ploki pealt.",
    "reach_gap": "Harjutus: pärast igat lööki vajuta korraks S (s-tap), et hoida ~3 plokki vahet.",
    "combos_taken": "Harjutus: kui saad löögi, liigu kohe külje peale ja hüppa löögi hetkel.",
    "jump_reset": "Harjutus: kerge tasemel hüppa iga kord täpselt siis, kui bot sind lööb.",
    "crit": "Harjutus: kui bot taganeb, hüppa ja löö kukkumise ajal (ilma sprindita).",
}


def tips(r, top=3):
    vals = dict(r)
    if r.get("reach") is not None and r.get("bot_reach") is not None:
        vals["reach_gap"] = r["bot_reach"] - r["reach"]
    found = []
    for key, bad, sev, title, fix in RULES:
        v = vals.get(key)
        if v is None: continue
        if bad(v):
            found.append((min(sev(v), 3), title, fix, key, v))
    found.sort(key=lambda x: -x[0])
    return found[:top]


def strengths(r):
    s = []
    if (r.get("accuracy") or 0) >= 70: s.append(f"hea täpsus ({r['accuracy']:.0f}%)")
    if (r.get("wtap") or 0) >= 60: s.append(f"w-tap ({r['wtap']:.0f}%)")
    if (r.get("strafe") or 0) >= 55: s.append(f"hea strafe ({r['strafe']:.0f}%)")
    if (r.get("first_hit") or 0) >= 60: s.append(f"saad esimese löögi ({r['first_hit']:.0f}%)")
    if (r.get("spam") is not None) and r["spam"] <= 10: s.append("ootad cooldowni ära")
    return s


def chat_lines(r):
    res = "VÕITSID" if r["winner"] == "op" else "kaotasid"
    lines = [f"[coach] Sa {res}. Sinu lööke {r['hits']}, boti {r['bot_hits']}. "
             f"Täpsus {fmt(r['accuracy'])}%, w-tap {fmt(r['wtap'])}%, strafe {fmt(r['strafe'])}%."]
    for i, (_, title, fix, _, _) in enumerate(tips(r), 1):
        lines.append(f"[coach] {i}. {title}: {fix.split('. ')[0]}.")
    t = tips(r, 1)
    if t and t[0][3] in DRILLS:
        lines.append("[coach] " + DRILLS[t[0][3]])
    if r.get("level") is not None:
        lines.append(f"[coach] Boti raskus nüüd {round(r['level'] * 100)}/100 (kohandub, et mängiksite võrdselt).")
    return [l[:250] for l in lines]


def fmt(v):
    return "–" if v is None else f"{v:.0f}"


def print_report(r, out=sys.stderr):
    res = "VÕITSID" if r["winner"] == "op" else "KAOTASID"
    p = lambda *a: print(*a, file=out)
    p(f"\n=== COACH: {res}  ({r['seconds']} s, sinu lööke {r['hits']}, boti lööke {r['bot_hits']}) ===")
    rows = [("täpsus", "accuracy", "%"), ("spämm (vara klikk)", "spam", "%"), ("w-tap", "wtap", "%"),
            ("sprindilöögid", "sprint_hits", "%"), ("kriitilised", "crit", "%"), ("strafe", "strafe", "%"),
            ("paigal seismine", "still", "%"), ("sihtimise viga", "aim_err", "°"),
            ("sinu löögikaugus", "reach", " pl"), ("boti löögikaugus", "bot_reach", " pl"),
            ("esimene löök", "first_hit", "%"), ("jump reset", "jump_reset", "%"),
            ("kombosid said (3+)", "combos_taken", "")]
    for name, k, unit in rows:
        v = r.get(k)
        p(f"  {name:22s} {('–' if v is None else v)}{unit if v is not None else ''}")
    s = strengths(r)
    if s: p("  TUGEVUSED: " + ", ".join(s))
    for i, (_, title, fix, key, _) in enumerate(tips(r), 1):
        p(f"  {i}. {title}\n     {fix}")
        if key in DRILLS: p(f"     {DRILLS[key]}")
    p("")


# ------------------------------------------------------------------ history + HTML
def load_history():
    try:
        with open(HISTORY) as f: return json.load(f)
    except (OSError, ValueError):
        return []


def save_round(r):
    h = load_history(); h.append(r)
    with open(HISTORY, "w") as f: json.dump(h, f, indent=1)
    write_html(h)
    return h


TREND = [("level100", "Boti raskus (sinu tase)", True), ("accuracy", "Täpsus %", True), ("wtap", "W-tap %", True), ("strafe", "Strafe %", True),
         ("first_hit", "Esimene löök %", True), ("spam", "Spämm %", False),
         ("aim_err", "Sihtimise viga °", False), ("combos_taken", "Kombosid said", False)]


def spark(vals, good_up):
    v = [x for x in vals if x is not None]
    if len(v) < 2: return ""
    lo, hi = min(v), max(v); span = (hi - lo) or 1
    pts = " ".join(f"{i * 140 / (len(v) - 1):.1f},{38 - (x - lo) / span * 34:.1f}" for i, x in enumerate(v))
    better = (v[-1] >= v[0]) == good_up
    col = "var(--good)" if better else "var(--bad)"
    return f'<svg viewBox="0 0 140 40" class="sp"><polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2"/></svg>'


def write_html(h, path=REPORT):
    import html as H
    if not h: return
    last = h[-1]
    wins = sum(r["winner"] == "op" for r in h)
    agg = {}
    for k, *_ in RULES:
        vals = [r.get(k) for r in h[-10:] if r.get(k) is not None]
        if vals: agg[k] = float(np.mean(vals))
    reach = [r["bot_reach"] - r["reach"] for r in h[-10:] if r.get("reach") and r.get("bot_reach")]
    if reach: agg["reach_gap"] = float(np.mean(reach))
    weak = tips(agg, top=4)
    cards = "".join(f'<div class="tip"><b>{i}. {H.escape(t)}</b><p>{H.escape(fx)}</p>'
                    + (f'<p><b>{H.escape(DRILLS[k])}</b></p>' if k in DRILLS else '') + '</div>'
                    for i, (_, t, fx, k, _) in enumerate(weak, 1)) or "<p>Nõrkusi ei leitud — tubli!</p>"
    lv = [r["level"] for r in h if r.get("level") is not None]
    if lv:
        cards += (f'<p class="mut">Boti raskus kohandub sinu järgi (eesmärk: ~50% võite). Praegu '
                  f'<b>{round(lv[-1] * 100)}/100</b>; kui see tõuseb, lähed sina paremaks.</p>')
    trend = "".join(f'<div class="tr"><span>{lab}</span>{spark([r.get(k) for r in h[-30:]], up)}'
                    f'<b>{fmt(last.get(k))}</b></div>' for k, lab, up in TREND)
    rows = "".join(
        f'<tr><td>{H.escape(r["time"])}</td><td class="{"w" if r["winner"] == "op" else "l"}">'
        f'{"võit" if r["winner"] == "op" else "kaotus"}</td><td>{r["hits"]}–{r["bot_hits"]}</td>'
        f'<td>{fmt(r.get("accuracy"))}</td><td>{fmt(r.get("wtap"))}</td><td>{fmt(r.get("strafe"))}</td>'
        f'<td>{fmt(r.get("spam"))}</td><td>{fmt(r.get("first_hit"))}</td></tr>' for r in reversed(h[-50:]))
    page = f"""<!doctype html><html lang="et"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>PvP treener</title><style>
:root{{--bg:#f6f7f9;--fg:#1b1f24;--card:#fff;--mut:#667;--good:#1a7f37;--bad:#c62828;--line:#dde}}
@media (prefers-color-scheme:dark){{:root{{--bg:#111418;--fg:#e8eaed;--card:#1b2027;--mut:#99a;--good:#4cc36a;--bad:#ef6b6b;--line:#2c333d}}}}
body{{background:var(--bg);color:var(--fg);font:15px/1.45 system-ui,sans-serif;margin:0;padding:16px;max-width:900px;margin:auto}}
h1{{font-size:22px;margin:4px 0}} h2{{font-size:17px;margin:22px 0 8px}} .mut{{color:var(--mut)}}
.tip{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 14px;margin:8px 0}}
.tip p{{margin:4px 0 0}} .grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:8px}}
.tr{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:8px 12px;display:flex;align-items:center;gap:8px}}
.tr span{{flex:1}} .sp{{width:90px;height:28px}} table{{width:100%;border-collapse:collapse;font-size:13px}}
.tw{{overflow-x:auto}} td,th{{padding:5px 6px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}}
.w{{color:var(--good);font-weight:600}} .l{{color:var(--bad)}}
</style></head><body>
<h1>PvP treener{(' — ' + H.escape(last.get('player') or '')) if last.get('player') else ''}</h1>
<p class="mut">{len(h)} raundi, võitsid {wins} ({100 * wins / len(h):.0f}%). Viimased 10 raundi põhjal:</p>
<h2>Mida treenida</h2>{cards}
<h2>Areng (viimased 30 raundi)</h2><div class="grid">{trend}</div>
<h2>Raundid</h2><div class="tw"><table><tr><th>aeg</th><th>tulemus</th><th>lööke</th><th>täpsus</th>
<th>w-tap</th><th>strafe</th><th>spämm</th><th>1. löök</th></tr>{rows}</table></div>
<p class="mut">Väärtused on hinnangulised (boti vaatest mõõdetud).</p></body></html>"""
    with open(path, "w") as f: f.write(page)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["report"])
    ap.add_argument("--last", type=int, default=0)
    a = ap.parse_args()
    h = load_history()
    if a.last: h = h[-a.last:]
    if not h: sys.exit("coach_history.json on tühi — mängi enne mõni raund botiga (play.py --coach)")
    write_html(h); print_report(h[-1], sys.stdout); print(f"-> {REPORT}")
