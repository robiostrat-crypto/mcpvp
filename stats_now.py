"""Every stat of the main bot in training (checkpoints_h3/latest.pt) -> bot_stats.json for the web page.
Human-likeness (humanlike.py, all metrics with the human range) + techniques (techniques.py) vs an aggressive
and a strafing opponent."""
import json, os, sys, time
import numpy as np
import humanlike, techniques
from train import Policy

HERE = os.path.dirname(os.path.abspath(__file__))
ck = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "checkpoints_h3", "latest.pt")
RANGES = {"reaktsioon": "ā‰ 150 ms", "sihtimise viga": "ā‰ 3Ā°", "pĆ¶Ć¶ramise kiirus": "ā‰¤ 360Ā°/s", "sihtimise vĆ¤rin": "ā‰¤ 4/s",
          "kliki rĆ¼tm (std)": "ā‰ 100 ms", "tĆ¤psus": "ā‰¤ 80%", "klahvivahetused": "ā‰¤ 8/s", "reaktsiooni kĆµikumine": "ā‰ 75 ms",
          "hĆ¼pe vĆµitluses": "15ā€“40%", "tagasi (S)": "10ā€“30%", "strafe": "40ā€“75%", "strafe vahetus": "1ā€“2.2/s",
          "sprindilĆ¶Ć¶k": "50ā€“85%", "kriitiline lĆ¶Ć¶k": "10ā€“60%", "klikid sekundis": "1.3ā€“4/s", "kauged lĆ¶Ć¶gid": "ā‰¤ 35%", "seisab paigal": "ā‰¤ 12%", "kombo pikkus": "1ā€“3"}
out = dict(note="vs agressiivne + strafe-mĆ¤ngija (keskmine)", updated=time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), ckpt=os.path.basename(ck))
# measured against both an aggressive and a strafing opponent and averaged: with one opponent style the
# numbers differed a lot from the live training numbers (which come from all training opponents)
total, parts = humanlike.score(humanlike.collect_multi(lambda: Policy.load(ck), n=100, ticks=800))
out["humanlike"] = round(total)
out["metrics"] = [dict(name=k, value=v, score=round(sc), human=RANGES.get(k, "")) for k, (sc, v) in parts.items()]
tech = {}
for st in ["aggro", "strafer"]:
    c = techniques.measure(Policy.load(ck), st, n=100, ticks=800)
    cb, hits = max(c["combat"], 1), max(c["hits"], 1)
    r = c["reach"] / max(c["reach"].sum(), 1)
    tech[st] = {"strafe hoitud": f"{100 * c['strafe'] / cb:.0f}%", "strafe vahetus": f"{c['swap'] / cb * 20:.2f}/s",
                "tagasi (S)": f"{100 * c['back'] / cb:.0f}%", "s-tap pĆ¤rast lĆ¶Ć¶ki": f"{100 * c['s_tap'] / hits:.0f}%",
                "w-tap": f"{100 * c['w_tap'] / hits:.0f}%", "sprindilĆ¶Ć¶k": f"{100 * c['sprint_hit'] / hits:.0f}%",
                "hĆ¼pe": f"{100 * c['jump'] / cb:.0f}%", "kriitiline lĆ¶Ć¶k": f"{100 * c['crit'] / hits:.0f}%",
                "lĆ¶Ć¶b max kauguselt (3.1)": f"{100 * r[3]:.0f}%", "ainult crit-lĆ¶Ć¶gid": f"{100 * r[4]:.0f}%"}
out["techniques"] = tech
json.dump(out, open(os.path.join(HERE, "bot_stats.json"), "w"), ensure_ascii=False)
print("humanlike", out["humanlike"])
