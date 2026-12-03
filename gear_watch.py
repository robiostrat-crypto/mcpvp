"""Watch the server log: give diamond gear when a player joins and after every death (new round)."""
import os, re, subprocess, sys, time
LOG = sys.argv[1]
BOT = "RLBot"
here = os.path.dirname(os.path.abspath(__file__))
def gear(player):
    time.sleep(1.5)
    subprocess.run([sys.executable, os.path.join(here, "gear.py"), BOT, player], stdout=subprocess.DEVNULL)
    print("gear", player, flush=True)
last = None
f = open(LOG, encoding="utf-8", errors="ignore"); f.seek(0, 2)
while True:
    line = f.readline()
    if not line:
        time.sleep(0.3)
        if os.path.getsize(LOG) < f.tell(): f = open(LOG, encoding="utf-8", errors="ignore")
        continue
    m = re.search(r"INFO\]: (\w+) joined the game", line)
    if m and m.group(1) != BOT:
        last = m.group(1); gear(last); continue
    if last and re.search(r"INFO\]: (\w+) (was slain|died|was killed|fell)", line):
        time.sleep(1.5); gear(last)
