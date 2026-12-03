"""Evaluate a checkpoint: win rates and combat technique per opponent style, plus an HTML replay.
Usage: python analyze.py checkpoints/final.pt [--replay replay.html] [--style aggro]
"""
import argparse, json
import numpy as np
from env import PvPEnv, ARENA
from bots import scripted, STYLES
from train import Policy


def run(policy, style, n=300, episodes=900, seed=11):
    rng = np.random.default_rng(seed)
    env = PvPEnv(n, seed=seed)
    o0, o1 = env.obs(0), env.obs(1)
    st = dict(swing=0, hit=0, crit=0, sprint=0, charge=0.0)
    w = l = done = 0
    ticks = []
    while done < episodes:
        t_before = env.t.copy()
        o0, o1, _, d, info = env.step(policy.env_action(o0, True), scripted(o1, rng, 1.0, style))
        h = env.hit_log.get(0)
        if h is not None:
            for k in ("swing", "hit", "crit", "sprint"):
                st[k] += h[k].sum()
            st["charge"] += h["charge"][h["hit"]].sum()
        w += info["win0"].sum(); l += info["win1"].sum(); done += d.sum()
        ticks.extend(t_before[d] + 1)
    hits = max(st["hit"], 1)
    return dict(win=w / done, loss=l / done, acc=st["hit"] / max(st["swing"], 1),
                crit=st["crit"] / hits, sprint_hit=st["sprint"] / hits,
                charge=st["charge"] / hits, secs=np.mean(ticks) / 20)


def record(policy, style, ticks=400, seed=5):
    rng = np.random.default_rng(seed)
    env = PvPEnv(1, max_ticks=ticks, seed=seed)
    H = env.H[0, 1:-1, 1:-1].tolist()
    o0, o1 = env.obs(0), env.obs(1)
    frames = []
    for _ in range(ticks):
        pos, yaw, hp = env.pos[0].copy(), env.yaw[0].copy(), env.hp[0].copy()
        o0, o1, _, d, info = env.step(policy.env_action(o0, True), scripted(o1, rng, 1.0, style))
        hl = env.hit_log
        frames.append(dict(p=pos.round(3).tolist(), yaw=yaw.round(3).tolist(), hp=hp.round(2).tolist(),
                           hit=[bool(hl[k]["hit"][0]) if hl.get(k) else False for k in (0, 1)],
                           crit=[bool(hl[k]["crit"][0]) if hl.get(k) else False for k in (0, 1)]))
        if d[0]:
            frames.append(dict(end="Agent võitis" if info["win0"][0] else
                               "Bot võitis" if info["win1"][0] else "Aeg läbi"))
            break
    return dict(H=H, A=ARENA, style=style, frames=frames)


HTML = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>PvP replay</title>
<style>body{background:#111;color:#ddd;font:14px system-ui;margin:16px}canvas{background:#2a3a24;width:100%;max-width:600px;display:block}
</style><div id=info></div><canvas id=c width=600 height=600></canvas>
<button onclick="i=0">uuesti</button> <label>kiirus <input id=sp type=range min=1 max=8 value=2></label>
<p>Sinine = RL-agent, punane = skriptitud bot (__STYLE__). Hallid ruudud = 1-2 ploki kõrgused takistused. Ringi suurus = kõrgus.</p>
<script>
const R=__DATA__,F=R.frames,c=document.getElementById('c'),g=c.getContext('2d'),S=600/(2*R.A);let i=0,acc=0;
function draw(){const f=F[Math.min(i,F.length-1)];if(f.end){document.getElementById('info').textContent=f.end;return}
g.clearRect(0,0,600,600);
R.H.forEach((row,x)=>row.forEach((h,z)=>{if(h>0){g.fillStyle=h>1?'#888':'#5a5a4a';g.fillRect(x*S,z*S,S,S)}}));
['#4af','#f54'].forEach((col,k)=>{const x=(f.p[k][0]+R.A)*S,z=(f.p[k][2]+R.A)*S,y=f.p[k][1];
g.fillStyle=col;g.beginPath();g.arc(x,z,0.3*S+y*6,0,7);g.fill();
g.strokeStyle=col;g.lineWidth=2;g.beginPath();g.moveTo(x,z);g.lineTo(x-Math.sin(f.yaw[k])*3*S,z-Math.cos(f.yaw[k])*3*S);g.stroke();
if(f.hit[k]){g.fillStyle=f.crit[k]?'#ff0':'#fff';g.font='bold 16px system-ui';g.fillText(f.crit[k]?'CRIT':'HIT',x+10,z-10)}});
document.getElementById('info').textContent=`tick ${i}   agent HP ${f.hp[0].toFixed(1)}   bot HP ${f.hp[1].toFixed(1)}`}
function loop(){acc+=+document.getElementById('sp').value/4;while(acc>=1){acc--;if(i<F.length-1)i++}draw();requestAnimationFrame(loop)}loop();
</script>"""


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--replay", default=None)
    ap.add_argument("--style", default="aggro")
    args = ap.parse_args()
    net = Policy.load(args.ckpt)
    print(f"mode: {net.mode}")
    print(f"{'vastane':10s} {'võit':>5s} {'kaotus':>6s} {'täpsus':>6s} {'crit':>5s} {'sprint':>6s} {'laeng':>5s} {'kestus':>6s}")
    for style in STYLES:
        r = run(net, style)
        print(f"{style:10s} {r['win']:5.2f} {r['loss']:6.2f} {r['acc']:6.2f} {r['crit']:5.2f} "
              f"{r['sprint_hit']:6.2f} {r['charge']:5.2f} {r['secs']:5.1f}s")
    if args.replay:
        rep = record(net, args.style)
        open(args.replay, "w").write(HTML.replace("__DATA__", json.dumps(rep)).replace("__STYLE__", args.style))
        print("replay ->", args.replay)
