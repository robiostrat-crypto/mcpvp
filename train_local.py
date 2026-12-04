"""Local fine-tune on the PC with the real-game style bands (STYLE_MATCH), archiving checkpoints for select_best.
Usage: python train_local.py [minutes]   (default 90)
Then:  python select_best.py checkpoints_local/history --every 2 --episodes 300 --out checkpoints_local/best.pt
"""
import os, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
minutes = float(sys.argv[1]) if len(sys.argv) > 1 else 90
out = "checkpoints_local"
hist = os.path.join(out, "history")
os.makedirs(hist, exist_ok=True)
shutil.copy("model/pvp_bot_human.pt", os.path.join(hist, "a_start_model.pt"))   # current model = candidate too
env = dict(os.environ, STYLE_MATCH="1", TRAIN_ROBO="1", TORCH_THREADS="4")
p = subprocess.Popen([sys.executable, "train.py", "--human", "--resume", "model/pvp_bot_human.pt", "--steps", "2e9",
                      "--lr", "1e-4", "--ent-coef", "0.003", "--ent-final", "0.002", "--eval-every", "400", "--out", out],
                     env=env, stdout=open("train_local_log.txt", "a"), stderr=subprocess.STDOUT)
t0, last = time.time(), 0
try:
    while p.poll() is None and time.time() - t0 < minutes * 60:
        time.sleep(30)
        lp = os.path.join(out, "latest.pt")
        if os.path.exists(lp) and os.path.getmtime(lp) != last and time.time() - last > 240:
            last = os.path.getmtime(lp)
            shutil.copy(lp, os.path.join(hist, time.strftime("s%m%d_%H%M%S") + ".pt"))
finally:
    if p.poll() is None:
        p.terminate()
print("done", time.strftime("%H:%M"))
