"""Neural clone of the real player from recorded games (play.py --log games.jsonl).

The log holds both sides every tick (my = bot, op = you). Your key presses are not logged, so they are
recovered from your movement (inverse dynamics, vanilla physics as in env.py):
  fwd / strafe  sign of the input acceleration (velocity change minus friction) in your facing frame
  jump          leaves the ground going up (other players are interpolated: ~0.14 on the first tick, not 0.42)
  sprint        your sprint flag;  attack = your swing;  yaw = your yaw change (binned)
Movement labels are masked for 10 ticks after you were hit (knockback hides the input).
A network then learns your action from your view of the game (same observation as the bot's, built with
the two players swapped) -> an opponent for the training league that plays like you did.

  python user_clone.py games.jsonl                 # train -> model/user_clone.pt, prints accuracy + style
"""
import argparse, math, os, sys
import numpy as np
import torch
import torch.nn as nn
from env import build_frame, FRAMES, FRAME_DIM, OBS_DIM, GROUND_ACCEL, AIR_ACCEL, SPRINT_MULT

YAW_BINS = np.deg2rad(np.array([-40, -25, -15, -9, -5, -2.5, -1, 0, 1, 2.5, 5, 9, 15, 25, 40], np.float32))
HEADS = [3, 3, 2, 2, 2, len(YAW_BINS)]     # fwd, strafe, jump, sprint, attack, yaw bin
GF, AF = 0.546, 0.91                         # horizontal friction ground / air


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def frame(s, swap):
    """Observation frame of one tick; swap=True = seen by the human (op)."""
    me, op = (s["op"], s["my"]) if swap else (s["my"], s["op"])
    a = lambda v: np.asarray([v], np.float32)
    hurt = lambda p: p.get("hurt", 0.0)
    return build_frame(
        a(me["pos"]), a(me["vel"]), a(me["yaw"]), a(me.get("hp", 20.0)), a(me.get("cd", 1.0)), a(me.get("ground", 1)),
        a(me.get("sprint", 0)), a(hurt(me)),
        a(op["pos"]), a(op["vel"]), a(op["yaw"]), a(op.get("hp", 20.0)), a(1.0), a(op.get("cd", 1.0)),
        a(op.get("ground", 1)), a(op.get("sprint", 0)), a(hurt(op)),
        np.zeros((1, 25), np.float32), a(20.0), a(s["my"].get("ping", 50.0)))[0]


def dataset(path):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from realcompare import load
    X, Y, M, R = [], [], [], []
    for ri, rnd in enumerate(load(path)):
        S = [t["state"] for t in rnd]
        pos = np.array([s["op"]["pos"] for s in S], float)
        yaw = np.array([s["op"]["yaw"] for s in S], float)
        gr = np.array([s["op"].get("ground", 1) for s in S], bool)
        spr = np.array([s["op"].get("sprint", 0) for s in S], bool)
        swing = np.array([s.get("ev", {}).get("op_swing", 0) for s in S], int)
        hurt = np.array([s.get("ev", {}).get("me_hit_op", 0) for s in S], int)
        # the real velocity of each tick from positions (the logged op velocity is the client's estimate)
        v = np.vstack([np.zeros((1, 3)), np.diff(pos, axis=0)])
        since = np.full(len(S), 99)
        c = 99
        for i in range(len(S)):
            c = 0 if hurt[i] else c + 1
            since[i] = c
        frames = np.stack([frame(s, True) for s in S])
        for t in range(FRAMES + 1, len(S) - 1):
            obs = frames[t - FRAMES + 1:t + 1].reshape(-1)
            f = GF if gr[t] else AF
            acc = v[t + 1, [0, 2]] - v[t, [0, 2]] * f
            sn, cs = math.sin(yaw[t + 1]), math.cos(yaw[t + 1])
            fwd_c = acc[0] * -sn + acc[1] * -cs
            str_c = acc[0] * cs + acc[1] * -sn
            base = (GROUND_ACCEL if gr[t] else AIR_ACCEL) * (SPRINT_MULT if spr[t] else 1.0)
            th = 0.15 * base   # the client interpolates other players over 3 ticks: ~1/3 of the input shows per tick
            fwd = 2 if fwd_c > th else 0 if fwd_c < -th else 1
            stf = 2 if str_c > th else 0 if str_c < -th else 1
            jump = int(gr[t] and not gr[t + 1] and v[t + 1, 1] > 0.08)   # interpolated: ~0.14 on the first tick, not 0.42
            dy = wrap(yaw[t + 1] - yaw[t])
            yb = int(np.argmin(np.abs(YAW_BINS - dy)))
            move_ok = since[t] > 10 and since[t + 1] > 10 and np.abs(v[t + 1]).max() < 1.5
            X.append(obs)
            Y.append([fwd, stf, jump, int(spr[t + 1]), int(swing[t + 1] > 0), yb])
            M.append([move_ok, move_ok, move_ok, 1, 1, 1])
            R.append(ri)
    return (np.asarray(X, np.float32), np.asarray(Y, np.int64), np.asarray(M, np.float32), np.asarray(R))


class CloneNet(nn.Module):
    def __init__(self, hid=256):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(OBS_DIM, hid), nn.ReLU(), nn.Linear(hid, hid), nn.ReLU())
        self.pi = nn.Linear(hid, sum(HEADS))

    def forward(self, x):
        return self.pi(self.body(x)).split(HEADS, -1)


class UserClone:
    """League opponent: plays your recovered actions (sampled, like a human is not deterministic)."""
    def __init__(self, path):
        ck = torch.load(path, map_location="cpu")
        self.net = CloneNet(ck.get("hid", 256)); self.net.load_state_dict(ck["state"]); self.net.eval()
        self.rng = np.random.default_rng()

    def env_action(self, obs, greedy=False):
        with torch.inference_mode():
            logits = self.net(torch.from_numpy(np.ascontiguousarray(obs, np.float32)))
        out = np.zeros((len(obs), 7))
        for k, l in enumerate(logits):
            p = torch.softmax(l, -1).numpy()
            a = p.argmax(-1) if greedy else (p.cumsum(-1) > self.rng.random((len(p), 1))).argmax(-1)
            out[:, k] = a
        yb = out[:, 5].astype(int)
        out[:, 6] = YAW_BINS[yb] + self.rng.normal(0, 0.004, len(obs))
        out[:, 5] = 4
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log", nargs="?", default="games.jsonl")
    ap.add_argument("--out", default="model/user_clone.pt")
    ap.add_argument("--epochs", type=int, default=40)
    args = ap.parse_args()
    X, Y, M, R = dataset(args.log)
    names = ["fwd", "strafe", "jump", "sprint", "attack", "yaw"]
    print(f"{len(X)} ticks from {R.max() + 1} rounds")
    mv = M[:, 0] > 0
    print("labels (your style):  forward %.0f%%  back %.0f%%  strafe %.0f%%  jump %.1f%%  sprint %.0f%%  swing %.1f%%" % (
        100 * (Y[mv, 0] == 2).mean(), 100 * (Y[mv, 0] == 0).mean(), 100 * (Y[mv, 1] != 1).mean(),
        100 * Y[mv, 2].mean(), 100 * Y[:, 3].mean(), 100 * Y[:, 4].mean()))
    rng = np.random.default_rng(0)
    rounds = rng.permutation(R.max() + 1)
    test = np.isin(R, rounds[: max(1, len(rounds) // 6)])
    torch.manual_seed(0)
    net = CloneNet()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
    Xt, Yt, Mt = map(torch.from_numpy, (X, Y, M))
    tr = np.nonzero(~test)[0]
    # class weights: rare actions (jump, swing, back) would otherwise never be predicted
    wts = []
    for k, n in enumerate(HEADS):
        cnt = np.bincount(Y[~test & (M[:, k] > 0), k], minlength=n) + 1
        wts.append(torch.tensor((cnt.sum() / cnt / n) ** 0.5, dtype=torch.float32))
    best, best_state = 1e9, None
    for ep in range(args.epochs):
        net.train()
        for b in np.array_split(rng.permutation(tr), max(1, len(tr) // 512)):
            out = net(Xt[b])
            loss = sum((nn.functional.cross_entropy(out[k], Yt[b, k], weight=wts[k], reduction="none") * Mt[b, k]).mean()
                       for k in range(len(HEADS)))
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            out = net(Xt[test])
            vl = sum((nn.functional.cross_entropy(out[k], Yt[test, k], weight=wts[k], reduction="none") * Mt[test, k]).mean()
                     for k in range(len(HEADS))).item()
        if vl < best:
            best, best_state = vl, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    with torch.no_grad():
        out = net(Xt[test])
    accs = []
    for k, n in enumerate(names):
        m = Mt[test, k] > 0
        pred = out[k].argmax(-1)
        base = np.bincount(Y[test][m.numpy(), k]).max() / max(m.sum().item(), 1)
        accs.append(f"{n} {100 * (pred[m] == Yt[test][m, k]).float().mean():.0f}% (base {100 * base:.0f}%)")
    print("test accuracy (held-out rounds):", "  ".join(accs))
    torch.save({"state": net.state_dict(), "hid": 256, "obs_dim": OBS_DIM}, args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
