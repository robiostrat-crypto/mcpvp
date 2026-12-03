// Port of env.py (1 arena), human.py (Humanizer) and the policy forward pass, for the browser game.
// Player 0 = you, player 1 = bot. Yaw convention: facing = (-sin yaw, -cos yaw) in (x, z).
(function (root) {
'use strict';
const PI = Math.PI, TAU = 2 * PI;
const GROUND_FRICTION = 0.546, AIR_FRICTION = 0.91, GROUND_ACCEL = 0.1, AIR_ACCEL = 0.02;
const SPRINT_MULT = 1.3, JUMP_VEL = 0.42, GRAVITY = 0.08, DRAG_Y = 0.98, STEP_HEIGHT = 0.6;
const EYE = 1.62, HEIGHT = 1.8, HALF_WIDTH = 0.3, SWORD_DMG = 7.0, SWORD_COOLDOWN = 12.5;
const HURT_TICKS = 10, KB_BASE = 0.4, KB_SPRINT = 0.5, ARENA = 12, WALL_H = 4, MAX_HP = 20;
const ARMOR = 20, TOUGHNESS = 8, REGEN_FAST = 10, REGEN_SLOW = 80, SAT_PER_HP = 1.5, MAX_SAT = 20;
const SERVER_REACH_SLACK = 1.0, PING_MAX = 200, INTERP_TICKS = 1.0;
const POS_NOISE = 0.03, VEL_NOISE = 0.015, HIST = 8, FRAMES = 4, FRAME_DIM = 52, OBS_DIM = 208;
const G = 2 * ARENA + 2;
const TERRAIN_OFFS = [];
for (const f of [-2, -1, 0, 1, 2]) for (const r of [-2, -1, 0, 1, 2]) TERRAIN_OFFS.push([f, r]);
const FEATURES = ["df", "dr", "dy", "dist", "sin_ang", "cos_ang", "my_vf", "my_vr", "my_vy", "op_vf",
  "op_vr", "op_vy", "my_hp", "op_hp", "op_hp_known", "my_cd", "op_cd", "my_ground", "op_ground",
  "my_sprint", "op_sprint", "my_hurt", "op_hurt", "op_look_sin", "op_look_cos", "my_sat", "my_ping"];
const I = {}; FEATURES.forEach((k, i) => I[k] = i);

const wrap = a => ((((a + PI) % TAU) + TAU) % TAU) - PI;
const clip = (x, a, b) => Math.min(Math.max(x, a), b);
const rnd = (a, b) => a + Math.random() * (b - a);
const randint = (a, b) => a + Math.floor(Math.random() * (b - a)); // [a, b)
let spare = null;
function normal(s) {
  if (spare !== null) { const v = spare; spare = null; return v * s; }
  let u = 0, v = 0; while (u === 0) u = Math.random(); v = Math.random();
  const m = Math.sqrt(-2 * Math.log(u)); spare = m * Math.sin(TAU * v); return m * Math.cos(TAU * v) * s;
}
const pyround = x => { const r = Math.round(x); return (Math.abs(x % 1) === 0.5 && r % 2 !== 0) ? r - 1 : r; };
function armorReduce(d) { const eff = clip(ARMOR - 4 * d / (TOUGHNESS + 8), ARMOR / 5, 20); return d * (1 - eff / 25); }

function makeTerrain() {
  const h = Array.from({ length: G }, () => new Float32Array(G));
  if (Math.random() > 0.25) {
    const k = randint(3, 12);
    for (let m = 0; m < k; m++) {
      const x = randint(1, G - 1), z = randint(1, G - 1), w = randint(1, 5), l = randint(1, 5);
      const v = Math.random() < 0.15 ? 2 : 1;
      for (let i = x; i < Math.min(x + w, G); i++) for (let j = z; j < Math.min(z + l, G); j++) h[i][j] = v;
    }
  }
  for (let i = 0; i < G; i++) { h[0][i] = h[G - 1][i] = h[i][0] = h[i][G - 1] = WALL_H; }
  return h;
}

function buildFrame(my, op, terr, hpKnown) {
  // my/op: {pos, vel, yaw, hp, cd, ground, sprint, hurt}; my.sat, my.ping
  const d = [op.pos[0] - my.pos[0], op.pos[1] - my.pos[1], op.pos[2] - my.pos[2]];
  const s = Math.sin(my.yaw), c = Math.cos(my.yaw);
  const local = v => [-s * v[0] - c * v[2], c * v[0] - s * v[2]];
  const [df, dr] = local(d);
  const dist = Math.hypot(d[0], d[2]);
  const ang = Math.atan2(dr, df);
  const [mvf, mvr] = local(my.vel), [ovf, ovr] = local(op.vel);
  const opRel = wrap(op.yaw - Math.atan2(d[0], d[2]));
  const out = new Float32Array(FRAME_DIM);
  const cols = [df / 10, dr / 10, d[1] / 2, dist / 10, Math.sin(ang), Math.cos(ang),
    mvf * 3, mvr * 3, my.vel[1] * 2, ovf * 3, ovr * 3, op.vel[1] * 2,
    my.hp / MAX_HP, op.hp * hpKnown / MAX_HP, hpKnown, my.cd, op.cd, my.ground, op.ground,
    my.sprint, op.sprint, my.hurt, op.hurt, Math.sin(opRel), Math.cos(opRel), my.sat / MAX_SAT, my.ping / PING_MAX];
  cols.forEach((v, i) => out[i] = v);
  for (let i = 0; i < 25; i++) out[27 + i] = clip(terr[i], -2, 2) / 2;
  return out;
}

class Sim {
  constructor(opt = {}) {
    this.myPing = opt.ping ?? 60;
    this.aimBonus = opt.aimBonus ?? 0;     // extra hitbox width for YOUR aim check (aim assist)
    this.tick = 0;
    this.reset();
  }
  heightAt(x, z) {
    const i = clip(Math.floor(x + ARENA + 1), 0, G - 1), j = clip(Math.floor(z + ARENA + 1), 0, G - 1);
    return this.H[i][j];
  }
  charge(p) { return Math.min((this.P[p].sinceAtk + 0.5) / SWORD_COOLDOWN, 1); }
  reset() {
    this.H = makeTerrain();
    const cx = rnd(-5, 5), cz = rnd(-5, 5), ang = rnd(-PI, PI), sep = rnd(4, 10) / 2;
    const ox = Math.cos(ang) * sep, oz = Math.sin(ang) * sep;
    const pings = [this.myPing, rnd(30, 200)];
    this.P = [0, 1].map(p => {
      const x = p ? cx - ox : cx + ox, z = p ? cz - oz : cz + oz;
      return { pos: [x, this.heightAt(x, z), z], vel: [0, 0, 0], yaw: rnd(-PI, PI), hp: MAX_HP, ground: true,
        sprint: false, lock: false, sat: rnd(0, 10), regenT: 0, sinceAtk: SWORD_COOLDOWN, sinceCmd: SWORD_COOLDOWN,
        hurt: 0, lastDmg: 0, ping: pings[p], aq: Array.from({ length: HIST }, () => null),
        kbq: Array.from({ length: HIST }, () => null) };
    });
    // you start looking at the bot
    const d0 = [this.P[1].pos[0] - this.P[0].pos[0], this.P[1].pos[2] - this.P[0].pos[2]];
    this.P[0].yaw = Math.atan2(-d0[0], -d0[1]);
    const lb = (pings[0] + pings[1]) / 2 / 50 + INTERP_TICKS;
    this.lagBase = lb;
    this.obsLag = [0, 1].map(() => clip(pyround(lb), 0, HIST - 2));
    this.up = pings.map(p => pyround(p / 2 / 50)); this.down = this.up.slice();
    this.hpKnown = Math.random() < 0.5 ? 1 : 0;
    this.kbMult = rnd(0.85, 1.15); this.reach = rnd(2.85, 3.0);
    this.t = 0; this.ptr = 0;
    this.hist = Array.from({ length: HIST }, () => null);
    for (let k = 0; k < HIST; k++) this.hist[k] = this.snapshot();
    this.stack = [0, 1].map(me => { const f = this.frame(me); return [f, f, f, f]; });
    this.hitLog = [{}, {}];
    this.done = false; this.winner = -1;
  }
  snapshot() {
    return this.P.map((p, i) => ({ pos: p.pos.slice(), vel: p.vel.slice(), yaw: p.yaw,
      misc: [p.hp, this.charge(i), p.ground ? 1 : 0, p.sprint ? 1 : 0, p.hurt / HURT_TICKS] }));
  }
  seen(me) { return this.hist[((this.ptr - this.obsLag[me]) % HIST + HIST) % HIST][1 - me]; }
  frame(me) {
    const o = this.seen(me), p = this.P[me];
    const oPos = o.pos.map(v => v + normal(POS_NOISE)), oVel = o.vel.map(v => v + normal(VEL_NOISE));
    const s = Math.sin(p.yaw), c = Math.cos(p.yaw);
    const terr = TERRAIN_OFFS.map(([f, r]) =>
      this.heightAt(p.pos[0] + (-s * f + c * r), p.pos[2] + (-c * f - s * r)) - p.pos[1]);
    return buildFrame(
      { pos: p.pos, vel: p.vel, yaw: p.yaw, hp: p.hp, cd: Math.min((p.sinceCmd + 0.5) / SWORD_COOLDOWN, 1),
        ground: p.ground ? 1 : 0, sprint: p.sprint ? 1 : 0, hurt: p.hurt / HURT_TICKS, sat: p.sat, ping: p.ping },
      { pos: oPos, vel: oVel, yaw: o.yaw, hp: o.misc[0], cd: o.misc[1], ground: o.misc[2], sprint: o.misc[3], hurt: o.misc[4] },
      terr, this.hpKnown);
  }
  obs(me) {
    const o = new Float32Array(OBS_DIM);
    this.stack[me].forEach((f, k) => o.set(f, k * FRAME_DIM));
    return o;
  }
  // a = {fwd 0..2, strafe 0..2, jump, sprint, attack, yaw (radian delta)}
  step(acts) {
    const P = this.P;
    acts.forEach((a, i) => { if (a.attack) P[i].sinceCmd = 0; });
    const fwd = acts.map(a => a.fwd - 1), strafe = acts.map(a => a.strafe - 1);
    P.forEach((p, i) => {
      const a = acts[i];
      p.yaw = wrap(p.yaw + a.yaw);
      p.lock = p.lock && a.sprint && fwd[i] > 0;
      p.sprint = !!a.sprint && fwd[i] > 0 && !p.lock;
    });
    const hpBefore = P.map(p => p.hp);
    this.hitLog = [{}, {}];
    this.tick++;
    this.obsLag = [0, 1].map(() => clip(pyround(this.lagBase + rnd(-0.7, 0.7)), 0, HIST - 2));
    this.click(0, 1, !!acts[0].attack); this.click(1, 0, !!acts[1].attack);
    if (Math.random() < 0.5) { this.serverHit(0, 1); this.serverHit(1, 0); } else { this.serverHit(1, 0); this.serverHit(0, 1); }
    this.applyKb();
    P.forEach((p, i) => {
      const a = acts[i], s = Math.sin(p.yaw), c = Math.cos(p.yaw);
      const ix = fwd[i] * -s + strafe[i] * c, iz = fwd[i] * -c + strafe[i] * -s;
      const norm = Math.max(Math.hypot(ix, iz), 1);
      const acc = (p.ground ? GROUND_ACCEL : AIR_ACCEL) * (p.sprint ? SPRINT_MULT : 1);
      p.vel[0] += ix / norm * acc; p.vel[2] += iz / norm * acc;
      if (a.jump && p.ground) {
        p.vel[1] = JUMP_VEL;
        if (p.sprint) { p.vel[0] += -s * 0.2; p.vel[2] += -c * 0.2; }
      }
      for (const ax of [0, 2]) {
        const n = p.pos.slice(); n[ax] += p.vel[ax];
        if (this.heightAt(n[0], n[2]) > p.pos[1] + STEP_HEIGHT) p.vel[ax] = 0; else p.pos[ax] = n[ax];
      }
      const floor = this.heightAt(p.pos[0], p.pos[2]);
      if (p.ground && floor > p.pos[1] && floor <= p.pos[1] + STEP_HEIGHT) p.pos[1] = floor;
      p.pos[1] += p.vel[1];
      const landed = p.pos[1] <= floor;
      p.pos[1] = Math.max(p.pos[1], floor);
      p.ground = landed;
      const fr = p.ground ? GROUND_FRICTION : AIR_FRICTION;
      p.vel[0] *= fr; p.vel[2] *= fr;
      p.vel[1] = landed ? 0 : (p.vel[1] - GRAVITY) * DRAG_Y;
    });
    const d = [0, 1, 2].map(k => P[1].pos[k] - P[0].pos[k]);
    const dh = Math.hypot(d[0], d[2]) + 1e-6;
    const overlap = Math.max(0.6 - dh, 0) * (Math.abs(d[1]) < HEIGHT ? 1 : 0);
    const push = overlap / 2 / dh;
    for (const k of [0, 2]) { P[0].pos[k] -= d[k] * push; P[1].pos[k] += d[k] * push; }
    P.forEach(p => {
      p.sinceAtk++; p.sinceCmd++; p.hurt = Math.max(p.hurt - 1, 0);
      p.regenT++;
      const fast = p.sat > 0;
      const due = p.hp < MAX_HP && p.hp > 0 && (fast ? p.regenT >= REGEN_FAST : p.regenT >= REGEN_SLOW);
      if (due) { p.hp = Math.min(p.hp + 1, MAX_HP); if (fast) p.sat = Math.max(p.sat - SAT_PER_HP, 0); }
      if (due || p.hp >= MAX_HP) p.regenT = 0;
    });
    this.t++;
    this.dmg = P.map((p, i) => hpBefore[i] - p.hp);
    const dead = P.map(p => p.hp <= 0);
    if (dead[0] || dead[1]) { this.done = true; this.winner = dead[1] && !dead[0] ? 0 : dead[0] && !dead[1] ? 1 : -1; }
    this.ptr = (this.ptr + 1) % HIST;
    this.hist[this.ptr] = this.snapshot();
    for (const me of [0, 1]) { this.stack[me].shift(); this.stack[me].push(this.frame(me)); }
  }
  click(a, b, pressed) {
    const log = this.hitLog[a] = { swing: pressed, hit: false, crit: false, sprint: false, charge: 0 };
    if (!pressed) return;
    const pa = this.P[a], charge = this.charge(a);
    pa.sinceAtk = 0;
    const seen = this.seen(a).pos;
    const eye = [pa.pos[0], pa.pos[1] + EYE, pa.pos[2]];
    const cl = [clip(eye[0], seen[0] - HALF_WIDTH, seen[0] + HALF_WIDTH), clip(eye[1], seen[1], seen[1] + HEIGHT),
      clip(eye[2], seen[2] - HALF_WIDTH, seen[2] + HALF_WIDTH)];
    const seenDist = Math.hypot(cl[0] - eye[0], cl[1] - eye[1], cl[2] - eye[2]);
    const ds = [seen[0] - pa.pos[0], seen[2] - pa.pos[2]], dsh = Math.hypot(ds[0], ds[1]) + 1e-6;
    const target = Math.atan2(-ds[0], -ds[1]);
    const width = HALF_WIDTH + 0.05 + (a === 0 ? this.aimBonus : 0);
    log.aimErr = Math.abs(wrap(target - pa.yaw)); log.seenDist = seenDist;
    const valid = log.aimErr <= Math.atan2(width, dsh) && seenDist <= this.reach;
    log.valid = valid;
    if (!valid) return;
    const slot = (this.tick + this.up[a]) % HIST;
    pa.aq[slot] = { charge, crit: charge > 0.9 && !pa.ground && pa.vel[1] < 0 && !pa.sprint, sprint: pa.sprint && charge > 0.9 };
  }
  serverHit(a, b) {
    const pa = this.P[a], pb = this.P[b], slot = this.tick % HIST, q = pa.aq[slot];
    pa.aq[slot] = null;
    if (!q) return;
    const eye = [pa.pos[0], pa.pos[1] + EYE, pa.pos[2]];
    const cl = [clip(eye[0], pb.pos[0] - HALF_WIDTH, pb.pos[0] + HALF_WIDTH), clip(eye[1], pb.pos[1], pb.pos[1] + HEIGHT),
      clip(eye[2], pb.pos[2] - HALF_WIDTH, pb.pos[2] + HALF_WIDTH)];
    const dist = Math.hypot(cl[0] - eye[0], cl[1] - eye[1], cl[2] - eye[2]);
    if (dist > this.reach + SERVER_REACH_SLACK) return;
    const log = this.hitLog[a];
    log.hit = true; log.crit = q.crit; log.charge = q.charge;
    const dmg = SWORD_DMG * (0.2 + 0.8 * q.charge ** 2) * (q.crit ? 1.5 : 1);
    const invul = pb.hurt > 0;
    const eff = invul ? Math.max(dmg - pb.lastDmg, 0) : dmg;
    const fresh = !invul, landed = eff > 0;
    if (landed) pb.hp -= armorReduce(eff);
    pb.lastDmg = fresh ? dmg : landed ? Math.max(dmg, pb.lastDmg) : pb.lastDmg;
    if (fresh) pb.hurt = HURT_TICKS;
    log.landed = landed; log.dmg = landed ? armorReduce(eff) : 0;
    if (!fresh) return;
    const sk = q.sprint;
    log.sprint = sk;
    const dx = pb.pos[0] - pa.pos[0], dz = pb.pos[2] - pa.pos[2], dh = Math.hypot(dx, dz) + 1e-6, k = this.kbMult;
    const sa = Math.sin(pa.yaw), ca = Math.cos(pa.yaw);
    const kx = dx / dh * KB_BASE * k + (sk ? -sa * KB_SPRINT * k : 0);
    const kz = dz / dh * KB_BASE * k + (sk ? -ca * KB_SPRINT * k : 0);
    pb.kbq[(this.tick + this.down[b]) % HIST] = [kx, kz, 0.4 * k];
    if (sk) { pa.vel[0] *= 0.6; pa.vel[2] *= 0.6; pa.sprint = false; pa.lock = true; }
  }
  applyKb() {
    const slot = this.tick % HIST;
    for (const p of this.P) {
      const kb = p.kbq[slot]; if (!kb) continue;
      p.kbq[slot] = null;
      const vy = p.ground ? Math.min(0.4, p.vel[1] / 2 + kb[2]) : p.vel[1];
      p.vel[0] = p.vel[0] / 2 + kb[0]; p.vel[2] = p.vel[2] / 2 + kb[1]; p.vel[1] = vy;
    }
  }
}

// ---------------------------------------------------------------- policy (MLP, greedy)
const NVEC = [3, 3, 2, 2, 5];
class Policy {
  constructor(buf) {
    const f = new Float32Array(buf); let o = 0;
    const take = n => { const a = f.subarray(o, o + n); o += n; return a; };
    this.W1 = take(256 * 208); this.b1 = take(256); this.W2 = take(256 * 256); this.b2 = take(256);
    this.W3 = take(15 * 256); this.b3 = take(15);
    this.h1 = new Float32Array(256); this.h2 = new Float32Array(256); this.out = new Float32Array(15);
  }
  static lin(W, b, x, y, nin, act) {
    for (let i = 0; i < y.length; i++) {
      let s = b[i]; const r = i * nin;
      for (let j = 0; j < nin; j++) s += W[r + j] * x[j];
      y[i] = act ? Math.tanh(s) : s;
    }
  }
  logits(x) {
    Policy.lin(this.W1, this.b1, x, this.h1, 208, true);
    Policy.lin(this.W2, this.b2, this.h1, this.h2, 256, true);
    Policy.lin(this.W3, this.b3, this.h2, this.out, 256, false);
    return this.out;
  }
  act(x) {
    const l = this.logits(x), a = []; let o = 0;
    for (const n of NVEC) { let best = 0; for (let k = 1; k < n; k++) if (l[o + k] > l[o + best]) best = k; a.push(best); o += n; }
    return a;
  }
}

// ---------------------------------------------------------------- humanizer (human.py)
const DEG = PI / 180;
const LEVELS = {
  kerge: { react: [5, 7], maxTurn: 11, aimGain: 0.35, offsetNoise: 1.3, tremor: 0.5, extraWait: 7, pEarly: 0.10, pWhiff: 0.03 },
  keskmine: { react: [3, 5], maxTurn: 16, aimGain: 0.45, offsetNoise: 0.75, tremor: 0.3, extraWait: 4, pEarly: 0.05, pWhiff: 0.008 },
  raske: { react: [2, 4], maxTurn: 20, aimGain: 0.55, offsetNoise: 0.45, tremor: 0.2, extraWait: 2, pEarly: 0.03, pWhiff: 0.0 },
};
const SMOOTH = 0.55, OFFSET_DECAY = 0.04, L = 8, MIN_GAP = 2, MIN_HOLD = 3;
const STRIKE_REACH = [0, 2.8, 2.95, 3.1, 2.95];
class Humanizer {
  constructor(level = "keskmine") { this.setLevel(level); this.buf = null; this.ptr = 0; this.fresh(); }
  setLevel(level) {
    const p = LEVELS[level]; this.level = level;
    this.react = p.react; this.maxTurn = p.maxTurn * DEG; this.aimGain = p.aimGain;
    this.offsetNoise = p.offsetNoise * DEG; this.tremor = p.tremor * DEG; this.extraWait = p.extraWait;
    this.pEarly = p.pEarly; this.pWhiff = p.pWhiff;
  }
  fresh() {
    this.R = randint(this.react[0], this.react[1] + 1); this.rate = 0; this.offset = 0; this.wait = -1;
    this.sinceClick = 99; this.turns = new Float64Array(L); this.keys = [1, 1, 0, 0]; this.keyT = [99, 99, 99, 99]; this.anyT = 99;
  }
  observe(obs) {
    if (!this.buf) this.buf = Array.from({ length: L }, () => obs);
    this.ptr = (this.ptr + 1) % L;
    this.buf[this.ptr] = obs;
    let same = true;
    for (let i = 0; i < FRAME_DIM; i++) if (Math.abs(obs[i] - obs[3 * FRAME_DIM + i]) >= 1e-6) { same = false; break; }
    if (same) { for (let k = 0; k < L; k++) this.buf[k] = obs; this.fresh(); }
    return this.buf[((this.ptr - this.R) % L + L) % L];
  }
  toRaw(x, h) {
    const o = x.subarray(3 * FRAME_DIM), R = this.R;
    const relF = o[I.df] * 10 + (o[I.op_vf] - o[I.my_vf]) / 3 * R;
    const relR = o[I.dr] * 10 + (o[I.op_vr] - o[I.my_vr]) / 3 * R;
    const dist = Math.hypot(relF, relR), ang = Math.atan2(relR, relF), dy = o[I.dy] * 2;
    let moved = 0;
    for (let k = 0; k < R; k++) moved += this.turns[((this.ptr - k) % L + L) % L];
    const resid = ang + moved;
    this.offset += -OFFSET_DECAY * this.offset + normal(this.offsetNoise);
    const cmd = clip(this.aimGain * (-resid + this.offset), -this.maxTurn, this.maxTurn);
    this.rate = SMOOTH * this.rate + (1 - SMOOTH) * cmd;
    const yaw = clip(this.rate + normal(this.tremor), -this.maxTurn, this.maxTurn);
    this.sinceClick += 1;
    const charge = Math.min((this.sinceClick + 0.5) / SWORD_COOLDOWN, 1);
    const reach = Math.hypot(Math.max(dist - HALF_WIDTH, 0), Math.max(Math.max(dy - EYE, EYE - (dy + HEIGHT)), 0));
    const strike = h[4];
    const falling = o[I.my_ground] < 0.5 && o[I.my_vy] < 0;
    const aimed = Math.abs(resid + yaw) <= Math.atan2(HALF_WIDTH + 0.1, Math.max(dist, 0.5)) + 1.5 * DEG;
    const want = strike > 0 && (strike !== 4 || falling) && reach <= STRIKE_REACH[strike] && aimed;
    const ready = want && charge >= 0.95;
    if (ready && this.wait < 0) this.wait = randint(0, this.extraWait);
    let click = ready && this.wait === 0;
    if (ready && this.wait > 0) this.wait -= 1;
    const early = want && charge >= 0.8 && charge < 0.95 && Math.random() < this.pEarly;
    const whiff = dist < 4.5 && charge >= 0.9 && Math.random() < this.pWhiff;
    click = click || early || whiff;
    if (click || !ready) this.wait = -1;
    if (click) this.sinceClick = 0;
    this.turns[this.ptr] = yaw;
    for (let k = 0; k < 4; k++) this.keyT[k]++;
    this.anyT++;
    for (let k = 0; k < 4; k++) {
      if (h[k] !== this.keys[k] && this.keyT[k] >= MIN_HOLD && this.anyT >= MIN_GAP) {
        this.keys[k] = h[k]; this.keyT[k] = 0; this.anyT = 0; break;
      }
    }
    return { fwd: this.keys[0], strafe: this.keys[1], jump: this.keys[2], sprint: this.keys[3], attack: click ? 1 : 0, yaw };
  }
}

root.MCPVP = { Sim, Policy, Humanizer, LEVELS, I, FRAME_DIM, OBS_DIM, EYE, HEIGHT, HALF_WIDTH, SWORD_COOLDOWN, ARENA, G, MAX_HP, wrap };
})(typeof window !== 'undefined' ? window : globalThis);
