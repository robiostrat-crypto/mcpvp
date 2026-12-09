// Sim-to-real check (HANDOFF point 4): two mineflayer bots fight scripted trials on a real vanilla server and
// every tick of both is logged. The server is the ground truth for what env.py models on the server side:
// knockback packets, damage (charge, crit, armor), i-frames, sprint-hit slowdown, reach.
//
// usage (server from setup.sh running):  node realserver/duel.js --trials 300 --out realserver/duel.jsonl
// then:                                  python realserver/compare.py realserver/duel.jsonl
module.paths.push(require('path').join(__dirname, '..', 'bridge', 'node_modules'))
const mineflayer = require('mineflayer')
const net = require('net')
const fs = require('fs')

const args = Object.fromEntries(process.argv.slice(2).reduce((acc, v, i, a) =>
  v.startsWith('--') ? [...acc, [v.slice(2), a[i + 1]]] : acc, []))
const HOST = args.host || 'localhost', PORT = +(args.port || 25565)
const TRIALS = +(args.trials || 200), SEED = +(args.seed || 1)
const out = fs.createWriteStream(args.out || 'realserver/duel.jsonl')
const log = (...m) => process.stderr.write('[duel] ' + m.join(' ') + '\n')
let rs = SEED >>> 0
const rnd = () => { rs = (rs * 1664525 + 1013904223) >>> 0; return rs / 4294967296 }
const pick = a => a[Math.floor(rnd() * a.length)]
const sleep = ms => new Promise(r => setTimeout(r, ms))

// ---------- RCON ----------
function rconClient (port = 25575, pw = 'pvpbot') {
  return new Promise((resolve, reject) => {
    const s = net.connect(port, HOST); let buf = Buffer.alloc(0), id = 0; const waiting = new Map()
    s.on('data', d => {
      buf = Buffer.concat([buf, d])
      while (buf.length >= 4 && buf.length >= 4 + buf.readInt32LE(0)) {
        const n = buf.readInt32LE(0), rid = buf.readInt32LE(4), body = buf.slice(12, 4 + n - 2).toString()
        buf = buf.slice(4 + n); const w = waiting.get(rid); if (w) { waiting.delete(rid); w(body) }
      }
    })
    const send = (type, body) => new Promise(res => {
      const i = ++id, b = Buffer.from(body, 'utf8'), p = Buffer.alloc(14 + b.length)
      p.writeInt32LE(10 + b.length, 0); p.writeInt32LE(i, 4); p.writeInt32LE(type, 8); b.copy(p, 12)
      waiting.set(i, res); s.write(p)
    })
    s.on('error', reject)
    s.on('connect', async () => { await send(3, pw); resolve(cmd => send(2, cmd)) })
  })
}

// ---------- bots ----------
function makeBot (name) {
  const bot = mineflayer.createBot({ host: HOST, port: PORT, username: name, auth: 'offline', version: '1.21.11' })
  const st = { name, sent: [], ev: [], sprintCtl: false, srvSprint: false, lastKey: null, air: false, fell: false, since: 100 }
  bot.st = st
  // what the server sees: every movement packet this client sends (position + onGround flag)
  const write = bot._client.write.bind(bot._client)
  bot._client.write = (n, p) => {
    if (n === 'position' || n === 'position_look') {
      const g = p.flags ? !!(p.flags.onGround ?? (p.flags & 1)) : !!p.onGround
      st.sent.push({ pos: [p.x, p.y, p.z], g }); if (st.sent.length > 4) st.sent.shift()
    } else if (n === 'flying' || n === 'look') {
      const last = st.sent[st.sent.length - 1]
      if (last) { st.sent.push({ pos: last.pos, g: p.flags ? !!(p.flags.onGround ?? (p.flags & 1)) : !!p.onGround }); if (st.sent.length > 4) st.sent.shift() }
    }
    return write(n, p)
  }
  bot._client.on('entity_velocity', p => {
    if (!bot.entity || p.entityId !== bot.entity.id) return
    const v = p.velocity
    const s1 = st.sent[st.sent.length - 1], s0 = st.sent[st.sent.length - 2]
    st.ev.push({ type: 'kb', v: [v.x, v.y, v.z], srv_d: s1 && s0 ? [0, 1, 2].map(i => s1.pos[i] - s0.pos[i]) : null, srv_g: s1 ? s1.g : null })
    process.nextTick(() => bot.entity.velocity.set(v.x, v.y, v.z)) // 1.21.9+: blocks/tick (mineflayer divides by 8000)
  })
  bot._client.on('animation', p => { if (p.animation === 4) st.ev.push({ type: 'crit_fx', id: p.entityId }) })
  bot._client.on('damage_event', p => { if (bot.entity && p.entityId === bot.entity.id) st.ev.push({ type: 'dmg_event' }) })
  bot.on('health', () => st.ev.push({ type: 'hp', hp: bot.health }))
  bot.once('spawn', () => {
    const origSet = bot.setControlState.bind(bot)
    bot.setControlState = (c, v) => { if (c === 'sprint') { st.sprintCtl = !!v; return } origSet(c, v) }
    const orig = bot.physics.simulatePlayer.bind(bot.physics)
    bot.physics.simulatePlayer = (s, w) => { s.control = { ...s.control, sprint: st.sprintCtl }; return orig(s, w) }
    bot.on('physicsTick', () => { // player_input / entity_action like bridge/bot.js (1.21.6+)
      const c = bot.controlState
      const inputs = { forward: c.forward, backward: c.back, left: c.left, right: c.right, jump: c.jump, shift: false, sprint: st.sprintCtl }
      const key = JSON.stringify(inputs)
      if (key !== st.lastKey) { bot._client.write('player_input', { inputs }); st.lastKey = key }
      const on = st.sprintCtl && c.forward
      if (on !== st.srvSprint) {
        bot._client.write('entity_action', { entityId: bot.entity.id, actionId: on ? 'start_sprinting' : 'stop_sprinting', jumpBoost: 0 })
        st.srvSprint = on
      }
    })
  })
  bot.on('spawn', () => { st.srvSprint = false; st.lastKey = null })
  bot.on('kicked', r => log(name, 'kicked', JSON.stringify(r)))
  bot.on('error', e => log(name, 'error', e.message))
  return bot
}

function lookAt (bot, t, noise = 0) {
  const me = bot.entity.position, p = t.entity.position
  const dx = p.x - me.x, dz = p.z - me.z, dy = p.y + 1.0 - (me.y + 1.62)
  bot.look(Math.atan2(-dx, -dz) + noise, Math.atan2(dy, Math.hypot(dx, dz)), true)
}

function snap (bot) {
  const e = bot.entity, st = bot.st
  return { pos: [e.position.x, e.position.y, e.position.z], vel: [e.velocity.x, e.velocity.y, e.velocity.z], yaw: e.yaw,
    g: e.onGround ? 1 : 0, hp: bot.health, sprint: st.srvSprint ? 1 : 0, since: st.since, fell: st.fell ? 1 : 0,
    ctl: ['forward', 'back', 'left', 'right', 'jump'].filter(k => bot.controlState[k]) }
}

// one trial = A attacks B once or twice under random conditions; 40 ticks are logged
function newTrial (i) {
  return {
    i,
    a_mode: pick(['sprint', 'sprint', 'walk', 'stand', 'crit', 'sprint_jump']),
    b_mode: pick(['stand', 'stand', 'walk_to', 'walk_away', 'strafe', 'jump', 'sprint_to']),
    gap: 3.5 + rnd() * 2.5,          // start distance
    reach: 2.6 + rnd() * 0.6,        // attack when closer than this (eye to feet, horizontal)
    charge_ticks: pick([4, 7, 10, 12, 13, 15, 20, 30]),
    second: rnd() < 0.4 ? 2 + Math.floor(rnd() * 14) : 0,   // second hit k ticks after the first (i-frames)
  }
}

async function main () {
  const rcon = await rconClient()
  const A = makeBot('SimA'), B = makeBot('SimB')
  await Promise.all([A, B].map(b => new Promise(r => b.once('spawn', r))))
  await sleep(1500)
  for (const c of ['gamerule doMobSpawning false', 'gamerule doDaylightCycle false', 'time set day', 'gamerule naturalRegeneration true',
    'gamerule doImmediateRespawn true', 'gamerule keepInventory true', 'kill @e[type=!player]'])
    await rcon(c)
  // fresh gear: armor wears out (~1 durability per piece per hit) and would break after a few hundred hits
  const gear = async () => {
    for (const n of ['SimA', 'SimB']) {
      for (const [slot, item] of [['armor.head', 'diamond_helmet'], ['armor.chest', 'diamond_chestplate'], ['armor.legs', 'diamond_leggings'],
        ['armor.feet', 'diamond_boots'], ['hotbar.0', 'diamond_sword']]) await rcon(`item replace entity ${n} ${slot} with ${item}`)
    }
  }
  await gear()
  await sleep(500)
  for (const b of [A, B]) { const s = b.inventory.items().find(i => i.name.endsWith('_sword')); if (s) await b.equip(s, 'hand').catch(() => {}) }
  log('ready, versions', A.version, B.version)

  for (let i = 0; i < TRIALS; i++) {
    const T = newTrial(i)
    if (i && i % 20 === 0) await gear()
    for (const b of [A, B]) { b.clearControlStates(); b.st.sprintCtl = false }
    const y = -60, z0 = (i % 20) * 40       // fresh ground every trial, far from the last one
    await rcon(`tp SimA 0.5 ${y} ${z0 + 0.5} 180 0`)
    await rcon(`tp SimB 0.5 ${y} ${(z0 + 0.5 - T.gap).toFixed(3)} 0 0`)
    await rcon('effect give SimA minecraft:instant_health 1 10'); await rcon('effect give SimB minecraft:instant_health 1 10')
    await rcon('effect give SimA minecraft:saturation 1 20'); await rcon('effect give SimB minecraft:saturation 1 20')
    await sleep(1600)                         // let both settle and the i-frames of the heal pass
    A.st.since = 100; A.st.ev = []; B.st.ev = []
    const hits = []; let tick = 0, hitAt = -1, done = false
    await new Promise(resolve => {
      const onTick = () => {
        tick++; A.st.since++
        const ga = A.entity.onGround
        if (ga) { A.st.air = false; A.st.fell = false } else { if (!A.st.air) { A.st.air = true; A.st.prevY = A.entity.position.y } if (A.entity.position.y < A.st.prevY) A.st.fell = true; A.st.prevY = A.entity.position.y }
        lookAt(A, B); lookAt(B, A, T.b_mode === 'strafe' ? 0 : 0)
        const d = Math.hypot(B.entity.position.x - A.entity.position.x, B.entity.position.z - A.entity.position.z)
        // --- victim ---
        B.clearControlStates(); B.st.sprintCtl = false
        if (hitAt < 0 || tick - hitAt < 3) {
          if (T.b_mode === 'walk_to') B.setControlState('forward', true)
          if (T.b_mode === 'sprint_to') { B.setControlState('forward', true); B.setControlState('sprint', true) }
          if (T.b_mode === 'walk_away') B.setControlState('back', true)
          if (T.b_mode === 'strafe') B.setControlState(tick % 20 < 10 ? 'left' : 'right', true)
          if (T.b_mode === 'jump') B.setControlState('jump', true)
        }
        // --- attacker ---
        A.clearControlStates(); A.st.sprintCtl = false
        const wantHit = hits.length === 0 ? (d < T.reach && A.st.since >= T.charge_ticks) : (T.second && tick - hitAt === T.second)
        if (hits.length === 0 && T.a_mode !== 'stand' && d > T.reach - 0.3) {
          A.setControlState('forward', true)
          if (T.a_mode.startsWith('sprint') || T.a_mode === 'crit') A.setControlState('sprint', true)
          if (T.a_mode === 'sprint_jump') A.setControlState('jump', true)
        }
        if (T.a_mode === 'crit' && hits.length === 0 && d < T.reach + 1.2 && A.entity.onGround) A.setControlState('jump', true)
        let atk = null
        const critReady = T.a_mode !== 'crit' || A.st.fell || hits.length > 0 || tick > 150
        if (wantHit && critReady && hits.length < (T.second ? 2 : 1)) {
          atk = { charge_ticks: A.st.since, sprint: A.st.srvSprint ? 1 : 0, g: A.entity.onGround ? 1 : 0, fell: A.st.fell ? 1 : 0, dist: d }
          A.attack(B.entity)
          if (A.st.srvSprint) { A.entity.velocity.x *= 0.6; A.entity.velocity.z *= 0.6 }
          A.st.since = 0; hits.push(tick); if (hitAt < 0) hitAt = tick
        }
        if (T.a_mode === 'stand' && hits.length === 0 && tick > 10 && d > T.reach) { // close in slowly
          A.setControlState('forward', true)
        }
        const rec = { trial: T, tick, A: snap(A), B: snap(B), atk, evA: A.st.ev, evB: B.st.ev, dist: d }
        A.st.ev = []; B.st.ev = []
        out.write(JSON.stringify(rec) + '\n')
        if ((hitAt >= 0 && tick - hitAt >= 40) || tick > 250) { A.removeListener('physicsTick', onTick); resolve() }
      }
      A.on('physicsTick', onTick)
    })
    if (i % 10 === 0) log('trial', i, JSON.stringify(T), 'hits', hits.length)
  }
  out.end(); A.quit(); B.quit(); setTimeout(() => process.exit(0), 500)
}
main().catch(e => { log('fatal', e.stack); process.exit(1) })
