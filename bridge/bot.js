// Mineflayer side of the bridge.
// Every physics tick: send the observable game state as one JSON line on stdout.
// Read raw actions [fwd, strafe, jump, sprint, attack, yawIdx] as JSON lines on stdin
// and apply the most recent one. Logs go to stderr.
//
// usage: node bot.js --host localhost --port 25565 --name RLBot [--target Steve] [--auth offline]
const mineflayer = require('mineflayer')
const readline = require('readline')
const Vec3 = require('vec3')

const args = Object.fromEntries(process.argv.slice(2).reduce((acc, v, i, a) =>
  v.startsWith('--') ? [...acc, [v.slice(2), a[i + 1]]] : acc, []))
const YAW_DELTAS = [-40, -15, -5, -1.5, 0, 1.5, 5, 15, 40].map(d => d * Math.PI / 180)
const TERRAIN_OFFS = []
for (const f of [-2, -1, 0, 1, 2]) for (const r of [-2, -1, 0, 1, 2]) TERRAIN_OFFS.push([f, r])
const SWORD_COOLDOWN = 12.5
const log = (...m) => process.stderr.write('[bot] ' + m.join(' ') + '\n')

const bot = mineflayer.createBot({
  host: args.host || 'localhost',
  port: +(args.port || 25565),
  username: args.name || 'RLBot',
  auth: args.auth || 'offline',
  version: args.version || false, // auto-detect from server
})

let sinceAtk = SWORD_COOLDOWN, myHurt = 0
let target = null
let noTargetTicks = 0
const opp = { since: SWORD_COOLDOWN, hurt: 0, prev: null, vel: { x: 0, y: 0, z: 0 } }
let action = null
const ev = { op_swing: 0, op_hit_me: 0, me_hit_op: 0 }

const send = obj => process.stdout.write(JSON.stringify(obj) + '\n')

function pickTarget () {
  const players = Object.values(bot.entities).filter(e => e.type === 'player' && e !== bot.entity)
  if (args.target) return players.find(e => e.username === args.target) || null
  let best = null, bd = Infinity
  for (const e of players) {
    const d = e.position.distanceTo(bot.entity.position)
    if (d < bd) { bd = d; best = e }
  }
  return best
}

function groundHeight (x, z, feetY) {
  // top of the highest solid block in a small window around the feet
  const by = Math.floor(feetY)
  for (let dy = 3; dy >= -3; dy--) {
    const b = bot.blockAt(new Vec3(Math.floor(x), by + dy, Math.floor(z)))
    if (b && b.boundingBox === 'block') return by + dy + 1
  }
  return feetY - 3
}

function entityHealth (e) {
  if (typeof e.health === 'number') return e.health
  // LivingEntity health metadata index differs per protocol version
  const v = bot.registry.version
  const idx = v['>=']('1.17') ? 9 : v['>=']('1.10') ? 7 + (v['>=']('1.14') ? 1 : 0) : 6
  const h = e.metadata && e.metadata[idx]
  return typeof h === 'number' && h > 0 ? h : null
}

function isSprinting (e) {
  const flags = e.metadata && e.metadata[0]
  return typeof flags === 'number' ? (flags & 0x08) !== 0 : false
}

// --- 1.21.6+ fixes (ported from the old bridge) ---
// Sprint: we own the sprint key and send player_input / entity_action once per tick, only on change.
let sprintCtl = false, srvSprint = false, lastInputKey = null
function wrapSprint () { // setControlState exists only after the physics plugin loads
  const origSet = bot.setControlState.bind(bot), origGet = bot.getControlState.bind(bot)
  bot.setControlState = (control, state) => { if (control === 'sprint') { sprintCtl = !!state; return } return origSet(control, state) }
  bot.getControlState = control => control === 'sprint' ? sprintCtl : origGet(control)
}
function sendInputs () {
  const c = bot.controlState
  try {
    const inputs = { forward: c.forward, backward: c.back, left: c.left, right: c.right, jump: c.jump, shift: c.sneak, sprint: sprintCtl }
    const key = JSON.stringify(inputs)
    if (key !== lastInputKey) { bot._client.write('player_input', { inputs }); lastInputKey = key }
    const on = sprintCtl && c.forward
    if (on !== srvSprint) {
      bot._client.write('entity_action', { entityId: bot.entity.id, actionId: on ? 'start_sprinting' : 'stop_sprinting', jumpBoost: 0 })
      srvSprint = on
    }
  } catch (e) {}
}
bot.on('spawn', () => { srvSprint = false; lastInputKey = null })
// Knockback: on 1.21.9+ entity_velocity is already blocks/tick, but mineflayer divides it by 8000.
bot._client.on('entity_velocity', p => {
  if (bot.entity && p.entityId === bot.entity.id && p.velocity) {
    const v = p.velocity
    process.nextTick(() => bot.entity.velocity.set(v.x, v.y, v.z))
  }
})

bot.once('spawn', () => {
  log('spawned, version', bot.version)
  wrapSprint()
  const orig = bot.physics.simulatePlayer.bind(bot.physics)
  bot.physics.simulatePlayer = (state, world) => { state.control = { ...state.control, sprint: sprintCtl }; return orig(state, world) }
  bot.on('physicsTick', sendInputs)
  const sword = bot.inventory.items().find(i => i.name.endsWith('_sword'))
  if (sword) bot.equip(sword, 'hand').catch(() => {})
})
bot.on('respawn', () => { send({ event: 'reset' }); sinceAtk = SWORD_COOLDOWN; myHurt = 0 })
bot.on('entitySwingArm', e => { if (target && e.id === target.id) { opp.since = 0; ev.op_swing = 1 } })
bot.on('entityHurt', e => {
  if (e === bot.entity) { myHurt = 10; ev.op_hit_me = 1 }
  else if (target && e.id === target.id) { opp.hurt = 10; ev.me_hit_op = 1 }
})
// round ends (for the coach): who died
bot.on('death', () => send({ event: 'round_end', winner: 'op' }))
bot.on('entityDead', e => { if (target && e.id === target.id) send({ event: 'round_end', winner: 'me' }) })
bot.on('kicked', r => log('kicked', JSON.stringify(r)))
bot.on('error', e => log('error', e.message))
bot.on('end', () => { log('disconnected'); process.exit(0) })

bot.on('physicsTick', () => {
  sinceAtk++; opp.since++
  myHurt = Math.max(myHurt - 1, 0); opp.hurt = Math.max(opp.hurt - 1, 0)

  const t = pickTarget()
  if (!t && ++noTargetTicks % 100 === 1) log('no target visible; players in tab list:', Object.keys(bot.players).join(','))
  if (t) noTargetTicks = 0
  if (!t) { if (target) send({ event: 'reset' }); target = null; bot.clearControlStates(); return }
  if (!target || t.id !== target.id) { target = t; opp.prev = null; send({ event: 'reset' }) }

  const me = bot.entity
  const p = t.position
  if (opp.prev) opp.vel = { x: p.x - opp.prev.x, y: p.y - opp.prev.y, z: p.z - opp.prev.z }
  opp.prev = p.clone()

  const s = Math.sin(me.yaw), c = Math.cos(me.yaw)
  const terrain = TERRAIN_OFFS.map(([f, r]) =>
    groundHeight(me.position.x - s * f + c * r, me.position.z - c * f - s * r, me.position.y) - me.position.y)
  const hp = entityHealth(t)
  send({
    my: {
      pos: [me.position.x, me.position.y, me.position.z],
      vel: [me.velocity.x, me.velocity.y, me.velocity.z],
      yaw: me.yaw, hp: bot.health, cd: Math.min((sinceAtk + 0.5) / SWORD_COOLDOWN, 1),
      ground: me.onGround ? 1 : 0, sprint: bot.getControlState('sprint') ? 1 : 0, hurt: myHurt / 10,
      sat: Number.isFinite(bot.foodSaturation) ? bot.foodSaturation : 0,
      ping: (bot.player && Number.isFinite(bot.player.ping) && bot.player.ping > 0) ? bot.player.ping : 50,
    },
    op: {
      pos: [p.x, p.y, p.z], vel: [opp.vel.x, opp.vel.y, opp.vel.z], yaw: t.yaw, pitch: t.pitch,
      name: t.username,
      hp: hp ?? 0, hp_known: hp == null ? 0 : 1,
      cd: Math.min((opp.since + 0.5) / SWORD_COOLDOWN, 1),
      ground: t.onGround ? 1 : 0, sprint: isSprinting(t) ? 1 : 0, hurt: opp.hurt / 10,
    },
    terrain,
    ev: { ...ev },
  })
  ev.op_swing = ev.op_hit_me = ev.me_hit_op = 0
  if (action) apply(action, t)
})

let pitchState = 0
function apply ([fwd, strafe, jump, sprint, attack, yawIdx, yawDelta], t) {
  bot.setControlState('forward', fwd === 2)
  bot.setControlState('back', fwd === 0)
  bot.setControlState('left', strafe === 0)
  bot.setControlState('right', strafe === 2)
  bot.setControlState('jump', jump === 1)
  bot.setControlState('sprint', sprint === 1 && fwd === 2)
  const me = bot.entity
  // human-like policies send a continuous yaw delta (radians) as the 7th value
  const human = typeof yawDelta === 'number' && Number.isFinite(yawDelta)
  const yaw = me.yaw + (human ? yawDelta : YAW_DELTAS[yawIdx])
  // the policy only controls yaw; pitch tracks the opponent's chest
  const dx = t.position.x - me.position.x, dz = t.position.z - me.position.z
  const dy = t.position.y + 1.0 - (me.position.y + 1.62)
  const pitchTarget = Math.atan2(dy, Math.sqrt(dx * dx + dz * dz))
  // human mode: pitch follows smoothly with a little noise instead of snapping
  pitchState = human ? pitchState + 0.3 * (pitchTarget - pitchState) + (Math.random() - 0.5) * 0.02 : pitchTarget
  const pitch = pitchState
  bot.look(yaw, pitch, true)
  if (attack === 1) {
    sinceAtk = 0
    const eye = me.position.offset(0, 1.62, 0)
    if (eye.distanceTo(t.position.offset(0, 0.9, 0)) <= 3.4) {
      const sprintHit = srvSprint
      bot.attack(t)
      if (sprintHit) { // like the vanilla client: a sprint hit slows you and stops the sprint
        me.velocity.x *= 0.6; me.velocity.z *= 0.6
        bot.setControlState('sprint', false)
      }
    } else bot.swingArm()
  }
}

// stdin: an action array per tick, or {"chat": "..."} for coach messages
readline.createInterface({ input: process.stdin }).on('line', line => {
  let m
  try { m = JSON.parse(line) } catch (e) { return log('bad action', line) }
  if (Array.isArray(m)) action = m
  else if (m && typeof m.chat === 'string') {
    if (m.whisper && target && target.username) bot.whisper(target.username, m.chat)
    else bot.chat(m.chat)
  }
})
