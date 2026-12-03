// Local flying-squid server for testing the bridge (offline mode, survival, flat world).
const mcServer = require('flying-squid')
mcServer.createMCServer({
  motd: 'mcpvp test', port: +(process.argv[2] || 25599), 'max-players': 10,
  'online-mode': false, logging: true, gameMode: 0, difficulty: 1,
  generation: { name: 'superflat', options: { worldHeight: 80 } },
  kickTimeout: 10000, plugins: {}, modpe: false, 'view-distance': 4,
  'player-list-text': { header: 'mcpvp', footer: 'test' },
  'everybody-op': true, 'max-entities': 50, version: process.argv[3] || '1.21.4',
})
