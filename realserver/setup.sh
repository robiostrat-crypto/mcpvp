#!/usr/bin/env bash
# Download + configure a vanilla Minecraft server for the sim-to-real check (point 4 in HANDOFF.md).
# usage: bash realserver/setup.sh [version]      -> realserver/server/ (not committed)
set -euo pipefail
VER="${1:-1.21.11}"
DIR="$(cd "$(dirname "$0")" && pwd)/server"
mkdir -p "$DIR"; cd "$DIR"
if [ ! -f server.jar ]; then
  MANIFEST=$(curl -fsS https://piston-meta.mojang.com/mc/game/version_manifest_v2.json)
  VURL=$(python3 -c "import json,sys;d=json.loads(sys.argv[1]);print([v['url'] for v in d['versions'] if v['id']==sys.argv[2]][0])" "$MANIFEST" "$VER")
  JURL=$(curl -fsS "$VURL" | python3 -c "import json,sys;print(json.load(sys.stdin)['downloads']['server']['url'])")
  curl -fsS -o server.jar "$JURL"
fi
echo "eula=true" > eula.txt
cat > server.properties <<P
online-mode=false
level-type=minecraft\:flat
generate-structures=false
spawn-monsters=false
spawn-animals=false
spawn-npcs=false
difficulty=easy
gamemode=survival
spawn-protection=0
allow-flight=true
view-distance=4
simulation-distance=4
enable-rcon=true
rcon.port=25575
rcon.password=pvpbot
server-port=25565
max-players=4
P
echo "ok: $DIR (start: cd $DIR && java -Xmx2G -jar server.jar nogui)"
