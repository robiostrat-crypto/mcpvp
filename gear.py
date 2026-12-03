"""Give diamond gear to the bot and players via RCON: python gear.py RLBot MinuNimi"""
import socket, struct, sys, time

def rcon(cmds, host="localhost", port=25575, pw="pvpbot"):
    s = socket.create_connection((host, port), timeout=5)
    def pkt(i, t, body):
        b = struct.pack("<ii", i, t) + body.encode() + b"\0\0"
        s.sendall(struct.pack("<i", len(b)) + b)
        n = struct.unpack("<i", s.recv(4))[0]
        data = b""
        while len(data) < n: data += s.recv(n - len(data))
        return data[8:-2].decode(errors="ignore")
    pkt(1, 3, pw)
    for c in cmds: print(c, "->", pkt(2, 2, c))
    s.close()

names = sys.argv[1:] or ["RLBot"]
cmds = ["gamerule doMobSpawning false", "gamerule doDaylightCycle false", "time set day", "weather clear",
        "kill @e[type=!player]", "gamerule keepInventory true", "gamerule doImmediateRespawn true"]
for n in names:
    cmds += [f"clear {n}", f"effect clear {n}", f"effect give {n} minecraft:instant_health 1 10",
             f"effect give {n} minecraft:saturation 1 20",
             f"item replace entity {n} armor.head with diamond_helmet",
             f"item replace entity {n} armor.chest with diamond_chestplate",
             f"item replace entity {n} armor.legs with diamond_leggings",
             f"item replace entity {n} armor.feet with diamond_boots",
             f"item replace entity {n} hotbar.0 with diamond_sword"]
if len(names) == 2:
    cmds += [f"tp {names[1]} {names[0]}", f"execute at {names[0]} run tp {names[1]} ~6 ~ ~"]
for i in range(30):
    try: rcon(cmds); break
    except OSError: time.sleep(2)
