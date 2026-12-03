"""Launch a second, offline Minecraft 1.21.11 Fabric client named RLBot (own game dir) for the real-client bot.
usage: python botclient/launch.py [--name RLBot] [--server localhost]"""
import argparse, json, os, platform, subprocess, uuid

ap = argparse.ArgumentParser()
ap.add_argument("--name", default="RLBot")
ap.add_argument("--server", default="localhost")
ap.add_argument("--java", default=r"C:\Users\robio\.vscode\extensions\redhat.java-1.58.0-win32-x64\jre\25.0.4.1-win32-x86_64\bin\javaw.exe")
args = ap.parse_args()

MC = os.path.join(os.environ["APPDATA"], ".minecraft")
HERE = os.path.dirname(os.path.abspath(__file__))
GAME = os.path.join(HERE, "game")
os.makedirs(os.path.join(GAME, "mods"), exist_ok=True)

def load(vid):
    return json.load(open(os.path.join(MC, "versions", vid, vid + ".json")))

def allowed(rules):
    if not rules: return True
    ok = False
    for r in rules:
        osr = r.get("os", {})
        if "features" in r: continue
        match = (not osr.get("name") or osr["name"] == "windows") and (not osr.get("arch") or osr["arch"] == "x86" and platform.architecture()[0] == "32bit")
        if match: ok = r["action"] == "allow"
    return ok

def lib_path(lib):
    if "downloads" in lib and "artifact" in lib["downloads"]:
        return os.path.join(MC, "libraries", lib["downloads"]["artifact"]["path"])
    g, a, v = lib["name"].split(":")[:3]
    return os.path.join(MC, "libraries", *g.split("."), a, v, f"{a}-{v}.jar")

fab = load("fabric-loader-0.19.3-1.21.11")
van = load(fab["inheritsFrom"])
cp, seen = [], set()
for lib in fab["libraries"] + van["libraries"]:
    if not allowed(lib.get("rules")): continue
    key = ":".join(lib["name"].split(":")[:2] + lib["name"].split(":")[3:])  # group:artifact[:classifier]
    if key in seen: continue
    seen.add(key)
    if lib["name"].startswith("net.fabricmc:fabric-loader:"): lib = {"name": "net.fabricmc:fabric-loader:0.20.1"}  # pvpbot mod needs >=0.20.1
    p = lib_path(lib)
    if os.path.exists(p): cp.append(p)
    else: print("missing", p)
cp.append(os.path.join(MC, "versions", van["id"], van["id"] + ".jar"))

natives = os.path.join(GAME, "natives")
os.makedirs(natives, exist_ok=True)
opts = os.path.join(GAME, "options.txt")
if not os.path.exists(opts):  # small window, no pause when unfocused, quiet
    open(opts, "w").write("pauseOnLostFocus:false\nrenderDistance:4\nsimulationDistance:5\nmaxFps:60\n"
                          "soundCategory_master:0.0\noverrideWidth:640\noverrideHeight:400\nonboardAccessibility:false\n"
                          "tutorialStep:none\njoinedFirstServer:true\nskipMultiplayerWarning:true\n")
cmd = [args.java, "-Xmx2G", "-Djava.library.path=" + natives, "-Dorg.lwjgl.system.SharedLibraryExtractPath=" + natives,
       "-Dpvpbot.port=5007", "-Dpvpbot.autostart=true", "-cp", os.pathsep.join(cp), fab["mainClass"],
       "--username", args.name, "--uuid", uuid.uuid3(uuid.NAMESPACE_DNS, "OfflinePlayer:" + args.name).hex,
       "--accessToken", "0", "--userType", "legacy", "--version", fab["id"],
       "--gameDir", GAME, "--assetsDir", os.path.join(MC, "assets"), "--assetIndex", van["assetIndex"]["id"],
       "--width", "640", "--height", "400", "--quickPlayMultiplayer", args.server]
log = open(os.path.join(HERE, "client.log"), "w")
subprocess.Popen(cmd, cwd=GAME, stdout=log, stderr=subprocess.STDOUT)
print("launched", args.name, "->", args.server, "(mod port 5007)")


