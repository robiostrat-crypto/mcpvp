"""Keeps the sparring bot up: relaunches the bot's Minecraft window and play.py if either is gone.
Stop it with stop_bot.bat."""
import os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)


def procs():
    out = subprocess.run(["powershell", "-NoProfile", "-Command",
                          "Get-CimInstance Win32_Process | ? { $_.Name -match 'java' -or $_.Name -eq 'python.exe' } | % { $_.CommandLine }"],
                         capture_output=True, text=True).stdout
    return out


while True:
    p = procs()
    if "botclient" not in p:
        print(time.strftime("%H:%M"), "bot client missing -> launch", flush=True)
        subprocess.run([sys.executable, os.path.join("botclient", "launch.py")])
    if "play.py" not in p:
        print(time.strftime("%H:%M"), "play.py missing -> start", flush=True)
        subprocess.Popen([sys.executable, "play.py", "model/pvp_bot_human.pt", "--client", "mod", "--coach",
                          "--log", "games.jsonl"], stdout=open("play_out.txt", "a"), stderr=open("play_err.txt", "a"))
    time.sleep(30)
