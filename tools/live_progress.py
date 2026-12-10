"""Merge the local training logs into docs/progress.json (runs named in progress.py RUNS that exist here).
Keeps the older runs already in docs/progress.json, replaces runs with the same name."""
import json, os, subprocess, sys
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
subprocess.run([sys.executable, os.path.join(R, "progress.py")], check=True, capture_output=True, cwd=R)
new = json.load(open(os.path.join(R, "progress.json")))
os.remove(os.path.join(R, "progress.json"))
names = set(sys.argv[1:]) or {"Uus füüsika (punkt 5)", "Uus füüsika 2", "GitHub treening"}
runs = [r for r in new["runs"] if r["name"] in names and r["steps"] > 0]
d = json.load(open(os.path.join(R, "docs", "progress.json")))
d["runs"] = [r for r in d["runs"] if r["name"] not in {x["name"] for x in runs}] + runs
d["updated"] = new["updated"]
if "exploiter" in new: d["exploiter"] = new["exploiter"]
elif any(r["name"] == "GitHub treening" for r in runs): d.pop("exploiter", None)
json.dump(d, open(os.path.join(R, "docs", "progress.json"), "w"))
print(d["updated"], [(r["name"], r["steps"], r.get("running")) for r in runs])
