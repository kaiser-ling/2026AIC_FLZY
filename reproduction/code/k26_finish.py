"""Wait for the Kimi-K2.6 run to finish, then drop errored rows and re-run them (up to 3 rounds)."""
import json, subprocess, time
from pathlib import Path

OUT = Path("sg_Kimi-K2.6.jsonl")
CMD = ["python3", "api_ground.py", "--ids", "k26_ids.json", "--model", "Pro/moonshotai/Kimi-K2.6",
       "--out", str(OUT), "--workers", "8", "--root", "data/semifinal"]

while subprocess.run(["pgrep", "-f", "api_ground.py.*Kimi"], capture_output=True).returncode == 0:
    time.sleep(120)
for rnd in range(3):
    rows = [json.loads(l) for l in OUT.read_text(encoding="utf-8").splitlines() if l.strip()]
    good = {r["id"]: r for r in rows if not r.get("error") and r.get("raw4")}
    n_bad = len({r["id"] for r in rows}) - len(good)
    print(f"round {rnd}: good={len(good)} bad={n_bad}", flush=True)
    if n_bad == 0:
        break
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in good.values()), encoding="utf-8")
    subprocess.run(CMD)
print("K26 FINISHED", flush=True)
