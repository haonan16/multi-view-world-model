"""Score MANO MuJoCo runs (default + variants) with the coordinator's success criteria.
python mjv_score.py  -> prints per run + passing (scene, variant) pairs; writes results/mujoco/mano_pass.json"""
import glob, json
from pathlib import Path
R = Path(__file__).resolve().parent / "results/mujoco"
rows = []
for f in sorted(glob.glob(str(R / "rh20t_human_*.json")) + glob.glob(str(R / "variants/rh20t_human_*.json"))):
    d = json.load(open(f))
    if "contact_steps" not in d:
        continue
    t, c = d["type"], d["contact_steps"]; mv = d.get("target_sim_move_mm") or 0; wr = d.get("wrist_track_end_mm", 1e9)
    if t in ("press", "touch"):
        ok = c > 0 and mv < 25
    elif t == "push":
        ok = c > 0 and mv >= 20
    elif t == "carry":
        ok = (d.get("target_end_err_mm") or 1e9) < 60 and d.get("lift_mm", 0) >= 15 and c > 0
    else:
        ok = None                                    # slide / hinge: not counted
    ok = ok and wr < 30 if ok is not None else None
    rows.append(dict(name=d["name"], variant=d.get("variant", "default"), type=t, ok=ok, contact=c, move=round(mv),
                     end=round(d.get("target_end_err_mm") or 0), lift=round(d.get("lift_mm", 0)), wrist=round(wr),
                     video=str(Path(f).with_suffix(".mp4"))))
for r in rows:
    print(f"{r['name']:16s} {r['variant']:15s} {r['type']:6s} ok={r['ok']} contact={r['contact']} move={r['move']} end={r['end']} lift={r['lift']} wrist={r['wrist']}")
P = [r for r in rows if r["ok"]]
print("PASS", len(P), "runs,", len({r["name"] for r in P}), "scenes")
json.dump(P, open(R / "mano_pass.json", "w"), indent=1)
