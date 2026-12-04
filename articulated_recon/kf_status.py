"""Status of the selected scenes: completion, closest approach before correction, max joint change, silhouettes.
python kf_status.py   (reads deck5/selection.json)"""
import json
from pathlib import Path
R = Path(__file__).resolve().parent
S = json.load(open(R / "deck5/selection.json"))
sil = json.load(open(R / "results/kf/silcheck.json")) if (R / "results/kf/silcheck.json").exists() else {}
for g in ("robot", "human"):
    print(f"== {g}")
    for n in S[g]:
        d = R / "results/real_v2" / f"kf_p_{n}_pred_s1.0r24"
        c = json.load(open(d / "complete.json")) if (d / "complete.json").exists() else {}
        ap = [round(c[k]) for k in ("approach_mm", "grasp_approach_mm", "release_approach_mm", "release_on_table_drop_mm") if c.get(k) is not None]
        jc = max(c.get("robot_change_max_joint_deg", [0]) or [0])
        s = sil.get(f"kf_p_{n}_pred", {})
        vid = (d / "overlay3_interp_complete.mp4").exists()
        print(f"  {n:16s} {c.get('type', '?'):6s} {str(c.get('status', 'NO COMPLETE'))[:28]:28s} approach {str(ap):16s} change {jc:5.0f}  sil {s.get('fit')} -> {s.get('completed')}  video {vid}")
