"""Recorded robot state (RH20T full-res transformed/joint.npy, gripper.npy) at the planner keyframe times, written
into real/v2/kf_<name>_<src>/obs.npz (q_gt, gripper_width_mm) for SCORING only (the fit never reads them with --no_recal).
Keyframe k time = first colour timestamp of view 0 + frame_times_s[k].  python kf_gtq.py <kf dir names>"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent
for n in sys.argv[1:]:
    d = ROOT / "real/v2" / n; m = json.load(open(d / "meta.json"))
    km = json.load(open(ROOT / "results/kf" / (n[3:]) / "meta.json"))
    cfg = int(m["episode"].split("cfg_")[1][:4])
    H = Path(f"/n/netscratch/ydu_lab/Lab/akiruga/rh20t_hq/data/RH20T_cfg{cfg}") / m["episode"]
    s0 = km["camera_serials"][0]
    c0 = int(np.asarray(np.load(H / f"cam_{s0}/timestamps.npy", allow_pickle=True).item()["color"])[0])
    J = np.load(H / "transformed/joint.npy", allow_pickle=True).item(); G = np.load(H / "transformed/gripper.npy", allow_pickle=True).item()
    js = J[s0] if s0 in J else J[list(J)[0]]; gs = G[s0] if s0 in G else G[list(G)[0]]
    jk = np.array(sorted(int(k) for k in js)); gk = np.array(sorted(int(k) for k in gs))
    tq = [c0 + int(t * 1000) for t in km["frame_times_s"]]
    q = np.stack([np.asarray(js[jk[np.argmin(np.abs(jk - t))]], np.float32)[:7] for t in tq])
    gw = np.array([float(gs[gk[np.argmin(np.abs(gk - t))]]["gripper_info"][0]) for t in tq], np.float32)
    z = dict(np.load(d / "obs.npz")); z["q_gt"] = q; z["gripper_width_mm"] = gw
    np.savez(d / "obs.npz", **z)
    print(n, "q_gt set; gripper width mm", np.round(gw, 1).tolist(), "max |dt| ms", int(max(np.min(np.abs(jk - t)) for t in tq)))
