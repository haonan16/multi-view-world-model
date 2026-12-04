"""Flange -> recorded RH20T TCP distance along the flange z, from FK of recorded joints (hq transformed data).
python measure_tcp.py <cfg> <urdf> <flange link> [n_arm_joints]"""
import sys, glob
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from artirecon.robot import URDFRobot
cfg, urdf, flange = int(sys.argv[1]), sys.argv[2], sys.argv[3]; na = int(sys.argv[4]) if len(sys.argv) > 4 else 7
r = URDFRobot(urdf, device="cpu", n_pts_per_m2=500)
eps = [p for p in sorted(glob.glob(f"/n/netscratch/ydu_lab/Lab/akiruga/rh20t_hq/data/RH20T_cfg{cfg}/task_*")) if "human" not in p and Path(p, "transformed/tcp_base.npy").exists()][:3]
vals = []
for e in eps:
    tb = np.load(f"{e}/transformed/tcp_base.npy", allow_pickle=True).item(); j = np.load(f"{e}/transformed/joint.npy", allow_pickle=True).item()
    s = list(j)[0]; J = j[s]; X = {int(y["timestamp"]): np.array(y["tcp"]) for y in tb[s] if y.get("tcp") is not None}
    for k in sorted(set(int(k) for k in J) & set(X))[::50][:8]:
        q = np.r_[np.array(J[k])[:na], 0.04, 0.04]
        T = r.fk(torch.tensor(np.array([q]), dtype=torch.float32))[flange][0].numpy()
        d = X[k][:3] - T[:3, 3]; a = d @ T[:3, 2]; vals.append((a, np.linalg.norm(d - a * T[:3, 2])))
v = np.array(vals); print(f"cfg{cfg}: along {np.median(v[:,0]):.4f} (sd {v[:,0].std():.4f}) off-axis {np.median(v[:,1]):.4f}  n={len(v)} eps={len(eps)}")
