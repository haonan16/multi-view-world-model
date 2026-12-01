"""Silhouette IoU of the robot posed at its RECORDED joints (real frames) vs SAM 3 'robot arm' masks: the ceiling the
model + masks allow.  python kf_silgt.py <kf dir names (gt)>"""
import json, os, pickle, sys
from pathlib import Path
import numpy as np, torch
ROOT = Path(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, str(ROOT))
import artirecon  # noqa
from artirecon.data import load_real
from artirecon.robot import robot_for
from artirecon.objects_v2 import Sam3Masks
from artirecon.splat import render_points
for e in sys.argv[1:]:
    meta = json.load(open(ROOT / "real/v2" / e / "meta.json")); robot = robot_for(meta, n_pts_per_m2=60000, device="cuda")
    obs = load_real("v2/" + e); z = np.load(ROOT / "real/v2" / e / "obs.npz")
    na = robot.dof - 2; q = np.c_[z["q_gt"][:, :na], np.full((obs.T, 2), 0.02)]
    with torch.no_grad():
        P, N = robot.surface(torch.as_tensor(q, dtype=torch.float32, device="cuda"))
    H, W = obs.rgb.shape[2:4]; sam = Sam3Masks(ROOT / "real/v2" / e / "sam3.npz", H, W); ious = []
    for t in range(obs.T):
        for v in range(obs.V):
            M = np.zeros((H, W), bool)
            for i in sam.ids("robot arm", t, v):
                if sam.score[i] > 0.4:
                    M |= sam.mask(i)
            if M.sum() < 500:
                continue
            _, A, _, _ = render_points([(P[t].cpu().numpy(), N[t].cpu().numpy(), (1, 1, 1))], obs.K[v], np.linalg.inv(obs.c2w[v]), H, W, dev="cuda", footprint=[2])
            A = np.asarray(A, bool); ious.append((A & M).sum() / max((A | M).sum(), 1))
    print(e, "recorded-joints silhouette IoU median %.3f" % np.median(ious), flush=True)
