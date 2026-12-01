"""Robot joint refinement with SAM 3 'robot arm' silhouettes on top of the multiview depth term.
Starts from results/real_v2/<ep>/robot.pkl; per frame, Adam on the 8 joint params (fingers tied):
  depth z-test (geom.depth_term) + w * [projected visible robot points outside the mask + mask not covered]
Reports robot surface error vs logged joints before / after.  python robot_sil.py <episode list> [w]"""
import os
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, str(ROOT))
import artirecon  # noqa: F401
from artirecon.data import load_real
from artirecon.geom import DepthViews, depth_term, rho
from artirecon.objects_v2 import Sam3Masks
from artirecon.robot import URDFRobot

W_SIL = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
robot = URDFRobot(n_pts_per_m2=20000)
dev = "cuda"
for e in open(sys.argv[1]).read().split():
    R = pickle.load(open(ROOT / "results/real_v2" / e / "robot.pkl", "rb"))
    obs = load_real("v2/" + e)
    T, V, H, W = obs.T, obs.V, obs.rgb.shape[2], obs.rgb.shape[3]
    depth = obs.depth * R["S"][:, :, None, None].astype(np.float32)
    if R["rob_scale"] is not None:
        depth = depth * R["rob_scale"][:, :, None, None].astype(np.float32)
    views = DepthViews(depth, obs.K, R["c2w"])
    sam = Sam3Masks(ROOT / "real/v2" / e / ("sam3_robot.npz" if (ROOT / "real/v2" / e / "sam3_robot.npz").exists() else "sam3.npz"), H, W)
    rob = R["rob"]
    base = torch.as_tensor(rob["base"], dtype=torch.float32, device=dev)[None]
    gts = obs.meta["gt_states"]
    qg = torch.tensor(np.stack([g["q"] for g in gts]), dtype=torch.float32, device=dev)
    with torch.no_grad():
        Pg, _ = robot.surface(qg, torch.eye(4, device=dev)[None].expand(T, 4, 4))
    q_new = rob["q"].copy()
    for t in range(T):
        sil = []
        for v in range(V):
            ids = sam.ids("robot arm", t, v)
            M = np.zeros((H, W), bool)
            for i in ids:
                if sam.score[i] > 0.4:
                    M |= sam.mask(i)
            if M.sum() < 500:
                continue
            dt = torch.as_tensor(cv2.distanceTransform((~M).astype(np.uint8), cv2.DIST_L2, 3), device=dev)
            ys, xs = np.nonzero(M)
            k = np.random.default_rng(t).permutation(len(xs))[:600]
            sil.append((v, dt, torch.as_tensor(np.stack([xs[k], ys[k]], 1), dtype=torch.float32, device=dev)))
        q8 = torch.as_tensor(rob["q"][t:t + 1, :8], dtype=torch.float32, device=dev).clone().requires_grad_(True)
        q0 = q8.detach().clone()
        opt = torch.optim.Adam([q8], lr=0.003)
        for it in range(80):
            qf = torch.cat([q8, q8[:, -1:]], 1)
            P, N = robot.surface(qf, base)
            L = depth_term(views, P, N, [t], tau=0.02, s=0.01)[0]
            if sil and W_SIL > 0:
                u, vv, z = views.project(P)
                Ls = 0
                for v, dt, mp in sil:
                    ui, vi = u[0, v], vv[0, v]
                    inside = (ui >= 0) & (ui <= W - 1) & (vi >= 0) & (vi <= H - 1)
                    g = torch.stack([ui.clamp(0, W - 1) / (W - 1) * 2 - 1, vi.clamp(0, H - 1) / (H - 1) * 2 - 1], -1)[None, None]
                    dpx = torch.nn.functional.grid_sample(dt[None, None], g, align_corners=True)[0, 0, 0]
                    D, _ = views.sample(u[:, v:v + 1], vv[:, v:v + 1], [t])
                    occl = (D[0, 0] > 0) & (D[0, 0] < z[0, v] - 0.02)
                    wv = (inside & ~occl).float()
                    out = (rho(dpx / 4.0, 1.0) * wv).sum() / wv.sum().clamp(min=1)
                    dc = torch.cdist(mp[None], torch.stack([ui, vi], -1)[None][:, ::4])[0].min(-1).values
                    Ls = Ls + out + rho(dc / 4.0, 1.0).mean()
                L = L + W_SIL * Ls / len(sil)
            L = L + 10 * ((q8 - q0) ** 2).sum()
            opt.zero_grad(); L.backward(); opt.step()
        q_new[t, :8] = q8.detach().cpu().numpy()[0]; q_new[t, 8] = q_new[t, 7]
    with torch.no_grad():
        def err(q):
            P, _ = robot.surface(torch.as_tensor(q, dtype=torch.float32, device=dev), base.expand(T, 4, 4))
            return float((P - Pg).norm(dim=-1).mean() * 1000)
        print(e, f"robot {err(rob['q']):.2f} -> {err(q_new):.2f} mm (w_sil {W_SIL})", flush=True)
    pickle.dump(q_new, open(ROOT / "results/real_v2" / e / f"robot_q_sil{W_SIL}.pkl", "wb"))
