"""Interpolated 3-row video of a fitted episode: between keyframes the robot moves in joint space (every pose is a
valid configuration), free objects move with interpolated pose (rotation slerp), and an object held at both ends of
a segment moves rigidly with the hand (its pose relative to the hand is interpolated). Top rows: the camera images
(and overlays) cross-faded between keyframes; bottom row: the reconstruction alone.
python render3d_interp.py <episode list> [substeps=12]  -> results/real_v2/<ep>/overlay3_interp.mp4"""
import os, pickle, sys
from pathlib import Path

import cv2
import imageio.v3 as iio
import numpy as np
import torch
import trimesh
from scipy.spatial.transform import Rotation as Rot, Slerp

ROOT = Path(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, str(ROOT))
import artirecon  # noqa: F401
from artirecon.data import load_real
from artirecon.robot import URDFRobot
from artirecon.splat import render_points

torch.set_num_threads(8)
from artirecon.robot import robot_for
COL = {"robot": (0.78, 0.86, 0.98), "free": (1.0, 0.62, 0.25), "static": (0.85, 0.80, 0.55)}
BG = np.array([30, 30, 34], np.uint8)
S = int(sys.argv[2]) if len(sys.argv) > 2 else 12
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def interp_T(A, B, a):
    r = Slerp([0, 1], Rot.from_matrix(np.stack([A[:3, :3], B[:3, :3]])))([a]).as_matrix()[0]
    T = np.eye(4); T[:3, :3] = r; T[:3, 3] = (1 - a) * A[:3, 3] + a * B[:3, 3]
    return T


def _one(e):
    d = ROOT / "results/real_v2" / (e + os.environ.get("TAG", ""))
    import json as _json
    robot = robot_for(_json.load(open(ROOT / "real/v2" / e / "meta.json")), n_pts_per_m2=150000, device="cpu")
    _fit = d / os.environ.get("FIT", "fit.pkl")
    res = pickle.load(open(_fit if _fit.exists() else d / "fit.pkl", "rb")); R = pickle.load(open(d / "robot.pkl", "rb"))
    obs = load_real("v2/" + e)
    c2w = R["c2w"]; T, V = obs.T, obs.V; H, W = obs.rgb.shape[2:4]
    rob = res["robot"]; q = np.asarray(rob["q"], np.float64); base = np.asarray(rob["base"], np.float64)
    # fractional times
    ts = [(k, i / S) for k in range(T - 1) for i in range(S)] + [(T - 2, 1.0)]
    Q = np.stack([(1 - a) * q[k] + a * q[k + 1] for k, a in ts])
    with torch.no_grad():
        Bt = torch.as_tensor(base, dtype=torch.float32)[None].expand(len(Q), 4, 4)
        Qt = torch.as_tensor(Q, dtype=torch.float32)
        RP, RN = robot.surface(Qt, Bt)
        hand = robot.fk(Qt, Bt)["panda_hand"].numpy().astype(np.float64)
        handK = robot.fk(torch.as_tensor(q, dtype=torch.float32), torch.as_tensor(base, dtype=torch.float32)[None].expand(T, 4, 4))["panda_hand"].numpy().astype(np.float64)
    RP, RN = RP.numpy(), RN.numpy()
    samp = []
    # table: a 1 m patch of the fitted support plane under the scene (the scene is one 3D model, grounded on it)
    _n, _d = np.asarray(res["plane"][0], float), float(res["plane"][1])
    _c = np.mean([ob["poses"][0][:3, 3] for ob in res["objects"]], 0) if res["objects"] else RP[0].mean(0)
    _c = _c - (_c @ _n + _d) * _n
    _e1 = np.cross(_n, [1.0, 0, 0]); _e1 = _e1 if np.linalg.norm(_e1) > 0.1 else np.cross(_n, [0, 1.0, 0]); _e1 /= np.linalg.norm(_e1)
    _e2 = np.cross(_n, _e1); _g = np.stack(np.meshgrid(np.linspace(-.5, .5, 260), np.linspace(-.5, .5, 260)), -1).reshape(-1, 2)
    TABLE = (_c + _g[:, :1] * _e1 + _g[:, 1:] * _e2, np.repeat(_n[None], len(_g), 0), (0.42, 0.42, 0.46))
    for ob in res["objects"]:
        tm = trimesh.Trimesh(ob["mesh"][0], ob["mesh"][1], process=False)
        sp, fi = trimesh.sample.sample_surface(tm, int(max(8000, tm.area * 1500000)), seed=0)
        samp.append((np.asarray(sp), np.asarray(tm.face_normals[fi]), COL.get(ob["type"], COL["free"])))
    vid = iio.imread(d / "overlay.mp4") if (d / "overlay.mp4").exists() else iio.imread(ROOT / "results/real_v2" / e / "overlay.mp4")
    frames = []
    for f, (k, a) in enumerate(ts):
        parts = [(RP[f], RN[f], COL["robot"]), TABLE]
        for (sp, sn, col), ob in zip(samp, res["objects"]):
            P0, P1 = ob["poses"][k], ob["poses"][k + 1]
            held = ob.get("held")
            if held is not None and held[k] and held[k + 1]:
                rel = interp_T(np.linalg.inv(handK[k]) @ P0, np.linalg.inv(handK[k + 1]) @ P1, a)
                P = hand[f] @ rel
            else:
                P = interp_T(P0, P1, a)
            parts.append((sp @ P[:3, :3].T + P[:3, 3], sn @ P[:3, :3].T, col))
        row = []
        for v in range(V):
            img, alpha, _, _ = render_points(parts, obs.K[v], np.linalg.inv(c2w[v]), H, W, dev=DEV,
                                             footprint=[2, 2] + [1] * len(samp))
            row.append(np.where(alpha[..., None], (img * 255).clip(0, 255).astype(np.uint8), BG))
        r3 = np.concatenate(row, 1)
        t0, t1 = vid[min(k, len(vid) - 1)], vid[min(k + 1, len(vid) - 1)]
        top = ((1 - a) * t0.astype(np.float32) + a * t1.astype(np.float32)).astype(np.uint8)[:, :r3.shape[1]].copy()
        lab = f"keyframe {k + int(round(a))}" if a in (0.0, 1.0) else f"interpolated {k + a:.2f}"
        cv2.putText(r3, lab, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        frames.append(np.concatenate([top, r3], 0))
    out = d / ("overlay3_interp.mp4" if os.environ.get("FIT", "fit.pkl") == "fit.pkl" else "overlay3_interp_complete.mp4")
    iio.imwrite(out, np.stack(frames), fps=12, codec="libx264", macro_block_size=8,
                ffmpeg_params=["-pix_fmt", "yuv420p", "-crf", "23"])
    print("wrote", out, len(frames), "frames", flush=True)


for e in open(sys.argv[1]).read().split():
    try:
        _one(e)
    except Exception as ex:                       # one bad sample must not stop the batch
        print(e, "RENDER FAILED", repr(ex)[:200], flush=True)
