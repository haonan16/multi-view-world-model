"""Agreement of the final (completed) reconstruction with the observations it was fitted to: per keyframe and view,
IoU between the rendered robot silhouette and the SAM 3 'robot arm' mask (views where the mask exists), for the fit
and for the completed trajectory.   python kf_silcheck.py <names>  (results/real_v2/kf_<name>_{pred,gt}_s1.0r24)"""
import json, os, pickle, sys
from pathlib import Path
import numpy as np, torch
ROOT = Path(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, str(ROOT))
import artirecon  # noqa
from artirecon.data import load_real
from artirecon.robot import robot_for
from artirecon.objects_v2 import Sam3Masks
from artirecon.splat import render_points
_jf = ROOT / "results/kf/silcheck.json"
out = json.load(open(_jf)) if _jf.exists() else {}   # merge: runs on different sample sets
for n in sys.argv[1:]:
    for s in ("pred", "gt"):
        e = f"kf_{n}_{s}"; d = ROOT / "results/real_v2" / (e + "_s1.0r24")
        if not (d / "fit.pkl").exists():
            continue
        meta = json.load(open(ROOT / "real/v2" / e / "meta.json")); robot = robot_for(meta, n_pts_per_m2=60000, device="cuda")
        obs = load_real("v2/" + e); R = pickle.load(open(d / "robot.pkl", "rb")); c2w = R["c2w"]
        H, W = obs.rgb.shape[2:4]
        sam = Sam3Masks(ROOT / "real/v2" / e / "sam3.npz", H, W)
        res = {}
        for tag, f in (("fit", "fit.pkl"), ("completed", "fit_complete.pkl")):
            if not (d / f).exists():
                continue
            F = pickle.load(open(d / f, "rb")); q = torch.as_tensor(np.asarray(F["robot"]["q"]), dtype=torch.float32, device="cuda")
            with torch.no_grad():
                P, N = robot.surface(q, torch.as_tensor(F["robot"]["base"], dtype=torch.float32, device="cuda")[None].expand(len(q), 4, 4))
            ious = []
            for t in range(obs.T):
                for v in range(obs.V):
                    M = np.zeros((H, W), bool)
                    for i in sam.ids("hand" if "human" in e else "robot arm", t, v):
                        if sam.score[i] > 0.4:
                            M |= sam.mask(i)
                    if M.sum() < 500:
                        continue
                    _, alpha, _, _ = render_points([(P[t].cpu().numpy(), N[t].cpu().numpy(), (1, 1, 1))], obs.K[v], np.linalg.inv(c2w[v]), H, W, dev="cuda", footprint=[2])
                    A = np.asarray(alpha, bool)
                    ious.append((A & M).sum() / max((A | M).sum(), 1))
            res[tag] = float(np.median(ious)) if ious else None
        out[e] = res
        print(e, {k: (round(v, 3) if v is not None else None) for k, v in res.items()}, flush=True)
json.dump(out, open(ROOT / "results/kf/silcheck.json", "w"), indent=1)
