"""Prep for mj_mano.py (test2 env): per keyframe the hand foreground points (SAM 3 'hand' masks x depth, all views),
the crude-hand wrist frames (fit and completed), objects, table plane, view-0 camera and prediction frames.
python mj_mano_prep.py <name e.g. rh20t_human_13>  ->  results/mujoco/<name>/prep.npz"""
import json, os, pickle, sys
from pathlib import Path
import numpy as np, torch, cv2
ROOT = Path(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, str(ROOT))
import artirecon  # noqa
from artirecon.data import load_real, backproject
from artirecon.robot import robot_for
from artirecon.objects_v2 import Sam3Masks

n = sys.argv[1]; e = f"kf_p_{n}_pred"; d = ROOT / "results/real_v2" / (e + "_s1.0r24")
out = ROOT / "results/mujoco" / n; out.mkdir(parents=True, exist_ok=True)
obs = load_real("v2/" + e); R = pickle.load(open(d / "robot.pkl", "rb")); c2w = R["c2w"]
H, W = obs.rgb.shape[2:4]
sam = Sam3Masks(ROOT / "real/v2" / e / "sam3.npz", H, W)
rng = np.random.default_rng(0)
pts, cnt = [], []
for t in range(obs.T):
    P = []
    for v in range(obs.V):
        M = np.zeros((H, W), bool)
        for i in sam.ids("hand", t, v):
            if sam.score[i] > 0.4:
                M |= sam.mask(i)
        if M.sum() < 200:
            continue
        M = cv2.erode(M.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0     # drop depth-edge flyers
        dep = obs.depth[t, v] * M
        p, _ = backproject(dep, obs.K[v], c2w[v], stride=2)
        P.append(p)
    P = np.concatenate(P) if P else np.zeros((0, 3))
    if len(P) > 30:                                                          # robust: keep points near the median
        med = np.median(P, 0); P = P[np.linalg.norm(P - med, axis=1) < 0.15]
    if len(P) > 3000:
        P = P[rng.choice(len(P), 3000, replace=False)]
    cnt.append(len(P)); P = np.concatenate([P, np.zeros((3000 - len(P), 3))]) if len(P) < 3000 else P
    pts.append(P)
meta = json.load(open(ROOT / "real/v2" / e / "meta.json"))
robot = robot_for(meta, n_pts_per_m2=2000, device="cpu")
F = pickle.load(open(d / "fit_complete.pkl", "rb"))
base = torch.as_tensor(np.asarray(F["robot"]["base"]), dtype=torch.float32)[None]
def hand_T(q):
    q = torch.as_tensor(np.asarray(q), dtype=torch.float32)
    with torch.no_grad():
        return robot.fk(q, base.expand(len(q), 4, 4))["panda_hand"].numpy()
objs = []
for o in F["objects"]:
    if o["name"] == "part":
        continue
    V0 = np.asarray(o["mesh"][0]); c = V0.mean(0); ext = np.ptp(V0, 0)
    poses = np.stack([np.asarray(p) for p in o["poses"]])
    poses = np.stack([np.concatenate([np.concatenate([p[:3, :3], (p[:3, :3] @ c + p[:3, 3])[:, None]], 1), [[0, 0, 0, 1]]]) for p in poses])
    objs.append(dict(name=o["name"], free=o["name"] == "target", ext=ext, poses=poses,
                     held=np.asarray(o.get("held", np.zeros(len(poses), bool)))))
ann = json.load(open(ROOT / "real/v2" / e / "ann.json"))
np.savez(out / "prep.npz", pts=np.stack(pts), cnt=np.array(cnt), hand_fit=hand_T(F["robot"]["q_fit"]),
         hand_comp=hand_T(F["robot"]["q"]), plane_n=np.asarray(F["plane"][0], float), plane_d=float(F["plane"][1]),
         K0=obs.K[0], c2w0=c2w[0], rgb0=obs.rgb[:, 0], H=H, W=W,
         obj=json.dumps([dict(name=o["name"], free=o["free"], ext=o["ext"].tolist()) for o in objs]),
         obj_poses=np.stack([o["poses"] for o in objs]), obj_held=np.stack([o["held"] for o in objs]),
         task=meta["task"], type=ann["type"])
print(n, "points per keyframe", cnt)
