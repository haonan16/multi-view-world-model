"""Planner export (cfg5 Franka) -> real/v2/kf_<name>_<src>/ in the real-pipeline format (real_v2.py).
Cameras: the export gives camera-to-view-0 poses; the robot base frame comes from the RH20T calibration of the
episode (marker->camera extrinsics x the cfg's base->marker transform, as in prep_rh20t_episode.py).
Depth: DA3 on the given (predicted or GT) RGB with the given cameras. No recorded robot state is written (zeros).
python kf_to_v2.py <name> <src pred|gt> [<name> <src> ...]"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
KF = ROOT / "results/kf"
CAL = Path("/n/netscratch/ydu_lab/Lab/akiruga/rh20t_lowres/calib/RH20T_cfg5/calib")
LOW = Path("/n/netscratch/ydu_lab/Lab/akiruga/rh20t_lowres/data/RH20T_cfg5")
REF = json.load(open(ROOT / "real/v2/task_0004_user_0010_scene_0007_cfg_0005/meta.json"))
M = np.array(REF["base_to_marker_M"], np.float64)
A = json.load(open(KF / "annotation.json"))
HQ = Path("/n/netscratch/ydu_lab/Lab/akiruga/rh20t_hq/data")
CFG = lambda m: int(m["episode"].split("cfg_")[1][:4])
from scipy.spatial.transform import Rotation as _Rot


def pose(p):
    M = np.eye(4); M[:3, 3] = p[:3]; M[:3, :3] = _Rot.from_quat(np.asarray(p[3:7])[[1, 2, 3, 0]]).as_matrix(); return M

args = sys.argv[1:]
NOCAL = "--nocal" in args       # no calibration for this cfg: world = view-0 camera, the fitter searches the base
args = [x for x in args if x != "--nocal"]
for name, src in zip(args[::2], args[1::2]):
    d = KF / f"{name}_{src}"
    m = json.load(open(d / "meta.json"))
    ser = m["camera_serials"]
    C = np.array(m["c2w_metric"], np.float64)                       # camera -> view-0 camera
    if NOCAL:
        calib, c2w, chk = None, C, {}
    elif (HQ / f"RH20T_cfg{CFG(m)}" / m["episode"] / "transformed/tcp.npy").exists() and \
            ser[0] in np.load(HQ / f"RH20T_cfg{CFG(m)}" / m["episode"] / "transformed/tcp.npy", allow_pickle=True).item():
        # base->camera per serial from the recorded TCP seen in each camera vs in the base (prep_rh20t_episode.py)
        E_ = HQ / f"RH20T_cfg{CFG(m)}" / m["episode"] / "transformed"
        tc = np.load(E_ / "tcp.npy", allow_pickle=True).item(); tb = np.load(E_ / "tcp_base.npy", allow_pickle=True).item()
        w2c_b = {}
        for s in ser:
            if s in tc and s in tb:
                X = [pose(x["tcp"]) @ np.linalg.inv(pose(y["tcp"])) for x, y in zip(tc[s], tb[s])
                     if x["timestamp"] == y["timestamp"] and x.get("tcp") is not None and y.get("tcp") is not None]
                if X:
                    w2c_b[s] = np.mean(X, 0)
        calib = "recorded TCP (camera vs base)"
        T0 = np.linalg.inv(w2c_b[ser[0]])
        c2w = np.stack([T0 @ C[v] for v in range(len(ser))])
        chk = {s: float(np.linalg.norm(np.linalg.inv(w2c_b[s])[:3, 3] - c2w[v, :3, 3]) * 1000) for v, s in enumerate(ser) if s in w2c_b}
    else:
        calib = json.load(open(LOW / m["episode"] / "metadata.json"))["calib"]
        Ex = np.load(CAL / str(calib) / "extrinsics.npy", allow_pickle=True).item()
        w2c_b = {s: np.asarray(Ex[s], np.float64).reshape(-1, 4, 4)[0] @ M for s in ser if s in Ex}
        T0 = np.linalg.inv(w2c_b[ser[0]])                            # view-0 camera -> base
        c2w = np.stack([T0 @ C[v] for v in range(len(ser))])
        chk = {s: float(np.linalg.norm(np.linalg.inv(w2c_b[s])[:3, 3] - c2w[v, :3, 3]) * 1000) for v, s in enumerate(ser) if s in w2c_b}
    rgb = np.load(d / "obs.npz")["rgb"]; z = np.load(d / "da3.npz")["z"].astype(np.float32)
    T, V = z.shape[:2]
    o = ROOT / "real/v2" / f"kf_{name}_{src}"
    o.mkdir(parents=True, exist_ok=True)
    np.savez(o / "obs.npz", rgb=rgb, depth_m=z, K=np.array(m["intrinsics"], np.float32),
             w2c=np.linalg.inv(c2w).astype(np.float32), times_s=np.array(m["frame_times_s"], np.float32),
             cam_serials=np.array(ser), q_gt=np.zeros((T, 7), np.float32), tcp_gt=np.zeros((T, 7), np.float32),
             gripper_width_mm=np.zeros(T, np.float32), frame_idx=np.zeros((T, V), np.int64))
    a = A[name]
    objs = [] if not a.get("uv") else [dict(name="target", prompt=a["target"], role="moved" if a["type"] in ("carry", "push", "slide", "hinge") else "static",
                 shape="box", hint=dict(t=0, v=a.get("view", 0), uv=a["uv"]))]   # no click: robot only
    for j, st in enumerate(a.get("static", [])):         # other task-relevant objects (containers, fixtures): static boxes
        objs.append(dict(name=f"static{j}", prompt=st["prompt"], role="static", shape="box",
                         hint=dict(t=0, v=st.get("view", 0), uv=st["uv"])))
    if a.get("dest"):
        objs.append(dict(name="dest", prompt=a["dest"], role="static", shape="box", hint=dict(t=0, v=a.get("dest_view", 0), uv=a["dest_uv"])))
    prompts = ["hand" if "human" in m["episode"] else "robot arm"] + [x["prompt"] for x in objs]
    json.dump(dict(task=m["instruction"], prompts=prompts, objects=objs, type=a["type"]), open(o / "ann.json", "w"), indent=1)
    json.dump(dict(episode=m["episode"], task=m["instruction"], src=src, planner_export=m.get("export_dir"),
                   calib=calib, camera_check_mm=chk), open(o / "meta.json", "w"), indent=1)
    print(o.name, "camera position vs calibration (mm):", {k: round(v, 1) for k, v in chk.items()}, flush=True)
