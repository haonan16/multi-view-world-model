"""Planner (multiview keyframe model) exports -> work dirs for the 3D best-fit, + DA3 depth (known cameras).
python kf_prep.py <export sample dirs...>
-> results/kf/<sample>_{pred,gt}/{obs.npz (rgb [T,V,H,W,3]), meta.json, ann.json (SAM 3 prompts), da3.npz (z [T,V,H,W])}
Prompts: end effector ("robot gripper" or "hand" for human demos) + candidate objects from the instruction (KF_OBJ table,
else nouns given in the env KF_PROMPTS='a|b')."""
import json, os, sys
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F, imageio.v3 as iio

ROOT = Path(__file__).resolve().parent
OBJ = {  # task -> candidate object prompts (agent annotation from the instruction)
    "task_0072": ["wooden block", "piggy bank", "coin"], "task_0052": ["basketball", "basket"],
    "task_0008": ["block"], "task_0040": ["cup"], "task_0079": ["microwave door", "microwave"],
    "task_0010": ["telephone handset", "telephone"], "task_0062": ["toilet paper roll", "toilet paper holder"],
    "task_0073": ["drawer", "box"], "task_0096": ["drawer", "box"],
}


def prompts_for(meta):
    task = meta["episode"][:9]
    human = "human" in meta["episode"] or meta.get("source", "").endswith("human")
    ee = "hand" if human else "robot arm"
    obj = os.environ["KF_PROMPTS"].split("|") if os.environ.get("KF_PROMPTS") else OBJ.get(task, ["object"])
    return [ee] + obj


def load(d, src):
    m = json.load(open(d / "meta.json"))
    V, Kf = m["n_views"], m["n_keyframes"]
    rgb = np.stack([np.stack([iio.imread(d / src / f"view{v}_key{k}.png")[..., :3] for v in range(V)]) for k in range(Kf)])
    return m, rgb


todo = []
for d in map(Path, sys.argv[1:]):
    for src in os.environ.get("KF_SRCS", "pred,gt").split(","):   # KF_SRCS=pred: prediction only
        o = ROOT / "results/kf" / f"{os.environ.get('KF_PREFIX', '')}{d.name}_{src}"
        o.mkdir(parents=True, exist_ok=True)
        m, rgb = load(d, src)
        m["src"] = src; m["export_dir"] = str(d)
        json.dump(m, open(o / "meta.json", "w"), indent=1)
        np.savez(o / "obs.npz", rgb=rgb)
        json.dump({"prompts": prompts_for(m)}, open(o / "ann.json", "w"))
        if not (o / "da3.npz").exists():
            todo.append(o)
print("prepared", len(sys.argv[1:]) * 2, "dirs; DA3 todo", len(todo), flush=True)
if todo:
    sys.path.insert(0, "/n/lab_storage/ydu_lab/Lab/akiruga/depth-anything-3/src")
    sys.modules["xformers.ops"] = None
    from depth_anything_3.api import DepthAnything3
    da3 = DepthAnything3.from_pretrained("depth-anything/DA3NESTED-GIANT-LARGE-1.1").to("cuda").eval()
    for o in todo:
        m = json.load(open(o / "meta.json")); rgb = np.load(o / "obs.npz")["rgb"]
        T, V, H, W = rgb.shape[:4]
        K = np.array(m["intrinsics"], np.float32); c2w = np.array(m["c2w_metric"], np.float64)
        w2c = np.linalg.inv(c2w).astype(np.float32)
        z = np.zeros((T, V, H, W), np.float32)
        for t in range(T):
            with torch.no_grad():
                p = da3.inference(image=[rgb[t, v] for v in range(V)], extrinsics=w2c, intrinsics=K,
                                  align_to_input_ext_scale=True, infer_gs=False, process_res=504, export_dir=None)
            dep = torch.from_numpy(np.asarray(p.depth, dtype=np.float32))[:, None]
            z[t] = F.interpolate(dep, size=(H, W), mode="bilinear", align_corners=False)[:, 0].numpy()
        np.savez_compressed(o / "da3.npz", z=z.astype(np.float16))
        print("da3", o.name, "median depth %.2f m" % np.median(z[z > 0]), flush=True)
