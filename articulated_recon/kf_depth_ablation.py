"""Depth ablation on real RH20T episodes: same frames / views / cameras, sensor depth vs DA3 (known cameras).
python kf_depth_ablation.py <episodes>  -> real/v2/<ep>_da3/ (copy with depth_m = DA3) ; run real_v2.py on both."""
import json, os, shutil, sys
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, "/n/lab_storage/ydu_lab/Lab/akiruga/depth-anything-3/src")
sys.modules["xformers.ops"] = None
from depth_anything_3.api import DepthAnything3
da3 = DepthAnything3.from_pretrained("depth-anything/DA3NESTED-GIANT-LARGE-1.1").to("cuda").eval()
for e in sys.argv[1:]:
    s, o = ROOT / "real/v2" / e, ROOT / "real/v2" / (e + "_da3")
    o.mkdir(exist_ok=True)
    for f in ("meta.json", "ann.json", "sam3.npz", "sam3_track.npz", "color_offset.json"):
        if (s / f).exists():
            shutil.copy(s / f, o / f)
    z = dict(np.load(s / "obs.npz")); rgb = z["rgb"]; T, V, H, W = rgb.shape[:4]
    K = z["K"].astype(np.float32); w2c = z["w2c"].astype(np.float32)
    D = np.zeros((T, V, H, W), np.float32)
    for t in range(T):
        with torch.no_grad():
            p = da3.inference(image=[rgb[t, v] for v in range(V)], extrinsics=w2c, intrinsics=K, align_to_input_ext_scale=True,
                              infer_gs=False, process_res=504, export_dir=None)
        D[t] = F.interpolate(torch.from_numpy(np.asarray(p.depth, np.float32))[:, None], size=(H, W), mode="bilinear", align_corners=False)[:, 0].numpy()
    ok = z["depth_m"] > 0
    print(e, "DA3 vs sensor abs rel %.3f" % np.median(np.abs(D[ok] / z["depth_m"][ok] - 1)), flush=True)
    z["depth_m"] = D
    np.savez(o / "obs.npz", **z)
