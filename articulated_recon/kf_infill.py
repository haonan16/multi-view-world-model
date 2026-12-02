"""Denser keyframes from the SAME planner sample: diffusion-forcing infill. The 7 predicted keyframes are given as
known history (all views); midpoints are generated in between, two calls of 7 slots each that keep progress 0 and 1
(as in training: first and last moment, uneven gaps):
  call 1: 0, 1/12*, 1/6, 3/12*, 2/6, 5/12*, 1      call 2: 0, 7/12*, 4/6, 9/12*, 5/6, 11/12*, 1     (* generated)
-> 13 keyframes (every 1/12 of the episode) written as a new export dir (pred13/, meta.json with frame times).
python kf_infill.py <export sample dir> <source name, e.g. rh20t> <sample index i used by qual_kf> <out dir>"""
import json, sys
from pathlib import Path
import numpy as np, torch
from PIL import Image

REPO = "/n/lab_storage/ydu_lab/Lab/akiruga/ego_world_model/ego_world_model_clean"
sys.path.insert(0, REPO)
from scripts.rh20t.eval_kf import load                       # noqa: E402
from datasets.planner_mix import _build, _source_cfg         # noqa: E402

exp, src, i_s, out = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), Path(sys.argv[4])
meta = json.load(open(exp / "meta.json"))
algo, cfg, step = load(meta["checkpoint"])
ds = _build(_source_cfg(cfg.dataset, src), "test")
idx = np.linspace(0, len(ds) - 1, min(16, len(ds))).round().astype(int)
s = ds[int(idx[i_s])]
assert str(s.get("episode", meta["episode"])) == meta["episode"], (s.get("episode"), meta["episode"])
V, K = s["videos"].shape[:2]
pt = torch.load(exp.parent.parent / f"{exp.name}.pt", map_location="cpu", weights_only=False)
pred = pt["rows"][1].float()                                   # V, 7, 3, H, W in [-1, 1] (the published prediction)
T_end = float(np.asarray(s["frame_times"])[-1])
dense = {k * 2: pred[:, k] for k in range(K)}                  # index on the 1/12 grid -> frames


def call(slots_known, slots_new, seed):
    prog = sorted([k / 12 for k in slots_known + slots_new])
    order = [round(p * 12) for p in prog]
    vids = torch.stack([dense[o] if o in dense else torch.zeros_like(pred[:, 0]) for o in order], 1)
    b = {k: (v[None] if torch.is_tensor(v) else [v]) for k, v in s.items()}
    b["videos"] = vids[None].to(b["videos"].dtype)
    b["frame_times"] = torch.tensor([p * T_end for p in prog], dtype=torch.float32)[None]
    b["progress"] = torch.tensor(prog, dtype=torch.float32)[None]
    torch.manual_seed(seed)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        lat, cond = algo.pack(b)
        hm = torch.zeros(lat.shape[:2] + lat.shape[3:4], dtype=torch.bool, device=lat.device)
        for j, o in enumerate(order):
            if o in dense:
                hm[:, :, j] = True                             # every view of a known keyframe is history
        z = algo.sample(lat, cond, batch=b, hist_mask=hm, text_guidance=2.0, hist_guidance=1.0)
        g = algo._views(z, 1).float()[0].clamp(-1, 1).cpu()
    for j, o in enumerate(order):
        if o not in dense:
            dense[o] = g[:, j]


call([0, 2, 4, 12], [1, 3, 5], 0)
call([0, 8, 10, 12], [7, 9, 11], 1)
assert sorted(dense) == list(range(13)), sorted(dense)
(out / "pred13").mkdir(parents=True, exist_ok=True)
u8 = lambda x: ((x.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).numpy()
for k in range(13):
    for v in range(V):
        Image.fromarray(u8(dense[k][v])).save(out / "pred13" / f"view{v}_key{k}.png")
m = dict(meta); m["n_keyframes"] = 13; m["frame_times_s"] = [k / 12 * T_end for k in range(13)]
m["progress"] = [k / 12 for k in range(13)]
m["infill"] = "keyframes 0,2,..,12 = the published prediction; odd = diffusion-forcing infill with those as history"
json.dump(m, open(out / "meta.json", "w"), indent=1)
print("wrote", out, flush=True)
