"""3D reconstruction video of a planner prediction vs ground truth: fused 4-view cloud per keyframe, orbiting
camera, fitted end-effector path (yellow, current = magenta) and fitted object box (green).
python kf_video.py <sample> [<sample> ...] -> results/kf/<sample>_3d.mp4"""
import json, sys
from pathlib import Path
import numpy as np, imageio.v3 as iio, cv2

R = Path(__file__).resolve().parent / "results/kf"


def cloud(rgb, z, K, C, t, step=2):
    P, Cc = [], []
    T, V, H, W = z.shape
    ys, xs = np.mgrid[0:H:step, 0:W:step]
    for v in range(V):
        zz = z[t, v, ys, xs]; ok = (zz > 0.05) & (zz < 2.5)
        X = np.stack([(xs - K[v, 0, 2]) / K[v, 0, 0] * zz, (ys - K[v, 1, 2]) / K[v, 1, 1] * zz, zz], -1)[ok]
        P.append(X @ C[v, :3, :3].T + C[v, :3, 3]); Cc.append(rgb[t, v, ys, xs][ok])
    return np.concatenate(P), np.concatenate(Cc)


def look(eye, at, up):
    f = at - eye; f /= np.linalg.norm(f); r = np.cross(f, up); r /= np.linalg.norm(r); u = np.cross(f, r)
    c2w = np.eye(4); c2w[:3, 0] = r; c2w[:3, 1] = u; c2w[:3, 2] = f; c2w[:3, 3] = eye
    return c2w


def proj(X, Kv, Cv):
    w2c = np.linalg.inv(Cv); Xc = X @ w2c[:3, :3].T + w2c[:3, 3]
    z = Xc[:, 2]
    return np.stack([Xc[:, 0] / np.maximum(z, 1e-3) * Kv[0, 0] + Kv[0, 2], Xc[:, 1] / np.maximum(z, 1e-3) * Kv[1, 1] + Kv[1, 2]], 1), z


def render(P, Cc, Kv, Cv, H, W):
    uv, z = proj(P, Kv, Cv)
    m = (z > 0.05) & (uv[:, 0] >= 0) & (uv[:, 0] < W - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < H - 1)
    u, v, z, c = uv[m, 0].astype(int), uv[m, 1].astype(int), z[m], Cc[m]
    o = np.argsort(-z)
    img = np.full((H, W, 3), 245, np.uint8)
    for du in (0, 1):
        for dv in (0, 1):
            img[v[o] + dv, u[o] + du] = c[o]
    return img


def draw_fit(img, F, t, Kv, Cv):
    if F is None or not F.get("ok"):
        return img
    ee = np.array(F["ee"])[:7]; obj = np.array(F["obj"]); n = np.array(F["table_n"]); ext = np.array(F["obj_extent_m"])
    uv, z = proj(ee, Kv, Cv)
    for i in range(len(ee) - 1):
        if z[i] > 0 and z[i + 1] > 0:
            cv2.line(img, tuple(uv[i].astype(int)), tuple(uv[i + 1].astype(int)), (230, 200, 0), 2)
    for i in range(len(ee)):
        if z[i] > 0:
            cv2.circle(img, tuple(uv[i].astype(int)), 7 if i == t else 3, (255, 0, 255) if i == t else (230, 200, 0), -1)
    a1 = np.cross(n, [1, 0, 0]); a1 /= np.linalg.norm(a1); a2 = np.cross(n, a1)
    cs = np.array([[sx, sy, sz] for sx in (-.5, .5) for sy in (-.5, .5) for sz in (-.5, .5)])
    co = obj[min(t, len(obj) - 1)] + cs[:, :1] * ext[0] * a1 + cs[:, 1:2] * ext[1] * a2 + cs[:, 2:] * ext[2] * n
    cu, cz = proj(co, Kv, Cv)
    if (cz > 0).all():
        for i in range(8):
            for j in range(i + 1, 8):
                if bin(i ^ j).count("1") == 1:
                    cv2.line(img, tuple(cu[i].astype(int)), tuple(cu[j].astype(int)), (0, 200, 0), 2)
    return img


for n in sys.argv[1:]:
    data = {}
    for src in ("gt", "pred"):
        d = R / f"{n}_{src}"
        m = json.load(open(d / "meta.json"))
        F = json.load(open(d / "fit.json")) if (d / "fit.json").exists() else None
        data[src] = (np.load(d / "obs.npz")["rgb"], np.load(d / "da3.npz")["z"].astype(np.float32),
                     np.array(m["intrinsics"]), np.array(m["c2w_metric"]), F, m)
    rgb, z, K, C, F, m = data["gt"]
    T, V, H, W = z.shape
    P0, _ = cloud(rgb, z, K, C, 0, 4)
    ctr = np.median(P0, 0)
    up = -C[0, :3, 1]                                   # camera-0 "up"
    eye0 = C[0, :3, 3]; r0 = eye0 - ctr
    Kv = K[0].copy()
    frames = []
    nper = 24
    for t in range(T):
        clouds = {s: cloud(data[s][0], data[s][1], data[s][2], data[s][3], t) for s in ("gt", "pred")}
        for i in range(nper):
            ang = np.deg2rad(-25 + 50 * ((t * nper + i) / (T * nper)))
            Rm = cv2.Rodrigues(up / np.linalg.norm(up) * ang)[0]
            Cv = look(ctr + Rm @ r0 * 1.15, ctr, up)
            tiles = []
            for s in ("gt", "pred"):
                im = render(*clouds[s], Kv, Cv, H, W)
                im = draw_fit(im, data[s][4], t, Kv, Cv)
                cv2.putText(im, ("ground truth" if s == "gt" else "planner prediction") + f"   keyframe {t}  ({m['frame_times_s'][t]:.0f} s)",
                            (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
                tiles.append(im)
            fr = np.concatenate(tiles, 1)
            lab = np.full((30, fr.shape[1], 3), 255, np.uint8)
            cv2.putText(lab, m["instruction"][:90], (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
            frames.append(np.concatenate([lab, fr], 0))
    out = R / f"{n}_3d.mp4"
    iio.imwrite(out, np.stack(frames), fps=24, codec="libx264", macro_block_size=2)
    print(out, flush=True)
