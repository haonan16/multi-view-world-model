"""Planner predictions as 3D: fuse the 4 views (DA3 depth, given cameras) per keyframe; multiview agreement
(fraction of pixels whose 3D point is confirmed by another view within 3 cm, and no view sees through it);
renders of the fused cloud from a fixed viewpoint, GT vs prediction.  python kf_cloud.py <sample names>"""
import json, sys
from pathlib import Path
import numpy as np, imageio.v3 as iio, cv2

R = Path(__file__).resolve().parent / "results/kf"


def agree(z, K, C, tol=0.03):
    T, V, H, W = z.shape
    ys, xs = np.mgrid[0:H:2, 0:W:2]
    fr = []
    for t in range(T):
        num = den = 0
        for v in range(V):
            zz = z[t, v, ys, xs]; ok = zz > 0.05
            X = np.stack([(xs - K[v, 0, 2]) / K[v, 0, 0] * zz, (ys - K[v, 1, 2]) / K[v, 1, 1] * zz, zz], -1)[ok]
            Xw = X @ C[v, :3, :3].T + C[v, :3, 3]
            a = np.zeros(len(Xw), bool); th = np.zeros(len(Xw), bool)
            for u in range(V):
                if u == v:
                    continue
                w2c = np.linalg.inv(C[u]); Xc = Xw @ w2c[:3, :3].T + w2c[:3, 3]
                zu = Xc[:, 2]; pu = np.round(Xc[:, 0] / np.maximum(zu, 1e-3) * K[u, 0, 0] + K[u, 0, 2]).astype(int)
                pv = np.round(Xc[:, 1] / np.maximum(zu, 1e-3) * K[u, 1, 1] + K[u, 1, 2]).astype(int)
                ins = (pu >= 0) & (pu < W) & (pv >= 0) & (pv < H) & (zu > 0.05)
                Du = np.zeros(len(Xw)); Du[ins] = z[t, u, pv[ins], pu[ins]]
                ok2 = ins & (Du > 0)
                a |= ok2 & (np.abs(zu - Du) < tol)
                th |= ok2 & (zu < Du - 2 * tol)
            num += (a & ~th).sum(); den += len(Xw)
        fr.append(num / max(den, 1))
    return np.array(fr)


def render(rgb, z, K, C, t, Kv, Cv, H, W):
    pts, col = [], []
    for v in range(z.shape[1]):
        ys, xs = np.mgrid[0:H:2, 0:W:2]; zz = z[t, v, ys, xs]; ok = (zz > 0.05) & (zz < 3)
        X = np.stack([(xs - K[v, 0, 2]) / K[v, 0, 0] * zz, (ys - K[v, 1, 2]) / K[v, 1, 1] * zz, zz], -1)[ok]
        pts.append(X @ C[v, :3, :3].T + C[v, :3, 3]); col.append(rgb[t, v, ys, xs][ok])
    P = np.concatenate(pts); Cc = np.concatenate(col)
    w2c = np.linalg.inv(Cv); Xc = P @ w2c[:3, :3].T + w2c[:3, 3]
    zc = Xc[:, 2]; m = zc > 0.05
    u = np.round(Xc[m, 0] / zc[m] * Kv[0, 0] + Kv[0, 2]).astype(int); vv = np.round(Xc[m, 1] / zc[m] * Kv[1, 1] + Kv[1, 2]).astype(int)
    img = np.full((H, W, 3), 255, np.uint8); zb = np.full((H, W), np.inf)
    o = np.argsort(-zc[m]); u, vv, zs, cc = u[o], vv[o], zc[m][o], Cc[m][o]
    for du in (0, 1):
        for dv in (0, 1):
            uu, vq = u + du, vv + dv; ins = (uu >= 0) & (uu < W) & (vq >= 0) & (vq < H)
            img[vq[ins], uu[ins]] = cc[ins]
    return img


rows, summ = [], {}
for n in sys.argv[1:]:
    imgs = []
    for src in ("gt", "pred"):
        d = R / f"{n}_{src}"
        m = json.load(open(d / "meta.json")); rgb = np.load(d / "obs.npz")["rgb"]; z = np.load(d / "da3.npz")["z"].astype(np.float32)
        K = np.array(m["intrinsics"]); C = np.array(m["c2w_metric"])
        T, V, H, W = z.shape
        fr = agree(z, K, C)
        summ.setdefault(n, {})[src] = dict(agree_per_key=np.round(fr, 3).tolist(), agree_mean=float(fr.mean()),
                                            instruction=m["instruction"], episode=m["episode"])
        # virtual viewpoint: midway between view 0 and view 1, pulled back and raised
        Cv = C[0].copy(); Cv[:3, 3] = 0.5 * (C[0, :3, 3] + C[1, :3, 3]) - 0.25 * C[0, :3, 2]
        for t in (0, 3, 6):
            im = render(rgb, z, K, C, t, K[0], Cv, H, W)
            cv2.putText(im, f"{src} key{t}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
            imgs.append(im[::2, ::2])
    row = np.concatenate(imgs, 1)
    lab = np.full((28, row.shape[1], 3), 255, np.uint8)
    s = summ[n]
    cv2.putText(lab, f"{n}: {s['gt']['instruction'][:60]}   multiview agreement GT {s['gt']['agree_mean']:.2f} / pred {s['pred']['agree_mean']:.2f}",
                (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    rows.append(np.concatenate([lab, row], 0))
    print(n, "agreement GT %.3f pred %.3f" % (s["gt"]["agree_mean"], s["pred"]["agree_mean"]), flush=True)
iio.imwrite(R / "clouds.jpg", np.concatenate(rows, 0), quality=88)
json.dump(summ, open(R / "clouds.json", "w"), indent=1)
