"""Best-fit 3D (end effector + manipulated object) of a planner prediction: robust to cross-view inconsistency,
grounded on the table, physically valid trajectory, completed action.  python kf_fit.py <work dirs (results/kf/..)>

Per keyframe (robust observation):
  depth: DA3 with the given cameras; table: RANSAC plane on keyframe-0 points (up = towards the cameras)
  end effector: per view, SAM 3 'robot arm' (lowest 6 cm of the arm above the table = gripper) or 'hand' -> 3D
  objects: per view, SAM 3 instances -> 3D (median of mask depth points); instances from different views are
           grouped in 3D (5 cm); a group must be seen in >= 2 views (otherwise it is inconsistent and dropped);
           estimate = median of the group.  End effector: views must agree within 6 cm of the median, else dropped.
Trajectory best fit (keyframes are seconds apart, so only physical rules, no dynamics):
  end effector: robust (Huber, 3 cm) fit with a smoothness prior (2nd differences), missing keyframes filled
  manipulated object: the track that moves and comes near the end effector; it is HELD where it is within 10 cm of
           the end effector and displaced > 4 cm from where it rested; held -> rigidly attached (constant offset =
           median over held keyframes); not held -> it does not move and rests on the table (bottom on the plane)
  completion: if still held at the last keyframe it is set down on the table below and released
Output: <dir>/fit.json, <dir>/overlay.jpg"""
import json, sys
from pathlib import Path
import numpy as np, imageio.v3 as iio, cv2


def backproj(z, K, c2w, m=None, step=2):
    H, W = z.shape
    ys, xs = np.mgrid[0:H:step, 0:W:step]
    zz = z[ys, xs]
    ok = zz > 0.05
    if m is not None:
        ok &= m[ys, xs]
    x = (xs[ok] - K[0, 2]) / K[0, 0] * zz[ok]; y = (ys[ok] - K[1, 2]) / K[1, 1] * zz[ok]
    P = np.stack([x, y, zz[ok]], 1)
    return P @ c2w[:3, :3].T + c2w[:3, 3]


def project(X, K, c2w):
    w2c = np.linalg.inv(c2w); Pc = X @ w2c[:3, :3].T + w2c[:3, 3]
    return np.stack([Pc[:, 0] / Pc[:, 2] * K[0, 0] + K[0, 2], Pc[:, 1] / Pc[:, 2] * K[1, 1] + K[1, 2]], 1), Pc[:, 2]


def plane_ransac(P, it=400, tol=0.01, rng=np.random.default_rng(0)):
    best = (0, None)
    for _ in range(it):
        s = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0]); nn = np.linalg.norm(n)
        if nn < 1e-6:
            continue
        n /= nn; d = -n @ s[0]
        c = (np.abs(P @ n + d) < tol).sum()
        if c > best[0]:
            best = (c, (n, d))
    n, d = best[1]
    inl = np.abs(P @ n + d) < tol
    c = P[inl].mean(0); u, s_, vt = np.linalg.svd(P[inl] - c); n = vt[2]; d = -n @ c
    return n, d


def robust_smooth(Y, ok, lam=1.0, delta=0.03, iters=10):
    T = len(Y); X = np.where(ok[:, None], Y, np.nan)
    w = ok.astype(float)
    D = np.zeros((max(T - 2, 0), T))
    for i in range(T - 2):
        D[i, i:i + 3] = [1, -2, 1]
    Yf = np.nan_to_num(Y)
    for _ in range(iters):
        A = np.diag(w) + lam * D.T @ D + 1e-6 * np.eye(T)
        X = np.linalg.solve(A, w[:, None] * Yf)
        r = np.linalg.norm(X - Yf, axis=1)
        w = ok * np.where(r < delta, 1.0, delta / np.maximum(r, 1e-9))
    return X


def fit(d):
    m = json.load(open(d / "meta.json")); rgb = np.load(d / "obs.npz")["rgb"]
    z = np.load(d / "da3.npz")["z"].astype(np.float32)
    T, V, H, W = z.shape
    Ks = np.array(m["intrinsics"]); C = np.array(m["c2w_metric"])
    s3 = np.load(d / "sam3.npz"); prompts = list(s3["prompts"])
    mask = lambda i: np.unpackbits(s3["mask"][i])[:H * W].reshape(H, W).astype(bool)
    # table plane + up
    P0 = np.concatenate([backproj(z[0, v], Ks[v], C[v], step=4) for v in range(V)])
    n, dd = plane_ransac(P0[np.random.default_rng(0).permutation(len(P0))[:20000]])
    cam_c = C[:, :3, 3].mean(0)
    if n @ cam_c + dd < 0:
        n, dd = -n, -dd
    h = lambda X: X @ n + dd                                     # height above the table
    ee_prompt = prompts[0]
    # ---- end effector per keyframe
    ee_obs = np.full((T, 3), np.nan); ee_nv = np.zeros(T, int)
    for t in range(T):
        est = []
        for v in range(V):
            ids = np.nonzero((s3["p"] == 0) & (s3["t"] == t) & (s3["v"] == v) & (s3["score"] > 0.4))[0]
            if not len(ids):
                continue
            M = np.zeros((H, W), bool)
            for i in ids:
                M |= mask(i)
            Pm = backproj(z[t, v], Ks[v], C[v], cv2.erode(M.astype(np.uint8), np.ones((3, 3))).astype(bool))
            Pm = Pm[(h(Pm) > -0.02) & (h(Pm) < 1.0)]
            if len(Pm) < 20:
                continue
            if ee_prompt == "robot arm":
                hh = h(Pm); Pm = Pm[hh < hh.min() + 0.06]
            est.append(np.median(Pm, 0))
        if est:
            E = np.array(est); med = np.median(E, 0)
            keep = np.linalg.norm(E - med, axis=1) < 0.06
            if keep.sum() >= 1:
                ee_obs[t] = np.median(E[keep], 0); ee_nv[t] = keep.sum()
    ok = ~np.isnan(ee_obs[:, 0])
    ee = robust_smooth(np.nan_to_num(ee_obs), ok) if ok.sum() >= 2 else np.nan_to_num(ee_obs)
    # ---- objects per keyframe: multiview-consistent groups
    groups = []                                                  # per t: list of (centre, views, prompt, extents)
    for t in range(T):
        inst = []
        for i in np.nonzero((s3["p"] > 0) & (s3["t"] == t) & (s3["score"] > 0.4))[0]:
            v = s3["v"][i]; M = mask(i)
            if M.sum() < 30 or M.sum() > 0.3 * H * W:
                continue
            Pm = backproj(z[t, v], Ks[v], C[v], cv2.erode(M.astype(np.uint8), np.ones((3, 3))).astype(bool), step=1)
            Pm = Pm[(h(Pm) > -0.01) & (h(Pm) < 0.6)]
            if len(Pm) < 15:
                continue
            inst.append((np.median(Pm, 0), v, int(s3["p"][i]), Pm))
        used = [False] * len(inst); G = []
        for a in range(len(inst)):
            if used[a]:
                continue
            mem = [b for b in range(len(inst)) if not used[b] and inst[b][2] == inst[a][2] and np.linalg.norm(inst[b][0] - inst[a][0]) < 0.05]
            vs = {inst[b][1] for b in mem}
            for b in mem:
                used[b] = True
            if len(vs) >= 2:
                c = np.median([inst[b][0] for b in mem], 0)
                pts = np.concatenate([inst[b][3] for b in mem]); pts = pts[np.linalg.norm(pts - c, axis=1) < 0.15]
                G.append(dict(c=c, views=sorted(vs), p=inst[a][2], pts=pts))
        groups.append(G)
    # tracks from keyframe 0 (or first appearance)
    tracks = []
    for t in range(T):
        for g in groups[t]:
            best = None
            for tr in tracks:
                if tr["p"] != g["p"] or t in tr["obs"]:
                    continue
                last = tr["obs"][max(tr["obs"])]["c"]
                dist = np.linalg.norm(last - g["c"])
                if dist < 0.15 and (best is None or dist < best[0]):
                    best = (dist, tr)
            if best:
                best[1]["obs"][t] = g
            else:
                tracks.append(dict(p=g["p"], obs={t: g}))
    def score(tr):
        cs = np.array([tr["obs"][t]["c"] for t in sorted(tr["obs"])]); ts = sorted(tr["obs"])
        disp = np.linalg.norm(cs - cs[0], axis=1).max()
        near = min(np.linalg.norm(tr["obs"][t]["c"] - ee[t]) for t in ts)
        return (len(ts) >= 2) * disp * (near < 0.12), disp, near
    if not tracks:
        return dict(ok=False, reason="no multiview-consistent object")
    sc = [score(tr) for tr in tracks]
    k = int(np.argmax([s[0] for s in sc])); tr = tracks[k]
    if sc[k][0] == 0:   # nothing moved near the hand: take the object closest to the end effector path
        k = int(np.argmin([s[2] for s in sc])); tr = tracks[k]
    ts = sorted(tr["obs"]); obj_obs = np.full((T, 3), np.nan)
    for t in ts:
        obj_obs[t] = tr["obs"][t]["c"]
    pts = np.concatenate([tr["obs"][t]["pts"] for t in ts])
    # object box: extents along the table plane principal axes + height
    a1 = np.cross(n, [1, 0, 0]); a1 /= np.linalg.norm(a1); a2 = np.cross(n, a1)
    ctr = [tr["obs"][t]["c"] for t in ts]
    rel = np.concatenate([tr["obs"][t]["pts"] - tr["obs"][t]["c"] for t in ts])
    ext = np.array([np.subtract(*np.percentile(rel @ a1, [90, 10])), np.subtract(*np.percentile(rel @ a2, [90, 10])),
                    max(0.02, np.percentile(h(pts), 90) - max(0.0, np.percentile(h(pts), 5)))])
    # ---- best fit trajectory with contact rules
    first = ts[0]
    rest0 = np.median([obj_obs[t] for t in ts if np.linalg.norm(obj_obs[t] - obj_obs[first]) < 0.04], 0)
    held = np.zeros(T, bool)
    for t in ts:
        held[t] = np.linalg.norm(obj_obs[t] - ee[t]) < 0.10 and np.linalg.norm(obj_obs[t] - rest0) > 0.04
    # fill single-keyframe gaps in held (object unseen while carried)
    for t in range(1, T - 1):
        if not held[t] and held[t - 1] and held[t + 1]:
            held[t] = True
    obj = np.zeros((T, 3))
    snap = lambda X: X - (h(X) - ext[2] / 2) * n                  # bottom on the table
    if held.any():
        off = np.median([obj_obs[t] - ee[t] for t in range(T) if held[t] and not np.isnan(obj_obs[t, 0])] or [np.zeros(3)], 0)
        kg = int(np.argmax(held)); kr = T - 1 - int(np.argmax(held[::-1]))
        rest_pre = snap(rest0)
        post = [obj_obs[t] for t in range(kr + 1, T) if not np.isnan(obj_obs[t, 0])]
        completed = kr == T - 1
        for t in range(T):
            if t < kg:
                obj[t] = rest_pre
            elif t <= kr:
                obj[t] = ee[t] + off
            else:
                obj[t] = snap(np.median(post, 0)) if post else snap(ee[kr] + off)
        ee[kg] = rest_pre - off                                   # grasp: the hand is at the object where it rested
        if completed:                                             # still held at the end: set it down and release
            place = snap(ee[-1] + off)
            obj = np.vstack([obj, place]); ee = np.vstack([ee, place - off]); held = np.r_[held, False]
    else:
        obj[:] = snap(rest0); completed = False; kg = kr = None
    # ---- consistency stats: reprojection of the fitted object into each view vs any mask of its prompt
    hit = tot = 0
    for t in range(T):
        for v in range(V):
            uv, zc = project(obj[t:t + 1], Ks[v], C[v])
            u, vv = uv[0]
            if zc[0] <= 0 or not (0 <= u < W and 0 <= vv < H):
                continue
            ids = np.nonzero((s3["p"] == tr["p"]) & (s3["t"] == t) & (s3["v"] == v))[0]
            tot += 1; hit += any(mask(i)[int(vv), int(u)] for i in ids)
    out = dict(ok=True, episode=m["episode"], src=m["src"], instruction=m["instruction"], ee_prompt=ee_prompt,
               object_prompt=prompts[tr["p"]], T=T, frame_times_s=m["frame_times_s"],
               ee=ee.tolist(), ee_obs=np.nan_to_num(ee_obs, nan=-99).tolist(), ee_views=ee_nv.tolist(),
               obj=obj.tolist(), obj_obs=np.nan_to_num(obj_obs, nan=-99).tolist(),
               obj_views=[len(tr["obs"][t]["views"]) if t in tr["obs"] else 0 for t in range(T)],
               held=held.tolist(), grasp_k=kg, release_k=kr, completed_release=bool(completed),
               obj_extent_m=ext.tolist(), table_n=n.tolist(), table_d=float(dd),
               obj_reproj_in_mask=hit / max(tot, 1), n_tracks=len(tracks))
    json.dump(out, open(d / "fit.json", "w"), indent=1)
    # overlay: per view x keyframe, fitted object (box corners) + end-effector path
    tiles = []
    for v in range(V):
        row = []
        for t in range(T):
            im = rgb[t, v].copy()
            uv, zc = project(ee[:T], Ks[v], C[v])
            good = (zc > 0.05) & np.isfinite(uv).all(1) & (np.abs(uv) < 1e4).all(1)
            for i_ in range(T - 1):
                if good[i_] and good[i_ + 1]:
                    cv2.line(im, tuple(int(x) for x in uv[i_]), tuple(int(x) for x in uv[i_ + 1]), (255, 255, 0), 1)
            if good[t]:
                cv2.circle(im, tuple(int(x) for x in uv[t]), 5, (255, 0, 255) if held[t] else (0, 255, 255), 2)
            cs = np.array([[sx, sy, sz] for sx in (-.5, .5) for sy in (-.5, .5) for sz in (-.5, .5)])
            corners = obj[t] + cs[:, :1] * ext[0] * a1 + cs[:, 1:2] * ext[1] * a2 + cs[:, 2:] * ext[2] * n
            cu, cz = project(corners, Ks[v], C[v])
            if (cz > 0.05).all() and (np.abs(cu) < 1e4).all():
                for i_ in range(8):
                    for j_ in range(i_ + 1, 8):
                        if bin(i_ ^ j_).count("1") == 1:
                            cv2.line(im, tuple(int(x) for x in cu[i_]), tuple(int(x) for x in cu[j_]), (0, 255, 0), 1)
            row.append(im[::2, ::2])
        tiles.append(np.concatenate(row, 1))
    iio.imwrite(d / "overlay.jpg", np.concatenate(tiles, 0), quality=85)
    return out


if __name__ == "__main__":
    for d in map(Path, sys.argv[1:]):
        try:
            r = fit(d)
            print(d.name, {k: r[k] for k in ("object_prompt", "held", "completed_release", "obj_reproj_in_mask", "ee_views", "obj_views") if k in r} if r.get("ok") else r, flush=True)
        except Exception as e:
            import traceback; traceback.print_exc()
            print(d.name, "FAILED", repr(e), flush=True)
