"""Best-fit 3D action of a planner prediction for HUMAN demos (hand = end effector), with action completion.
python kf_fit2.py <sample names (results/kf/<name>_{pred,gt})> [--src pred|gt|both]
Inputs: DA3 depth (given cameras), SAM 3 masks ('hand', target, destination), agent annotation (results/kf/annotation.json:
target click on the REAL input frame view 0 / keyframe 0, motion type, destination).
Observation (robust): per keyframe, hand = median of the hand-mask 3D points over views that agree (6 cm); objects =
multiview groups (>= 2 views within 5 cm) of the prompt's instances; target at keyframe 0 from the click (real frame).
Fit + completion (no simulator):
  table plane (RANSAC); objects rest on it (bottom on the plane) unless held; object boxes = robust extents, constant
  hand path: robust (Huber) smoothing of the observations, missing keyframes filled
  carry : grasp at the hand's closest approach to the target (hand moved to the grasp point), target rigid with the
          hand until release at the closest approach to the destination (hand moved there), target set on its top
  press / touch : the hand touches the target's top at the closest approach; target static
  push  : touch at the closest approach, target then displaced by its observed displacement (else static)
  slide / hinge : target follows the hand from the contact keyframe (slide: projected on the best-fit line)
  hand corrections are spread half-way onto neighbouring keyframes; corrections (mm) are reported = how far the
  prediction was from a complete action.
Outputs: <dir>/fit2.json, <dir>/fit2_interp.mp4 (rows: image, overlay, reconstruction alone; 12 sub-steps per gap)"""
import json, sys
from pathlib import Path
import numpy as np, imageio.v3 as iio, cv2

R = Path(__file__).resolve().parent / "results/kf"
A = json.load(open(R / "annotation.json"))


def bp(z, K, c2w, m=None, step=1):
    H, W = z.shape; ys, xs = np.mgrid[0:H:step, 0:W:step]; zz = z[ys, xs]; ok = zz > 0.05
    if m is not None:
        ok &= m[ys, xs]
    X = np.stack([(xs[ok] - K[0, 2]) / K[0, 0] * zz[ok], (ys[ok] - K[1, 2]) / K[1, 1] * zz[ok], zz[ok]], 1)
    return X @ c2w[:3, :3].T + c2w[:3, 3]


def proj(X, K, c2w):
    w2c = np.linalg.inv(c2w); P = X @ w2c[:3, :3].T + w2c[:3, 3]; z = P[:, 2]
    return np.stack([P[:, 0] / np.maximum(z, 1e-3) * K[0, 0] + K[0, 2], P[:, 1] / np.maximum(z, 1e-3) * K[1, 1] + K[1, 2]], 1), z


def plane(P, rng=np.random.default_rng(0)):
    best = (0, None)
    for _ in range(500):
        s = P[rng.choice(len(P), 3, replace=False)]; n = np.cross(s[1] - s[0], s[2] - s[0]); nn = np.linalg.norm(n)
        if nn < 1e-6:
            continue
        n /= nn; d = -n @ s[0]; c = (np.abs(P @ n + d) < 0.01).sum()
        if c > best[0]:
            best = (c, (n, d))
    n, d = best[1]; inl = np.abs(P @ n + d) < 0.01; c = P[inl].mean(0); n = np.linalg.svd(P[inl] - c)[2][2]
    return n, -n @ c


def smooth(Y, ok, lam=0.5, delta=0.03):
    T = len(Y); D = np.zeros((max(T - 2, 0), T))
    for i in range(T - 2):
        D[i, i:i + 3] = [1, -2, 1]
    w = ok.astype(float); Yf = np.nan_to_num(Y); X = Yf
    for _ in range(10):
        X = np.linalg.solve(np.diag(w) + lam * D.T @ D + 1e-6 * np.eye(T), w[:, None] * Yf)
        r = np.linalg.norm(X - Yf, axis=1); w = ok * np.where(r < delta, 1, delta / np.maximum(r, 1e-9))
    return X


def box_pts(c, ext, a1, a2, n, num=3000, rng=np.random.default_rng(0)):
    u = rng.uniform(-.5, .5, (num, 3)); f = rng.integers(0, 3, num); u[np.arange(num), f] = np.sign(u[np.arange(num), f]) * .5
    nr = np.zeros((num, 3)); nr[np.arange(num), f] = np.sign(u[np.arange(num), f])
    B = np.stack([a1 * ext[0], a2 * ext[1], n * ext[2]]); Bn = np.stack([a1, a2, n])
    return c + u @ B, nr @ Bn


def fit(d, name):
    a = A[name]; m = json.load(open(d / "meta.json")); rgb = np.load(d / "obs.npz")["rgb"]
    z = np.load(d / "da3.npz")["z"].astype(np.float32); T, V, H, W = z.shape
    Ks = np.array(m["intrinsics"]); C = np.array(m["c2w_metric"])
    s3 = np.load(d / "sam3.npz"); prompts = list(s3["prompts"])
    mk = lambda i: np.unpackbits(s3["mask"][i])[:H * W].reshape(H, W).astype(bool)
    P0 = np.concatenate([bp(z[0, v], Ks[v], C[v], step=4) for v in range(V)])
    n, dd = plane(P0[np.random.default_rng(0).permutation(len(P0))[:20000]])
    if n @ C[:, :3, 3].mean(0) + dd < 0:
        n, dd = -n, -dd
    h = lambda X: X @ n + dd
    a1 = np.cross(n, C[0, :3, 0]); a1 /= np.linalg.norm(a1); a2 = np.cross(n, a1)
    ids = lambda p, t, v: np.nonzero((s3["p"] == p) & (s3["t"] == t) & (s3["v"] == v) & (s3["score"] > 0.35))[0]
    er = lambda M: cv2.erode(M.astype(np.uint8), np.ones((3, 3))).astype(bool)
    # hand per keyframe
    hand = np.full((T, 3), np.nan); hv = np.zeros(T, int)
    for t in range(T):
        E = []
        for v in range(V):
            M = np.zeros((H, W), bool)
            for i in ids(0, t, v):
                M |= mk(i)
            M = er(M)
            if M.sum() < 30:
                continue
            # fingertip end: the arm enters the image at the border; keep the mask pixels farthest from that entry
            ys, xs = np.nonzero(M)
            bd = np.minimum.reduce([xs, W - 1 - xs, ys, H - 1 - ys])
            ent = np.array([xs[bd <= bd.min() + 3].mean(), ys[bd <= bd.min() + 3].mean()]) if bd.min() < 15 else None
            if ent is not None:
                dist = np.hypot(xs - ent[0], ys - ent[1])
                keep = dist >= np.percentile(dist, 85)
                M = np.zeros((H, W), bool); M[ys[keep], xs[keep]] = True
            Pm = bp(z[t, v], Ks[v], C[v], M); Pm = Pm[(h(Pm) > 0.0) & (h(Pm) < 0.8)] if len(Pm) else Pm
            if len(Pm) > 8:
                E.append(np.median(Pm, 0))
        if E:
            E = np.array(E); med = np.median(E, 0); k = np.linalg.norm(E - med, axis=1) < 0.06
            if k.any():
                hand[t] = np.median(E[k], 0); hv[t] = k.sum()
    hok = ~np.isnan(hand[:, 0])
    if hok.sum() < 2:
        return dict(ok=False, reason="hand seen in < 2 keyframes")
    hand_obs = hand.copy(); hand = smooth(hand, hok, lam=0.02, delta=0.08)   # keyframes are seconds apart: keep observations, fill gaps

    def groups(p, t):
        inst = []
        for v in range(V):
            for i in ids(p, t, v):
                M = mk(i)
                if M.sum() < 20 or M.sum() > 0.35 * H * W:
                    continue
                Pm = bp(z[t, v], Ks[v], C[v], er(M)); Pm = Pm[(h(Pm) > -0.01) & (h(Pm) < 0.8)] if len(Pm) else Pm
                if len(Pm) > 10:
                    inst.append((np.median(Pm, 0), v, Pm))
        used = [False] * len(inst); G = []
        for i in range(len(inst)):
            if used[i]:
                continue
            mem = [j for j in range(len(inst)) if not used[j] and np.linalg.norm(inst[j][0] - inst[i][0]) < 0.05]
            for j in mem:
                used[j] = True
            if len({inst[j][1] for j in mem}) >= 2:
                G.append((np.median([inst[j][0] for j in mem], 0), np.concatenate([inst[j][2] for j in mem])))
        return G

    def from_click(p, uv):
        best = None
        for i in ids(p, 0, 0):
            M = mk(i); ys, xs = np.nonzero(M)
            dpx = 0 if M[int(uv[1]), int(uv[0])] else np.min(np.hypot(xs - uv[0], ys - uv[1]))
            if dpx < 30 and (best is None or dpx < best[0] or (dpx == best[0] and M.sum() < best[1].sum())):
                best = (dpx, M)
        if best is None:                                    # no mask under the click: the clicked pixel's 3D point
            M = np.zeros((H, W), bool); u0, v0 = int(uv[0]), int(uv[1]); M[max(0, v0 - 4):v0 + 5, max(0, u0 - 4):u0 + 5] = True
            Pm = bp(z[0, 0], Ks[0], C[0], M)
            if len(Pm) < 5:
                return None
            c = np.median(Pm, 0); rng = np.random.default_rng(0)
            return c, c + rng.uniform(-0.025, 0.025, (200, 3))
        Pm = bp(z[0, 0], Ks[0], C[0], er(best[1])); Pm = Pm[(h(Pm) > -0.01) & (h(Pm) < 0.8)]
        return (np.median(Pm, 0), Pm) if len(Pm) > 10 else None

    def track(p, uv):
        o0 = from_click(p, uv) if uv else None
        G0 = groups(p, 0)
        if o0 is None and G0:
            o0 = min(G0, key=lambda g: np.linalg.norm(g[0] - np.nanmean(hand_obs, 0)))
        if o0 is None:
            return None
        obs = np.full((T, 3), np.nan); obs[0] = o0[0]; pts = [o0[1] - o0[0]]
        for t in range(1, T):
            G = groups(p, t); prev = obs[~np.isnan(obs[:, 0])][-1]
            if G:
                g = min(G, key=lambda g: np.linalg.norm(g[0] - prev))
                if np.linalg.norm(g[0] - prev) < 0.25:
                    obs[t] = g[0]; pts.append(g[1] - g[0])
        rel = np.concatenate(pts)
        ext = np.array([np.subtract(*np.percentile(rel @ a1, [92, 8])), np.subtract(*np.percentile(rel @ a2, [92, 8])),
                        max(0.015, np.percentile(h(o0[1]), 95) - max(0.0, np.percentile(h(o0[1]), 2)))])
        return dict(obs=obs, ext=np.clip(ext, 0.015, 0.6))

    tgt = track(1, a.get("uv"))
    if tgt is None:
        return dict(ok=False, reason="target not found")
    dst = track(2, a.get("dest_uv")) if a.get("dest") else None
    snap = lambda c, ext: c - (h(c) - ext[2] / 2) * n

    def sdist(P, c, ext):                                    # distance from points P to the (axis a1,a2,n) box surface/inside = 0
        Q = P - c; l = np.stack([Q @ a1, Q @ a2, Q @ n], -1)
        return np.linalg.norm(np.maximum(np.abs(l) - ext / 2, 0), axis=-1)
    rest = snap(tgt["obs"][0], tgt["ext"])
    hand_fit = hand.copy(); obj = np.repeat(rest[None], T, 0); held = np.zeros(T, bool); rep = dict(type=a["type"])
    corr = {}
    ty = a["type"]
    if ty in ("press", "touch", "push"):
        top = rest + n * (tgt["ext"][2] / 2 + 0.01)
        sd = sdist(hand, rest, tgt["ext"]); k = int(np.argmin(sd)); rep["approach_mm"] = float(sd[k] * 1000)
        corr[k] = top
        if ty == "push":
            ob = tgt["obs"]; last = ob[~np.isnan(ob[:, 0])][-1]
            for t in range(k + 1, T):
                obj[t] = snap(last, tgt["ext"]) if np.linalg.norm(last - tgt["obs"][0]) > 0.03 else rest
    elif ty == "carry":
        grasp = rest + n * (tgt["ext"][2] / 2)
        dg = sdist(hand, rest, tgt["ext"]); kg = int(np.argmin(dg[:-1])); rep["grasp_approach_mm"] = float(dg[kg] * 1000)
        corr[kg] = grasp
        if dst is not None:
            dtop = dst["obs"][0] + n * (dst["ext"][2] / 2 + tgt["ext"][2] / 2)        # furniture may be raised: not snapped
            place_h = dtop + n * (tgt["ext"][2] / 2)
        else:                                                   # no destination: keep where the prediction carries it
            ob = tgt["obs"]; last = ob[~np.isnan(ob[:, 0])][-1]
            dtop = snap(last, tgt["ext"]) if np.linalg.norm(last - tgt["obs"][0]) > 0.04 else None
            place_h = None if dtop is None else dtop + n * (tgt["ext"][2] / 2)
        if place_h is not None:
            dr = (sdist(hand, dst["obs"][0], dst["ext"] + tgt["ext"][2]) if dst is not None else np.linalg.norm(hand - place_h, axis=1)); dr[:kg + 1] = np.inf; kr = int(np.argmin(dr)) if np.isfinite(dr).any() else T - 1
            rep["release_approach_mm"] = float(dr[kr] * 1000) if np.isfinite(dr[kr]) else None
            corr[kr] = place_h
        else:
            kr = T - 1
        rep["grasp_k"], rep["release_k"] = kg, kr
    elif ty in ("slide", "hinge"):
        top = rest + n * (tgt["ext"][2] / 2)
        sd = sdist(hand, rest, tgt["ext"]); k = int(np.argmin(sd)); rep["approach_mm"] = float(sd[k] * 1000)
        corr[k] = top
    # hand corrections, spread half-way to neighbours
    Dl = np.zeros((T, 3))
    for k, g in corr.items():
        Dl[k] = g - hand[k]
    Dn = Dl.copy()
    for t in range(T):
        if t not in corr:
            nb = [Dl[s] for s in (t - 1, t + 1) if s in corr]
            if nb:
                Dn[t] = 0.5 * np.mean(nb, 0)
    hand_fit = hand + Dn
    rep["hand_correction_mm"] = np.round(np.linalg.norm(Dn, axis=1) * 1000).astype(int).tolist()
    if ty == "carry":
        off = rest - hand_fit[kg]
        for t in range(T):
            if kg <= t < kr:
                obj[t] = hand_fit[t] + off; held[t] = True
            elif t >= kr:
                obj[t] = dtop if dtop is not None else hand_fit[kr] + off
    elif ty in ("slide", "hinge"):
        ob = tgt["obs"]; ok = ~np.isnan(ob[:, 0])
        off = rest - hand_fit[k]
        path = hand_fit + off
        if ty == "slide" and ok.sum() >= 2 and np.ptp(ob[ok], 0).max() > 0.02:
            dvec = np.linalg.svd(ob[ok] - ob[ok].mean(0))[2][0]; dvec -= (dvec @ n) * n; dvec /= np.linalg.norm(dvec)
            path = rest + np.outer((path - rest) @ dvec, dvec)          # constrained to the slide axis
        for t in range(k, T):
            obj[t] = path[t]; held[t] = True
    # physical checks
    rep["object_min_height_mm"] = float((np.min([h(o) for o in obj]) - tgt["ext"][2] / 2) * 1000)
    rep["hand_views"] = hv.tolist(); rep["target_views"] = int((~np.isnan(tgt["obs"][:, 0])).sum())
    out = dict(ok=True, name=name, src=m["src"], instruction=m["instruction"], hand=hand_fit.tolist(), hand_obs=np.nan_to_num(hand_obs, nan=-99).tolist(),
               obj=obj.tolist(), held=held.tolist(), ext=tgt["ext"].tolist(), dest=(None if dst is None else dict(c=dst["obs"][0].tolist(), ext=dst["ext"].tolist())),
               n=n.tolist(), d=float(dd), a1=a1.tolist(), a2=a2.tolist(), report=rep)
    json.dump(out, open(d / "fit2.json", "w"), indent=1)
    video(d, out, rgb, Ks, C, T, V, H, W)
    return out


def video(d, F, rgb, Ks, C, T, V, H, W, S=12):
    import torch
    sys.path.insert(0, str(R.parent.parent)); import artirecon  # noqa
    from artirecon.splat import render_points
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    n, a1, a2 = map(np.array, (F["n"], F["a1"], F["a2"])); hand = np.array(F["hand"]); obj = np.array(F["obj"]); ext = np.array(F["ext"])
    # table patch around the scene
    ctr = obj[0] - (obj[0] @ n + F["d"]) * n
    g = np.stack(np.meshgrid(np.linspace(-.35, .35, 120), np.linspace(-.35, .35, 120)), -1).reshape(-1, 2)
    table = (ctr + g[:, :1] * a1 + g[:, 1:] * a2, np.repeat(n[None], len(g), 0), (0.55, 0.55, 0.6))
    dst = None
    if F["dest"]:
        dc, de = np.array(F["dest"]["c"]), np.array(F["dest"]["ext"]); dst = box_pts(dc, de, a1, a2, n)
    sph = np.random.default_rng(1).normal(size=(1500, 3)); sph /= np.linalg.norm(sph, axis=1, keepdims=True)
    frames = []
    ts = [(k, i / S) for k in range(T - 1) for i in range(S)] + [(T - 2, 1.0)]
    for (k, al) in ts:
        hp = (1 - al) * hand[k] + al * hand[k + 1]; op = (1 - al) * obj[k] + al * obj[k + 1]
        held = F["held"][k] and F["held"][k + 1]
        bp_, bn_ = box_pts(op, ext, a1, a2, n)
        parts = [table, (bp_, bn_, (1.0, 0.62, 0.25)), (hp + 0.03 * sph, sph, (0.9, 0.3, 0.9) if held else (0.95, 0.85, 0.75))]
        if dst is not None:
            parts.append((dst[0], dst[1], (0.85, 0.80, 0.55)))
        rows = [[], [], []]
        kk = k + (1 if al >= 0.5 else 0)
        for v in range(V):
            img, alpha, _, _ = render_points(parts, Ks[v], np.linalg.inv(C[v]), H, W, dev=dev, footprint=[2] * len(parts))
            r3 = np.where(alpha[..., None], (img * 255).clip(0, 255).astype(np.uint8), np.array([30, 30, 34], np.uint8))
            base = ((1 - al) * rgb[k, v].astype(np.float32) + al * rgb[k + 1, v].astype(np.float32)).astype(np.uint8)
            ov = base.copy(); m_ = alpha & ~np.all(np.abs(img - np.array([0.55, 0.55, 0.6])) < 0.02, -1)
            ov[m_] = (0.4 * ov[m_] + 0.6 * r3[m_]).astype(np.uint8)
            uv, zc = proj(hand, Ks[v], C[v])
            for i in range(T - 1):
                if zc[i] > 0 and zc[i + 1] > 0:
                    cv2.line(ov, tuple(uv[i].astype(int)), tuple(uv[i + 1].astype(int)), (255, 255, 0), 1)
            rows[0].append(base); rows[1].append(ov); rows[2].append(r3)
        fr = np.concatenate([np.concatenate(r, 1) for r in rows], 0)
        lab = f"keyframe {k + int(round(al))}" if al in (0.0, 1.0) else f"interpolated {k + al:.2f}"
        cv2.putText(fr, f"{F['src']}: {F['instruction'][:70]}   {lab}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        frames.append(fr[::2, ::2])
    iio.imwrite(d / "fit2_interp.mp4", np.stack(frames), fps=12, codec="libx264", macro_block_size=2)


if __name__ == "__main__":
    args = [x for x in sys.argv[1:] if not x.startswith("--")]
    srcs = ("pred", "gt")
    for name in args:
        for s in srcs:
            d = R / f"{name}_{s}"
            try:
                r = fit(d, name)
                print(name, s, json.dumps(r["report"]) if r.get("ok") else r, flush=True)
            except Exception as e:
                import traceback; traceback.print_exc(); print(name, s, "FAILED", repr(e), flush=True)
