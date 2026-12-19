"""Action completion on a fitted planner prediction (no simulator): make the reconstructed robot + object trajectory a
valid, complete action of the annotated type, staying as close as possible to the fitted (observed) robot.
  press / touch : at the keyframe of closest approach the fingertip touches the target's top
  carry         : grasp at the closest approach before the target moves (fingertip at the target centre, gripper
                  closes), the target then moves rigidly with the hand, release where the hand comes closest to the
                  destination with the target resting on the destination's top; the target never moves unless held
Each constrained keyframe: IK in joint space, min |tcp - goal|^2 + lam |q - q_fit|^2 (the fit is the prior).
Reports how far the robot had to move (mm at the fingertip, deg in joints) = how far the prediction was from a valid
complete action.   python kf_complete.py <result dir names (results/real_v2/...)>  -> fit_complete.pkl, complete.json"""
import json, os, pickle, sys
from pathlib import Path
import numpy as np, torch

ROOT = Path(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, str(ROOT))
import artirecon  # noqa: F401
from artirecon.robot import URDFRobot

from artirecon.robot import robot_for
WJ = None
TCP_OFF = 0.1034                      # hand -> fingertip centre along hand z (Franka; UR5 model built to match)


def tcp(q, base):
    Hn = robot.fk(torch.as_tensor(q, dtype=torch.float32), torch.as_tensor(base, dtype=torch.float32)[None].expand(len(q), 4, 4))["panda_hand"]
    return Hn[:, :3, 3] + Hn[:, :3, 2] * TCP_OFF


def ik(q0, base, goal, lam=0.002, iters=800, ref=None, lam_ref=0.05):
    """joint angles reaching goal near q0 (the fit); ref: previous keyframe's solution, penalised for continuity"""
    if WJ is not None:                               # free hand: reach by translating the wrist, keep the fitted orientation
        qh = np.array(q0, np.float64)
        Rb = np.asarray(base, np.float64)[:3, :3]
        for _ in range(5):
            p = tcp(torch.tensor(qh[None], dtype=torch.float32), base)[0].detach().numpy()
            qh[:3] += Rb.T @ (np.asarray(goal) - p)
        return qh
    q = torch.tensor((q0 if ref is None else ref)[None], dtype=torch.float32, requires_grad=True)
    g = torch.as_tensor(goal, dtype=torch.float32)
    opt = torch.optim.Adam([q], lr=0.01)
    for _ in range(iters):
        W = WJ if WJ is not None else 1.0
        L = ((tcp(q, base)[0] - g) ** 2).sum() + lam * (W * (q[0, :robot.dof - 2] - torch.as_tensor(q0[:robot.dof - 2])) ** 2).sum()
        if ref is not None:
            L = L + lam_ref * (W * (q[0, :robot.dof - 2] - torch.as_tensor(ref[:robot.dof - 2])) ** 2).sum()
        opt.zero_grad(); L.backward(); opt.step()
        with torch.no_grad():
            q[:] = torch.max(torch.min(q, robot.hi), robot.lo)
    return q.detach().numpy()[0]


def on_box(o, p, t=0, face=None):
    """closest point on the surface of object o's box (pose at keyframe t) to p; face: restrict to the face whose
    outward normal is closest to this world direction"""
    T_ = o["poses"][t]; R_ = T_[:3, :3]; c = centre(o, t); h = np.ptp(o["mesh"][0], 0) / 2
    l = R_.T @ (p - c); l = np.clip(l, -h, h)
    if face is not None:
        i = int(np.argmax(np.abs(R_.T @ face))); l[i] = np.sign(R_[:, i] @ face) * h[i]
    elif (np.abs(l) < h).all():                               # inside: push out through the nearest face
        i = int(np.argmin(h - np.abs(l))); l[i] = np.sign(l[i] or 1.0) * h[i]
    return R_ @ l + c


def centre(o, t):
    T = o["poses"][t]; return T[:3, :3] @ o["mesh"][0].mean(0) + T[:3, 3]


def _complete(name):
    global robot
    d = ROOT / "results/real_v2" / name
    base_ep = name.split("_s1")[0]
    robot = robot_for(json.load(open(ROOT / "real/v2" / base_ep / "meta.json")), n_pts_per_m2=2000, device="cpu")
    global WJ
    # free-wrist hand (x, y, z translations in m, then yaw / pitch / roll): a correction should MOVE the hand, not spin it
    HAND = "hand.urdf" in str(robot.urdf)
    WJ = torch.tensor([1.0, 1.0, 1.0, 30.0, 30.0, 30.0]) if HAND else None
    # a gripper closes AROUND the object (fingertip at its centre); a hand acts on its SURFACE (closest point)
    ann = json.load(open(ROOT / "real/v2" / base_ep / "ann.json"))
    F = pickle.load(open(d / "fit.pkl", "rb"))
    q = np.array(F["robot"]["q"], np.float64); base = np.array(F["robot"]["base"]); T = len(q)
    obj = {o["name"]: o for o in F["objects"]}
    rep = dict(type=ann["type"], name=name)
    if "target" not in obj:
        rep["status"] = "target not reconstructed (no consistent mask under the click)"
        json.dump(rep, open(d / "complete.json", "w"), indent=1); print(name, rep); return
    tg = obj["target"]; ext = np.ptp(tg["mesh"][0], 0)
    A_ = json.load(open(ROOT / "results/kf/annotation.json")).get(base_ep[3:].rsplit("_", 1)[0], {})
    container = None
    if A_.get("carried_size"):                       # the target is a container; the carried item is a small piece from it
        import trimesh as _tm
        cs = float(A_["carried_size"]); container = tg
        top = centre(tg, 0) + np.asarray(F['plane'][0], float) * (ext[2] / 2 + cs / 2)
        box = _tm.creation.box((cs, cs, cs))
        P0 = np.eye(4); P0[:3, 3] = top
        tg = dict(name="target", type="free", mesh=(np.asarray(box.vertices) , np.asarray(box.faces)),
                  poses=[P0.copy() for _ in range(len(q))], held=np.zeros(len(q), bool))
        obj = dict(obj, target=tg); ext = np.array([cs, cs, cs])
    tc = tcp(q, base).detach().numpy()
    rest = centre(tg, 0)
    UP = np.asarray(F["plane"][0], float); UP /= np.linalg.norm(UP)          # table normal (towards the cameras)
    qn = q.copy(); poses = [P.copy() for P in tg["poses"]]; held = np.zeros(T, bool)
    part = None
    if ann["type"] in ("hinge", "slide"):
        # articulated object, part-level model: static body (the fitted box) + ONE moving part on its front face
        # (door panel about a vertical hinge edge, or drawer front sliding along the front normal), one joint value per
        # keyframe, from the instruction's start state to its goal state; the fingertip follows the handle by IK.
        R0 = tg["poses"][0][:3, :3]; L = ext
        ax_up = int(np.argmax(np.abs(R0.T @ UP))); hor = [i for i in range(3) if i != ax_up]
        toward = tc.mean(0) - rest; toward -= (toward @ UP) * UP
        if os.environ.get("FRONT_FROM_CAM") == "1":                # the drawer front is the face seen in the input view
            c0_ = pickle.load(open(d / "robot.pkl", "rb"))["c2w"][0][:3, 3]
            toward = c0_ - rest; toward -= (toward @ UP) * UP
        fa = max(hor, key=lambda i: abs(R0[:, i] @ toward)); sgn = np.sign(R0[:, fa] @ toward) or 1.0
        nf = sgn * R0[:, fa]; wa = [i for i in hor if i != fa][0]; wdir = R0[:, wa]
        up = np.sign(R0[:, ax_up] @ UP) * R0[:, ax_up]
        if os.environ.get("GRAVITY_PART") == "1":                  # drawers / doors are gravity-aligned: up = table normal,
            up = UP / np.linalg.norm(UP)                           # front normal and width direction horizontal
            nf = nf - (nf @ up) * up; nf /= np.linalg.norm(nf) + 1e-9
            wdir = np.cross(up, nf); wdir /= np.linalg.norm(wdir) + 1e-9
        fc = rest + nf * L[fa] / 2                                # front-face centre
        e_a, e_b = fc + wdir * L[wa] / 2, fc - wdir * L[wa] / 2  # the two vertical edges
        hinge = max((e_a, e_b), key=lambda e: np.linalg.norm(e - tc.mean(0)))
        across = (fc - hinge) / (np.linalg.norm(fc - hinge) + 1e-9)
        width, height = L[wa], L[ax_up]
        opening = not any(w in ann.get("task", "").lower() for w in ("close", "shut", "push in"))
        g0, g1 = (0.0, 1.0) if opening else (1.0, 0.0)
        r_h, a_h, z_h = 0.85, 0.0, 0.0                           # handle: radius from the hinge (x width), offsets on the face
        if HAND:                                                  # hand: the handle is where the hand meets the front face
            fd = np.array([np.linalg.norm(tc[t] - on_box(tg, tc[t], face=nf)) for t in range(T)])
            kc = 1 + int(np.argmin(fd[1:max(2, T - 2)])); pf = on_box(tg, tc[kc], face=nf)
            z_h = float(np.clip((pf - fc) @ up, -0.4 * height, 0.4 * height))
            a_h = float(np.clip((pf - fc) @ across, -0.4 * width, 0.4 * width))
            r_h = float(np.clip((pf - hinge) @ across / max(width, 1e-6), 0.3, 0.95))
        handle_at = lambda s: (hinge + width * r_h * (np.cos(s * np.pi / 2) * across + np.sin(s * np.pi / 2) * nf) + up * z_h
                               if ann["type"] == "hinge" else fc + nf * (0.02 + 0.25 * s) + across * a_h + up * z_h)
        hd = np.array([np.linalg.norm(tc[t] - handle_at(g0)) for t in range(T)])
        k = 1 + int(np.argmin(hd[1:max(2, T - 2)])); rep["approach_mm"] = float(hd[k] * 1000); rep["contact_k"] = k   # >= 2 keyframes to move the part
        # best fit to the observed motion: after contact the hand keeps its fitted path; the part's joint value is read
        # from it (drawer: displacement along the front normal / 0.25 m; door: angle about the hinge / 90 deg),
        # monotone towards the goal; only the last keyframe is corrected to reach the goal state if the prediction
        # stopped short (task completion)
        sgn = 1.0 if g1 > g0 else -1.0
        sv = np.full(T, g0)
        for t in range(k + 1, T):
            if ann["type"] == "slide":
                obs_s = g0 + ((tc[t] - tc[k]) @ nf) / 0.25
            else:
                r = tc[t] - hinge; r -= (r @ up) * up
                obs_s = np.arctan2(r @ nf, r @ across) / (np.pi / 2)
            sv[t] = np.clip(obs_s, min(g0, g1), max(g0, g1))
            sv[t] = sv[t - 1] + max(0.0, (sv[t] - sv[t - 1]) * sgn) * sgn          # monotone towards the goal
        rep["joint_observed_end"] = float(sv[-1])
        sv[-1] = g1
        qn[k] = ik(q[k], base, handle_at(sv[k]))                                   # contact
        qn[T - 1] = ik(q[T - 1], base, handle_at(g1), ref=qn[T - 2] if T - 2 > k else None)   # goal state reached
        for st in (qn[k], q[T - 1]):                                                # unreachable near the path: retry
            if np.linalg.norm(tcp(torch.tensor(qn[T - 1][None], dtype=torch.float32), base)[0].detach().numpy() - handle_at(g1)) < 0.02:
                break
            qn[T - 1] = ik(st, base, handle_at(g1), iters=1500)
        for t in range(T):
            poses[t] = tg["poses"][0].copy()
        # part mesh in a local frame: x = across (from hinge), y = front normal, z = up; origin at the hinge / face centre
        import trimesh as _tm
        if ann["type"] == "hinge":
            pm = _tm.creation.box((width, 0.015, height * 0.9)); pm.apply_translation([width / 2, 0.0075, 0])
        else:
            pm = _tm.creation.box((width * 0.9, 0.02, height * 0.4)); pm.apply_translation([0, 0.01, 0])
        Pp = []
        for t in range(T):
            th = sv[t] * np.pi / 2
            if ann["type"] == "hinge":
                x = np.cos(th) * across + np.sin(th) * nf; y = np.cross(up, x)
                o = hinge
            else:
                x, y, o = across, nf, fc + nf * 0.25 * sv[t]
                if np.cross(x, y) @ up < 0:                        # right-handed frame (the drawer box is symmetric in x)
                    x = -x
            M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = x, y, up, o
            Pp.append(M)
        part = dict(name="part", type="free", mesh=(np.asarray(pm.vertices), np.asarray(pm.faces)), poses=Pp,
                    held=np.zeros(T, bool), joint=sv.tolist())
        rep["joint_start_goal"] = [g0, g1]; rep["joint"] = np.round(sv, 2).tolist()
        top = handle_at(sv[k])
    elif ann["type"] in ("press", "touch", "push"):
        top = rest + UP * ext[2] / 2
        k = int(np.argmin(np.linalg.norm(tc - top, axis=1)))
        if HAND:                                                  # press: on the top face under the hand; touch / push: closest surface point
            sp = [on_box(tg, tc[t], face=UP if ann["type"] == "press" else None) for t in range(T)]
            k = int(np.argmin([np.linalg.norm(tc[t] - sp[t]) for t in range(T)])); top = sp[k]
        rep["approach_mm"] = float(np.linalg.norm(tc[k] - top) * 1000); rep["contact_k"] = k
        qn[k] = ik(q[k], base, top)
        for t in range(T):                                      # pressed object does not move
            poses[t] = tg["poses"][0].copy()
    else:  # carry
        dest = obj.get("dest")
        gp_t = [on_box(tg, tc[t]) if HAND else rest for t in range(T)]
        dd = np.array([np.linalg.norm(tc[t] - gp_t[t]) for t in range(T)])
        kg = 1 + int(np.argmin(dd[1:-1])) if T > 2 else 0      # grasp after the real start frame, before the last keyframe
        gp = gp_t[kg]; off = rest - gp                          # object centre relative to the grasp point
        rep["grasp_approach_mm"] = float(dd[kg] * 1000); rep["grasp_k"] = kg
        qn[kg] = ik(q[kg], base, gp); qn[kg, robot.dof - 2:] = 0.0
        if dest is not None:
            dtop = centre(dest, 0) + UP * (np.ptp(dest["mesh"][0], 0)[2] / 2 + ext[2] / 2)
            dr = np.linalg.norm(tc - (dtop - off), axis=1); dr[:kg + 1] = np.inf
            kr = int(np.argmin(dr)); rep["release_approach_mm"] = float(dr[kr] * 1000); rep["release_k"] = kr
            qn[kr] = ik(q[kr], base, dtop - off)
        elif any(w in ann.get("task", "").lower() for w in ("pick up", "lift", "hold up", "take out", "pick one", "pick the")) and \
                not any(w in ann.get("task", "").lower() for w in ("place", "put ", "move it")):   # "pick up and place" sets it down
            kr = T; rep["release_k"] = None                     # "pick up": still held at the end (no set-down)
        else:                                                   # no destination: set it down on the table below the hand
            pn, pd = F["plane"]; pn = np.asarray(pn, float)
            hh = tc @ pn + pd; hh[:kg + 1] = np.inf
            kr = int(np.argmin(hh)) if np.isfinite(hh).any() else T - 1   # where the predicted hand comes lowest after the grasp
            hpos = tc[kr] + off; drop = hpos - (hpos @ pn + pd - ext[2] / 2) * pn
            rep["release_on_table_drop_mm"] = float(np.linalg.norm(hpos - drop) * 1000); rep["release_k"] = kr
            qn[kr] = ik(q[kr], base, drop - off)
        tcn = tcp(qn, base).detach().numpy()
        for t in range(T):
            P = tg["poses"][0].copy()
            if kg <= t <= kr:                                   # held: rigid with the hand (centre on the fingertip)
                held[t] = t < kr
                P[:3, 3] += tcn[t] + off - rest
            elif t > kr:
                P[:3, 3] += tcn[kr] + off - rest
            poses[t] = P
        for t in range(kg, kr):
            qn[t, robot.dof - 2:] = min(qn[t, robot.dof - 2], ext[:2].min() / 2)        # fingers closed on the object
    # spread each keyframe correction half-way onto its neighbours (smooth joint trajectory, contact frames exact)
    D = qn[:, :robot.dof - 2] - q[:, :robot.dof - 2]; Dn = D.copy()
    for t in range(T):
        if not np.abs(D[t]).any():
            nb = [D[s] for s in (t - 1, t + 1) if 0 <= s < T and np.abs(D[s]).any()]
            if nb:
                Dn[t] = 0.5 * np.mean(nb, 0)
    qn[:, :robot.dof - 2] = q[:, :robot.dof - 2] + Dn
    tcf = tcp(qn, base).detach().numpy()
    goals = {}
    if part is not None:
        goals = {k: handle_at(sv[k]), T - 1: handle_at(sv[T - 1])}
    elif ann["type"] in ("press", "touch", "push"):
        goals[k] = top
    else:
        goals[kg] = gp
        if dest is not None:
            goals[kr] = dtop - off
    rep["residual_mm"] = {int(t): float(np.linalg.norm(tcf[t] - g) * 1000) for t, g in goals.items()}
    dq = np.degrees(np.abs(qn[:, :robot.dof - 2] - q[:, :robot.dof - 2])).max(1); dt = np.linalg.norm(tcp(qn, base).detach().numpy() - tc, axis=1) * 1000
    rep["robot_change_fingertip_mm"] = np.round(dt).tolist(); rep["robot_change_max_joint_deg"] = np.round(dq, 1).tolist()
    rep["status"] = "completed"
    F2 = dict(F); F2["robot"] = dict(F["robot"], q=qn, q_fit=q)
    F2["objects"] = [dict(o, poses=poses, held=held) if o["name"] == "target" else o for o in F["objects"]]
    if part is not None:
        F2["objects"] = F2["objects"] + [part]
    if container is not None:                         # container stays put; the small carried item is the target
        F2["objects"] = [dict(container, name="container", type="static", poses=[container["poses"][0]] * T, held=np.zeros(T, bool))] + \
                        [dict(tg, poses=poses, held=held)] + [o for o in F["objects"] if o["name"] not in ("target",)]
    pickle.dump(F2, open(d / "fit_complete.pkl", "wb"))
    json.dump(rep, open(d / "complete.json", "w"), indent=1)
    print(name, json.dumps(rep), flush=True)


for name in sys.argv[1:]:
    try:
        _complete(name)
    except Exception as ex:                       # one bad sample must not stop the batch
        print(name, "FAILED", repr(ex)[:200], flush=True)
