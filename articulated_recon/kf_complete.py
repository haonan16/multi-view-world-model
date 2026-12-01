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
TCP_OFF = 0.1034                      # hand -> fingertip centre along hand z (Franka; UR5 model built to match)


def tcp(q, base):
    Hn = robot.fk(torch.as_tensor(q, dtype=torch.float32), torch.as_tensor(base, dtype=torch.float32)[None].expand(len(q), 4, 4))["panda_hand"]
    return Hn[:, :3, 3] + Hn[:, :3, 2] * TCP_OFF


def ik(q0, base, goal, lam=0.002, iters=800):
    q = torch.tensor(q0[None], dtype=torch.float32, requires_grad=True)
    g = torch.as_tensor(goal, dtype=torch.float32)
    opt = torch.optim.Adam([q], lr=0.01)
    for _ in range(iters):
        L = ((tcp(q, base)[0] - g) ** 2).sum() + lam * ((q[0, :robot.dof - 2] - torch.as_tensor(q0[:robot.dof - 2])) ** 2).sum()
        opt.zero_grad(); L.backward(); opt.step()
        with torch.no_grad():
            q[:] = torch.max(torch.min(q, robot.hi), robot.lo)
    return q.detach().numpy()[0]


def centre(o, t):
    T = o["poses"][t]; return T[:3, :3] @ o["mesh"][0].mean(0) + T[:3, 3]


for name in sys.argv[1:]:
    d = ROOT / "results/real_v2" / name
    base_ep = name.split("_s1")[0]
    robot = robot_for(json.load(open(ROOT / "real/v2" / base_ep / "meta.json")), n_pts_per_m2=2000, device="cpu")
    ann = json.load(open(ROOT / "real/v2" / base_ep / "ann.json"))
    F = pickle.load(open(d / "fit.pkl", "rb"))
    q = np.array(F["robot"]["q"], np.float64); base = np.array(F["robot"]["base"]); T = len(q)
    obj = {o["name"]: o for o in F["objects"]}
    rep = dict(type=ann["type"], name=name)
    if "target" not in obj:
        rep["status"] = "target not reconstructed (no consistent mask under the click)"
        json.dump(rep, open(d / "complete.json", "w"), indent=1); print(name, rep); continue
    tg = obj["target"]; ext = np.ptp(tg["mesh"][0], 0)
    A_ = json.load(open(ROOT / "results/kf/annotation.json")).get(base_ep[3:].rsplit("_", 1)[0], {})
    container = None
    if A_.get("carried_size"):                       # the target is a container; the carried item is a small piece from it
        import trimesh as _tm
        cs = float(A_["carried_size"]); container = tg
        top = centre(tg, 0) + np.array([0, 0, ext[2] / 2 + cs / 2])
        box = _tm.creation.box((cs, cs, cs))
        P0 = np.eye(4); P0[:3, 3] = top
        tg = dict(name="target", type="free", mesh=(np.asarray(box.vertices) , np.asarray(box.faces)),
                  poses=[P0.copy() for _ in range(len(q))], held=np.zeros(len(q), bool))
        obj = dict(obj, target=tg); ext = np.array([cs, cs, cs])
    tc = tcp(q, base).detach().numpy()
    rest = centre(tg, 0)
    qn = q.copy(); poses = [P.copy() for P in tg["poses"]]; held = np.zeros(T, bool)
    if ann["type"] in ("press", "touch", "push", "hinge", "slide"):   # doors / taps: contact (part motion not modelled)
        top = rest + np.array([0, 0, ext[2] / 2])
        k = int(np.argmin(np.linalg.norm(tc - top, axis=1)))
        rep["approach_mm"] = float(np.linalg.norm(tc[k] - top) * 1000); rep["contact_k"] = k
        qn[k] = ik(q[k], base, top)
        for t in range(T):                                      # pressed object does not move
            poses[t] = tg["poses"][0].copy()
    else:  # carry
        dest = obj.get("dest")
        dd = np.linalg.norm(tc - rest, axis=1)
        kg = int(np.argmin(dd[:-1]))                            # grasp before the last keyframe
        rep["grasp_approach_mm"] = float(dd[kg] * 1000); rep["grasp_k"] = kg
        qn[kg] = ik(q[kg], base, rest); qn[kg, robot.dof - 2:] = 0.0
        if dest is not None:
            dtop = centre(dest, 0) + np.array([0, 0, np.ptp(dest["mesh"][0], 0)[2] / 2 + ext[2] / 2])
            dr = np.linalg.norm(tc - dtop, axis=1); dr[:kg + 1] = np.inf
            kr = int(np.argmin(dr)); rep["release_approach_mm"] = float(dr[kr] * 1000); rep["release_k"] = kr
            qn[kr] = ik(q[kr], base, dtop)
        else:                                                   # no destination: set it down on the table below the hand
            pn, pd = F["plane"]; pn = np.asarray(pn, float)
            hh = tc @ pn + pd; hh[:kg + 1] = np.inf
            kr = int(np.argmin(hh)) if np.isfinite(hh).any() else T - 1   # where the predicted hand comes lowest after the grasp
            hpos = tc[kr]; drop = hpos - (hpos @ pn + pd - ext[2] / 2) * pn
            rep["release_on_table_drop_mm"] = float(np.linalg.norm(hpos - drop) * 1000); rep["release_k"] = kr
            qn[kr] = ik(q[kr], base, drop)
        tcn = tcp(qn, base).detach().numpy()
        for t in range(T):
            P = tg["poses"][0].copy()
            if kg <= t <= kr:                                   # held: rigid with the hand (centre on the fingertip)
                held[t] = t < kr
                P[:3, 3] += tcn[t] - rest
            elif t > kr:
                P[:3, 3] += tcn[kr] - rest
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
    if ann["type"] in ("press", "touch", "push", "hinge", "slide"):   # doors / taps: contact (part motion not modelled)
        goals[k] = top
    else:
        goals[kg] = rest
        if dest is not None:
            goals[kr] = dtop
    rep["residual_mm"] = {int(t): float(np.linalg.norm(tcf[t] - g) * 1000) for t, g in goals.items()}
    dq = np.degrees(np.abs(qn[:, :robot.dof - 2] - q[:, :robot.dof - 2])).max(1); dt = np.linalg.norm(tcp(qn, base).detach().numpy() - tc, axis=1) * 1000
    rep["robot_change_fingertip_mm"] = np.round(dt).tolist(); rep["robot_change_max_joint_deg"] = np.round(dq, 1).tolist()
    rep["status"] = "completed"
    F2 = dict(F); F2["robot"] = dict(F["robot"], q=qn, q_fit=q)
    F2["objects"] = [dict(o, poses=poses, held=held) if o["name"] == "target" else o for o in F["objects"]]
    if container is not None:                         # container stays put; the small carried item is the target
        F2["objects"] = [dict(container, name="container", type="static", poses=[container["poses"][0]] * T, held=np.zeros(T, bool))] + \
                        [dict(tg, poses=poses, held=held)] + [o for o in F["objects"] if o["name"] not in ("target",)]
    pickle.dump(F2, open(d / "fit_complete.pkl", "wb"))
    json.dump(rep, open(d / "complete.json", "w"), indent=1)
    print(name, json.dumps(rep), flush=True)
