"""Planner prediction -> 3D -> MuJoCo, S4D-style learning-free inverse dynamics (Li et al. 2026, arXiv 2607.01166).

  1. registration: the robot URDF is already registered to the reconstructed point clouds per keyframe
     (RobotFitter: depth + chamfer + silhouettes), then task-completed (fit_complete.pkl) -> joint keyframes q[T]
  2. retargeting: same URDF converted to MJCF (bodies / joints / meshes), base at the fitted base pose; gravity along
     the fitted table normal; objects = free boxes from the reconstruction, table = the fitted plane
  3. trajectory: keyframes -> FFT band-limited resampling (mirror-extended, no wrap jump) -> q, qd, qdd at SIM_HZ
  4. inverse dynamics: mj_inverse gives the joint torques of the desired motion (computed-torque control:
     tau = ID(q*, qd*, qdd*) + Kp e + Kd ed), executed under full physics; objects move only through contact
Reports max |tau|, tracking error, target object end vs reconstruction.
python mj_robot.py <name e.g. rh20t_2> [...]   -> results/mujoco/<name>.mp4, results/mujoco/<name>.json"""
import json, os, pickle, sys
from pathlib import Path
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np, trimesh, torch, mujoco, imageio.v3 as iio, cv2
from scipy.signal import resample
from scipy.spatial.transform import Rotation as Rot
ROOT = Path(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, str(ROOT))
from artirecon.robot import robot_for
from artirecon.data import load_real, backproject
from artirecon.objects_v2 import Sam3Masks
from scipy.spatial import cKDTree


def gripper_links(robot):
    ch = {}
    for jd in robot.order:
        ch.setdefault(jd["parent"], []).append(jd["child"])
    g, fr = set(), [robot.hand_link]
    while fr:
        l = fr.pop(); g.add(l); fr += ch.get(l, [])
    return g


def icp(src, dst, iters=30, trim=0.8):
    """point-to-point ICP (trimmed), src -> dst; returns 4x4 D with D(src) ~ dst, median residual before / after (m)"""
    tree = cKDTree(dst); D = np.eye(4); cur = src.copy()
    r0 = np.median(tree.query(cur)[0])
    for _ in range(iters):
        dist, idx = tree.query(cur); keep = dist <= np.quantile(dist, trim)
        a, b = cur[keep], dst[idx[keep]]; ca, cb = a.mean(0), b.mean(0)
        U, _, Vt = np.linalg.svd((a - ca).T @ (b - cb)); R = Vt.T @ U.T
        if np.linalg.det(R) < 0:
            Vt[-1] *= -1; R = Vt.T @ U.T
        t = cb - R @ ca; S_ = np.eye(4); S_[:3, :3] = R; S_[:3, 3] = t
        cur = cur @ R.T + t; D = S_ @ D
    return D, float(r0), float(np.median(tree.query(cur)[0]))


def register_gripper(robot, e, F, c2w, obs):
    """S4D registration: per keyframe, ICP of the gripper geometry (hand + fingers of the URDF at the fitted joints)
    to the reconstructed point cloud (DA3 depth of the generated views inside the SAM 3 arm mask, near the gripper);
    then IK of the arm to the registered end-effector pose (position + orientation). Completion corrections
    (q_complete - q_fit) are re-applied on top, so the task-completing changes survive."""
    qf = np.asarray(F["robot"].get("q_fit", F["robot"]["q"]), float); qc = np.asarray(F["robot"]["q"], float)
    base = torch.as_tensor(np.asarray(F["robot"]["base"], float), dtype=torch.float32)
    T, V = qf.shape[0], obs.rgb.shape[1]; H, W = obs.rgb.shape[2:4]
    sam = Sam3Masks(ROOT / "real/v2" / e / "sam3.npz", H, W)
    g = gripper_links(robot); gi = [i for i, l in enumerate(robot.mesh_links) if l in g]
    sel = torch.as_tensor(np.isin(robot.link_of.cpu().numpy(), gi))
    q_out, res = qc.copy(), []
    for t in range(T):
        qt = torch.as_tensor(qf[t:t + 1], dtype=torch.float32)
        with torch.no_grad():
            P, _ = robot.surface(qt, base[None]); src = P[0][sel].numpy()
            Th = robot.fk(qt, base[None])[robot.hand_link][0].numpy()
        c = src.mean(0); pts = []
        for v in range(V):
            M = np.zeros((H, W), bool)
            for i in sam.ids("robot arm", t, v):
                if sam.score[i] > 0.4:
                    M |= sam.mask(i)
            if M.sum() < 200:
                continue
            dpt = np.where(M, obs.depth[t, v], 0)
            p, _ = backproject(dpt, obs.K[v], c2w[v], stride=2)
            pts.append(p[np.linalg.norm(p - c, axis=1) < 0.15])
        dst = np.concatenate(pts) if pts else np.zeros((0, 3))
        if len(dst) < 100:
            res.append(None); continue
        src_s = src[np.random.default_rng(0).choice(len(src), min(len(src), 3000), replace=False)]
        D, r0, r1 = icp(src_s, dst)
        if np.linalg.norm(D[:3, 3]) > 0.08 or r1 > r0:            # implausible jump: keep the fit
            res.append(dict(t=t, before_mm=r0 * 1000, after_mm=r0 * 1000, accepted=False)); continue
        goal = torch.as_tensor(D @ Th, dtype=torch.float32)
        q = torch.tensor(qf[t:t + 1], dtype=torch.float32, requires_grad=True); opt = torch.optim.Adam([q], lr=0.01)
        for _ in range(300):                                       # IK to the registered end-effector pose
            Tq = robot.fk(q, base[None])[robot.hand_link][0]
            L = ((Tq[:3, 3] - goal[:3, 3]) ** 2).sum() + 0.01 * ((Tq[:3, :3] - goal[:3, :3]) ** 2).sum() \
                + 1e-4 * ((q - torch.as_tensor(qf[t:t + 1], dtype=torch.float32)) ** 2).sum()
            opt.zero_grad(); L.backward(); opt.step()
        qi = q.detach().numpy()[0]
        q_out[t] = qi + (qc[t] - qf[t])                            # keep the task-completion correction
        res.append(dict(t=t, before_mm=r0 * 1000, after_mm=r1 * 1000, accepted=True, shift_mm=float(np.linalg.norm(D[:3, 3]) * 1000)))
    return q_out, res
OUT = ROOT / "results/mujoco"; OUT.mkdir(parents=True, exist_ok=True)
SEG_S, SIM_HZ, CTRL_HZ = float(os.environ.get("SEG_S", 1.2)), 500, 30
FRIC, MASS = os.environ.get("FRIC", "1.5"), os.environ.get("MASS", "0.15")
VAR = os.environ.get("VAR", "")                     # variant tag: outputs go to results/mujoco/variants/<name>__<VAR>.*
if VAR:
    OUT = OUT / "variants"; OUT.mkdir(parents=True, exist_ok=True)            # seconds per keyframe interval, physics rate, trajectory rate


def quat(R):
    x, y, z, w = Rot.from_matrix(R).as_quat(); return f"{w} {x} {y} {z}"


def vec(v):
    return " ".join(f"{x:.6f}" for x in v)


def fft_traj(Q, n_out):
    """band-limited (Fourier) interpolation of keyframes; mirror-extend so the signal is periodic without a jump"""
    Qm = np.concatenate([Q, Q[-2:0:-1]], 0)                       # even extension
    up = resample(Qm, len(Qm) * (n_out - 1) // (len(Q) - 1), axis=0)
    return up[:n_out]


def HANDLE_L(V):
    """door handle in the part frame (x across from the hinge, y front normal, z up): bar 3 cm in front of the panel,
    near the free edge, at mid height"""
    lo, hi = V.min(0), V.max(0)
    return np.array([lo[0] + 0.85 * (hi[0] - lo[0]), hi[1] + 0.03, 0.5 * (lo[2] + hi[2])])


def build_xml(robot, F, name, mdir):
    mdir.mkdir(parents=True, exist_ok=True)
    assets, body_xml = [], {}
    for l, tm in robot.visual.items():
        f = mdir / f"{l}.stl"
        if not f.exists():
            m = tm.copy()
            m.export(f)
        assets.append(f'<mesh name="m_{l}" file="{f}"/>')
    children = {}
    for jd in robot.order:
        children.setdefault(jd["parent"], []).append(jd)
    grip, fr = set(), [robot.hand_link]                            # links that may touch the scene: hand + fingers
    while fr:
        l = fr.pop(); grip.add(l); fr += [c["child"] for c in children.get(l, [])]

    def body(link, jd):
        s = ""
        if jd is not None:
            T = jd["T"]; s += f'<body name="{link}" pos="{vec(T[:3, 3])}" quat="{quat(T[:3, :3])}">'
            if jd["type"] in ("revolute", "continuous"):
                rng = f'range="{jd["lo"]} {jd["hi"]}" limited="true"' if jd["type"] == "revolute" else ""
                s += f'<joint name="{jd["name"]}" type="hinge" axis="{vec(jd["axis"])}" {rng} damping="2" armature="0.1"/>'
            elif jd["type"] == "prismatic":
                s += f'<joint name="{jd["name"]}" type="slide" axis="{vec(jd["axis"])}" range="{jd["lo"]} {jd["hi"]}" limited="true" damping="5" armature="0.1"/>'
            s += '<inertial pos="0 0 0" mass="0.5" diaginertia="0.002 0.002 0.002"/>'
        if link in robot.visual:
            cc = 'contype="2" conaffinity="1"' if link in grip else 'contype="0" conaffinity="0"'   # no self-collision
            s += f'<geom type="mesh" mesh="m_{link}" rgba="0.85 0.85 0.9 1" friction="{FRIC} 0.02 0.001" condim="4" {cc}/>'
        for c in children.get(link, []):
            s += body(c["child"], c)
        if jd is not None:
            s += "</body>"
        return s
    base = np.asarray(F["robot"]["base"], float)
    rob = f'<body name="robot_base" pos="{vec(base[:3, 3])}" quat="{quat(base[:3, :3])}">{body(robot.root, None)}</body>'
    n, d = np.asarray(F["plane"][0], float), float(F["plane"][1]); n /= np.linalg.norm(n)
    objs = ""
    c0 = np.mean([o["poses"][0][:3, 3] for o in F["objects"]], 0) if F["objects"] else base[:3, 3]
    tp = c0 - (c0 @ n + d) * n                                     # table point under the scene
    Rt = np.eye(3); Rt[:, 2] = n; Rt[:, 0] = np.cross([0, 1, 0] if abs(n[1]) < 0.9 else [1, 0, 0], n); Rt[:, 0] /= np.linalg.norm(Rt[:, 0]); Rt[:, 1] = np.cross(n, Rt[:, 0])
    objs += f'<geom name="table" type="box" size="1 1 0.01" pos="{vec(tp - n * 0.01)}" quat="{quat(Rt)}" rgba="0.42 0.42 0.46 1" friction="1 0.01 0.001" contype="1" conaffinity="3"/>'
    ART = os.environ.get("ARTIC") == "1" and any(o["name"] == "part" for o in F["objects"])
    for o in F["objects"]:
        V = np.asarray(o["mesh"][0], float); P0 = np.asarray(o["poses"][0], float)
        if ART and o["name"] == "part":
            # articulated part: one joint (hinge about the panel's local z at the hinge edge, or slide along the front
            # normal = local y), starting at the first keyframe's state; moved only by contact with the gripper
            Pl = np.asarray(o["poses"][-1], float)
            hinge_ = np.linalg.norm(Pl[:3, :3] - P0[:3, :3]) > 1e-3
            hp_ = np.ptp(V, 0) / 2; op_ = V.min(0) + hp_
            ax_l = P0[:3, :3].T @ n                                   # hinges are vertical: the table normal
            jt = f'<joint name="part_j" type="hinge" axis="{vec(ax_l)}" range="-3.2 3.2" damping="2" armature="0.05"/>' if hinge_ else \
                 '<joint name="part_j" type="slide" axis="0 1 0" range="-0.4 0.4" damping="5"/>'
            objs += (f'<body name="part" pos="{vec(P0[:3, 3])}" quat="{quat(P0[:3, :3])}">{jt}'
                     f'<geom type="box" size="{vec(np.maximum(hp_, 0.006))}" pos="{vec(op_)}" rgba="0.3 0.6 1 1" mass="0.3" friction="{FRIC} 0.02 0.001" condim="4" contype="1" conaffinity="3"/>'
                     + (f'<geom name="handle" type="box" size="0.008 0.008 0.04" pos="{vec(HANDLE_L(V))}" rgba="0.9 0.9 0.2 1" mass="0.02" friction="{FRIC} 0.02 0.001" condim="4" contype="1" conaffinity="3"/>'
                        f'<geom type="box" size="0.006 0.015 0.006" pos="{vec(HANDLE_L(V) - np.array([0, 0.015, 0]))}" rgba="0.9 0.9 0.2 1" mass="0.005" contype="0" conaffinity="0"/>'
                        if os.environ.get("HANDLE") == "1" else "") + '</body>')
            continue
        h = np.maximum(np.ptp(V, 0) / 2, 0.006); off = V.min(0) + h
        c = P0[:3, :3] @ off + P0[:3, 3]
        if os.environ.get("EXTRUDE") == "1":                    # depth sees only the top: the object reaches down to the table
            ia = int(np.argmax(np.abs(P0[:3, :3].T @ n)))
            top = c @ n + d + h[ia] * abs(P0[:3, ia] @ n)          # top height above the table
            if top > 2 * h[ia] * abs(P0[:3, ia] @ n):
                h = h.copy(); h[ia] = top / (2 * abs(P0[:3, ia] @ n)); c = c - n * (c @ n + d - top / 2)
        col = "1 0.55 0.1 1" if o["name"] == "target" else ("0.3 0.6 1 1" if o["name"] in ("dest", "part") else "0.8 0.75 0.5 1")
        if ART and o["name"] == "target":                       # the cabinet / microwave body is fixed
            objs += f'<geom name="target_body" type="box" size="{vec(h)}" pos="{vec(c)}" quat="{quat(P0[:3, :3])}" rgba="{col}" contype="1" conaffinity="3"/>'
            continue
        if o["name"] in ("target",) or o.get("type") == "free" and o["name"] != "part":
            # resting on the table: lift by the penetration so it does not explode at t=0
            objs += (f'<body name="{o["name"]}" pos="{vec(c + n * 0.002)}" quat="{quat(P0[:3, :3])}"><freejoint/>'
                     f'<geom type="box" size="{vec(h)}" rgba="{col}" mass="{MASS}" friction="{FRIC} 0.02 0.001" condim="4" contype="1" conaffinity="3"/></body>')
        else:
            objs += f'<geom name="{o["name"]}" type="box" size="{vec(h)}" pos="{vec(c)}" quat="{quat(P0[:3, :3])}" rgba="{col}" {'contype="1" conaffinity="3"' if os.environ.get("STATIC_COLLIDE") == "1" else 'contype="0" conaffinity="0"'}/>'
    g = -9.81 * n
    return f"""<mujoco model="{name}"><compiler angle="radian" meshdir="{mdir}"/>
<option timestep="{1 / SIM_HZ}" gravity="{vec(g)}" integrator="implicitfast" cone="elliptic" impratio="10"/>
<visual><global offwidth="1280" offheight="720"/></visual>
<asset>{''.join(assets)}</asset>
<worldbody><light pos="{vec(tp + n * 2)}" dir="{vec(-n)}" diffuse="0.8 0.8 0.8"/>{objs}{rob}</worldbody>
<actuator>{''.join(f'<position joint="{j["name"]}" kp="3000" kv="150" ctrllimited="false"/>' for j in robot.active)}</actuator>
{'<contact><exclude body1="part" body2="world"/></contact>' if ART else ''}</mujoco>"""


def run(name):
    e = f"kf_p_{name}_pred"; d = ROOT / "results/real_v2" / (e + "_s1.0r24")
    F = pickle.load(open(d / "fit_complete.pkl", "rb")); Rb = pickle.load(open(d / "robot.pkl", "rb"))
    meta = json.load(open(ROOT / "real/v2" / e / "meta.json"))
    robot = robot_for(meta, n_pts_per_m2=1000, device="cpu")
    xml = build_xml(robot, F, name, OUT / "meshes" / Path(robot.urdf).stem)
    (OUT / f"{name}{'__' + VAR if VAR else ''}.xml").write_text(xml)
    m = mujoco.MjModel.from_xml_string(xml); dd = mujoco.MjData(m)
    jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j["name"]) for j in robot.active]
    qa = np.array([m.jnt_qposadr[j] for j in jid]); va = np.array([m.jnt_dofadr[j] for j in jid])
    obs = load_real("v2/" + e)
    Qk, icp_rep = (register_gripper(robot, e, F, Rb["c2w"], obs) if "hand.urdf" not in str(robot.urdf) and os.environ.get("ICP", "1") == "1"
                   else (np.asarray(F["robot"]["q"], float).copy(), []))
    T = len(Qk)
    if "hand.urdf" not in str(robot.urdf):                       # parallel gripper is symmetric under a pi wrist roll:
        w = robot.dof - 3; lo_, hi_ = float(robot.lo[w]), float(robot.hi[w])   # retarget to the closest equivalent roll
        for t in range(1, T):
            c = [Qk[t, w] + k * np.pi for k in (-2, -1, 0, 1, 2) if lo_ <= Qk[t, w] + k * np.pi <= hi_]
            Qk[t, w] = min(c, key=lambda x: abs(x - Qk[t - 1, w]))
    ctype = json.load(open(d / "complete.json")).get("type")
    if ctype in ("press", "touch") and os.environ.get("PRESS_OFF") and "hand.urdf" not in str(robot.urdf):
        # contact subgoal: fingers closed into one blunt tip, contact point PRESS_OFF above the surface (light press)
        kc = int(json.load(open(d / "complete.json")).get("contact_k", 0))
        nrm_ = np.asarray(F["plane"][0], float); nrm_ /= np.linalg.norm(nrm_)
        bt_ = torch.as_tensor(np.asarray(F["robot"]["base"], float), dtype=torch.float32)[None]

        def up_(qk, dz):
            qr = torch.as_tensor(qk[None], dtype=torch.float32)
            with torch.no_grad():
                G = robot.fk(qr, bt_)[robot.hand_link][0].clone()
            G[:3, 3] += torch.as_tensor(nrm_ * dz, dtype=torch.float32)
            q = qr.clone().requires_grad_(True); opt = torch.optim.Adam([q], lr=0.01)
            for _ in range(400):
                Tq = robot.fk(q, bt_)[robot.hand_link][0]
                L = ((Tq[:3, 3] - G[:3, 3]) ** 2).sum() + 0.05 * ((Tq[:3, :3] - G[:3, :3]) ** 2).sum() + 1e-4 * ((q - qr) ** 2).sum()
                opt.zero_grad(); L.backward(); opt.step()
            return q.detach().numpy()[0].astype(float)
        off_ = float(os.environ["PRESS_OFF"])
        if os.environ.get("APPROACH") == "1":                     # approach / leave the contact from straight above
            Qk = np.concatenate([Qk[:1] if os.environ.get("DIRECT") == "1" else Qk[:kc], [up_(Qk[kc], 0.08), up_(Qk[kc], off_), up_(Qk[kc], off_), up_(Qk[kc], 0.08)], Qk[kc + 1:]])
        else:
            Qk = Qk.copy(); Qk[kc] = up_(Qk[kc], off_)
        Qk[:, robot.dof - 2:] = 0.0
        T = len(Qk)
    if ctype == "push" and os.environ.get("PUSH") == "1" and "hand.urdf" not in str(robot.urdf):
        # push primitive: direction = predicted TCP motion after contact (on the table plane; else the approach
        # direction); closed gripper placed behind the object at mid-height, pushes it PUSH_D along that direction
        kc = int(json.load(open(d / "complete.json")).get("contact_k", 0))
        nrm_ = np.asarray(F["plane"][0], float); nrm_ /= np.linalg.norm(nrm_)
        bt_ = torch.as_tensor(np.asarray(F["robot"]["base"], float), dtype=torch.float32)[None]

        def tcp_(q):
            Hn = robot.fk(q, bt_)[robot.hand_link]; return Hn[:, :3, 3] + Hn[:, :3, 2] * robot.tcp_off
        with torch.no_grad():
            TC = tcp_(torch.as_tensor(Qk, dtype=torch.float32)).numpy()
        flat = lambda v: v - (v @ nrm_) * nrm_
        dirv = flat(TC[-1] - TC[kc])
        if np.linalg.norm(dirv) < 0.03:
            dirv = flat(TC[kc] - TC[max(kc - 1, 0)])
        dirv /= np.linalg.norm(dirv) + 1e-9
        tg0 = [o for o in F["objects"] if o["name"] == "target"][0]
        Vt = np.asarray(tg0["mesh"][0], float); P0t = np.asarray(tg0["poses"][0], float); ht = np.ptp(Vt, 0) / 2
        ct = P0t[:3, :3] @ (Vt.min(0) + ht) + P0t[:3, 3]
        tb_ = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "target")
        if tb_ >= 0:                                                   # plan from where the object comes to rest
            ds_ = mujoco.MjData(m); ds_.qpos[qa] = Qk[0]; ds_.ctrl[:] = Qk[0]; mujoco.mj_forward(m, ds_)
            for _ in range(300):
                ds_.ctrl[:] = Qk[0]; mujoco.mj_step(m, ds_)
            ct = ds_.xpos[tb_].copy()
        r_ = float(np.abs(P0t[:3, :3].T @ dirv) @ ht)                  # object half-size along the push direction
        hgt = float(ct @ nrm_ + float(F["plane"][1]))                  # centre height above the table
        mid = ct if os.environ.get("STATIC_COLLIDE") == "1" else ct - nrm_ * (hgt / 2)   # object on a support: its own centre
        mid = mid + nrm_ * float(os.environ.get("PUSH_H", 0.0))       # raise the pushing fingertips above the support

        def ik_p(qref, goal):
            qr = torch.as_tensor(qref[None], dtype=torch.float32)
            with torch.no_grad():
                R0 = robot.fk(qr, bt_)[robot.hand_link][0, :3, :3].clone()
            q = qr.clone().requires_grad_(True); opt = torch.optim.Adam([q], lr=0.01); g = torch.as_tensor(goal, dtype=torch.float32)
            for _ in range(500):
                L = ((tcp_(q)[0] - g) ** 2).sum() + 0.02 * ((robot.fk(q, bt_)[robot.hand_link][0, :3, :3] - R0) ** 2).sum()
                opt.zero_grad(); L.backward(); opt.step()
            return q.detach().numpy()[0].astype(float)
        dpush = float(os.environ.get("PUSH_D", 0.10))
        behind = mid - dirv * (r_ + 0.02)
        w1 = ik_p(Qk[kc], behind + nrm_ * 0.08); w2 = ik_p(w1, behind); w3 = ik_p(w2, behind + dirv * (dpush + 0.02))
        w4 = ik_p(w3, behind + dirv * (dpush + 0.02) + nrm_ * 0.08)
        pre = Qk[:kc]
        if os.environ.get("DIRECT") == "1":                            # start -> straight up -> over the object
            pre = np.stack([Qk[0], ik_p(Qk[0], TC[0] + nrm_ * 0.12)])
        Qk = np.concatenate([pre, [w1, w2, w3, w4]]); Qk[:, robot.dof - 2:] = 0.0; T = len(Qk)
    tg_ = [o for o in F["objects"] if o["name"] == "target"]
    held = np.asarray(tg_[0].get("held", np.zeros(T, bool)), bool) if tg_ and len(tg_[0].get("held", [])) == T else np.zeros(T, bool)
    gripper = "hand.urdf" not in str(robot.urdf)
    if os.environ.get("PLAN") == "1" and gripper and held.any():
        # S4D-style execution of the subgoals: grasp primitive around the reconstructed grasp keyframe (pre-grasp above
        # the object with the gripper open -> descend -> close and dwell -> lift), subgoals while held, then place ->
        # open -> retreat. Waypoints by IK of the hand pose shifted along the table normal.
        nrm_ = np.asarray(F["plane"][0], float); nrm_ /= np.linalg.norm(nrm_)
        base_t = torch.as_tensor(np.asarray(F["robot"]["base"], float), dtype=torch.float32)[None]
        fo = float(robot.hi[robot.dof - 1])

        def above(qref, dz):
            qr = torch.as_tensor(qref[None], dtype=torch.float32)
            with torch.no_grad():
                G = robot.fk(qr, base_t)[robot.hand_link][0].clone()
            G[:3, 3] += torch.as_tensor(nrm_ * dz, dtype=torch.float32)
            q = qr.clone().requires_grad_(True); opt = torch.optim.Adam([q], lr=0.01)
            for _ in range(400):
                Tq = robot.fk(q, base_t)[robot.hand_link][0]
                L = ((Tq[:3, 3] - G[:3, 3]) ** 2).sum() + 0.05 * ((Tq[:3, :3] - G[:3, :3]) ** 2).sum() + 1e-4 * ((q - qr) ** 2).sum()
                opt.zero_grad(); L.backward(); opt.step()
            return q.detach().numpy()[0].astype(float)

        def g(q, f):
            q = q.copy(); q[robot.dof - 2:] = f; return q
        kg = int(np.argmax(held)); kr = kg + int(np.argmax(~held[kg:])) if (~held[kg:]).any() else T
        if os.environ.get("GALIGN") == "1":
            # grasp orientation: rotate the gripper about the table normal (smallest rotation) so the fingers close
            # across the object's narrowest horizontal side
            tg0 = [o for o in F["objects"] if o["name"] == "target"][0]
            Ro = np.asarray(tg0["poses"][0], float)[:3, :3]; ext_ = np.ptp(np.asarray(tg0["mesh"][0], float), 0)
            hor = [i for i in range(3) if i != int(np.argmax(np.abs(Ro.T @ nrm_)))]
            u = Ro[:, min(hor, key=lambda i: ext_[i])]; u = u - (u @ nrm_) * nrm_; u /= np.linalg.norm(u)
            qr = torch.as_tensor(Qk[kg][None], dtype=torch.float32)
            with torch.no_grad():
                G = robot.fk(qr, base_t)[robot.hand_link][0].clone().numpy()
            a_ = G[:3, 1] - (G[:3, 1] @ nrm_) * nrm_; a_ /= np.linalg.norm(a_) + 1e-9
            best_ = None
            for uu in (u, -u):
                ang = np.arctan2(np.cross(a_, uu) @ nrm_, a_ @ uu)
                if best_ is None or abs(ang) < abs(best_):
                    best_ = ang
            Rn = Rot.from_rotvec(nrm_ * best_).as_matrix() @ G[:3, :3]
            tcp_w = G[:3, 3] + G[:3, 2] * robot.tcp_off                 # keep the TCP where it was
            Gt = torch.as_tensor(Rn, dtype=torch.float32); pt = torch.as_tensor(tcp_w, dtype=torch.float32)
            q = qr.clone().requires_grad_(True); opt = torch.optim.Adam([q], lr=0.01)
            for _ in range(600):
                H_ = robot.fk(q, base_t)[robot.hand_link][0]
                L = ((H_[:3, 3] + H_[:3, 2] * robot.tcp_off - pt) ** 2).sum() + 0.1 * ((H_[:3, :3] - Gt) ** 2).sum()
                opt.zero_grad(); L.backward(); opt.step()
            Qk = Qk.copy(); Qk[kg] = q.detach().numpy()[0]
        if os.environ.get("GRASP_AT") == "1":
            # grasp the object where it actually rests: TCP at the settled object centre, gripper orientation kept
            tb_ = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "target")
            if tb_ >= 0:
                ds_ = mujoco.MjData(m); ds_.qpos[qa] = Qk[0]; ds_.ctrl[:] = Qk[0]; mujoco.mj_forward(m, ds_)
                for _ in range(300):
                    ds_.ctrl[:] = Qk[0]; mujoco.mj_step(m, ds_)
                ctr = torch.as_tensor(ds_.xpos[tb_].copy(), dtype=torch.float32)
                qr = torch.as_tensor(Qk[kg][None], dtype=torch.float32)
                with torch.no_grad():
                    R0 = robot.fk(qr, base_t)[robot.hand_link][0, :3, :3].clone()
                if os.environ.get("GRASP_DOWN") == "1":           # top-down grasp: gripper axis along -table normal
                    z_ = R0[:, 2].numpy(); Ra_ = Rot.align_vectors([-nrm_], [z_])[0].as_matrix()
                    R0 = torch.as_tensor(Ra_ @ R0.numpy(), dtype=torch.float32)
                q = qr.clone().requires_grad_(True); opt = torch.optim.Adam([q], lr=0.01)
                for _ in range(600):
                    H_ = robot.fk(q, base_t)[robot.hand_link][0]
                    L = ((H_[:3, 3] + H_[:3, 2] * robot.tcp_off - ctr) ** 2).sum() + 0.05 * ((H_[:3, :3] - R0) ** 2).sum()
                    opt.zero_grad(); L.backward(); opt.step()
                    with torch.no_grad():                          # respect joint limits (the trajectory is clipped later)
                        q[:] = torch.max(torch.min(q, robot.hi.cpu()), robot.lo.cpu())
                Qk = Qk.copy(); Qk[kg] = q.detach().numpy()[0]
                with torch.no_grad():
                    H_ = robot.fk(q, base_t)[robot.hand_link][0]
                    print("grasp-at residual mm", float(((H_[:3, 3] + H_[:3, 2] * robot.tcp_off - ctr).norm()) * 1000),
                          "obj settled h mm", float((ctr.numpy() @ nrm_ + float(F["plane"][1])) * 1000), flush=True)
        if os.environ.get("ROBOT_MIN"):                            # the gripper cannot be in the table (fitted start)
            rm_ = float(os.environ["ROBOT_MIN"])
            for t in range(T):
                if t == kg:
                    continue
                with torch.no_grad():
                    Hq = robot.fk(torch.as_tensor(Qk[t][None], dtype=torch.float32), base_t)[robot.hand_link][0].numpy()
                h_ = float((Hq[:3, 3] + Hq[:3, 2] * robot.tcp_off) @ nrm_ + float(F["plane"][1]))
                if h_ < rm_:
                    Qk = Qk.copy(); Qk[t] = above(Qk[t], rm_ - h_)
        W = [g(Qk[t], fo) for t in ((0,) if os.environ.get("DIRECT") == "1" else range(kg))]
        if os.environ.get("DIRECT") == "1" and os.environ.get("ROBOT_MIN"):
            W.append(g(above(Qk[0], 0.12), fo))                     # lift straight up first   # DIRECT: start -> pre-grasp
        W += [g(above(Qk[kg], 0.10), fo), g(Qk[kg], fo), g(Qk[kg], 0.0), g(Qk[kg], 0.0), g(above(Qk[kg], 0.10), 0.0)]
        W += [g(Qk[t], 0.0) for t in range(kg + 1, min(kr, T))]
        if kr < T:
            W += [g(above(Qk[kr], 0.03), 0.0), g(Qk[kr], 0.0), g(Qk[kr], fo), g(above(Qk[kr], 0.10), fo)]
            W += [g(Qk[t], fo) for t in range(kr + 1, T)]
        W = np.stack(W)
        n_ctrl = int((len(W) - 1) * SEG_S * CTRL_HZ) + 1
        Q = fft_traj(W, n_ctrl)
        x = np.linspace(0, len(W) - 1, n_ctrl)                      # gripper command: piecewise linear (no ringing)
        for c in range(robot.dof - 2, robot.dof):
            Q[:, c] = np.interp(x, np.arange(len(W)), W[:, c])
        T_traj = len(W)
    else:
        n_ctrl = int((T - 1) * SEG_S * CTRL_HZ) + 1
        Q = fft_traj(Qk, n_ctrl)
        # grasp: where the reconstruction holds the target, command the fingers shut (squeeze through the object), so
        # the object is carried by contact friction only (no attachment)
        hold_c = held[np.clip(np.round(np.arange(n_ctrl) / (n_ctrl - 1) * (T - 1)).astype(int), 0, T - 1)]
        if gripper:
            Q[hold_c, robot.dof - 2:] = 0.0
        T_traj = T
    pj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "part_j")
    if pj >= 0 and gripper:
        # articulated: from the contact keyframe the gripper holds the panel edge and its TCP follows the handle along
        # the joint's path (door arc / drawer line) from the contact state to the goal state, IK at 4 waypoints per
        # keyframe interval (continuity with the previous waypoint)
        kc = int(json.load(open(d / "complete.json")).get("contact_k", 0))
        prt = [o for o in F["objects"] if o["name"] == "part"][0]; Pp = [np.asarray(P, float) for P in prt["poses"]]
        sv_ = np.asarray(prt["joint"], float); hng = m.jnt_type[pj] == mujoco.mjtJoint.mjJNT_HINGE
        bt = torch.as_tensor(np.asarray(F["robot"]["base"], float), dtype=torch.float32)[None]

        def tcp_(q):
            Hn = robot.fk(q, bt)[robot.hand_link]; return Hn[:, :3, 3] + Hn[:, :3, 2] * robot.tcp_off

        with torch.no_grad():
            tc_k = tcp_(torch.as_tensor(Qk[kc][None], dtype=torch.float32))[0].numpy()
        lh = (np.linalg.inv(Pp[kc]) @ np.append(tc_k, 1))[:3]          # handle point in the part frame
        if os.environ.get("HANDLE") == "1":                            # grasp the modelled handle bar
            lh = HANDLE_L(np.asarray(prt["mesh"][0], float))
            P_k = Pp[kc]; gk = torch.as_tensor((P_k @ np.append(lh, 1))[:3], dtype=torch.float32)
            q = torch.tensor(Qk[kc][None], dtype=torch.float32, requires_grad=True); opt = torch.optim.Adam([q], lr=0.01)
            for _ in range(600):                                       # contact keyframe: TCP on the handle
                L = ((tcp_(q)[0] - gk) ** 2).sum()
                opt.zero_grad(); L.backward(); opt.step()
                with torch.no_grad():
                    q[:] = torch.max(torch.min(q, robot.hi.cpu()), robot.lo.cpu())
            Qk = Qk.copy(); Qk[kc] = q.detach().numpy()[0]

        def pose_at(sv):
            P = Pp[0].copy(); ds = sv - sv_[0]
            if hng:
                nn_ = np.asarray(F["plane"][0], float); nn_ /= np.linalg.norm(nn_)
                ax_ = P[:3, :3] @ (P[:3, :3].T @ nn_)                     # = table normal (same as the MJCF joint axis)
                sgn_ = np.sign(P[:3, 2] @ nn_) or 1.0
                P[:3, :3] = Rot.from_rotvec(ax_ * sgn_ * ds * np.pi / 2).as_matrix() @ P[:3, :3]
            else:
                P[:3, 3] = P[:3, 3] + P[:3, 1] * 0.25 * ds
            return P
        W = [Qk[t].copy() for t in range(kc + 1)]; qprev = Qk[kc].copy(); fo = 0.0
        ss = np.linspace(sv_[kc], sv_[-1], 4 * max(T - 1 - kc, 1) + 1)[1:]
        for sv in ss:
            g = torch.as_tensor((pose_at(sv) @ np.append(lh, 1))[:3], dtype=torch.float32)
            q = torch.tensor(qprev[None], dtype=torch.float32, requires_grad=True); opt = torch.optim.Adam([q], lr=0.01)
            for _ in range(300):
                L = ((tcp_(q)[0] - g) ** 2).sum() + 1e-3 * ((q - torch.as_tensor(qprev[None], dtype=torch.float32)) ** 2).sum()
                opt.zero_grad(); L.backward(); opt.step()
            qprev = q.detach().numpy()[0].astype(float); W.append(qprev.copy())
        W = np.stack(W)
        for i in range(kc + 1, len(W)):
            W[i, robot.dof - 2:] = fo                                   # fingers shut on the panel edge
        W[kc, robot.dof - 2:] = float(robot.hi[robot.dof - 1])
        W = np.concatenate([W[:kc + 1], W[kc:kc + 1], W[kc + 1:]])       # dwell: close on the edge before pulling
        W[kc + 1, robot.dof - 2:] = fo
        n_ctrl = int((len(W) - 1) * SEG_S * CTRL_HZ / 2) + 1
        Q = fft_traj(W, n_ctrl)
        x = np.linspace(0, len(W) - 1, n_ctrl)
        for c in range(robot.dof - 2, robot.dof):
            Q[:, c] = np.interp(x, np.arange(len(W)), W[:, c])
    Q = np.clip(Q, [m.jnt_range[j][0] if m.jnt_limited[j] else -1e9 for j in jid], [m.jnt_range[j][1] if m.jnt_limited[j] else 1e9 for j in jid])
    Qd = np.gradient(Q, 1 / CTRL_HZ, axis=0); Qdd = np.gradient(Qd, 1 / CTRL_HZ, axis=0)
    dd.qpos[qa] = Q[0]; mujoco.mj_forward(m, dd)
    for _ in range(200):                                         # settle objects with the arm held
        dd.qpos[qa] = Q[0]; dd.qvel[va] = 0; dd.ctrl[:] = Q[0]; mujoco.mj_step(m, dd)
    settled = dd.xpos.copy()                                       # object positions after settling, before the motion
    # camera = view 0 of the generated video
    K = obs.K[0]; c2w = Rb["c2w"][0]; H, W = obs.rgb.shape[2:4]
    cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    ren = mujoco.Renderer(m, H, W)
    Rc = c2w[:3, :3] @ np.diag([1, -1, -1])
    fovy = np.degrees(2 * np.arctan(H / (2 * K[1, 1])))
    m.vis.global_.fovy = fovy

    def render():
        # free camera from a pose: lookat along -z of the MuJoCo camera frame
        fwd = -Rc[:, 2]; cam.lookat[:] = c2w[:3, 3] + fwd * 1.0; cam.distance = 1.0
        cam.azimuth, cam.elevation = 0, 0
        ren.update_scene(dd, camera=cam)
        return ren.render()
    # use a fixed MJCF camera instead (exact pose)
    frames, taus, errs = [], [], []
    steps = SIM_HZ // CTRL_HZ
    tid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "part" if pj >= 0 else "target")
    Kp, Kd = 400.0, 40.0
    rob_bodies = set(range(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "robot_base"), m.nbody))
    nrm = -m.opt.gravity / np.linalg.norm(m.opt.gravity)
    contact_steps, h0, lift = 0, (dd.xpos[tid] @ nrm if tid >= 0 else 0.0), 0.0
    mi = mujoco.MjModel.from_xml_string(xml); mi.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    ref = mujoco.MjData(mi)                                      # inverse dynamics without contacts: inertia + gravity
    for i in range(n_ctrl):
        # inverse dynamics of the desired robot motion in the current scene
        ref.qpos[:] = dd.qpos; ref.qvel[:] = dd.qvel; ref.qacc[:] = 0
        ref.qpos[qa] = Q[i]; ref.qvel[va] = Qd[i]; ref.qacc[va] = Qdd[i]
        mujoco.mj_inverse(mi, ref)
        tff = ref.qfrc_inverse[va].copy(); taus.append(np.abs(tff).max())
        for _ in range(steps):
            dd.ctrl[:] = Q[i]                                     # implicit PD (position actuators) + ID feedforward
            dd.qfrc_applied[:] = 0; dd.qfrc_applied[va] = tff
            mujoco.mj_step(m, dd)
        if tid >= 0:                                              # real contact between the robot and the target
            for c_ in dd.contact[:dd.ncon]:
                b1, b2 = m.geom_bodyid[c_.geom1], m.geom_bodyid[c_.geom2]
                if (b1 == tid and b2 in rob_bodies) or (b2 == tid and b1 in rob_bodies):
                    contact_steps += 1; break
            lift = max(lift, float(dd.xpos[tid] @ nrm - h0))
        errs.append(np.abs(Q[i] - dd.qpos[qa]).max())
        if os.environ.get("MJDBG") and i % 10 == 0:
            hb_ = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, robot.hand_link)
            tcp_s = dd.xpos[hb_] + dd.xmat[hb_].reshape(3, 3)[:, 2] * robot.tcp_off
            print(i, "err", np.round(errs[-1], 3), "target", np.round(dd.xpos[tid], 3) if tid >= 0 else None, "tcp", np.round(tcp_s, 3),
                  "tcp-target mm", round(float(np.linalg.norm(tcp_s - dd.xpos[tid])) * 1000) if tid >= 0 else None, "ncon", dd.ncon, flush=True)
        frames.append(i)
        if i % 2 == 0 or i == n_ctrl - 1:
            frames[-1] = (i, dd.qpos.copy())
        else:
            frames[-1] = None
    # render pass from the exact view-0 camera (MJCF camera added by recompiling)
    xml2 = xml.replace("<worldbody>", f'<worldbody><camera name="v0" pos="{vec(c2w[:3, 3])}" quat="{quat(Rc)}" fovy="{fovy}"/>', 1)
    m2 = mujoco.MjModel.from_xml_string(xml2); d2 = mujoco.MjData(m2); ren2 = mujoco.Renderer(m2, H, W)
    vid = []
    pred = obs.rgb[:, 0]                                         # T x H x W x 3 keyframes, view 0
    for fr in frames:
        if fr is None:
            continue
        i, qp = fr; d2.qpos[:] = qp; mujoco.mj_forward(m2, d2)
        ren2.update_scene(d2, camera="v0"); sim = ren2.render()
        Tp = len(pred); k = min(int(round(i / (n_ctrl - 1) * (Tp - 1))), Tp - 1)
        top = (pred[k] * 255).astype(np.uint8) if pred.dtype != np.uint8 else pred[k]
        blend = (0.5 * top[..., :3] + 0.5 * sim).astype(np.uint8)
        row = np.concatenate([top[..., :3], blend, sim], 1).copy()
        cv2.putText(row, f"t={i / CTRL_HZ:.1f}s  keyframe~{k}", (8, 22), 0, 0.6, (255, 255, 255), 2)
        vid.append(row)
    iio.imwrite(OUT / f"{name}{'__' + VAR if VAR else ''}.mp4", np.stack(vid), fps=15, codec="libx264", macro_block_size=8)
    if pj >= 0:
        prt = [o for o in F["objects"] if o["name"] == "part"][0]; sv_ = np.asarray(prt["joint"], float)
        hinge_ = m.jnt_type[pj] == mujoco.mjtJoint.mjJNT_HINGE
        goal_j = (sv_[-1] - sv_[0]) * (np.pi / 2 if hinge_ else 0.25)
        end_j = float(dd.qpos[m.jnt_qposadr[pj]])
        art = dict(part_joint_goal=float(goal_j), part_joint_end=end_j,
                   part_progress=float(end_j / goal_j) if abs(goal_j) > 1e-6 else 0.0)
    ok_ = [r for r in icp_rep if r and r["accepted"]]
    rep = dict(plan=os.environ.get("PLAN", "0"), variant=VAR or "default", seg_s=SEG_S, friction=FRIC, mass=MASS, icp=os.environ.get("ICP", "1"), icp_keyframes_registered=f"{len(ok_)}/{T}",
               icp_residual_mm=(f"{np.median([r['before_mm'] for r in ok_]):.1f} -> {np.median([r['after_mm'] for r in ok_]):.1f}" if ok_ else None),
               name=name, robot=Path(robot.urdf).name, seconds=(n_ctrl - 1) / CTRL_HZ, max_tau=float(np.max(taus)),
               max_track_err_rad=float(np.max(errs)), mean_track_err_rad=float(np.mean(errs)))
    if tid >= 0:
        tgt = [o for o in F["objects"] if o["name"] == "target"][0]
        V = np.asarray(tgt["mesh"][0], float); h = np.ptp(V, 0) / 2; off = V.min(0) + h
        Pend = np.asarray(tgt["poses"][-1], float); want = Pend[:3, :3] @ off + Pend[:3, 3]
        P0 = np.asarray(tgt["poses"][0], float); start = P0[:3, :3] @ off + P0[:3, 3]
        got = dd.xpos[tid]
        ds = [o for o in F["objects"] if o["name"] == "dest"]
        if ds:                                                    # placed at the destination: box-to-box gap on the table plane
            Vd = np.asarray(ds[0]["mesh"][0], float); hd = np.ptp(Vd, 0) / 2; Pd = np.asarray(ds[0]["poses"][0], float)
            cd = Pd[:3, :3] @ (Vd.min(0) + hd) + Pd[:3, 3]
            nn = np.asarray(F["plane"][0], float); nn /= np.linalg.norm(nn)
            dv = got - cd; dh = dv - (dv @ nn) * nn
            rt = np.linalg.norm(h[:2]) * 0.7; rd = np.linalg.norm(hd[:2]) * 0.7   # in-plane radii of the boxes
            rep.update(dest_gap_mm=float(max(0.0, np.linalg.norm(dh) - rt - rd) * 1000), released=bool(dd.xpos[tid] @ nn < (lift * 0.5 + (start @ nn))) if lift > 0 else True)
        rep.update(contact_steps=int(contact_steps), lift_mm=lift * 1000, end_lift_mm=float((dd.xpos[tid] @ nrm - h0) * 1000), target_end_err_mm=float(np.linalg.norm(got - want) * 1000),
                   target_recon_move_mm=float(np.linalg.norm(want - start) * 1000),
                   target_sim_move_mm=float(np.linalg.norm(got - settled[tid]) * 1000),     # moved by the robot
                   settle_mm=float(np.linalg.norm(settled[tid] - start) * 1000))            # settling before the motion
    if pj >= 0:
        rep.update(art)
    json.dump(rep, open(OUT / f"{name}{'__' + VAR if VAR else ''}.json", "w"), indent=1)
    print(json.dumps(rep), flush=True)


if __name__ == "__main__":
    for n in sys.argv[1:]:
        try:
            run(n)
        except Exception as ex:
            import traceback; traceback.print_exc()
            print(n, "FAILED", repr(ex)[:300], flush=True)
