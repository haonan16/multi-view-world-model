"""MANO hand -> MuJoCo (roboprog env: torch + mujoco 3.5).   python mj_mano.py <name>   (after mj_mano_prep.py)

S4D-style learning-free inverse dynamics for the human hand:
 1. registration: per keyframe, MANO (global rotation, wrist translation, 12 finger PCA coefficients, one shared
    shape) registered to the reconstructed hand points by ICP (closest-point chamfer, trimmed), multi-start over
    24 rotations; keyframes without hand points take the crude-hand wrist path with the mean MANO-from-crude offset.
    Task completion: the completion's wrist correction (completed crude frame x fitted crude frame^-1) is applied
    to the MANO wrist; fingers flex while the object is held.
 2. retarget: MJCF hand built from the fitted MANO skeleton (16 bodies, 3 hinges per joint, capsules), wrist = 3
    slides + 3 hinges; keyframe joint trajectory -> FFT band-limited resampling (mirror-extended) to 30 Hz.
 3. inverse dynamics: mj_inverse along the trajectory (generalised forces); then executed with position actuators
    under physics (gravity along -table normal, object free, static objects fixed); report object end error.
Writes results/mujoco/<name>/{mano_fit.npz, hand.xml, sim.json, <name>.mp4}"""
import json, os, sys
os.environ.setdefault("MUJOCO_GL", "egl")
from pathlib import Path
import numpy as np, torch, mujoco, imageio.v3 as iio
from scipy.spatial.transform import Rotation as Rot

ROOT = Path(os.path.dirname(os.path.abspath(__file__)))
MANO = Path("/n/lab_storage/ydu_lab/Lab/akiruga/mano_assets/MANO_RIGHT.npz")
n = sys.argv[1]; D = ROOT / "results/mujoco" / n
z = np.load(D / "prep.npz", allow_pickle=False)
T = len(z["cnt"])
m = np.load(MANO)
vt = torch.tensor(m["v_template"], dtype=torch.float32); sd = torch.tensor(m["shapedirs"], dtype=torch.float32)
pd_ = torch.tensor(m["posedirs"], dtype=torch.float32); Jr = torch.tensor(m["J_regressor"], dtype=torch.float32)
Wt = torch.tensor(m["weights"], dtype=torch.float32); par = m["kintree_table"][0].astype(int); par[0] = -1
comps = torch.tensor(m["hands_components"][:12], dtype=torch.float32); hmean = torch.tensor(m["hands_mean"], dtype=torch.float32)
faces = m["f"].astype(int)
TIPS = {3: 317, 6: 445, 9: 673, 12: 556, 15: 745}            # index, middle, pinky, ring, thumb tips (MANO vertex ids)


def rodr(a):                                                   # [...,3] axis-angle -> [...,3,3]
    th = a.norm(dim=-1, keepdim=True).clamp_min(1e-8); k = a / th
    K = torch.zeros(a.shape[:-1] + (3, 3)); K[..., 0, 1], K[..., 0, 2], K[..., 1, 0] = -k[..., 2], k[..., 1], k[..., 2]
    K[..., 1, 2], K[..., 2, 0], K[..., 2, 1] = -k[..., 0], -k[..., 1], k[..., 0]
    th = th[..., None]
    return torch.eye(3) + torch.sin(th) * K + (1 - torch.cos(th)) * K @ K


def mano(go, tr, pca, betas, extra=None):
    """go [B,3] axis-angle, tr [B,3], pca [B,12], betas [10] -> verts [B,778,3], joints [B,16,3] (world)"""
    B = len(go)
    vs = vt + sd @ betas                                       # [778,3]
    J = Jr @ vs                                                # [16,3]
    hp = hmean + pca @ comps                                   # [B,45]
    if extra is not None:
        hp = hp + extra
    Rl = rodr(torch.cat([torch.zeros(B, 3), hp], 1).view(B, 16, 3))      # local rotations (root = identity here)
    vp = vs + ((Rl[:, 1:] - torch.eye(3)).reshape(B, -1) @ pd_.reshape(-1, 135).T).view(B, 778, 3)
    G = [None] * 16
    for i in range(16):
        A = torch.eye(4).repeat(B, 1, 1); A[:, :3, :3] = Rl[:, i]
        A[:, :3, 3] = J[i] - (J[par[i]] if i else 0)
        G[i] = A if i == 0 else G[par[i]] @ A
    G = torch.stack(G, 1)                                      # [B,16,4,4]
    Jw = G[:, :, :3, 3]
    Gs = G.clone(); Gs[:, :, :3, 3] = Gs[:, :, :3, 3] - (G[:, :, :3, :3] @ J[None, :, :, None])[..., 0]
    Tv = torch.einsum("vj,bjxy->bvxy", Wt, Gs)
    v = (Tv[:, :, :3, :3] @ vp[..., None])[..., 0] + Tv[:, :, :3, 3]
    Rg = rodr(go)
    v = (v - J[0]) @ Rg.transpose(1, 2) + tr[:, None]; Jw = (Jw - J[0]) @ Rg.transpose(1, 2) + tr[:, None]
    return v, Jw, J, hp


# ---------------------------------------------------------------- 1. registration (ICP)
pts = torch.tensor(z["pts"], dtype=torch.float32); cnt = z["cnt"]
HF, HC = z["hand_fit"], z["hand_comp"]
obs_t = [t for t in range(T) if cnt[t] >= 100]
rots = Rot.from_euler("xyz", [[a, b, c] for a in (0, 90, 180, 270) for b in (0, 90, 180, 270) for c in (0, 90)], degrees=True)
rots = Rot.from_matrix(np.unique(np.round(rots.as_matrix(), 3), axis=0))                     # the 24 cube rotations
betas = torch.zeros(10, requires_grad=False)


def icp_loss(v, P, k):
    d = torch.cdist(P[:k][None].expand(len(v), -1, -1), v)                 # obs -> model (closest point)
    a = d.min(2).values; a = torch.clamp(a, max=0.03)                      # trimmed
    b = d.min(1).values; b = torch.clamp(b, max=0.03)                      # model -> obs (visible side only: small weight)
    return (a ** 2).mean(1) + 0.1 * (b ** 2).mean(1)


CACHE = D / "icp_cache.pt"
if CACHE.exists():
    GO, TR, PC, betas, res, obs_t = torch.load(CACHE)
    oi = torch.tensor(obs_t)
    with torch.no_grad():
        v, _, J0, _ = mano(GO[oi], TR[oi], PC[oi], betas)
else:
    GO = torch.zeros(T, 3); TR = torch.zeros(T, 3); PC = torch.zeros(T, 12)
    for t in obs_t:                                                            # multi-start per keyframe
        k = int(cnt[t]); P = pts[t]; med = P[:k].median(0).values
        R0 = rots * Rot.from_matrix(HF[t][:3, :3])
        go = torch.tensor(R0.as_rotvec(), dtype=torch.float32, requires_grad=True)
        tr = med.repeat(len(go), 1).clone().requires_grad_(True); pc = torch.zeros(len(go), 12, requires_grad=True)
        opt = torch.optim.Adam([go, tr, pc], lr=0.02)
        for it in range(150):
            v, _, _, _ = mano(go, tr, pc, betas)
            L = icp_loss(v[:, ::3], P, k) + 1e-4 * (pc ** 2).sum(1)
            opt.zero_grad(); L.sum().backward(); opt.step()
        i = int(L.argmin()); GO[t], TR[t], PC[t] = go[i].detach(), tr[i].detach(), pc[i].detach()
    # joint refinement: all observed keyframes, shared shape, temporal smoothness
    go = GO.clone().requires_grad_(True); tr = TR.clone().requires_grad_(True); pc = PC.clone().requires_grad_(True)
    bt = torch.zeros(10, requires_grad=True)
    opt = torch.optim.Adam([go, tr, pc, bt], lr=0.005)
    oi = torch.tensor(obs_t)
    for it in range(300):
        v, _, _, _ = mano(go[oi], tr[oi], pc[oi], bt)
        L = sum(icp_loss(v[j:j + 1, ::2], pts[t], int(cnt[t])).sum() for j, t in enumerate(obs_t))
        L = L + 1e-4 * (pc[oi] ** 2).sum() + 1e-3 * (bt ** 2).sum()
        if len(obs_t) > 1:
            L = L + 1e-3 * ((pc[oi][1:] - pc[oi][:-1]) ** 2).sum()
        opt.zero_grad(); L.backward(); opt.step()
    GO, TR, PC, betas = go.detach(), tr.detach(), pc.detach(), bt.detach()
    with torch.no_grad():
        v, _, J0, _ = mano(GO[oi], TR[oi], PC[oi], betas)
        res = [float(torch.cdist(pts[t][:int(cnt[t])], v[j]).min(1).values.median() * 1000) for j, t in enumerate(obs_t)]
    torch.save((GO, TR, PC, betas, res, obs_t), CACHE)
print(n, "ICP median point-to-MANO residual (mm) per observed keyframe:", np.round(res, 1).tolist(), flush=True)


def Tm(R, t):
    A = np.eye(4); A[:3, :3] = R; A[:3, 3] = t; return A


Jroot = J0[0].numpy()
Wfit = [Tm(Rot.from_rotvec(GO[t].numpy()).as_matrix(), TR[t].numpy()) for t in range(T)]
# keyframes without hand points: crude wrist frame x mean (crude -> MANO) offset
offs = [np.linalg.inv(HF[t]) @ Wfit[t] for t in obs_t]
Ro = Rot.from_matrix(np.stack([o[:3, :3] for o in offs])).mean().as_matrix(); to = np.mean([o[:3, 3] for o in offs], 0)
for t in range(T):
    if t not in obs_t:
        Wfit[t] = HF[t] @ Tm(Ro, to)
        PC[t] = PC[oi].mean(0)
# task completion: the completion's wrist correction, applied to the MANO wrist
Wc = [HC[t] @ np.linalg.inv(HF[t]) @ Wfit[t] for t in range(T)]
# ---- variants (env): VARIANT name, SEC per keyframe interval, FRIC, OMASS (kg), FLEX_SCALE, EARLY (s the hand closes
# before the grasp keyframe), PRESS_OFF (m: press / touch / push contact stopped short along the table normal)
SOFT = 'solref="0.02 1" solimp="0.8 0.95 0.003"' if os.environ.get("SOFT") == "1" else ""   # soft hand contacts
TF, CD = ("0.05 0.005", 6) if os.environ.get("CONDIM6") == "1" else ("0.01 0.001", 4)   # torsional / rolling friction
VARIANT = os.environ.get("VARIANT", ""); FRIC = float(os.environ.get("FRIC", 1.5)); OMASS = float(os.environ.get("OMASS", 0.08))
FLEX_SCALE = float(os.environ.get("FLEX_SCALE", 1.0)); EARLY = float(os.environ.get("EARLY", 0.0)); PRESS_OFF = float(os.environ.get("PRESS_OFF", 0.0))
if PRESS_OFF and str(z["type"]) in ("press", "touch", "push"):
    _up = z["plane_n"] / np.linalg.norm(z["plane_n"]); _d = HC[:, :3, 3] - HF[:, :3, 3]
    for t in range(T):
        if np.linalg.norm(_d[t]) > 1e-6 or True:
            Wc[t][:3, 3] = Wc[t][:3, 3] + PRESS_OFF * _up
held = z["obj_held"].any(0) if len(z["obj_held"]) else np.zeros(T, bool)
ttype = str(z["type"])
FLEX = np.zeros(45)
for j in range(15):                                            # finger flexion about local z (non-thumb), thumb about y
    FLEX[3 * j + (1 if j >= 12 else 2)] = 0.45 if j < 12 else 0.25
grip = np.array([1.0 if held[t] else 0.0 for t in range(T)])
if ttype == "carry":                                           # close the hand at the grasp keyframe too
    gk = np.where(held)[0]
    if len(gk):
        grip[gk[0]] = 1.0
with torch.no_grad():
    hp = (hmean + PC @ comps).numpy()                       # flexion added after resampling (timed grip curve)
np.savez(D / "mano_fit.npz", W=np.stack(Wc), W_fit=np.stack(Wfit), pose45=hp, betas=betas.numpy(), residual_mm=np.array(res))

# ---------------------------------------------------------------- 2. MJCF hand from the fitted skeleton
Jr_ = (J0 - J0[0]).numpy()                                     # rest joints relative to the wrist
with torch.no_grad():
    vs = (vt + sd @ betas).numpy() - J0[0].numpy()
child = {i: [j for j in range(16) if par[j] == i] for i in range(16)}
up = z["plane_n"] / np.linalg.norm(z["plane_n"])


def fq(R):
    return " ".join(f"{x:.6f}" for x in Rot.from_matrix(R).as_quat(scalar_first=True))


def body(i, indent):
    s = ""
    pos = Jr_[i] - (Jr_[par[i]] if i else 0)
    s += f'{indent}<body name="j{i}" pos="{pos[0]:.5f} {pos[1]:.5f} {pos[2]:.5f}" gravcomp="1">\n'
    if i:
        for a, ax in zip("xyz", ("1 0 0", "0 1 0", "0 0 1")):
            s += f'{indent} <joint name="j{i}{a}" type="hinge" axis="{ax}" range="-3.1 3.1" damping="0.05" armature="0.001"/>\n'
    if HANDMESH and i in HPARTS:                                # MANO surface piece of this bone (convex hull in MuJoCo)
        s += f'{indent} <geom type="mesh" mesh="hp{i}" rgba="0.95 0.75 0.65 1" friction="{FRIC} {TF}" mass="{0.05 if i == 0 else 0.01}" contype="2" conaffinity="1" {SOFT} condim="{CD}"/>\n'
        for c in child[i]:
            s += body(c, indent + " ")
        return s + f"{indent}</body>\n"
    ends = [Jr_[c] - Jr_[i] for c in child[i]] if i else []
    if i in TIPS:
        ends = [vs[TIPS[i]] - Jr_[i]]
    r = 0.0085 if i < 13 else 0.0095
    for e in ends:
        s += f'{indent} <geom type="capsule" fromto="0 0 0 {e[0]:.5f} {e[1]:.5f} {e[2]:.5f}" size="{r}" rgba="0.95 0.75 0.65 1" friction="{FRIC} {TF}" mass="0.01" contype="2" conaffinity="1" {SOFT} condim="{CD}"/>\n'
    if i == 0:                                                  # palm: capsules wrist -> finger bases + across bases
        bases = [1, 4, 10, 7]
        for b in bases + [13]:
            e = Jr_[b]
            s += f'{indent} <geom type="capsule" fromto="0 0 0 {e[0]:.5f} {e[1]:.5f} {e[2]:.5f}" size="0.013" rgba="0.95 0.75 0.65 1" friction="{FRIC} {TF}" mass="0.05" contype="2" conaffinity="1" {SOFT} condim="{CD}"/>\n'
        for a_, b_ in zip(bases[:-1], bases[1:]):
            e1, e2 = Jr_[a_], Jr_[b_]
            s += f'{indent} <geom type="capsule" fromto="{e1[0]:.5f} {e1[1]:.5f} {e1[2]:.5f} {e2[0]:.5f} {e2[1]:.5f} {e2[2]:.5f}" size="0.012" rgba="0.95 0.75 0.65 1" mass="0.02" contype="2" conaffinity="1" {SOFT}/>\n'
    for c in child[i]:
        s += body(c, indent + " ")
    return s + f"{indent}</body>\n"


objs = json.loads(str(z["obj"])); OP = z["obj_poses"]
pn, pdist = up, float(z["plane_d"])
ctr = np.mean([OP[k][0][:3, 3] for k in range(len(objs))], 0) if objs else Wfit[0][:3, 3]
tc = ctr - (ctr @ pn + pdist) * pn                              # table centre on the plane
Rt = np.eye(3); Rt[:, 2] = pn; Rt[:, 0] = np.cross([0, 1, 0], pn) if abs(pn[1]) < 0.9 else np.cross([1, 0, 0], pn)
Rt[:, 0] /= np.linalg.norm(Rt[:, 0]); Rt[:, 1] = np.cross(Rt[:, 2], Rt[:, 0])
H, W = int(z["H"]), int(z["W"]); K0, C0 = z["K0"], z["c2w0"]
fovy = np.degrees(2 * np.arctan(H / 2 / K0[1, 1]))
Rc = C0[:3, :3] @ np.diag([1, -1, -1])
HANDMESH = os.environ.get("HANDMESH") == "1"
HPARTS = {}
if HANDMESH:                                                   # rest-pose MANO vertices split by dominant skinning bone
    lab_ = Wt.argmax(1).numpy()
    for i_ in range(16):
        P_ = vs[lab_ == i_] - Jr_[i_]
        sh_ = float(os.environ.get("MESH_SHRINK", 1.0)); P_ = P_.mean(0) + sh_ * (P_ - P_.mean(0))   # no overlap at joints
        if len(P_) >= 8:
            HPARTS[i_] = " ".join(f"{x:.5f}" for x in P_.reshape(-1))
_oc = np.mean([OP[k][0][:3, 3] for k in range(len(objs))], 0) if objs else Wc[0][:3, 3]   # overview camera on the objects
_hz = C0[:3, 3] - _oc; _hz -= (_hz @ up) * up; _hz /= np.linalg.norm(_hz) + 1e-9
OVp = _oc + up * 0.8 + _hz * 0.4; _f = (_oc - OVp) / np.linalg.norm(_oc - OVp); _zc = -_f
_xc = np.cross(up, _zc); _xc /= np.linalg.norm(_xc) + 1e-9; _yc = np.cross(_zc, _xc); OVR = np.stack([_xc, _yc, _zc], 1)
xml = f"""<mujoco model="mano_{n}">
 <option timestep="{os.environ.get('DT', '0.002')}" integrator="implicitfast" gravity="{-9.81 * pn[0]:.4f} {-9.81 * pn[1]:.4f} {-9.81 * pn[2]:.4f}" cone="elliptic" impratio="10"/>
 <visual><global offwidth="{W}" offheight="{H}"/><quality shadowsize="2048"/></visual>
 <asset>{"".join(f'<mesh name="hp{i_}" vertex="{v_}"/>' for i_, v_ in HPARTS.items())}</asset>
 <worldbody>
  <light pos="{C0[0, 3]:.3f} {C0[1, 3]:.3f} {C0[2, 3]:.3f}" dir="{-pn[0]:.3f} {-pn[1]:.3f} {-pn[2]:.3f}" directional="true"/>
  <camera name="view0" pos="{C0[0, 3]:.5f} {C0[1, 3]:.5f} {C0[2, 3]:.5f}" quat="{fq(Rc)}" fovy="{fovy:.3f}"/>
  <camera name="overview" pos="{OVp[0]:.5f} {OVp[1]:.5f} {OVp[2]:.5f}" quat="{fq(OVR)}" fovy="60"/>
  <geom name="table" type="box" size="0.8 0.8 0.01" pos="{tc[0] - 0.01 * pn[0]:.5f} {tc[1] - 0.01 * pn[1]:.5f} {tc[2] - 0.01 * pn[2]:.5f}" quat="{fq(Rt)}" rgba="0.45 0.45 0.5 1" friction="1.0 0.01 0.001" contype="1" conaffinity="3"/>
"""
ARTP = None
if os.environ.get("ARTIC") == "1" and str(z["type"]) in ("slide", "hinge"):
    import pickle as _pk                                     # drawer / door part from the 3D result (one joint)
    _F = _pk.load(open(ROOT / "results/real_v2" / f"kf_p_{n}_pred_s1.0r24" / "fit_complete.pkl", "rb"))
    _p = next((o for o in _F["objects"] if o["name"] == "part"), None)
    if _p is not None:
        ARTP = dict(V=np.asarray(_p["mesh"][0], float), P=[np.asarray(P_, float) for P_ in _p["poses"]], sv=np.asarray(_p["joint"], float))
for k, o in enumerate(objs):
    P0 = OP[k][0].copy(); e = np.array(o["ext"]) / 2
    if os.environ.get("STABLE") == "1" and o["free"]:         # rest on the largest face: smallest extent vertical
        ia = int(np.argmin(e)); R_ = P0[:3, :3]
        ax = R_[:, ia] * (np.sign(R_[:, ia] @ pn) or 1.0)
        Ra = Rot.align_vectors([pn], [ax])[0].as_matrix(); P0[:3, :3] = Ra @ R_
        OP[k] = np.array([np.concatenate([np.concatenate([Ra @ T_[:3, :3], T_[:3, 3:]], 1), T_[3:]]) for T_ in OP[k]])   # keep the planned path
    if ARTP is not None and o["free"]:                       # the cabinet body is fixed; only its drawer / door moves
        xml += f'  <geom name="target_body" type="box" pos="{P0[0, 3]:.5f} {P0[1, 3]:.5f} {P0[2, 3]:.5f}" quat="{fq(P0[:3, :3])}" size="{e[0]:.4f} {e[1]:.4f} {e[2]:.4f}" rgba="0.85 0.8 0.6 1" contype="1" conaffinity="3"/>\n'
        continue
    low = min(((P0[:3, :3] * e) @ np.array(s)) @ pn for s in np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).T.reshape(-1, 3))
    h = P0[:3, 3] @ pn + pdist + low                            # lowest corner above the table -> rest on it
    P0[:3, 3] -= (h - 0.0005) * pn
    col = "0.95 0.55 0.15 1" if o["free"] else "0.85 0.8 0.6 1"
    if o["free"] and os.environ.get("CLOTH_FLEX") == "1":    # deformable cloth: 2-D flex grid of the reconstructed size
        ia_ = int(np.argmin(e)); ax_ = P0[:3, ia_] * (np.sign(P0[:3, ia_] @ pn) or 1.0)
        Ra_ = Rot.align_vectors([pn], [ax_])[0].as_matrix(); Rc = Ra_ @ P0[:3, :3]
        hor_ = [i for i in range(3) if i != ia_]
        nx, ny = 9, 5; sx, sy = 2 * e[hor_[0]] / (nx - 1), 2 * e[hor_[1]] / (ny - 1)
        Rg = np.stack([Rc[:, hor_[0]], Rc[:, hor_[1]], pn / np.linalg.norm(pn)], 1)
        if np.linalg.det(Rg) < 0:
            Rg[:, 1] *= -1
        cpos = P0[:3, 3] - (P0[:3, 3] @ pn + pdist - 0.006) * pn
        xml += (f'  <flexcomp name="target" type="grid" count="{nx} {ny} 1" spacing="{sx:.4f} {sy:.4f} 0.01" pos="{cpos[0]:.5f} {cpos[1]:.5f} {cpos[2]:.5f}" '
                f'quat="{fq(Rg)}" radius="0.004" dim="2" mass="{OMASS}" rgba="{col}"><edge equality="true" damping="0.05"/>'
                f'<contact condim="3" solref="0.005 1" selfcollide="none" contype="1" conaffinity="3" friction="{FRIC} 0.01 0.001"/></flexcomp>\n')
        continue
    if o["free"]:
        xml += f'  <body name="{o["name"]}" pos="{P0[0, 3]:.5f} {P0[1, 3]:.5f} {P0[2, 3]:.5f}" quat="{fq(P0[:3, :3])}"><freejoint/>' \
               f'<geom type="box" size="{e[0]:.4f} {e[1]:.4f} {e[2]:.4f}" rgba="{col}" mass="{OMASS}" friction="{FRIC} 0.01 0.001" contype="1" conaffinity="3"/></body>\n'
    else:
        xml += f'  <geom name="{o["name"]}" type="box" pos="{P0[0, 3]:.5f} {P0[1, 3]:.5f} {P0[2, 3]:.5f}" quat="{fq(P0[:3, :3])}" size="{e[0]:.4f} {e[1]:.4f} {e[2]:.4f}" rgba="{col}" contype="1" conaffinity="3"/>\n'
if ARTP is not None and os.environ.get("ARTFIX") == "1" and not (np.linalg.norm(ARTP["P"][-1][:3, :3] - ARTP["P"][0][:3, :3]) > 1e-3):
    # drawer frame rebuilt from the cabinet box: slide out of the vertical face that points towards the hand
    _ct = next((k for k, o in enumerate(objs) if o["free"]), None)
    Pc = OP[_ct][0].copy(); ec = np.array(objs[_ct]["ext"]) / 2
    lowc = min(((Pc[:3, :3] * ec) @ np.array(s_)) @ pn for s_ in np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).T.reshape(-1, 3))
    Pc[:3, 3] -= (Pc[:3, 3] @ pn + pdist + lowc - 0.0005) * pn
    hand_mean = np.mean([W_[:3, 3] for W_ in Wc], 0); tow = hand_mean - Pc[:3, 3]; tow -= (tow @ up) * up
    cand = [(i, sg) for i in range(3) for sg in (1, -1) if abs(Pc[:3, i] @ up) < 0.7]
    i_, sg_ = max(cand, key=lambda c: c[1] * Pc[:3, c[0]] @ tow)
    yf = sg_ * Pc[:3, i_]; yf -= (yf @ up) * up; yf /= np.linalg.norm(yf); zf = up / np.linalg.norm(up); xf = np.cross(yf, zf)
    face_c = Pc[:3, 3] + yf * float(np.abs(Pc[:3, :3].T @ yf) @ ec)
    wd = float(np.abs(Pc[:3, :3].T @ xf) @ ec) * 2 * 0.9; hgt = float(np.abs(Pc[:3, :3].T @ zf) @ ec) * 2 * 0.4
    Pn = np.eye(4); Pn[:3, 0], Pn[:3, 1], Pn[:3, 2], Pn[:3, 3] = xf, yf, zf, face_c
    ARTP["P"] = [Pn] * len(ARTP["P"])
    ARTP["V"] = np.array([[-wd / 2, 0, -hgt / 2], [wd / 2, 0.02, hgt / 2]])
if ARTP is not None:
    _V = ARTP["V"]; _lo, _hi = _V.min(0), _V.max(0); _c = 0.5 * (_lo + _hi); _h = np.maximum(0.5 * (_hi - _lo), 0.006)
    _hinge = np.linalg.norm(ARTP["P"][-1][:3, :3] - ARTP["P"][0][:3, :3]) > 1e-3
    HANDLE_ART = np.array([_lo[0] + 0.85 * (_hi[0] - _lo[0]) if _hinge else _c[0], _hi[1] + 0.03, _c[2]])
    _P0 = ARTP["P"][0]
    _trv = float((ARTP["sv"][-1] - ARTP["sv"][0]) * 0.25)          # drawer travel: stops at closed / fully open
    _jt = (f'<joint name="part_j" type="hinge" axis="{" ".join(f"{x:.5f}" for x in _P0[:3, :3].T @ up)}" range="-3.2 3.2" damping="2"/>' if _hinge
           else f'<joint name="part_j" type="slide" axis="0 1 0" range="{min(0.0, _trv) - 0.005:.4f} {max(0.0, _trv) + 0.005:.4f}" limited="true" damping="5"/>')
    xml += (f'  <body name="part" pos="{_P0[0, 3]:.5f} {_P0[1, 3]:.5f} {_P0[2, 3]:.5f}" quat="{fq(_P0[:3, :3])}">{_jt}'
            f'<geom type="box" size="{_h[0]:.4f} {_h[1]:.4f} {_h[2]:.4f}" pos="{_c[0]:.4f} {_c[1]:.4f} {_c[2]:.4f}" rgba="0.3 0.6 1 1" mass="0.3" friction="{FRIC} 0.01 0.001" contype="1" conaffinity="3"/>'
            f'<geom name="handle" type="box" size="0.04 0.008 0.008" pos="{HANDLE_ART[0]:.4f} {HANDLE_ART[1]:.4f} {HANDLE_ART[2]:.4f}" rgba="0.9 0.9 0.2 1" mass="0.02" friction="{FRIC} 0.01 0.001" contype="1" conaffinity="3"/></body>\n')
    ARTP["hinge"] = _hinge
xml += ' <body name="hand_root" gravcomp="1">\n'
for a, ax in zip("xyz", ("1 0 0", "0 1 0", "0 0 1")):
    xml += f'  <joint name="w_t{a}" type="slide" axis="{ax}" range="-3 3" damping="5"/>\n'
for a, ax in zip("xyz", ("1 0 0", "0 1 0", "0 0 1")):
    xml += f'  <joint name="w_r{a}" type="hinge" axis="{ax}" range="-20 20" damping="0.5"/>\n'
xml += '  <geom type="sphere" size="0.005" contype="0" conaffinity="0" mass="0.05" rgba="0 0 0 0"/>\n'
xml += body(0, "  ") + " </body>\n </worldbody>\n <actuator>\n"
jn = [f"w_t{a}" for a in "xyz"] + [f"w_r{a}" for a in "xyz"] + [f"j{i}{a}" for i in range(1, 16) for a in "xyz"]
for j in jn:
    kp = 3000 if j.startswith("w_t") else (300 if j.startswith("w_r") else float(os.environ.get("FINGER_KP", 20)))
    xml += f'  <position joint="{j}" kp="{kp}" kv="{kp / 20:.2f}" ctrlrange="-30 30" forcerange="-500 500"/>\n'
xml += " </actuator>\n" + (' <contact><exclude body1="part" body2="world"/></contact>\n' if ARTP is not None else "") + "</mujoco>\n"
(D / "hand.xml").write_text(xml)
M = mujoco.MjModel.from_xml_string(xml); Dd = mujoco.MjData(M)

# keyframe joint targets: wrist (slides = translation of the wrist origin, hinges = intrinsic XYZ Euler), fingers (XYZ Euler)
Q = []
for t in range(T):
    eu = Rot.from_matrix(Wc[t][:3, :3]).as_euler("XYZ")
    fe = [Rot.from_rotvec(hp[t, 3 * j:3 * j + 3]).as_euler("XYZ") for j in range(15)]
    Q.append(np.concatenate([Wc[t][:3, 3], eu] + fe))
Q = np.stack(Q); Q[:, 3:6] = np.unwrap(Q[:, 3:6], axis=0)

Qpre = None


def _rest_pose(Po_default):
    """the free target's pose after settling (hand lifted out of the way); tall boxes topple, others shift"""
    if os.environ.get("REST_POSE") != "1":
        return Po_default
    tb_ = mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_BODY, "target")
    if tb_ < 0:
        return Po_default
    jn_ = [f"w_t{a}" for a in "xyz"] + [f"w_r{a}" for a in "xyz"] + [f"j{i}{a}" for i in range(1, 16) for a in "xyz"]
    qa_ = np.array([M.jnt_qposadr[mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in jn_])
    Ds_ = mujoco.MjData(M); Ds_.qpos[qa_] = Q[0]; Ds_.qpos[qa_[:3]] += 0.3 * up; mujoco.mj_forward(M, Ds_)
    for _ in range(600):
        Ds_.ctrl[:] = Ds_.qpos[qa_]; mujoco.mj_step(M, Ds_)
    P_ = np.eye(4); P_[:3, :3] = Ds_.xmat[tb_].reshape(3, 3); P_[:3, 3] = Ds_.xpos[tb_]
    return P_


if os.environ.get("GSYN") == "1" and ttype == "carry" and held.any():
    # grasp synthesis on the reconstructed object box: MANO wrist + 45-D finger pose optimised so the thumb and the
    # index / middle finger pads touch opposite faces of the box (signed distance 0), no hand vertex inside the box or
    # below the table, close to the fitted pose; the result is retargeted to the MJCF hand for the held keyframes
    _tg = next((k for k, o in enumerate(objs) if o["free"]), None)
    if _tg is not None:
        kg_ = int(np.argmax(held)); kr_ = kg_ + int(np.argmax(~held[kg_:])) if (~held[kg_:]).any() else T
        Po = OP[_tg][0].copy(); eo = np.array(objs[_tg]["ext"]) / 2
        lowc = min(((Po[:3, :3] * eo) @ np.array(s_)) @ pn for s_ in np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).T.reshape(-1, 3))
        Po[:3, 3] -= (Po[:3, 3] @ pn + pdist + lowc - 0.0005) * pn
        Po = _rest_pose(Po)
        cb = torch.tensor(Po[:3, 3], dtype=torch.float32); Rb_ = torch.tensor(Po[:3, :3], dtype=torch.float32)
        eb = torch.tensor(np.maximum(eo - float(os.environ.get("GSYN_SQUEEZE", 0.0)), 0.008), dtype=torch.float32)   # squeeze: pads aim inside
        upt = torch.tensor(up, dtype=torch.float32)

        def sdf(P_):
            q_ = (P_ - cb) @ Rb_; dd_ = q_.abs() - eb
            return dd_.clamp_min(0).norm(dim=-1) + dd_.max(-1).values.clamp_max(0)
        go0 = torch.tensor(Rot.from_euler("XYZ", Q[kg_][3:6]).as_rotvec(), dtype=torch.float32)
        Rg0 = Rot.from_rotvec(go0.numpy()).as_matrix()
        # start: palm 3 cm above the box top, same orientation
        tr0 = torch.tensor(Q[kg_][:3], dtype=torch.float32)
        go = go0.clone().requires_grad_(True); tr = tr0.clone().requires_grad_(True)
        ex = torch.zeros(45, requires_grad=True)
        pc0 = PC[kg_:kg_ + 1].detach().clone()
        opt = torch.optim.Adam([{"params": [go], "lr": 0.02}, {"params": [tr], "lr": 0.005}, {"params": [ex], "lr": 0.03}])
        tips = [745, 317, 445, 556, 673] if os.environ.get("GSYN_ALL") == "1" else [745, 317, 445]   # thumb, index, middle (+ ring, pinky)
        for it in range(500):
            v_, Jw_, _, hp_ = mano(go[None], tr[None], pc0, betas, extra=ex[None])
            v_ = v_[0]; sd_t = sdf(v_[tips])
            L = 10 * (sd_t ** 2).sum()                                          # pads on the surface
            dth = v_[745] - cb; dfi = (v_[tips[1:]].mean(0)) - cb
            if os.environ.get("GSYN_SIDE") == "1":                # pinch across the sides (horizontal opposition)
                dth = dth - (dth @ upt) * upt; dfi = dfi - (dfi @ upt) * upt
                L = L + 20 * (((v_[745] - cb) @ upt) ** 2 + ((v_[tips[1:]].mean(0) - cb) @ upt) ** 2)   # pads at mid-height
            L = L + 5 * torch.relu((dth * dfi).sum() / (dth.norm() * dfi.norm() + 1e-6) + 0.5)   # opposition
            pen = sdf(v_[::3]); L = L + 50 * (torch.relu(-pen) ** 2).sum()      # no penetration
            ht_ = v_[::3] @ upt + float(pdist); L = L + 50 * (torch.relu(0.002 - ht_) ** 2).sum()   # above the table
            L = L + 1e-3 * (ex ** 2).sum() + 0.1 * ((go - go0) ** 2).sum()
            if os.environ.get("GSYN_PALM") == "1":                 # palm close to the object (wrap, not fingertip reach)
                pc_ = Jw_[0][[0, 1, 4, 7, 10]].mean(0); L = L + 20 * (sdf(pc_[None])[0] - 0.02) ** 2
            opt.zero_grad(); L.backward(); opt.step()
        with torch.no_grad():
            v_, _, _, hp_ = mano(go[None], tr[None], pc0, betas, extra=ex[None])
            gs_res = sdf(v_[0][tips]).abs().numpy() * 1000; gs_pen = float(torch.relu(-sdf(v_[0])).max()) * 1000
        print("grasp synthesis: pad distances mm", np.round(gs_res, 1), "max penetration mm", round(gs_pen, 1), flush=True)
        GS_INFO = dict(grasp_pad_mm=[float(x) for x in gs_res], grasp_penetration_mm=gs_pen)
        Qpre = Q[kg_].copy()
        eu = Rot.from_rotvec(go.detach().numpy()).as_euler("XYZ"); hpn = hp_[0].numpy()
        fe = np.concatenate([Rot.from_rotvec(hpn[3 * j:3 * j + 3]).as_euler("XYZ") for j in range(15)])
        base_ = Q[kg_][:3].copy(); trn = tr.detach().numpy()
        for t in range(kg_, min(kr_ + 1, T)):
            Q[t][:3] = trn + (Q[t][:3] - base_); Q[t][3:6] = eu; Q[t][6:] = fe
        Qpre[:3] = trn + up * 0.0; Qpre[3:6] = eu                                  # pre-grasp: same wrist, fitted (open) fingers
        if os.environ.get("APPROACH_PALM") == "1":
            # approach along the palm normal: the pre-grasp sits 6 cm back from the grasp on the palm's side (+2 cm up),
            # so the open hand moves in around the object instead of landing on it
            _jnp = [f"w_t{a}" for a in "xyz"] + [f"w_r{a}" for a in "xyz"] + [f"j{i}{a}" for i in range(1, 16) for a in "xyz"]
            _qap = np.array([M.jnt_qposadr[mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in _jnp])
            _bp = lambda i: mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_BODY, f"j{i}")
            _Dp = mujoco.MjData(M); qg_ = Q[kg_].copy(); qg_[:3] = trn; qg_[3:6] = eu; qg_[6:] = fe
            _Dp.qpos[_qap] = qg_; mujoco.mj_kinematics(M, _Dp)
            pc_ = 0.4 * _Dp.xpos[_bp(0)] + 0.6 * np.mean([_Dp.xpos[_bp(i)] for i in (1, 4, 7, 10)], 0)
            pn_ = np.cross(_Dp.xpos[_bp(1)] - _Dp.xpos[_bp(0)], _Dp.xpos[_bp(7)] - _Dp.xpos[_bp(0)]); pn_ /= np.linalg.norm(pn_) + 1e-9
            if (cb.numpy() - pc_) @ pn_ < 0:                              # palm normal points at the object
                pn_ = -pn_
            Qpre[:3] = Qpre[:3] - pn_ * 0.06 + up * 0.02
        if os.environ.get("OPEN_APPROACH") == "1":                               # flat open hand on the way in
            Qpre[6:] = 0.0
        Q[:, 3:6] = np.unwrap(Q[:, 3:6], axis=0)
if os.environ.get("PGRASP") == "1" and ttype == "carry" and held.any():
    # power-grasp retargeting: at the grasp keyframe the palm is centred just above the object's top with the palm
    # facing the table (minimal rotation from the fitted wrist), so the curling fingers close around the object; the
    # held keyframes keep that grasp and follow the fitted / completed wrist path (same translation deltas)
    _tg = next((k for k, o in enumerate(objs) if o["free"]), None)
    if _tg is not None:
        _jn = [f"w_t{a}" for a in "xyz"] + [f"w_r{a}" for a in "xyz"] + [f"j{i}{a}" for i in range(1, 16) for a in "xyz"]
        _qa = [M.jnt_qposadr[mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in _jn]
        _D = mujoco.MjData(M); _b = lambda i: mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_BODY, f"j{i}")
        kg_ = int(np.argmax(held))

        def _pts(fing):
            _D.qpos[:] = 0; _D.qpos[np.array(_qa)[6:]] = fing; mujoco.mj_kinematics(M, _D)
            return {i: _D.xpos[_b(i)].copy() for i in range(16)}
        P0_ = _pts(Q[kg_][6:]); P1_ = _pts(Q[kg_][6:] + 1.8 * FLEX)
        palm_c = 0.4 * P0_[0] + 0.6 * np.mean([P0_[i] for i in (1, 4, 7, 10)], 0)
        nrm = np.cross(P0_[4] - P0_[0], P0_[10] - P0_[0]); nrm /= np.linalg.norm(nrm)
        dflex = np.mean([P1_[i] - P0_[i] for i in (3, 6, 9, 12)], 0)
        pdir = nrm * (1.0 if dflex @ nrm > 0 else -1.0)                 # palm side (where fingers curl to)
        Rf = Rot.from_euler("XYZ", Q[kg_][3:6]).as_matrix()
        Ra = Rot.align_vectors([-up], [Rf @ pdir])[0].as_matrix(); Rw = Ra @ Rf
        Po = OP[_tg][0].copy(); eo = np.array(objs[_tg]["ext"]) / 2
        lowc = min(((Po[:3, :3] * eo) @ np.array(s_)) @ pn for s_ in np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).T.reshape(-1, 3))
        Po[:3, 3] -= (Po[:3, 3] @ pn + pdist + lowc - 0.0005) * pn
        Po = _rest_pose(Po)
        hu = float(np.abs(Po[:3, :3].T @ up) @ eo)
        top = Po[:3, 3] + up * (hu + 0.012)
        wpos = top - Rw @ palm_c
        kr_ = kg_ + int(np.argmax(~held[kg_:])) if (~held[kg_:]).any() else T
        eu = Rot.from_matrix(Rw).as_euler("XYZ"); base_ = Q[kg_][:3].copy()
        for t in range(kg_, min(kr_ + 1, T)):
            Q[t][:3] = wpos + (Q[t][:3] - base_); Q[t][3:6] = eu
        Q[:, 3:6] = np.unwrap(Q[:, 3:6], axis=0)


def fft_resample(x, n_out):
    """band-limited (FFT) resampling of keyframes x [T,D] to n_out samples over the same span; mirror-extended so the
    sequence is periodic (no wrap-around jump)"""
    T_ = len(x); xm = np.concatenate([x, x[-2:0:-1]], 0); N = len(xm)
    Xf = np.fft.rfft(xm, axis=0)
    n_full = int(round((n_out - 1) * N / (T_ - 1)))
    y = np.fft.irfft(Xf, n=n_full, axis=0) * n_full / N
    return y[:n_out]


SEC = float(os.environ.get("SEC", 1.0)); FPS = 30
if os.environ.get("HAND_MIN"):                          # no part of the hand under the table (lowest joint + radius)
    _jn = [f"w_t{a}" for a in "xyz"] + [f"w_r{a}" for a in "xyz"] + [f"j{i}{a}" for i in range(1, 16) for a in "xyz"]
    _qa = np.array([M.jnt_qposadr[mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in _jn])
    _bd = [mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_BODY, f"j{i}") for i in range(16)]
    _Dk = mujoco.MjData(M)
    _keep = {int(np.argmax(held))} if ttype == "carry" and held.any() else set()    # the grasp pose is a planned contact
    for t_ in range(len(Q)):
        if t_ in _keep:
            continue
        _Dk.qpos[:] = 0; _Dk.qpos[_qa] = Q[t_]; mujoco.mj_kinematics(M, _Dk)
        lo_ = min(float(_Dk.xpos[b_] @ up + pdist) for b_ in _bd) - 0.013
        if lo_ < float(os.environ["HAND_MIN"]):
            Q[t_][:3] = Q[t_][:3] + (float(os.environ["HAND_MIN"]) - lo_) * up
if os.environ.get("WRIST_MIN"):                         # a hand cannot be under the table (unobserved keyframes)
    for t_ in range(len(Q)):
        h_ = Q[t_][:3] @ up + pdist
        if h_ < float(os.environ["WRIST_MIN"]):
            Q[t_][:3] = Q[t_][:3] + (float(os.environ["WRIST_MIN"]) - h_) * up
if os.environ.get("APPROACH") == "1" and ttype in ("press", "touch"):
    # contact subgoal approached and left from 8 cm straight above (no sweeping through the object)
    kc_ = int(json.load(open(ROOT / "results/real_v2" / f"kf_p_{n}_pred_s1.0r24" / "complete.json")).get("contact_k", 0))

    def _u(q, dz):
        q = q.copy(); q[:3] = q[:3] + dz * up; return q
    if os.environ.get("TIPFIX") == "1":
        # put the MANO index fingertip (not the old hand's TCP) on the object's top face, under the fingertip
        _tg = next((k for k, o in enumerate(objs) if o["free"]), None)
        if _tg is not None:
            _jn = [f"w_t{a}" for a in "xyz"] + [f"w_r{a}" for a in "xyz"] + [f"j{i}{a}" for i in range(1, 16) for a in "xyz"]
            _qa = [M.jnt_qposadr[mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in _jn]
            _D = mujoco.MjData(M); _D.qpos[np.array(_qa)] = Q[kc_]; mujoco.mj_kinematics(M, _D)
            b2, b3 = [mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_BODY, f"j{i}") for i in (2, 3)]
            tip = _D.xpos[b3] + 0.8 * (_D.xpos[b3] - _D.xpos[b2])
            Po = OP[_tg][0].copy(); eo = np.array(objs[_tg]["ext"]) / 2
            lowc = min(((Po[:3, :3] * eo) @ np.array(s_)) @ pn for s_ in np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).T.reshape(-1, 3))
            Po[:3, 3] -= (Po[:3, 3] @ pn + pdist + lowc - 0.0005) * pn
            _tb = mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_BODY, "target")
            if _tb >= 0:                                     # plan on the object's resting pose (tall boxes topple)
                _Ds = mujoco.MjData(M); _Ds.qpos[_qa] = Q[0]; _Ds.qpos[_qa[:3]] += 0.3 * up; mujoco.mj_forward(M, _Ds)
                for _ in range(600):
                    _Ds.ctrl[:] = _Ds.qpos[_qa]; mujoco.mj_step(M, _Ds)
                Po = np.eye(4); Po[:3, :3] = _Ds.xmat[_tb].reshape(3, 3); Po[:3, 3] = _Ds.xpos[_tb]
            lq = Po[:3, :3].T @ (tip - Po[:3, 3]); lq = np.clip(lq, -0.8 * eo, 0.8 * eo)
            hu = float(np.abs(Po[:3, :3].T @ up) @ eo)
            goal = Po[:3, :3] @ lq + Po[:3, 3]; goal = goal - (goal - Po[:3, 3]) @ up * up + up * (hu + 0.008 + float(os.environ.get("TIP_OFF", 0.0)))
            Q[kc_][:3] = Q[kc_][:3] + (goal - tip)
    Q = np.concatenate([np.stack([Q[0], _u(Q[0], 0.12)]) if os.environ.get("DIRECT") == "1" else Q[:kc_], [_u(Q[kc_], 0.08), Q[kc_], Q[kc_], _u(Q[kc_], 0.08)], Q[kc_ + 1:kc_ + 1] if os.environ.get("DIRECT") == "1" else Q[kc_ + 1:]])
PLAN = os.environ.get("PLAN") == "1" and ttype == "carry" and held.any()
WIPE = os.environ.get("WIPE") == "1" and any(w in str(z["task"]).lower() for w in ("clean", "wipe"))
if WIPE:
    # wipe: palm face-down on the cloth, press lightly, drag it along the predicted direction and half-way back, retreat
    _tg = next((k for k, o in enumerate(objs) if o["free"]), None)
    Po = OP[_tg][0]; eo = np.array(objs[_tg]["ext"]) / 2; hu = float(np.abs(Po[:3, :3].T @ up) @ eo)
    _jn = [f"w_t{a}" for a in "xyz"] + [f"w_r{a}" for a in "xyz"] + [f"j{i}{a}" for i in range(1, 16) for a in "xyz"]
    _qa = np.array([M.jnt_qposadr[mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in _jn])
    _bd = {i: mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_BODY, f"j{i}") for i in (0, 1, 4, 7, 10)}
    q0 = Q[0].copy(); q0[6:] = 0.0                                   # flat hand
    Dk_ = mujoco.MjData(M); Dk_.qpos[_qa] = q0; mujoco.mj_kinematics(M, Dk_)
    nrm_p = np.cross(Dk_.xpos[_bd[1]] - Dk_.xpos[_bd[0]], Dk_.xpos[_bd[7]] - Dk_.xpos[_bd[0]]); nrm_p /= np.linalg.norm(nrm_p)
    tips0 = np.mean([Dk_.xpos[mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_BODY, f"j{i}")] for i in (3, 6, 9, 12)], 0)
    qf_ = q0.copy(); qf_[6:] = FLEX * 1.5; Dk_.qpos[_qa] = qf_; mujoco.mj_kinematics(M, Dk_)
    tips1 = np.mean([Dk_.xpos[mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_BODY, f"j{i}")] for i in (3, 6, 9, 12)], 0)
    nrm_p = nrm_p * (1.0 if (tips1 - tips0) @ nrm_p > 0 else -1.0)            # palm side = where the fingers curl
    Rw0 = Rot.from_euler("XYZ", q0[3:6]).as_matrix()
    Ra = Rot.align_vectors([-up], [nrm_p])[0].as_matrix()
    qp = q0.copy(); qp[3:6] = Rot.from_matrix(Ra @ Rw0).as_euler("XYZ")
    Dk_.qpos[_qa] = qp; mujoco.mj_kinematics(M, Dk_)
    palm_c = 0.4 * Dk_.xpos[_bd[0]] + 0.6 * np.mean([Dk_.xpos[_bd[i]] for i in (1, 4, 7, 10)], 0)
    top = Po[:3, 3] + up * (hu + 0.008)
    qp[:3] = qp[:3] + (top - palm_c)
    dv = OP[_tg][-1][:3, 3] - OP[_tg][0][:3, 3]; dv -= (dv @ up) * up
    if np.linalg.norm(dv) < 0.05:
        dv = Wc[-1][:3, 3] - Wc[0][:3, 3]; dv -= (dv @ up) * up
    dv = dv / (np.linalg.norm(dv) + 1e-9) * min(max(np.linalg.norm(dv), 0.1), 0.2)
    def _u(q, dz):
        q = q.copy(); q[:3] = q[:3] + dz * up; return q
    def _m(q, v):
        q = q.copy(); q[:3] = q[:3] + v; return q
    press = _u(qp, float(os.environ.get("WIPE_DEPTH", -0.006)))
    WP = np.stack([Q[0], _u(Q[0], 0.12), _u(qp, 0.08), press, _m(press, 0.5 * dv), _m(press, dv), _m(press, 0.5 * dv), _u(_m(press, 0.5 * dv), 0.1)])
    GP = np.zeros(len(WP))
    NS = int(SEC * FPS * (len(WP) - 1)) + 1
    Qd = fft_resample(WP, NS); gc = np.zeros(NS); _hk = []; PLAN = True
    WIPE_NWP = len(WP)
elif ARTP is not None:
    # drawer / door: fingertip on the handle (from above), grip, move the handle along the joint path from the start to
    # the goal state, release, retreat
    kc_ = int(json.load(open(ROOT / "results/real_v2" / f"kf_p_{n}_pred_s1.0r24" / "complete.json")).get("contact_k", 1))
    _jn = [f"w_t{a}" for a in "xyz"] + [f"w_r{a}" for a in "xyz"] + [f"j{i}{a}" for i in range(1, 16) for a in "xyz"]
    _qa = np.array([M.jnt_qposadr[mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in _jn])
    _Dk = mujoco.MjData(M); _Dk.qpos[_qa] = Q[kc_]; mujoco.mj_kinematics(M, _Dk)
    _b2, _b3 = [mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_BODY, f"j{i}") for i in (2, 3)]
    _tip = _Dk.xpos[_b3] + 0.8 * (_Dk.xpos[_b3] - _Dk.xpos[_b2])
    sv_ = ARTP["sv"]; P0_ = ARTP["P"][0]

    def handle_w(ds):                                         # handle position after moving the joint by ds (state units)
        if ARTP["hinge"]:
            nrm = P0_[:3, :3] @ (P0_[:3, :3].T @ up); sg = np.sign(P0_[:3, 2] @ up) or 1.0
            R_ = Rot.from_rotvec(nrm * sg * ds * np.pi / 2).as_matrix()
            return R_ @ (P0_[:3, :3] @ HANDLE_ART) + P0_[:3, 3]
        return P0_[:3, :3] @ HANDLE_ART + P0_[:3, 3] + P0_[:3, 1] * 0.25 * ds
    qh = Q[kc_].copy(); qh[:3] = qh[:3] + (handle_w(0.0) - _tip)
    def _u(q, dz):
        q = q.copy(); q[:3] = q[:3] + dz * up; return q
    WP = [Q[0], _u(Q[0], 0.12), _u(qh, 0.08), qh, qh]; GP = [0, 0, 0, 1, 1]
    for f_ in np.linspace(0.25, 1.0, 4):
        qm = qh.copy(); qm[:3] = qm[:3] + handle_w(f_ * (sv_[-1] - sv_[0])) - handle_w(0.0); WP.append(qm); GP.append(1)
    WP += [WP[-1], _u(WP[-1], 0.08)]; GP += [0, 0]
    WP = np.stack(WP); GP = np.array(GP, float)
    NS = int(SEC * FPS * (len(WP) - 1)) + 1
    Qd = fft_resample(WP, NS)
    gc = np.interp(np.linspace(0, len(WP) - 1, NS), np.arange(len(WP)), GP)
    _hk = []; PLAN = True
elif PLAN:
    # S4D-style grasp primitive (as for the robots): pre-grasp 8 cm above the reconstructed grasp with the hand open,
    # descend, close and dwell, lift, held subgoals, set down on the release keyframe, open, retreat
    kg = int(np.argmax(held)); kr = kg + int(np.argmax(~held[kg:])) if (~held[kg:]).any() else T

    def upq(t, dz):
        q = Q[t].copy(); q[:3] = q[:3] + dz * up; return q
    WP, GP = [], []
    for t in ((0,) if os.environ.get("DIRECT") == "1" else range(kg)):   # DIRECT: start -> pre-grasp
        WP.append(Q[t]); GP.append(0.0)
    if os.environ.get("DIRECT") == "1":                       # lift straight up first, then over to the pre-grasp
        WP.append(upq(0, 0.12)); GP.append(0.0)
    GWP = len(WP) + 1                                         # waypoint index of the grasp descent (for phase-wise clearance)
    if Qpre is not None:                                      # approach with the open hand, then close into the planned grasp
        qa_ = Qpre.copy(); qa_[:3] = qa_[:3] + 0.08 * up
        WP += [qa_, Qpre, Q[kg], Q[kg], upq(kg, 0.08)]; GP += [0.0, 0.0, 1.0, 1.0, 1.0]
    else:
        WP += [upq(kg, 0.08), Q[kg], Q[kg], Q[kg], upq(kg, 0.08)]; GP += [0.0, 0.0, 1.0, 1.0, 1.0]
    POUR = "pour" in str(z["task"]).lower() and os.environ.get("POUR") == "1"
    if POUR:
        # pour: carry the held cup above the destination cup, tilt the wrist 100 deg about a horizontal axis, hold,
        # tilt back, then continue to the release
        _kd = next((k for k, o in enumerate(objs) if o["name"] == "dest"), None); _tg = next((k for k, o in enumerate(objs) if o["free"]), None)
        cd_ = OP[_kd][0][:3, 3]; hd_ = float(np.abs(OP[_kd][0][:3, :3].T @ up) @ (np.array(objs[_kd]["ext"]) / 2))
        ct_ = OP[_tg][0][:3, 3]; ht_ = float(np.abs(OP[_tg][0][:3, :3].T @ up) @ (np.array(objs[_tg]["ext"]) / 2))
        hv = cd_ - ct_; hv -= (hv @ up) * up
        above = (cd_ - (cd_ @ up) * up) + up * (cd_ @ up + hd_ + ht_ + 0.04)          # cup centre above the destination
        delta = above - (ct_ + up * 0.0) - hv / (np.linalg.norm(hv) + 1e-9) * 0.04     # stop slightly short (spout over it)
        qa = Q[kg].copy(); qa[:3] = qa[:3] + delta
        ax_ = np.cross(up, hv / (np.linalg.norm(hv) + 1e-9)); ax_ /= np.linalg.norm(ax_) + 1e-9
        R0_ = Rot.from_euler("XYZ", qa[3:6]).as_matrix()
        qt = qa.copy(); qt[3:6] = Rot.from_matrix(Rot.from_rotvec(ax_ * np.radians(float(os.environ.get("POUR_DEG", 100)))).as_matrix() @ R0_).as_euler("XYZ")
        qt[3:6] = qa[3:6] + ((qt[3:6] - qa[3:6] + np.pi) % (2 * np.pi) - np.pi)          # shortest angle
        if os.environ.get("POUR_STEPS") == "2":                # tilt in two halves (gentler rotation)
            qm = qa.copy(); qm[3:6] = Rot.from_matrix(Rot.from_rotvec(ax_ * np.radians(0.5 * float(os.environ.get("POUR_DEG", 100)))).as_matrix() @ R0_).as_euler("XYZ")
            qm[3:6] = qa[3:6] + ((qm[3:6] - qa[3:6] + np.pi) % (2 * np.pi) - np.pi)
            WP += [qa, qa, qm, qt, qt, qm, qa]; GP += [1.0] * 7
        else:
            WP += [qa, qa, qt, qt, qa]; GP += [1.0] * 5
    else:
        for t in range(kg + 1, min(kr, T)):
            WP.append(Q[t]); GP.append(1.0)
    if kr < T:
        _pu = float(os.environ.get("PLACE_UP", 0.0))            # release this high above the place pose (drop onto it)
        WP += [upq(kr, 0.03 + _pu), upq(kr, _pu), upq(kr, _pu), upq(kr, 0.08 + _pu)]; GP += [1.0, 1.0, 0.0, 0.0]
        for t in range(kr + 1, T):
            WP.append(Q[t]); GP.append(0.0)
    WP = np.stack(WP); GP = np.array(GP)
    if os.environ.get("HOLD_MIN"):                             # while holding, keep the wrist clear of the table
        hm_ = float(os.environ["HOLD_MIN"])
        for i_ in np.where(GP > 0.5)[0]:
            h_ = WP[i_, :3] @ up + pdist
            if h_ < hm_:
                WP[i_, :3] = WP[i_, :3] + (hm_ - h_) * up
    NS = int(SEC * FPS * (len(WP) - 1)) + 1
    Qd = fft_resample(WP, NS)
    gc = np.interp(np.linspace(0, len(WP) - 1, NS), np.arange(len(WP)), GP)
    _hk = []
else:
    NS = int(SEC * FPS * (len(Q) - 1)) + 1
    Qd = fft_resample(Q, NS)
_ts = np.arange(NS) / FPS / SEC                                  # keyframe time of each sample
if not PLAN:
    _hk = np.where(grip > 0)[0]
if PLAN:
    pass
elif len(_hk):                                                     # grip curve: closes EARLY s before the grasp keyframe
    g0_, g1_ = _hk[0] - EARLY / SEC, _hk[-1] + 1.0
    gc = np.clip(np.minimum((_ts - g0_ + 0.25) / 0.25, (g1_ - _ts) / 0.25), 0, 1)
else:
    gc = np.zeros(NS)
ADAPT = os.environ.get("ADAPT") == "1"; REGRIP = os.environ.get("REGRIP") == "1"
if not ADAPT:
    Qd[:, 6:] += FLEX_SCALE * gc[:, None] * FLEX[None]
qadr = [M.jnt_qposadr[mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in jn]
vadr = [M.jnt_dofadr[mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in jn]
# ---------------------------------------------------------------- 3. inverse dynamics + execution
if os.environ.get("HAND_MIN"):                         # FFT overshoot between waypoints must not drive the hand into the table
    _jn2 = [f"w_t{a}" for a in "xyz"] + [f"w_r{a}" for a in "xyz"] + [f"j{i}{a}" for i in range(1, 16) for a in "xyz"]
    _qa2 = np.array([M.jnt_qposadr[mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in _jn2])
    _bd2 = [mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_BODY, f"j{i}") for i in range(16)]
    _Dk2 = mujoco.MjData(M)
    _nwp = len(WP) if "WP" in globals() and hasattr(WP, "__len__") else None
    for i_ in range(len(Qd)):
        if gc[i_] > 0.5 and not ("GWP" in globals() and _nwp):   # gripping: the hand must reach the object
            continue
        if "GWP" in globals() and _nwp:                  # grasp descent .. lift: planned contact, no clearance
            wp_ = i_ / max(len(Qd) - 1, 1) * (_nwp - 1)
            if GWP - 1.0 <= wp_ <= GWP + 3.0:
                continue
        _Dk2.qpos[:] = 0; _Dk2.qpos[_qa2] = Qd[i_]; mujoco.mj_kinematics(M, _Dk2)
        lo_ = min(float(_Dk2.xpos[b_] @ up + pdist) for b_ in _bd2) - 0.013
        mm_ = float(os.environ.get("TRAJ_MIN", 0.015))           # joint clearance (fingertips extend past the last joint)
        if lo_ < mm_:
            Qd[i_, :3] = Qd[i_, :3] + (mm_ - lo_) * up
dt = 1 / FPS; Vd = np.gradient(Qd, dt, axis=0); Ad = np.gradient(Vd, dt, axis=0)
tau = []
mujoco.mj_resetData(M, Dd)
M.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)          # rigid-body inverse dynamics (no contact)
for s in range(NS):
    Dd.qpos[qadr] = Qd[s]; Dd.qvel[vadr] = Vd[s]; Dd.qacc[:] = 0; Dd.qacc[vadr] = Ad[s]
    mujoco.mj_inverse(M, Dd); tau.append(Dd.qfrc_inverse[vadr].copy())
tau_s = np.stack(tau); tau = np.abs(tau_s); M.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
mujoco.mj_resetData(M, Dd); Dd.qpos[qadr] = Qd[0]; Dd.ctrl[:] = Qd[0]; mujoco.mj_forward(M, Dd)
R_ = mujoco.Renderer(M, H, W)
sub = int(round(dt / M.opt.timestep)); frames = []
tgt = next((k for k, o in enumerate(objs) if o["free"]), None)
tb = mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_BODY, "target") if tgt is not None else -1
FLEXC = os.environ.get("CLOTH_FLEX") == "1"
if FLEXC:                                                     # cloth: track its centre vertex body
    tb = mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_BODY, "target_22")
if ARTP is not None:                                          # contact / progress on the moving part
    tb = mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_BODY, "part"); tgt = None
pred = z["rgb0"]; terr = []; csteps = 0; hpos = []
hand_b = set(range(mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_BODY, "hand_root"), M.nbody))
p_recon = Dd.xpos[tb].copy() if tb >= 0 else None
for _ in range(300):                                  # settle the objects with the hand held at its start pose
    Dd.ctrl[:] = Qd[0]; Dd.qfrc_applied[:] = 0; mujoco.mj_step(M, Dd)
FGROUPS = [(1, 2, 3), (4, 5, 6), (7, 8, 9), (10, 11, 12), (13, 14, 15)]   # index, middle, pinky, ring, thumb
FB = {j: mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_BODY, f"j{j}") for j in range(1, 16)}
lvl = np.zeros(5); touched = np.zeros(5, bool)
kd_pour = next((k for k, o in enumerate(objs) if o["name"] == "dest"), None) if "pour" in str(z["task"]).lower() else None
pour_tilt = [0.0]; cloth_off = [0.0]
if tb >= 0:
    _R0t = Dd.xmat[tb].reshape(3, 3); ia_up0 = int(np.argmax(np.abs(_R0t.T @ up))); sg_up0 = float(np.sign(_R0t[:, ia_up0] @ up) or 1.0)
p_start = Dd.xpos[tb].copy() if tb >= 0 else None     # disturbance is measured from the settled object
SLIPCTL = os.environ.get("SLIPCTL") == "1"
_j0 = mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_BODY, "j0"); grip_ref = None; paused = 0; npause = 0
s = 0
while s < NS:
    ctrl_s = Qd[s].copy()
    if ADAPT and tb >= 0:
        # contact-adaptive grasp: while gripping, each finger keeps closing until it touches the object, then squeezes
        # a bit further and holds; all fingers open on release
        if gc[s] > 0.5:
            pairs = {(M.geom_bodyid[c.geom1], M.geom_bodyid[c.geom2]) for c in Dd.contact[:Dd.ncon]}
            for g, js in enumerate(FGROUPS):
                inc = any((tb, FB[j]) in pairs or (FB[j], tb) in pairs for j in js)
                if not touched[g]:
                    if inc:
                        touched[g] = True; lvl[g] += 0.35
                    else:
                        lvl[g] = min(lvl[g] + 0.06, 3.0)
                elif REGRIP and not inc:                     # lost contact while holding: close further (re-grip)
                    lvl[g] = min(lvl[g] + 0.03, 3.0)
            if os.environ.get("FORCECTL") == "1":                 # regulate the grip force on the object (5..20 N normal)
                fn_ = 0.0; f6_ = np.zeros(6)
                for ci_ in range(Dd.ncon):
                    c_ = Dd.contact[ci_]
                    b1_, b2_ = M.geom_bodyid[c_.geom1], M.geom_bodyid[c_.geom2]
                    if (b1_ == tb and b2_ in hand_b) or (b2_ == tb and b1_ in hand_b):
                        mujoco.mj_contactForce(M, Dd, ci_, f6_); fn_ += abs(f6_[0])
                if fn_ < 5.0:
                    lvl[:] = np.minimum(lvl + 0.04, 3.0)
                elif fn_ > 20.0:
                    lvl[:] = np.maximum(lvl - 0.02, 0.0)
        else:
            lvl[:] = 0.0; touched[:] = False
        for g, js in enumerate(FGROUPS):
            for j in js:
                ctrl_s[6 + 3 * (j - 1):6 + 3 * j] += lvl[g] * FLEX[3 * (j - 1):3 * j]
    if WIPE and os.environ.get("WIPE_FORCE"):
        # force-limited wipe: from the press through the strokes the wrist translation is compliant (soft kp) with its
        # target below the cloth, so the palm presses with a bounded force while following the stroke
        wp_ = s / max(NS - 1, 1) * (WIPE_NWP - 1); kps = float(os.environ["WIPE_FORCE"])
        soft = 2.8 <= wp_ <= 6.2
        for ai in range(3):
            kk = kps if soft else 3000.0
            M.actuator_gainprm[ai, 0] = kk; M.actuator_biasprm[ai, 1] = -kk; M.actuator_biasprm[ai, 2] = -kk / 20
        if soft:
            ctrl_s[:3] = ctrl_s[:3] - up * 0.02
    if os.environ.get("HOLD_SOFT"):                    # compliant wrist while holding (no yanking the grasp)
        kk = float(os.environ["HOLD_SOFT"]) if gc[s] > 0.5 else 3000.0
        for ai in range(3):
            M.actuator_gainprm[ai, 0] = kk; M.actuator_biasprm[ai, 1] = -kk; M.actuator_biasprm[ai, 2] = -kk / 20
    Dd.ctrl[:] = ctrl_s; Dd.qfrc_applied[:] = 0; Dd.qfrc_applied[vadr] = tau_s[s]     # inverse-dynamics feedforward
    for _ in range(sub):
        mujoco.mj_step(M, Dd)
    terr.append(np.abs(Dd.qpos[qadr[3:6]] - Qd[s][3:6]).max())
    if tb >= 0:                                       # any hand geom touching the target body during this control step
        if FLEXC:                                     # hand geom against the cloth flex
            csteps += any((c.flex[0] >= 0 and c.geom[1] >= 0 and M.geom_bodyid[c.geom[1]] in hand_b) or
                          (c.flex[1] >= 0 and c.geom[0] >= 0 and M.geom_bodyid[c.geom[0]] in hand_b) for c in Dd.contact[:Dd.ncon])
        else:
            bb = [(M.geom_bodyid[c.geom1], M.geom_bodyid[c.geom2]) for c in Dd.contact[:Dd.ncon]]
            csteps += any((a == tb and b in hand_b) or (b == tb and a in hand_b) for a, b in bb)
        hpos.append(float((Dd.xpos[tb] - p_start) @ up))
        if FLEXC:                                     # cloth off the table: its LOWEST vertex height above the table
            fv_ = Dd.flexvert_xpos.reshape(-1, 3); cloth_off[0] = max(cloth_off[0], float(np.min(fv_ @ up + pdist)))
        if kd_pour is not None:
            Rt_ = Dd.xmat[tb].reshape(3, 3); tilt_ = np.degrees(np.arccos(np.clip(Rt_[:, ia_up0] @ up * sg_up0, -1, 1)))   # the axis that started vertical
            dv_ = Dd.xpos[tb] - OP[kd_pour][0][:3, 3]; hor_ = np.linalg.norm(dv_ - (dv_ @ up) * up)
            if hor_ < 0.5 * max(objs[kd_pour]["ext"]) + 0.04 and dv_ @ up > 0:
                pour_tilt[0] = max(pour_tilt[0], float(tilt_))
    R_.update_scene(Dd, camera="overview" if os.environ.get("OVERVIEW") == "1" else "view0"); im = R_.render()
    kf = s / max(NS - 1, 1) * (T - 1); k0 = min(int(kf), T - 2); a = min(kf - k0, 1.0)
    p = ((1 - a) * pred[k0].astype(float) + a * pred[k0 + 1].astype(float)).astype(np.uint8)
    frames.append(np.concatenate([p, (0.5 * p + 0.5 * im).astype(np.uint8), im], 1))
    # closed-loop grip: while gripping, if the object slips away from the palm (> 1 cm beyond the grasp distance),
    # pause the trajectory and squeeze harder until it is back (at most 30 control steps per pause)
    adv = True
    if SLIPCTL and tb >= 0 and gc[s] > 0.5:
        dpo = float(np.linalg.norm(Dd.xpos[_j0] - Dd.xpos[tb]))
        if grip_ref is None and touched.sum() >= 2:
            grip_ref = dpo
        if grip_ref is not None and dpo > grip_ref + 0.01 and paused < 30 and npause < 300:
            adv = False; paused += 1; npause += 1; lvl[:] = np.minimum(lvl + 0.05, 3.0)
    elif gc[s] <= 0.5:
        grip_ref = None
    if adv:
        s += 1; paused = 0
VD = D.parent / "variants" if VARIANT else D.parent; VD.mkdir(exist_ok=True)
NN = f"{n}__{VARIANT}" if VARIANT else n
iio.imwrite(VD / f"{NN}.mp4", np.stack(frames), fps=FPS, codec="libx264", macro_block_size=8)
track = float(np.abs(Dd.qpos[qadr[:3]] - Qd[-1][:3]).max() * 1000)
rep = dict(name=n, task=str(z["task"]), type=ttype, icp_residual_mm=np.round(res, 1).tolist(), observed_keyframes=obs_t,
           max_inverse_force_wrist_N=float(tau[:, :3].max()), max_inverse_torque_wrist_Nm=float(tau[:, 3:6].max()),
           max_inverse_torque_finger_Nm=float(tau[:, 6:].max()), wrist_tracking_end_mm=track)
if tb >= 0 and tgt is not None:
    goal = OP[tgt][-1][:3, 3]; start = OP[tgt][0][:3, 3]
    endp = Dd.xpos[tb].copy()
    rep.update(object_goal_moved_mm=float(np.linalg.norm(goal - start) * 1000),
               object_sim_moved_mm=float(np.linalg.norm(endp - p_start) * 1000), settle_mm=float(np.linalg.norm(p_start - p_recon) * 1000),
               object_end_error_mm=float(np.linalg.norm(endp - goal) * 1000))
json.dump(rep, open(D / f"sim{VARIANT}.json", "w"), indent=1)
out = dict(name=n, task=rep["task"], type=ttype, agent="mano", max_tau=float(tau.max()), max_track_err_rad=float(max(terr)),
           icp_residual_mm=float(np.median(res)), target_recon_move_mm=rep.get("object_goal_moved_mm"),
           target_sim_move_mm=rep.get("object_sim_moved_mm"), target_end_err_mm=rep.get("object_end_error_mm"),
           wrist_track_end_mm=track, contact_steps=int(csteps), lift_mm=float(max(hpos) * 1000) if hpos else 0.0,
           end_lift_mm=float(hpos[-1] * 1000) if hpos else 0.0)
kd_ = next((k for k, o in enumerate(objs) if o["name"] == "dest"), None)
if kd_ is not None and tb >= 0:                       # carry to a destination: horizontal box-to-box gap at the end
    dv_ = Dd.xpos[tb] - OP[kd_][0][:3, 3]; dh_ = dv_ - (dv_ @ up) * up
    rt_ = 0.7 * np.linalg.norm(np.sort(np.array(objs[tgt]["ext"]))[1:] / 2); rd_ = 0.7 * np.linalg.norm(np.sort(np.array(objs[kd_]["ext"]))[1:] / 2)
    out["dest_gap_mm"] = float(max(0.0, np.linalg.norm(dh_) - rt_ - rd_) * 1000)
    dv0 = p_start - OP[kd_][0][:3, 3]; dh0 = dv0 - (dv0 @ up) * up                       # gap before the motion
    out["dest_gap_start_mm"] = float(max(0.0, np.linalg.norm(dh0) - rt_ - rd_) * 1000)
if "GS_INFO" in globals():
    out.update(GS_INFO)
if ARTP is not None:
    _pj = mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_JOINT, "part_j"); _goal = (ARTP["sv"][-1] - ARTP["sv"][0]) * (np.pi / 2 if ARTP["hinge"] else 0.25)
    _end = float(Dd.qpos[M.jnt_qposadr[_pj]])
    out.update(part_joint_goal=float(_goal), part_joint_end=_end, part_progress=float(_end / _goal) if abs(_goal) > 1e-6 else 0.0)
if kd_pour is not None:
    out["pour_tilt_over_dest_deg"] = pour_tilt[0]
out["slip_pauses"] = int(npause)
out["wipe"] = bool(WIPE)
if FLEXC:
    out["cloth_off_table_mm"] = cloth_off[0] * 1000
out["variant"] = VARIANT or "default"; out["plan"] = bool(PLAN); out["adaptive_grasp"] = ADAPT
json.dump(out, open(VD / f"{NN}.json", "w"), indent=1)
print(json.dumps(rep), flush=True)
