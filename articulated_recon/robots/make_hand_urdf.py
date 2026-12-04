"""Articulated human-hand model in the robot pipeline's format -> robots/hand.urdf.
The wrist pose is a free 6-DoF chain (prismatic x, y, z in the world frame, then revolute yaw / pitch / roll), so the
per-keyframe joint fit (fit_robot.RobotFitter), IK completion (kf_complete) and rendering work unchanged for hands.
Hand (link names shared with the grippers): panda_hand = palm (8 x 3 x 9 cm, fingers along +z), panda_leftfinger =
the four fingers as one plate, panda_rightfinger = the thumb; both close along y (0..4 cm). Grasp point = hand + 0.1034 z,
between the fingers and the thumb, as for the grippers. Not MANO (no licensed assets here): a coarse, rigid-part hand."""
from pathlib import Path
import trimesh

OUT = Path(__file__).resolve().parent
M = OUT / "meshes"; M.mkdir(exist_ok=True)
T = trimesh.transformations.translation_matrix
trimesh.creation.box((0.085, 0.03, 0.095), T([0, 0, 0.0475])).export(M / "hand_palm.stl")
trimesh.creation.box((0.08, 0.018, 0.085), T([0, 0.009, 0.0425])).export(M / "hand_fingers.stl")
trimesh.creation.box((0.024, 0.022, 0.06), T([0.025, -0.011, 0.03])).export(M / "hand_thumb.stl")
P = 2.0
chain = ""
prev = "world_base"
for i, (name, typ, axis) in enumerate([("vx", "prismatic", "1 0 0"), ("vy", "prismatic", "0 1 0"), ("vz", "prismatic", "0 0 1"),
                                       ("ryaw", "revolute", "0 0 1"), ("rpitch", "revolute", "0 1 0"), ("rroll", "revolute", "1 0 0")]):
    lo, hi = (-P, P) if typ == "prismatic" else (-6.2832, 6.2832)
    chain += f"""  <link name="l_{name}"/>
  <joint name="j_{name}" type="{typ}"><parent link="{prev}"/><child link="l_{name}"/><origin rpy="0 0 0" xyz="0 0 0"/>
    <axis xyz="{axis}"/><limit effort="1" lower="{lo}" upper="{hi}" velocity="1"/></joint>
"""
    prev = f"l_{name}"
urdf = f"""<?xml version="1.0"?>
<robot name="hand">
  <link name="world_base"/>
{chain}  <link name="panda_hand"><visual><geometry><mesh filename="{M / 'hand_palm.stl'}"/></geometry></visual></link>
  <joint name="j_hand" type="fixed"><parent link="{prev}"/><child link="panda_hand"/><origin rpy="0 0 0" xyz="0 0 0"/></joint>
  <link name="panda_leftfinger"><visual><geometry><mesh filename="{M / 'hand_fingers.stl'}"/></geometry></visual></link>
  <link name="panda_rightfinger"><visual><geometry><mesh filename="{M / 'hand_thumb.stl'}"/></geometry></visual></link>
  <joint name="panda_finger_joint1" type="prismatic"><parent link="panda_hand"/><child link="panda_leftfinger"/>
    <origin rpy="0 0 0" xyz="0 0.015 0.07"/><axis xyz="0 1 0"/><limit effort="1" lower="0.0" upper="0.04" velocity="1"/></joint>
  <joint name="panda_finger_joint2" type="prismatic"><parent link="panda_hand"/><child link="panda_rightfinger"/>
    <origin rpy="0 0 0" xyz="0 -0.015 0.06"/><axis xyz="0 -1 0"/><limit effort="1" lower="0.0" upper="0.04" velocity="1"/></joint>
</robot>
"""
(OUT / "hand.urdf").write_text(urdf)
import sys
sys.path.insert(0, str(OUT.parent))
from artirecon.robot import URDFRobot
r = URDFRobot(str(OUT / "hand.urdf"), device="cpu", n_pts_per_m2=20000)
print("hand dof", r.dof, [j["name"] for j in r.active], "mesh links", r.mesh_links, "pts", len(r.pts))
