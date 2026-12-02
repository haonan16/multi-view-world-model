"""Attach a real gripper body (public CAD) to an arm URDF, with Franka-compatible link names.
panda_hand sits at tcp_len - 0.1034 from the arm's flange (so fingertip centre = hand + 0.1034 = measured RH20T TCP);
visuals: a coupling cylinder (flange -> gripper body), the gripper body mesh (approach = +z, base at z=0), and two
finger pads (prismatic 0..0.04, ending 1.5 cm past the TCP).
    add_gripper(urdf_text, flange_link, tcp_len, body_stl, body_scale, out_prefix) -> urdf_text"""
from pathlib import Path
import numpy as np
import trimesh

OUT = Path(__file__).resolve().parent / "meshes"


def add_gripper(src, flange, tcp_len, body_stl, body_scale, prefix, finger=(0.022, 0.012, 0.05)):
    OUT.mkdir(exist_ok=True)
    body = trimesh.load(body_stl, force="mesh"); body.apply_scale(body_scale)
    zmin, zmax = body.bounds[:, 2]; L = zmax - zmin
    hand_z = tcp_len - 0.1034                                   # flange -> panda_hand
    fing_top = 0.1034 + 0.015 - finger[2]                       # finger start, in hand frame
    body_start = max(0.0, (hand_z + fing_top) - L)              # body ends where the fingers start
    body.apply_translation([0, 0, body_start - zmin - hand_z])  # into the hand frame
    parts = [body]
    if body_start > 0.005:                                      # coupling / FT sensor between flange and body
        cyl = trimesh.creation.cylinder(radius=0.04, height=body_start)
        cyl.apply_translation([0, 0, body_start / 2 - hand_z]); parts.append(cyl)
    trimesh.util.concatenate(parts).export(OUT / f"{prefix}_body.stl")
    trimesh.creation.box(finger, trimesh.transformations.translation_matrix([0, finger[1] / 2, finger[2] / 2])).export(OUT / f"{prefix}_fl.stl")
    trimesh.creation.box(finger, trimesh.transformations.translation_matrix([0, -finger[1] / 2, finger[2] / 2])).export(OUT / f"{prefix}_fr.stl")
    add = f"""
  <link name="panda_hand"><visual><geometry><mesh filename="{OUT / f'{prefix}_body.stl'}"/></geometry></visual></link>
  <joint name="hand_joint" type="fixed"><parent link="{flange}"/><child link="panda_hand"/><origin rpy="0 0 0" xyz="0 0 {hand_z:.4f}"/></joint>
  <link name="panda_leftfinger"><visual><geometry><mesh filename="{OUT / f'{prefix}_fl.stl'}"/></geometry></visual></link>
  <link name="panda_rightfinger"><visual><geometry><mesh filename="{OUT / f'{prefix}_fr.stl'}"/></geometry></visual></link>
  <joint name="panda_finger_joint1" type="prismatic"><parent link="panda_hand"/><child link="panda_leftfinger"/>
    <origin rpy="0 0 0" xyz="0 0 {fing_top:.4f}"/><axis xyz="0 1 0"/><limit effort="100" lower="0.0" upper="0.04" velocity="0.2"/></joint>
  <joint name="panda_finger_joint2" type="prismatic"><parent link="panda_hand"/><child link="panda_rightfinger"/>
    <origin rpy="0 0 0" xyz="0 0 {fing_top:.4f}"/><axis xyz="0 -1 0"/><limit effort="100" lower="0.0" upper="0.04" velocity="0.2"/></joint>
</robot>"""
    return src.replace("</robot>", add), dict(body_len=float(L), coupling=float(body_start), hand_z=float(hand_z))
