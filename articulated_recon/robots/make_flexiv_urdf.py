"""Flexiv Rizon 4 (flexivrobotics/flexiv_description, xacro -> URDF, STL meshes) + a generic parallel gripper
-> robots/rizon4_gripper.urdf.  Root = base_link. Gripper links reuse the Franka names (panda_hand, fingers 0..0.04 m,
fingertip centre 0.1034 m along hand z); the flange->fingertip distance TCP_LEN is measured on RH20T cfg1 (recorded
TCP vs FK of the recorded joints).  python make_flexiv_urdf.py <generated rizon4.urdf> [TCP_LEN]"""
import re, sys
from pathlib import Path
import numpy as np
import trimesh

F = Path("/n/lab_storage/ydu_lab/Lab/akiruga/ext/robots/flexiv_description")
OUT = Path(__file__).resolve().parent
import xml.etree.ElementTree as ET
TCP_LEN = float(sys.argv[2]) if len(sys.argv) > 2 else 0.20
root = ET.parse(sys.argv[1]).getroot()
for l in root.findall("link"):
    for v in list(l.findall("visual")):
        m = v.find("geometry/mesh")
        if m is not None and "ring" in m.get("filename", ""):
            l.remove(v)
        elif m is not None:
            m.set("filename", re.sub(r".*/meshes/Rizon4/visual/(\w+)\.obj", lambda q: f"{F}/meshes/Rizon4/collision/{q.group(1)}.stl", m.get("filename")))
    for c in list(l.findall("collision")):
        l.remove(c)
for l in list(root.findall("link")):
    if l.get("name") == "world":
        root.remove(l)
for j in list(root.findall("joint")):
    if j.get("name") == "base_joint":
        root.remove(j)
src = ET.tostring(root, encoding="unicode")
(OUT / "meshes").mkdir(exist_ok=True)
hand_z = TCP_LEN - 0.1034                                     # flange -> panda_hand
trimesh.creation.box((0.09, 0.07, hand_z + 0.058), trimesh.transformations.translation_matrix([0, 0, (0.058 - hand_z) / 2])).export(OUT / "meshes/flexiv_palm.stl")
add = f"""
  <link name="panda_hand"><visual><geometry><mesh filename="{OUT / 'meshes/flexiv_palm.stl'}"/></geometry></visual></link>
  <joint name="hand_joint" type="fixed"><parent link="flange"/><child link="panda_hand"/><origin rpy="0 0 0" xyz="0 0 {hand_z:.4f}"/></joint>
  <link name="panda_leftfinger"><visual><geometry><mesh filename="{OUT / 'meshes/finger_l.stl'}"/></geometry></visual></link>
  <link name="panda_rightfinger"><visual><geometry><mesh filename="{OUT / 'meshes/finger_r.stl'}"/></geometry></visual></link>
  <joint name="panda_finger_joint1" type="prismatic"><parent link="panda_hand"/><child link="panda_leftfinger"/>
    <origin rpy="0 0 0" xyz="0 0 0.0584"/><axis xyz="0 1 0"/><limit effort="100" lower="0.0" upper="0.04" velocity="0.2"/></joint>
  <joint name="panda_finger_joint2" type="prismatic"><parent link="panda_hand"/><child link="panda_rightfinger"/>
    <origin rpy="0 0 0" xyz="0 0 0.0584"/><axis xyz="0 -1 0"/><limit effort="100" lower="0.0" upper="0.04" velocity="0.2"/></joint>
</robot>"""
src = src.replace("</robot>", add)
(OUT / "rizon4_gripper.urdf").write_text(src)
sys.path.insert(0, str(OUT.parent))
import torch
from artirecon.robot import URDFRobot
r = URDFRobot(str(OUT / "rizon4_gripper.urdf"), device="cpu", n_pts_per_m2=2000)
print("root", r.root, "dof", r.dof, [j["name"] for j in r.active], "mesh links", r.mesh_links)
