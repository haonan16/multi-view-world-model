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
# gripper: Dahuan AG-95 (RH20T cfg1, rh20t_api configs.json), body from DH-Robotics/dh_gripper_ros (mm)
sys.path.insert(0, str(OUT))
from make_gripper import add_gripper
AG = "/n/lab_storage/ydu_lab/Lab/akiruga/ext/robots/dh_gripper_ros/dh_robotics_ag95_gripper/dh_robotics_ag95_description/meshes/visual/base_link.STL"
src, info = add_gripper(src, "flange", TCP_LEN, AG, 0.001, "ag95")
print("gripper", info)

(OUT / "rizon4_gripper.urdf").write_text(src)
sys.path.insert(0, str(OUT.parent))
import torch
from artirecon.robot import URDFRobot
r = URDFRobot(str(OUT / "rizon4_gripper.urdf"), device="cpu", n_pts_per_m2=2000)
print("root", r.root, "dof", r.dof, [j["name"] for j in r.active], "mesh links", r.mesh_links)
