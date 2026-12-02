"""KUKA LBR iiwa (rh20t_api models/kuka/model.urdf, visual OBJ meshes) + Robotiq 2F-85 body -> robots/kuka_gripper.urdf.
TCP_LEN (link_7 -> RH20T TCP along link_7 z) measured on cfg7 (recorded TCP vs FK of the recorded joints).
python make_kuka_urdf.py [TCP_LEN]"""
import sys, xml.etree.ElementTree as ET
from pathlib import Path
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT)); sys.path.insert(0, str(OUT.parent))
from make_gripper import add_gripper
K = Path("/n/lab_storage/ydu_lab/Lab/akiruga/ext/robots/RH20T/models/kuka")
RQ = "/n/lab_storage/ydu_lab/Lab/akiruga/ext/robots/robotiq/robotiq_2f_85_gripper_visualization/meshes/collision/robotiq_arg2f_85_base_link.stl"
TCP_LEN = float(sys.argv[1]) if len(sys.argv) > 1 else 0.20
root = ET.parse(K / "model.urdf").getroot()
for l in root.findall("link"):
    for c in list(l.findall("collision")):
        l.remove(c)
    for v in l.findall("visual"):
        m = v.find("geometry/mesh")
        if m is not None and not m.get("filename").startswith("/"):
            m.set("filename", str(K / m.get("filename")))
src = ET.tostring(root, encoding="unicode")
src, info = add_gripper(src, "lbr_iiwa_link_7", TCP_LEN, RQ, 1.0, "kuka_robotiq85")
(OUT / "kuka_gripper.urdf").write_text(src)
print("gripper", info)
from artirecon.robot import URDFRobot
r = URDFRobot(str(OUT / "kuka_gripper.urdf"), device="cpu", n_pts_per_m2=2000)
print("root", r.root, "dof", r.dof, [j["name"] for j in r.active])
