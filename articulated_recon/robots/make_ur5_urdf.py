"""UR5 (example-robot-data ur_description, STL meshes) + a generic parallel gripper -> robots/ur5_gripper.urdf.
Root = base_link (checked: RH20T cfg4 tcp_base poses match FK of the recorded joints in base_link, not in UR 'base').
RH20T cfg4 gripper: recorded TCP is 0.26 m beyond tool0 along its z; panda_hand sits at tool0 + 0.157 so that the
fingertip centre (hand + 0.1034) lands there.
Gripper links reuse the Franka names (panda_hand, panda_leftfinger/rightfinger, finger joints 0..0.04 m, fingertip
centre 0.1034 m along the hand z) so the rest of the pipeline (grasp / fingertip code) works unchanged.
Gripper geometry is approximate (palm 9 x 5 x 6 cm, fingers 2 x 1.5 x 5 cm)."""
import re
from pathlib import Path
import numpy as np
import trimesh

ER = Path("/n/lab_storage/ydu_lab/Lab/akiruga/ext/robots/example-robot-data/robots/ur_description")
OUT = Path(__file__).resolve().parent
src = (ER / "urdf/ur5_robot.urdf").read_text()
src = re.sub(r"<gazebo>.*?</gazebo>", "", src, flags=re.S)
src = re.sub(r"<transmission.*?</transmission>", "", src, flags=re.S)
src = re.sub(r'<link name="world"/>', "", src)
src = re.sub(r'<joint name="world_joint".*?</joint>', "", src, flags=re.S)
src = re.sub(r'<link name="base">.*?</link>', "", src, flags=re.S)
src = re.sub(r'<joint name="base_link-base_fixed_joint".*?</joint>', "", src, flags=re.S)
src = re.sub(r'package://example-robot-data/robots/ur_description/meshes/ur5/visual/(\w+)\.dae',
             lambda m: str(ER / f"meshes/ur5/collision/{m.group(1)}.stl"), src)
# gripper: Robotiq 2F-85 (RH20T cfg4, rh20t_api configs.json), body from ros-industrial/robotiq
sys_path = str(OUT)
import sys as _s; _s.path.insert(0, sys_path)
from make_gripper import add_gripper
RQ = "/n/lab_storage/ydu_lab/Lab/akiruga/ext/robots/robotiq/robotiq_2f_85_gripper_visualization/meshes/collision/robotiq_arg2f_85_base_link.stl"
src = src.replace("</robot>", """
  <link name="rh20t_base"/>
  <joint name="rh20t_base_joint" type="fixed">
    <parent link="rh20t_base"/><child link="base_link"/><origin rpy="0 0 0" xyz="0 0 0"/>
  </joint>
</robot>""")
src, info = add_gripper(src, "tool0", 0.26, RQ, 1.0, "robotiq85")
print("gripper", info)

(OUT / "ur5_gripper.urdf").write_text(src)
# smoke test
import sys
sys.path.insert(0, str(OUT.parent))
import torch
from artirecon.robot import URDFRobot
r = URDFRobot(str(OUT / "ur5_gripper.urdf"), device="cpu", ready=[0, -1.57, 1.57, -1.57, -1.57, 0, 0.04, 0.04])
print("root", r.root, "dof", r.dof, [j["name"] for j in r.active], "mesh links", r.mesh_links)
T = r.fk(torch.tensor([r.ready], dtype=torch.float32))
print("hand at ready", np.round(T["panda_hand"][0, :3, 3].numpy(), 3))
