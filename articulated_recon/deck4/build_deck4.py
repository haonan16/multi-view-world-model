"""deck4/planner_3d.pptx: multiview keyframe planner predictions (RH20T) -> grounded, completed 3D actions.
Same look as deck2/deck3."""
import json, os, sys
from pathlib import Path
import imageio.v3 as iio
HERE = Path(os.path.dirname(os.path.abspath(__file__)))
OLD = (HERE.parent.parent / "ego_world_model/ego_world_model_clean/articulated_recon/deck/build_deck.py")
src = OLD.read_text().split("# ---")[0]
src = src[:src.index("\n# ")] if "\n# " in src else src
exec(compile(src.split('\ndef autoplay')[0] + '\ndef autoplay' + src.split('\ndef autoplay')[1].split('\n\n\n')[0], "deck_helpers", "exec"))
M = HERE / "media"; globals()["M"] = M


def vid(slide, name, y=1.15, max_w=12.6, max_h=5.2):
    im = iio.imread(M / f"{name}.jpg"); ar = im.shape[1] / im.shape[0]
    w = min(max_w, max_h * ar)
    return video(slide, name, (SW - w) / 2, y, w=w)


def table(slide, data, y=1.3, col_w=None, size=18, row_h=0.45, x=0.5):
    nr, nc = len(data), len(data[0]); col_w = col_w or [12.3 / nc] * nc
    tb = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(sum(col_w)), Inches(row_h * nr)).table
    for i in range(nr):
        tb.rows[i].height = Inches(row_h)
    for j, w_ in enumerate(col_w):
        tb.columns[j].width = Inches(w_)
    for i, row in enumerate(data):
        for j, val in enumerate(row):
            c = tb.cell(i, j); c.text = str(val)
            for p in c.text_frame.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(size); r.font.name = FONT; r.font.bold = (i == 0)


s = new_slide("Planner prediction → 3D action")
vid(s, "tel", max_h=4.9)
text(s, "rows: predicted image · reconstruction overlaid · reconstruction alone (robot model + objects)\n"
        "input to the planner: one real frame (view 0) + the instruction; everything else is generated", 0.6, 6.25, 12.2, 1, size=18)

s = new_slide("What the code does")
text(s, "1. Depth: Depth Anything 3 on the predicted views, with the given cameras\n"
        "2. Cameras in the robot frame: RH20T calibration (no recorded joints used)\n"
        "3. Masks: SAM 3 ('robot arm', target, destination); target = one click on the real input frame\n"
        "4. Robot: URDF fit per keyframe (Franka / UR5 + Robotiq 2F-85 / Flexiv + AG-95);\n"
        "    candidates chosen by depth + agreement with the arm masks in every view\n"
        "5. Objects: boxes fitted to masks + depth; rest on the table unless held\n"
        "6. Completion (no simulator): grasp = fingertip on the object, carried rigidly, released on the\n"
        "    destination; robot moved by IK as little as possible from the fit (change reported)\n"
        "7. Between keyframes: joint-space interpolation (every pose a valid robot configuration)", 0.6, 1.3, 12.3, 5.5, size=20)

for name, title, note in [
        ("kuka", "Grab the basketball, shoot it into the hoop (KUKA)", "prediction already close: grasp 33 mm, release 60 mm before completion; silhouette 0.58 → 0.58"),
        ("block", "Grab the block, place it at the marked spot (Flexiv)", "completion change: 6°"),
        ("go", "Play a Go stone (Flexiv)", "stone taken from the bowl, set down where the hand comes lowest; change 7°"),
        ("cups", "Stack the cups (Flexiv)", "change 11°"),
        ("piggy", "Piggy bank (UR5)", "change 13°"),
        ("micro", "Open the microwave (Flexiv)", "contact only: the door's motion is not modelled"),
        ("button", "Press the button (Franka): a failure case", "the prediction never reaches the button (34 cm): the press is forced (53°)")]:
    s = new_slide(title); vid(s, name)
    text(s, note, 0.6, 6.5, 12.2, 0.6, size=18, color=GREY)

s = new_slide("Denser keyframes: infill from the same prediction")
vid(s, "tel13", max_h=4.6)
text(s, "the 7 predicted keyframes kept as history, 6 midpoints generated (diffusion forcing) → 13 keyframes\n"
        "completion needs less change (silhouette 0.67 → 0.66 instead of → 0.63); robot error unchanged (45 → 48 mm)", 0.6, 6.0, 12.2, 1, size=18)

s = new_slide("Results (robot error vs recorded joints, not used by the fit)")
table(s, [["sample", "robot", "real frames", "prediction", "approach before completion", "completed"],
          ["telephone", "Franka", "19 mm", "45 mm", "82 / 77 mm", "yes (9°)"],
          ["basketball", "KUKA", "50 mm", "68 mm", "33 / 60 mm", "yes (small)"],
          ["block", "Flexiv", "49 mm", "57 mm", "99 mm", "yes (6°)"],
          ["Go stone", "Flexiv", "37 mm", "93 mm", "61 mm", "yes (7°)"],
          ["cups", "Flexiv", "50 mm", "120 mm", "87 / 102 mm", "yes (11°)"],
          ["piggy bank", "UR5", "51 mm", "81 mm", "165 / 56 mm", "yes (13°)"],
          ["piggy bank (2)", "UR5", "55 mm", "87 mm", "51 / 170 mm", "yes (12°)"],
          ["open microwave", "Flexiv", "137 mm", "151 mm", "139 mm", "contact only"],
          ["button", "Franka", "39 mm", "45 mm", "339 mm", "forced"],
          ["tap", "Flexiv", "82 mm", "105 mm", "236 mm", "forced"],
          ["close microwave", "Flexiv", "94 mm", "147 mm", "–", "target not found"]],
      col_w=[2.3, 1.4, 1.6, 1.6, 3.2, 2.2], size=14, row_h=0.39)

s = new_slide("What limits robot accuracy")
table(s, [["test", "result"],
          ["same real episodes, sensor depth vs Depth Anything (20 frames, 5 views)", "15 vs 17–19 mm: depth adds 2–5 mm"],
          ["camera self-calibration on the FITTED robot (no recorded joints)", "−1 to −4 mm"],
          ["camera refinement WITH recorded joints (deck 2's 2.8 mm)", "privileged: not used here"],
          ["fit vs robot at its true joints: agreement with the masks", "equal (0.43–0.77): images can't resolve more"],
          ["real gripper meshes (Robotiq 2F-85, AG-95)", "no change"],
          ["13 instead of 7 keyframes", "no change in accuracy; completion needs less change"]],
      col_w=[7.6, 4.7], size=16, row_h=0.6)
text(s, "joint-free floor on real RH20T ≈ 13–15 mm; planner samples 37–137 mm (real frames): limited by\n"
        "4 views at 576×320, arms cut off at the image edge, and masks that include cables / mounts", 0.6, 5.7, 12.2, 1, size=18)

s = new_slide("Not done")
text(s, "• Human demos (13 samples): hand = a point; needs a hand model (MANO licence)\n"
        "• Doors / taps: contact only; part motion not modelled\n"

        "• Button / tap predictions never reach the target: completion forces the action (flagged by\n"
        "  the silhouette drop 0.66 → 0.41)", 0.6, 1.3, 12.3, 5, size=22)

for sl in ALL:
    autoplay(sl)
out = HERE / "planner_3d.pptx"
prs.save(out)
print("wrote", out, len(prs.slides._sldIdLst), "slides")
