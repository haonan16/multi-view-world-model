"""deck5/planner_3d_40.pptx: 20 robot + 20 human cherry-picked planner predictions -> grounded, task-complete 3D.
Media: deck5/media/<name>.mp4|.jpg (made here from results/real_v2/kf_p_<name>_pred_s1.0r24/overlay3_interp_complete.mp4)."""
import json, os, sys
from pathlib import Path
import imageio.v3 as iio
import numpy as np
HERE = Path(os.path.dirname(os.path.abspath(__file__)))
ROOT = HERE.parent
OLD = (ROOT.parent / "ego_world_model/ego_world_model_clean/articulated_recon/deck/build_deck.py")
src = OLD.read_text().split("# ---")[0]
src = src[:src.index("\n# ")] if "\n# " in src else src
exec(compile(src.split('\ndef autoplay')[0] + '\ndef autoplay' + src.split('\ndef autoplay')[1].split('\n\n\n')[0], "deck_helpers", "exec"))
HERE = Path(os.path.dirname(os.path.abspath(__file__))); ROOT = HERE.parent    # (the helpers redefine these)
M = HERE / "media"; M.mkdir(parents=True, exist_ok=True); globals()["M"] = M
A = json.load(open(ROOT / "results/kf/annotation.json"))
SEL = json.load(open(HERE / "selection.json"))          # {"robot": [...], "human": [...]}


def media(n):
    d = ROOT / "results/real_v2" / f"kf_p_{n}_pred_s1.0r24"
    f = d / "overlay3_interp_complete.mp4"
    if not f.exists():
        return False
    if not (M / f"{n}.mp4").exists():
        v = iio.imread(f)[:, ::2, ::2]
        iio.imwrite(M / f"{n}.mp4", v, fps=12, codec="libx264", macro_block_size=2)
        iio.imwrite(M / f"{n}.jpg", v[len(v) // 2], quality=85)
    return True


def vid(slide, name, y=1.1, max_w=12.6, max_h=5.1):
    im = iio.imread(M / f"{name}.jpg"); ar = im.shape[1] / im.shape[0]
    w = min(max_w, max_h * ar)
    return video(slide, name, (SW - w) / 2, y, w=w)


def table(slide, data, y=1.2, col_w=None, size=12, row_h=0.26, x=0.4):
    nr, nc = len(data), len(data[0]); col_w = col_w or [12.5 / nc] * nc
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


def info(n):
    d = ROOT / "results/real_v2" / f"kf_p_{n}_pred_s1.0r24"
    c = json.load(open(d / "complete.json")) if (d / "complete.json").exists() else {}
    m = json.load(open(ROOT / "real/v2" / f"kf_p_{n}_pred" / "meta.json"))
    sil = json.load(open(ROOT / "results/kf/silcheck.json")).get(f"kf_p_{n}_pred", {}) if (ROOT / "results/kf/silcheck.json").exists() else {}
    ap = [c.get(k) for k in ("approach_mm", "grasp_approach_mm", "release_approach_mm", "release_on_table_drop_mm") if c.get(k) is not None]
    jc = max(c.get("robot_change_fingertip_mm", [0]) or [0])
    return dict(task=m["task"].split("  [")[0], type=A.get("p_" + n, {}).get("type", "?"), status=c.get("status", "-"),
                approach=", ".join(f"{x:.0f}" for x in ap) or "-", change=f"{jc:.0f} mm" if c else "-",
                sil=f"{sil.get('fit', float('nan')):.2f} → {sil.get('completed', float('nan')):.2f}" if sil else "-",
                episode=m["episode"])


s = new_slide("Planner predictions → grounded, task-complete 3D")
text(s, "20 robot + 20 human-hand predictions of the final multiview keyframe planner (text guidance 6),\n"
        "heavily cherry-picked from 80 + 80 held-out RH20T samples (VLM task judge + by eye)\n\n"
        "Each: 7 keyframes x 3-4 calibrated views generated from ONE real frame + the instruction\n"
        "→ one 3D scene per keyframe (robot URDF / articulated hand, objects, table), multiview-consistent by\n"
        "construction, best fit to all views, then corrected until the task is done (the prediction is an\n"
        "initialisation, not ground truth)\n\nvideos: prediction · 3D overlaid · 3D alone (joint-space interpolation between keyframes)",
     0.6, 1.3, 12.2, 5.5, size=20)

s = new_slide("Pipeline (≈2–3 min optimisation per scene; agent in the loop)")
text(s, "1. Depth Anything 3 on the generated views (given cameras)   2. cameras: RH20T calibration (robot) / view 0 (human)\n"
        "3. agent annotation from the REAL input frame: target click + name, motion type, destination, other objects\n"
        "4. SAM 3 masks (agent, objects)   5. body fit per keyframe: robot URDF + real gripper (Franka, UR5+Robotiq,\n"
        "    Flexiv+AG-95, KUKA+Robotiq) or articulated hand (free wrist + palm / fingers / thumb); many starts,\n"
        "    depth + chamfer, candidate chosen by silhouette agreement in every view (robust to inconsistent views)\n"
        "6. objects: one 3D box per object seen by all cameras, resting on the table unless held\n"
        "7. self-refinement: IK corrections (minimal joint change) until the task is fulfilled:\n"
        "    carry = grasp at closest approach, rigid carry, release on destination; press / touch = contact;\n"
        "    articulated = part-level model (static body + one door / drawer part, 1 joint value per keyframe,\n"
        "    joint value read from the fitted hand path, goal state forced at the end, fingertip follows the handle)\n"
        "    hands: act on the object's SURFACE (closest point), corrections translate the wrist (no spin)\n"
        "8. video + silhouette agreement of the fitted and the completed body with the masks", 0.5, 1.2, 12.4, 5.8, size=16)

for grp in ("robot", "human"):
    for n in SEL[grp]:
        if not media(n):
            continue
        i = info(n)
        s = new_slide(f"{'Robot' if grp == 'robot' else 'Human'}: {i['task'][:60]}")
        vid(s, n)
        text(s, f"{n} ({i['episode'][-30:]}) · {i['type']} · closest approach before correction {i['approach']} mm · "
                f"max fingertip correction {i['change']} · silhouette fit → completed {i['sil']}", 0.4, 6.35, 12.5, 0.8, size=13, color=GREY)

for grp in ("robot", "human"):
    s = new_slide(f"Summary: {grp} ({len(SEL[grp])})")
    data = [["sample", "task", "type", "approach (mm)", "correction", "silhouette IoU fit → completed"]]
    for n in SEL[grp]:
        if (ROOT / "results/real_v2" / f"kf_p_{n}_pred_s1.0r24" / "fit.pkl").exists():
            i = info(n); data.append([n, i["task"][:44], i["type"], i["approach"], i["change"], i["sil"]])
    table(s, data, col_w=[1.9, 5.0, 0.9, 1.7, 1.0, 1.6], size=11, row_h=0.25)

for sl in ALL:
    autoplay(sl)
out = HERE / "planner_3d_40.pptx"
prs.save(out)
print("wrote", out, len(prs.slides._sldIdLst), "slides")
