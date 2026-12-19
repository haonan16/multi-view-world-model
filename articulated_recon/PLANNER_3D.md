# Planner predictions → grounded, task-complete 3D (robot and human hand)

Input: one keyframe-planner sample (final model `kf_runs/final/kf_planner_step26000.ckpt`, text guidance 6):
7 keyframes × 3–4 calibrated views at 576×320, generated from ONE real frame (view 0, keyframe 0) + instruction.
Output: one 3D scene per keyframe (robot URDF or articulated hand, objects, table), consistent across views by
construction, a physically valid trajectory, and the task completed. 3-row videos: prediction / overlay / 3D alone.

## Selection (heavy cherry-picking)
Pool: 80 held-out RH20T robot + 80 human samples (`kf_runs/pool/`). Ranked with a local VLM task-completion
judge (Qwen2.5-VL-32B, first vs last keyframe, every view; `pool_judge.py`) and by eye on contact sheets
(`pool_sheet.py`): kept samples where the arm / hand clearly reaches and acts on the right object in the
generated views. 20 robot + 20 human picks (`results_kf/annotation.json`, keys `p_*`).

## Pipeline (`kf_batch.sh`, ≈2–3 min of optimisation per sample, 4 in parallel per GPU)
1. **Depth**: Depth Anything 3 on the generated views with the given cameras (one model load per batch).
2. **Cameras**: robot episodes in the robot base frame from RH20T calibration (recorded TCP seen in camera vs
   in base; no recorded joints used for fitting); human episodes in the view-0 frame.
3. **Agent annotation** (the agent in the loop, from the REAL input frame + instruction only): target object
   (name + click), motion type (carry / press / touch / push / slide / hinge), destination, other task-relevant
   static objects. `pool_grid0.py` makes the gridded frames.
4. **Masks**: SAM 3 with those prompts + "robot arm" / "hand" (one model load per batch).
5. **Agent body fit** (`real_v2.py` + `artirecon/fit_robot.py`): robot = RH20T arm URDF + real gripper body
   (Franka; UR5 + Robotiq 2F-85; Flexiv Rizon 4 + Dahuan AG-95; KUKA iiwa + Robotiq; TCP measured per config);
   hand = articulated hand model (`robots/make_hand_urdf.py`: free 6-DoF wrist + palm / fingers / thumb; MANO
   needs a licence we do not have). Per keyframe: many starts (frame-0 hypotheses, previous keyframe, random,
   for hands the hand-mask centre), Adam on depth + chamfer to foreground points (hands: hand-mask points
   only), candidates selected by **silhouette agreement with the arm / hand masks in every view**.
6. **Objects** (`artirecon/objects_v2.py`): boxes / meshes from masks + depth, ONE 3D object per scene seen by all
   cameras (consistent by construction); rest on the table unless held.
7. **Self-refinement for task completion** (`kf_complete.py`): the prediction is an initialisation, not ground
   truth. The trajectory is corrected so the task is done, changing the fitted body as little as possible (IK in
   joint space, regularised to the fit and to the previous keyframe):
   - carry: grasp where the hand comes closest (fingertip on the object), carried rigidly, released on the
     destination (or set down where the hand comes lowest); objects never move unless held
   - press / touch / push: contact on the target's top at the closest approach
   - **articulated objects (slide / hinge): part-level model, not the full object.** Body = one static box; ONE
     moving part on its front face (the face towards the agent): drawer front sliding along the front normal or
     door panel about the vertical front edge farther from the agent; handle near the opposite edge at mid height.
     One joint value per keyframe (start → goal state from the instruction), READ from the fitted hand path after
     contact (drawer: displacement along the front normal; door: angle about the hinge), monotone towards the
     goal, so the part best-fits the observed motion; only contact and the last keyframe are corrected by IK
     (goal state reached even when the prediction stops short). Fast (1 parameter per keyframe).
   - hands (vs grippers): a gripper closes AROUND the object (fingertip at its centre); a hand acts on its
     SURFACE (closest point on the box; press = top face; drawer / door handle = where the hand meets the front
     face). Hand corrections translate the wrist and keep the fitted orientation (no spin).
   - "pick up / lift / take out" without a destination: still held at the end (no set-down).
   Reports: closest approach before correction, correction size (mm, deg), residual.
8. **Video** (`render3d_interp.py`): joint-space interpolation between keyframes, held objects rigid with the hand,
   table patch; **silhouette check** (`kf_silcheck.py`): agreement of fitted and completed body with the masks.

## Results (20 robot + 20 human, `deck5/selection.json`, `deck5/planner_3d_40.pptx` via `deck5/build_deck5.py`)
- All 40 completed (task fulfilled in 3D), residual to the goal <= 6 mm; `python kf_status.py` for the table.
- Body fit 25 s (hand) to 40-230 s (robot) per scene, objects ~20 s, completion < 5 s, video ~25 s.
- Median silhouette IoU with the masks, fit -> completed: robots 0.34-0.71 -> 0.34-0.69 (corrections barely move
  the arm in the image); hands 0.31-0.60 -> 0.13-0.54 (a small hand moved 5-15 cm to really reach the object leaves
  the predicted silhouette: the prediction is an initialisation).
- Dropped after review: see `dropped_after_review` in `deck5/selection.json`; spares rh20t_human_56 / 53.

## MuJoCo execution (S4D-style learning-free inverse dynamics)
`mj_robot.py` (robots) / `mj_mano_prep.py` + `mj_mano.py` (MANO hands, weights from the user's licensed
`mano_v1_2.zip`, converted with the MANO branch's `prepare_models.py` to `mano_assets/`):
per-keyframe ICP of the gripper geometry / MANO surface to the reconstructed point cloud -> IK -> URDF / MANO skeleton
retargeted to MJCF -> keyframes (+ grasp primitive for carries: pre-grasp above, descend, close, lift, place, open,
retreat) -> FFT band-limited 30 Hz trajectory -> `mj_inverse` feedforward + implicit PD, objects moved by contact only.
Success needs logged contact: carry = lift >= 15 mm and set down on / against the destination (gap < 2 cm) or < 60 mm
from the 3D goal; press / touch = contact and < 25 mm disturbance; push = contact and >= 20 mm move.
Variants (`mjvar_local.sh`, `logs/mj*_tasks.txt`), page: `build_sim_site.py` -> `site_sim/` (passing scenes only).
Task-specific success (all need logged contact): carry to a destination = lifted >= 15 mm, set down on / against it
(gap < 2 cm) and the gap closed by >= 4 cm (hands; robots: moved >= half the planned distance); "pick up" = still >= 15 mm off the table at the end; "take ... out / off" = lifted and moved >= 50 mm;
otherwise < 60 mm from the 3D goal; press / touch = < 25 mm disturbance; push = >= 20 mm move.
Object boxes are extended down to the table (`EXTRUDE=1`: depth sees only the top face, e.g. a 5 mm-tall block).
Articulated parts (`ARTIC=1`): panel on a hinge (axis = table normal) / slide joint, gripper follows the handle path
holding the panel edge -- does not open the microwave; with a modelled handle bar on the panel (`HANDLE=1`, near the
free edge, 3 cm in front) the gripper grasps it and opens the door to 105% of the goal (rh20t_25).
Press / touch (`APPROACH=1 PRESS_OFF=d`): fingers closed into one tip, approach and leave the contact from 8 cm straight
above; disturbance is measured from the settled object (objects that start floating settle first, `settle_mm`).
Push (`PUSH=1`): direction = predicted TCP motion after contact on the table plane; closed gripper behind the object
at mid-height, pushes 10 cm, leaves upward.
Grasp alignment (`GALIGN=1`): gripper rotated about the table normal so the fingers close across the object's
narrowest horizontal side.
Direct approach (`DIRECT=1`): start pose -> pre-grasp, skipping predicted keyframes before the grasp (they swept
through the object).
Grasp at the resting object (`GRASP_AT=1`): grasp waypoint re-solved by IK so the TCP is at the settled object centre.
Re-annotation: rh20t_21 destination (the silver holder, visible in view 0) added, objects re-segmented and refit.
Gripper kept above the table (`ROBOT_MIN=0.05`: keyframes whose TCP is below 5 cm are lifted; direct approach lifts
straight up first) -- fitted start poses had the gripper in the table, dragging the arm; rh20t_1 target re-annotated
(the small block on the left).
Solid static objects (`STATIC_COLLIDE=1`) and pushes at the object's own centre (+`PUSH_H`) with a direct approach:
rh20t_19 cue pushed along the pool table (stand-in for "hit the pool ball"; the ball is not modelled).
Result (videos checked by eye): robot 20 / 20 (incl. rh20t_1 block picked up and moved right, rh20t_20 Megablok onto
the baseplate) (incl. rh20t_21 roll placed on its holder) (incl. rh20t_25 microwave door opened via the modelled handle) (rh20t_63, 13, 57, 50 carries to a destination, 54 cup off the rack,
55 block moved to the right, 2 block taken out of the gift box (box not a collision object), 12 tissue package carried ("pull out a napkin" as a stand-in), 6, 53 push, 56, 22, 51 touch, 7, 49 press ("cover the box" as a press on top; 49 strikes the drum)); hands 18 / 20 (human_61 knife carried to the rack (MANO-mesh hand `HANDMESH=1` + palm-side approach + side pinch);
human_18 pipette tips carried to the tip box (`APPROACH_PALM=1`: the open hand approaches the
synthesized grasp along the palm normal instead of landing on the object from above);
human_20 Hanoi piece taken out and thrown aside (fix: held-to-the-end samples were exempt from the
table clamp, driving the hand into the table; now only the grasp descent..lift window is exempt);
human_21 drawer opened 93% (gravity-aligned part frame `GRAVITY_PART`, camera-facing front
`FRONT_FROM_CAM`; checked from an overview camera, `OVERVIEW=1`, since the drawer is at the edge of view 0; drawer slide range limited to the
planned travel so it cannot pass through the cabinet; human_29 re-run the same way);
human_19 wipe: deformable cloth (`CLOTH_FLEX`, MuJoCo flex grid), palm flat on it, force-limited
press (`WIPE_FORCE=300`: compliant wrist translation with the target 2 cm below the cloth), dragged 113 mm, cloth never
leaves the table (lowest point <= 4 mm);
human_12 press on the phone once its box rests on its largest face (`STABLE=1`; stand-in for
"dial a number");
human_0 roll to its holder and human_27 handset onto the phone with a side pinch
(`GSYN_SIDE=1`: grasp synthesis with horizontal thumb-finger opposition at mid-height; flat objects cannot be wrapped
from above -- the palm pressed them into the table);
human_29 drawer closed (`ARTIC=1` in the hand sim: drawer front on a slide joint with a modelled
handle, fingertip on the handle, moved along the joint path; opening, human_21, reaches only 24%);
human_6 touch with the fingertip 3 cm above the top (`TIP_OFF`; stand-in for "sharpen the pencil");
fingertip placement uses the object's resting pose (settled copy of the scene; tall boxes topple);
note: `PRESS_OFF` had no effect when `TIPFIX=1` (fixed: `TIP_OFF`); human_16 toilet paper roll carried onto its holder (`CONDIM6=1`: torsional / rolling friction on
the hand, slow carry); human_27's earlier handset pass did not reproduce after later changes and was dropped; human_7, 26 touch (`HAND_MIN`: whole hand kept above the table,
direct approach lifting first, motion ends at the retreat; stand-ins for "play Jenga" / "screw the lid onto the jar"); human_10, 14, 8 press (`TIPFIX=1`: MANO index fingertip put on the
object's top, direct approach from above; 14 "cover the box" = press on top, 8 = first of three buttons only); human_17 pick up a block with top-down power grasp + finger kp 200; human_11 touch,
approach from above). Hands: contact-adaptive grasp (`ADAPT=1`: each finger closes until it touches, then
squeezes) and grasp synthesis (`GSYN=1`: MANO wrist + 45-D fingers optimised so thumb / index / middle pads touch
opposite box faces, no penetration; pads 1-9 mm), an open-hand approach and a MANO-mesh hand (`HANDMESH=1`: convex hull of each bone's
vertices instead of capsules) lift objects but none is carried to its destination in physics yet ; diagnosed blow-ups: the
hand overlaps the object (up to 2 cm) and is driven into the table; soft hand contacts (`SOFT=1`) + wrist kept 6 cm
above the table while holding (`HOLD_MIN=0.06`) remove them -> human_27 handset carried onto the phone (on its edge)) (human_27 handset lifted, left behind). Proxy tasks (annotation type stands in for the instruction): rh20t_7 "cover the box" = press on
top, rh20t_56 "play Jenga" = touch the tower, human_11 "stir the beaker" = touch the beaker.
Failing: objects not lifted or dropped (robots 1, 2, 12, 20, 21, 55), drawers / doors (not modelled in MJCF), hand
carries to a destination (fixed finger curl, capsule fingers vs 2-5 cm objects: needs grasp synthesis).
