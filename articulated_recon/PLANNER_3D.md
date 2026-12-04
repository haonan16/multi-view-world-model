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
