# 3. The robot API

| Call | Arguments & Return | Purpose |
| :--- | :--- | :--- |
| `robot.task` | property -> `TaskInfo` | Authoritative instruction, `step`, `step_limit`, start arm poses. |
| `robot.state()` | `() -> Status` | Current step budget and `.left` / `.right` `ArmStatus` (`at`, `angles`, `gripper`, `holding`). |
| `robot.mission_info()` | `(mission_id='mission_001', multi_order=True) -> dict` | Observable customer order manifest: SKUs, uppercase French titles, weights, aisles, tiers, waypoints, target bags (`Bag 1` / `Bag 2`), and authorized OOS substitutes. |
| `robot.look(cams='head', ...)` | `grid=False, crop=None, zoom=None, masks=None, fresh=False -> Picture` | Attach camera view(s) (`'head'`, `'left_wrist'`, `'right_wrist'`, `'overview'`, `'all'`). Supports `crop='shelf_center'` and `zoom=True` (`3x` high-res ROI crop around candidate/reticle for French OCR). |
| `robot.reticle(cam='head')` | `-> dict` | Detect emerald affordance reticle (`{'found', 'uv', 'pixel', 'xyz'}`). Treat as a region hint; confirm OCR and `measure()` before grasping. |
| `robot.find(cam='head', text=None, ...)` | `at=None, box=None -> MaskList` | Segment objects with SAM 3 (`robot.find()` defaults to `'head'` package query; `Mask.center` is **2-D pixel `(x, y)`**). |
| `robot.measure(target=None, ...)` | `-> Thing` | Reconstruct 3-D `Thing` in `base_link` (`Thing.center` is **3-D `(x, y, z)`**, `Thing.size` is `(L, W, H)`). Accepts `Mask`, `MaskList`, label `str`, or `None`. |
| `robot.to_world(cam, xy)` / `robot.to_pixel(xyz, cam)` | `-> Spot` / `(x, y)` | Convert between 2-D image pixels and 3-D `base_link` coordinates. |
| `robot.goto(arm, xyz=None, ...)` | `by=None, pitch=None, yaw=None, roll=None, grip=None, gentle=False, dry_run=False -> Move` | Shelf-safe whole-body IK motion in `base_link`. |
| `robot.gripper(arm, opening, ...)` | `gentle=False, max_force_n=None -> Grip` | `'open'` (`1.0`), `'close'`, or `0.0..1.0`. Pass `gentle=True` (or `0.54..0.56`) to enforce `F <= 12.0 N` clamp force. |
| `robot.squat(depth='deep', ...)` | `'deep' \| 'medium' \| 'stand'` -> `dict` | Active 3-joint Z-squat (`'deep'` lowers shoulders smoothly for shadowed Tier 1 bays; `'stand'` restores upright height). |
| `robot.gaze(yaw_deg=None, pitch_deg=None, target=None)` | `-> dict` | Aim neck camera (`pitch_deg=+24` pitches gaze downward onto bottom Tier 1). |
| `robot.waist(yaw_deg=None, pitch_deg=None)` | `-> dict` | Rotate upper-body waist yaw or lean pitch. |
| `robot.navigate(waypoint_id=None, ...)` | `standoff_xy=None, heading_deg=None, sku_id=None -> dict` | Drive AMR base to bay standoff. **Monotonic single-pass rule**: never revisit a previously exited aisle (`Aisle_10 -> Aisle_11`). |
| `robot.local_search(direction, radius_m=0.18)` | `direction in {'left','right'}, radius_m <= 0.30 -> dict` | Shift AMR base laterally (`<= 0.30 m`) to clear vertical shelf uprights before reaching. |
| `robot.orient_scan(arm='right')` | `delta_rad=1.15 -> dict` | Rotate wrist J7 `+1.15 rad` outside the shelf bay to scan the side-gusset EAN-13 barcode and read weight/DDM. |
| `robot.check_compliance(sku_id=None, ...)` | `observed_weight_g=..., expected_weight_g=..., expiry_valid=True -> dict` | Verify `±8%` weight tolerance and expiry validity. |
| `robot.place_bag(container_id='Bag 1', ...)` | `'Bag 1' \| 'Bag 2' \| 'single_bin'` -> `dict` | Route held item safely around the outer right flank above the target tote bag, open jaws (`1.0`) to release, and return to ready flank. |
| `robot.recover_oos(failure_reason=..., substitute_sku=..., escalate_to_human=True)` | `-> dict` | Record empty-bay OOS rupture recovery and retrieve observable substitute bay metadata. |
| `robot.reject_distractor(sku_id=None, ocr_text='', reason=...)` | `-> dict` | Reject a look-alike French packaging distractor with `0` arm extension steps. |
| `robot.home(arm='both')` / `robot.wait(n)` | `-> Homing` / `Waited` | Return arm(s) + torso to ready flank pose, or hold still for `n` steps. |
