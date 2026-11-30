# straighten_object

## Judging
- Parse the active arm (`'left'` or `'right'`) and target tilted/lying beverage can or bottle from
  `robot.task.instruction`; keep the non-instructed arm untouched at home.
- Two sequential gated stages with tight per-stage step windows: (1) grasp and lift the named item
  with the instructed arm, then (2) stand it vertical on its flat base at its original `(x, y)`
  spot, open the gripper fully (`'open'`), and retract the hand clear without tipping it (2 eps).

## Flow
1. Segment the named can/bottle in `head` via `robot.find` and `robot.measure` to save `orig_x`,
   `orig_y` from `.center`, `table_z = thing.on_z`, and `cyl_len = max(thing.size)`. Inspect zoomed
   `head` and start wrist crops (`tile=True`, 0 steps) to locate the cap/pull-tab end (`top_uv`) vs
   flat/concave bottom (`base_uv`), back-project both via `robot.to_world('head', ...)`, and compute
   `yaw_b2t = math.degrees(math.atan2(top_pt.y - base_pt.y, top_pt.x - base_pt.x))` (2 eps).
2. Set arm-specific top-down `grasp_yaw` and camera-on-top horizontal placement angles so the cap
   lands at `+z` and the `9 cm` wrist-camera bracket stays on `+z` clear of the table (24 demos):
   - `'right'` arm: grasp at `pitch=90, yaw=yaw_b2t, roll=0`; place at `pitch=0, yaw=65, roll=0`.
   - `'left'` arm: grasp at `pitch=90, yaw=(yaw_b2t % 360) - 180, roll=0` (`180` deg opposite
     `yaw_b2t`); place at `pitch=0, yaw=-65, roll=180` (lean `waist` if `not dr.ok`) (24 demos).
3. Hover `0.08 m` above `.top` (`grip='open'`), refine `(orig_x, orig_y)` and `cyl_len` from
   `[head_mask, wrist_mask]`, descend to `table_z + 0.022`, close, lift straight to `table_z +
   0.18`, rotate at `(orig_x, orig_y, table_z + 0.18)` to the placement angles (`path='swing'`),
   lower vertically (`path='line', gentle=True, contact=True`) to `table_z + 0.5 * cyl_len + 0.004`,
   open fully, retract horizontally `-0.08 m` along `(-cos(yaw_place), -sin(yaw_place))`
   (`path='line'`) then `+0.05 m` up, `wait(20)`, and `look('head')` (24 demos, 2 eps).

## Verified parameters
- Top-down cylinder grasp holds cleanly at `table_z + 0.022` m (`opening ~ 0.39..0.47` on cans and
  tea bottles); verify `dry_run=True` `.ok` for `yaw_place` in `55..75` deg (`-75..-55` left)
  (24 demos, 2 eps).
- At pre-grasp hover (`pitch=90`), the cap/pull-tab points toward the upper edge of the active
  wrist image on both arms; confirm upright standing posture in `head` after release (24 demos).

## Common failures and fixes
- Grasping `'left'` at `yaw_b2t` instead of `(yaw_b2t % 360) - 180` inverts the can at `roll=180`,
  while `roll=0` drives the left camera bracket `-9 cm` below the wrist into the table; flipping
  `roll` by `180` deg mid-air flings the can out of the jaws: follow Step 2's exact rule (2 eps).
- Spending multiple `look`-only turns exhausts the second stage's tight step window: execute grasp,
  lift, swing, gentle place, open, and axial retract in `1..2` cells once ends are verified (2 eps).

## Typical step costs
- Full pick, mid-air `90 -> 0` deg pitch swing, gentle placement, open, and axial retract takes
  `190..250` steps across `2..3` turns (24 demos, 2 eps).
