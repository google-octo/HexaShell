# pick_common_sense

## Judging
- Identify the single tabletop object that satisfies the functional, situational, or gift need in
  `robot.task.instruction`, grasp it with the instructed arm (or the same-side arm `y >= 0` left,
  `y < 0` right when no arm is named), and hold it lifted clear of the table (`dz >= 0.18 m`).
- Keep the idle arm untouched at home; a tight per-stage step window ends the episode early if
  pickup and full lift are not completed briskly in `1..2` turns (2 eps).

## Flow
1. Inventory all tabletop objects from the start `head`, `left_wrist`, and `right_wrist` pictures
   first; when bottle labels or small items look ambiguous, inspect zoomed crops (`zoom=3`,
   `tile=True`, 0 steps) to match every clause of `robot.task.instruction` (e.g., an actual fruit
   to eat vs. a milk-tea or pill bottle, or a juice drink bottle when thirsty) (2 eps, 24 demos).
2. Localize the chosen object via `robot.find` and `robot.measure`. If `max(thing.size[:2]) > 0.20`
   (arm or background mask merge), pass `[head_mask, wrist_mask]` or refine from the active wrist
   camera hovering `0.10 m` above `thing.top` (`pitch` in `[90, 75]`, `roll=0`; check `dr.ok` on
   hover, grasp, and lift first, leaning `waist` if needed) (2 eps).
3. Align `yaw` (`0` on round fruits, `thing.grip_yaw` across the narrow width of bottles/boxes),
   descend to `grasp_z`, call `robot.gripper(arm, 'close')`, lift straight up at the exact same
   `(pitch, yaw, roll)` via `by=(0, 0, 0.22)` (normal speed, NOT `gentle=True`), call
   `robot.wait(25)`, and check `head` plus the opposite wrist view (2 eps, 24 demos).

## Verified parameters
- Round fruits (`height ~ 0.06..0.07 m`): grasp slightly below the equator at
  `grasp_z = thing.on_z + 0.38 * (thing.top - thing.on_z)` (`~0.020..0.024 m` above `on_z`) with
  `pitch=90, yaw=0, roll=0` so smooth spheres do not pop downward out of the pads (2 eps, 24 demos).
- Tall bottles (`height > 0.11 m`): align `yaw = thing.grip_yaw` and grasp at mid-body
  `grasp_z = thing.on_z + 0.45 * (thing.top - thing.on_z)` (`~0.055..0.070 m` above `on_z`), never
  near the tapered cap/neck; thin flat items use `thing.on_z + 0.010` with `contact=True` (2 eps).
- Lift `dz = 0.20..0.24` m clears the sustained hold height with margin (24 demos, median `0.19 m`).

## Common failures and fixes
- Changing wrist `pitch` (`90 -> 60` deg) while lifting a round fruit levers it out of the jaws:
  keep `(pitch, yaw, roll)` fixed throughout grasp, lift, and `wait` (1 ep).
- False `holding` after tipping a tall bottle: shoulder occlusion in `head` and looking straight
  down at a fallen bottle in the active wrist view can mimic a grasp; verify `state()` gripper
  opening (`0.12..0.75`) and check the opposite wrist view to confirm table liftoff (1 ep).
- Slow `gentle=True` lifts late in a turn can clip the stage window: lift at normal speed (2 eps).

## Typical step costs
- Direct `1..2` turn localization, wrist-refined grasp, `0.22 m` lift, and `wait(25)` takes
  `110..165` steps, finishing well within the stage budget (24 demos, 2 eps).
