# pick_block_color

## Judging
- Parse the active arm (`'left'` vs `'right'`) and target block color from
  `robot.task.instruction`; command only `arm` and keep the idle arm untouched at start with its
  gripper open (2 eps, 24 demos).
- Lifting one tabletop block of the requested color (even when plural `"blocks"` is used) and
  holding it steady ends the episode automatically; never call `finish()` early (2 eps, 24 demos).

## Flow
1. Parse `arm` and `color` from `robot.task.instruction`. Segment via
   `robot.find('head', f'{color} block')` (or `'block'` fallback), measure each mask with
   `robot.measure(m)`, and keep only tabletop blocks with `max(t.size) < 0.20` m (2 eps).
2. Verify mean RGB hue on `robot.image('head')` within each candidate mask (or inspect a zoomed
   `robot.look` crop around `m.box`) to separate close shades like `blue`/`cyan`/`purple` or
   shadowed `red`/`yellow` blocks across cubes, prisms, and cylinders (2 eps, 24 demos).
3. Test `(pitch, yaw)` reachability before moving: check `yaw` in `[t.grip_yaw, t.grip_yaw + 90,
   0, 30, -30]` and `pitch` in `[90, 75, 65]` (`roll=0`, `dry_run=True`), requiring `.ok` at both
   `t.top + 0.08` m and `grasp_z`; if none is `.ok`, lean `robot.waist(pitch_deg=12)` forward and
   re-measure `t` (2 eps).
4. Move to `t.top + 0.08` m (`grip='open'`), refine `t` with `robot.measure` once the active wrist
   camera is overhead, descend to `grasp_z = max(t.on_z + 0.015, t.top - 0.022)`, close
   `g = robot.gripper(arm, 'close')`, verify `g.holding`, lift `by=(dx, 0, dz)` with `dz = 0.23` m
   (`dx = -0.04` m if far forward), and hold via `robot.wait(30)` (2 eps, 24 demos).

## Verified parameters
- `grasp_z = max(t.on_z + 0.015, t.top - 0.022)` m with `roll=0` and `pitch=75..90` (demo median
  `52..66` deg on forward blocks) closes cleanly (`0.13..0.46` opening) (2 eps, 24 demos).
- Lift TCP at least `0.22..0.24` m above `t.on_z` (demo median `0.22` m); lifting only `0.15` m
  above `.top` left an episode running an extra turn until raised higher (2 eps, 24 demos).

## Common failures and fixes
- `dry_run=True` returns `Move` with `.ok == False` instead of raising `NotExecuted`: always check
  `r_pre.ok and r_grasp.ok` directly (never `try/except`), using `+90` deg cube yaw symmetry or
  `pitch=75` when `pitch=90` saturates wrist joints on forward blocks (2 eps).
- If `g.holding` is `False`, open the gripper, lift `0.08` m, inspect `head` and active wrist views
  via `robot.look`, and re-center from the wrist view before retrying (2 eps).

## Typical step costs
- One approach, wrist refinement, grasp, `0.23` m lift, and `wait(30)` sequence completes in
  `95..145` steps across `1..2` turns within the `1200`-step budget (2 eps, 24 demos).
