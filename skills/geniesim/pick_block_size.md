# pick_block_size

## Judging
- Parse the active arm (`'left'` vs `'right'`), size target (`largest`/`biggest` vs `smallest`),
  and optional color/shape filter from `robot.task.instruction`; keep the idle arm untouched at
  home (2 eps, 24 demos).
- Lifting the true 3D extremum block among all matching tabletop candidates and holding steady ends
  the episode automatically; never judge size from perspective pixels alone (2 eps, 24 demos).

## Flow
1. Parse `arm`, extremum (`largest` vs `smallest`), and optional color/shape filter from
   `robot.task.instruction`, then inspect `head` to count all visible candidate blocks on the table
   (blocks may all share one color or span multiple colors) (2 eps, 24 demos).
2. Segment candidates via `robot.find('head', prompt)` (`f'{color} block'` if filtered, else
   `'block'`); if patterned tablecloths cause `find('head', 'block')` to miss visible blocks, call
   `robot.look('head', grid=True)` and measure every visible candidate via `robot.measure(('head',
   px_uv))` or per-color `find` so zero tabletop blocks are omitted (2 eps).
3. Discard non-block background masks by keeping only tabletop items with `max(t.size) < 0.20` m
   and consistent tabletop `t.on_z`, then rank 3D volume `t.size[0] * t.size[1] * t.size[2]`
   (and `max(t.size[:2])`) across all valid candidates to select `target` (2 eps).
4. Check IK `.ok` via `dry_run=True` (`pitch` in `[90, 75]`, `yaw` in `[target.grip_yaw,
   target.grip_yaw + 90, 0]`, `roll=0`; lean `robot.waist(pitch_deg=12)` if needed), approach
   `target.top + 0.08` m (`grip='open'`), refine from the active wrist view, descend to `grasp_z`,
   close, verify `g.holding`, lift `by=(0, 0, 0.08)` then `by=(-0.05, 0, 0.16)` at `pitch=75` if
   far forward (or `by=(0, 0, 0.23)` when `.ok` at `pitch=90`), and `robot.wait(30)` (2 eps).

## Verified parameters
- Candidate cubes span `~0.03` m (`min_opening` `0.13..0.23`) to `~0.062` m (`0.30..0.44`): descend
  to `max(target.on_z + 0.012, target.top - 0.020)` (`contact=True`) on tiny blocks and
  `max(target.on_z + 0.018, target.top - 0.025)` on big blocks, lifting `0.23` m (2 eps, 24 demos).

## Common failures and fixes
- `find('head', 'block')` or `'yellow block'` often segments the `1.1` m background wooden panel at
  the left border (`max(t.size) > 1.0` m), causing unfiltered `max` to pick furniture and raise
  `NotExecuted`: always enforce `max(t.size) < 0.20` m before ranking (2 eps).
- Straight vertical lifts to high `z` on far-forward blocks with `pitch=90` saturate wrist joints:
  lift `by=(0, 0, 0.08)` first, then pull `dx = -0.05` m closer via `by=(-0.05, 0, 0.16)` at
  `pitch=75` (2 eps).

## Typical step costs
- Measuring all candidates (`0` steps) plus approach, grasp, two-stage lift, and `wait(30)` takes
  `95..135` steps across `1..2` turns within the `1200`-step budget (2 eps, 24 demos).
