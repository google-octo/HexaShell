# pick_block_number

## Judging
- Parse the active arm (`'left'` vs `'right'`) and target digit (`0..9`) from
  `robot.task.instruction`; move only `arm` and keep the idle arm untouched at start with gripper
  open (2 eps, 24 demos).
- Lifting the matching numeral block cleanly above the table and holding steady ends the episode
  automatically; never trust SAM 3 digit text alone or call `finish()` early (2 eps, 24 demos).

## Flow
1. Parse `arm` and target numeral `N` from `robot.task.instruction`. Call `robot.find('head',
   'block')` and attach a zoomed `robot.look('head', grid=True, crop=..., zoom=3)` crop over the
   block cluster to visually read every 3D numeral shape or top-face digit (2 eps, 24 demos).
2. Disambiguate `6` vs `9` and rotated digits (`2`/`5`, `1`/`7`) by checking stem-vs-loop geometry
   and the full tabletop digit set across `head` and wrist views; then localize the confirmed block
   at its pixel centroid `px_uv` via `robot.find('head', f'{color} block')` or `robot.find('head',
   at=px_uv)` and measure `t = robot.measure(mask)` (`max(t.size) < 0.20` m) (2 eps, 24 demos).
3. Measure neighbor blocks within `0.10` m of `t.center` and pick a reachable `(pitch, yaw)`
   (`dry_run=True` checking `.ok` with `pitch` in `[90, 75]`, `yaw` in `[t.grip_yaw, 0, 90, -45,
   45]`, `roll=0`) whose closing axis (`yaw + 90` deg) clears adjacent blocks by `> 0.05` m (2 eps).
4. Approach `t.top + 0.09` m (`grip='open'`), refine `t` from `head` + active wrist view, descend
   to `max(t.on_z + 0.015, t.top - 0.024)` over solid material, close `g = robot.gripper(arm,
   'close')`, verify `g.holding`, lift `by=(0, 0, 0.23)` (`>= t.on_z + 0.24` m), and call
   `robot.wait(30)` (2 eps, 24 demos).

## Verified parameters
- Numeral blocks measure `0.05..0.065` m wide by `0.033..0.041` m thick (`min_opening` `0.24..0.49`,
  median `0.39`); `max(t.on_z + 0.015, t.top - 0.024)` m at `roll=0` holds well (2 eps, 24 demos).
- All `24` demos lifted `>= 0.20` m (median `0.21..0.22` m); lifting only `0.15` m above `.top`
  stalled completion for `3` extra turns until raised `0.24` m above `t.on_z` (2 eps, 24 demos).

## Common failures and fixes
- Tight clusters (`< 0.09` m spacing) cause `t.grip_yaw` to clip neighbors: switch `yaw` (`0`
  closes along `y`, `90` along `x`) so open jaws straddle empty table space (2 eps).
- On hollow or curved numerals (`0`, `6`, `8`, `9`), if `g.holding` is `False`, inspect the wrist
  view and shift `(cx, cy)` onto the solid loop/stem wall rather than the central hole (24 demos).

## Typical step costs
- Zero-step zoomed visual reading plus one approach, wrist refine, grasp, `0.23` m lift, and
  `wait(30)` completes in `95..140` steps and `2` turns within `1200` steps (2 eps, 24 demos).
