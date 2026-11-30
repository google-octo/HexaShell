# pick_object_type

## Judging
- Parse the active arm (`'left'` vs `'right'`) and superordinate category (`drinks`/`beverage`,
  `fruit`, `toys`, `stationery`, `tableware`, `cleaning tool`, `appliance`, `cosmetics`) from
  `robot.task.instruction`; move only `arm` and keep the idle arm untouched (2 eps, 24 demos).
- Lifting and holding **one** matching tabletop instance well above the table ends the episode
  automatically (even for plural prompts like `"drinks"` or `"toys"`) (2 eps, 24 demos).

## Flow
1. Parse `arm` and category from `robot.task.instruction`. Inspect the initial `head` and wrist
   views first (using `robot.look('head', grid=True, crop=..., zoom=2)` if needed) to identify the
   concrete visible member on the table (e.g. bottle/can for `drinks`, apple/peach/orange for
   `fruit`, block/Rubik's cube/car for `toys`, pen/marker for `stationery`) (2 eps, 24 demos).
2. Segment that specific object with a concrete color+shape query `robot.find('head',
   concrete_noun)` (or `at=px_uv`), check `mask.center` matches the visual item, and fuse multi-view
   `t = robot.measure(...)` (`max(t.size) < 0.25` m, reading `table_z` from lowest tabletop `on_z`
   so shadowed bottle bases do not overestimate `on_z`) (2 eps).
3. Check IK `.ok` via `dry_run=True` (`pitch=75..90`, `roll=0`; lean `robot.waist` if needed) and
   swing high to `t.top + 0.10` m (`path='swing'`, `grip='open'`) so tall bottles or cans are never
   knocked sideways during approach (2 eps, 24 demos).
4. Refine `(cx, cy)` from `head` + active wrist masks, descend along `'line'` to shape-matched
   `grasp_z`, close `g = robot.gripper(arm, 'close')`, confirm `g.holding`, lift straight up to
   `table_z + 0.24` m (`t.top + 0.16..0.20` m) keeping `pitch` constant, and `robot.wait(30)`
   (2 eps, 24 demos).

## Verified parameters
- Category members span `min_opening` `0.07..0.66` and heights `h = t.top - table_z` from `0.01` m
  to `0.18` m: grasp standing bottles/cans **below the cap/neck** on the body at `t.top -
  0.045..0.060` m; grasp round fruits at `table_z + 0.022` m (`pitch=90`); grasp flat pens/toys
  (`h < 0.04` m) at `table_z + 0.010..0.015` m (`yaw=t.grip_yaw`, `contact=True`) (2 eps, 24 demos).

## Common failures and fixes
- Generic `robot.find('head', 'bottle')` scored a toy car (`0.49`) above the real drink bottle
  (`0.47`), and pinching a bottle cap tips the bottle onto the table while stalling jaws at false
  `holding`: always confirm mask location visually, grasp below bottle shoulders, and keep `pitch`
  fixed during lift so round or heavy items do not slip out (2 eps).

## Typical step costs
- Visual grounding (`0` steps) plus high swing approach, line descent, grasp, `0.24` m lift, and
  `wait(30)` completes in `110..145` steps and `1..2` turns within `1200` steps (2 eps, 24 demos).
