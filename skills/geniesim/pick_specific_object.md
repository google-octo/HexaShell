# pick_specific_object

## Judging
- Parse the active arm (`'left'` vs `'right'`) and exact target object or brand from
  `robot.task.instruction`; move only `arm` and keep the idle arm untouched (3 eps, 24 demos).
- Disambiguating the exact item among similar distractors, lifting it cleanly above the table, and
  holding steady ends the episode automatically; never call `finish()` early (3 eps, 24 demos).

## Flow
1. Parse `arm` and specific object name from `robot.task.instruction` (e.g. `Sprite`, `Coca-Cola`,
   `Fanta`, `Oolong tea`, `orange` vs `peach`/`lemon`/`apple`, `mouse`, `dishwashing sponge`,
   `paper cup`, `bowl`, `alarm clock`, `Rubik's cube`, or `Charmander figurine`) (3 eps, 24 demos).
2. Inspect `head` plus `left_wrist`/`right_wrist` angled views (attaching zero-step zoomed crops via
   `robot.look(..., crop=..., zoom=3)`) to verify brand labels, packaging color, or fine fruit/item
   features before moving (3 eps, 24 demos).
3. Segment the verified item in `head` using a concrete visual appearance query (`'green can'` for
   `Sprite`, `'orange fruit'` for `orange`) or `robot.find('head', at=px_uv)` on its confirmed pixel
   centroid, and measure `t = robot.measure(mask, cams=['head'])` (`max(t.size) < 0.25` m; only fuse
   active-wrist masks with `max(wt.size) < 0.20` m within `0.06` m of `t.center`) (3 eps).
4. Set `yaw = 0` on upright cans, bottles, and round fruits (`abs(t.size[0] - t.size[1]) < 0.03` m)
   and `yaw = t.grip_yaw` only on elongated flat items. Check IK `.ok` (`dry_run=True`, `pitch` in
   `[90, 75]`, `roll=0`), swing to `(cx, cy, t.top + 0.10)` (`grip='open', path='swing'`), then
   descend **omitting `pitch, yaw, roll`** via `robot.goto(arm, (cx, cy, grasp_z), path='line')`,
   close, check `g.holding`, lift via `by=(0, 0, 0.24)` (`path='line'`), and `wait(30)` (3 eps).

## Verified parameters
- Match `grasp_z` to `.size` (`min_opening` `0.06..0.59` across `24` demos): cans/bottles on main
  body at `max(t.on_z + 0.03, t.top - 0.045)` m (`yaw=0`); round fruits/cubes/clocks near equator
  `t.on_z + 0.022` m (`yaw=0`); low mice/sponges/figurines at `t.on_z + 0.010..0.015` m
  (`yaw=t.grip_yaw, contact=True, gentle=True`); wide open bowls/cups (`min(t.size[:2]) > 0.075` m)
  by pinching **one rim wall** (`min_opening ~ 0.06..0.11`, tangent `yaw`) (3 eps, 24 demos).

## Common failures and fixes
- Passing noisy `t.grip_yaw` near `+-90` deg on a standing cylinder (`-88` deg on `Sprite`) flipped
  wrist `roll` by `180` deg between hover and descent, triggering a `60`-step joint `swing` that
  swept the can off the table: always use `yaw=0` on cans/bottles and omit `pitch/yaw/roll` on
  `Descend` and `Lift` so `self.asked` keeps the exact hover wrist branch in straight `'line'`
  motion (3 eps).

## Typical step costs
- Zero-step visual verification plus swing hover, straight `'line'` descent, grasp, `0.24` m lift,
  and `wait(30)` finishes in `115..150` steps across `1..2` turns (3 eps, 24 demos).
