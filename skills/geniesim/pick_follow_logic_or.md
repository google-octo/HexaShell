# pick_follow_logic_or

## Judging
- Parse the active arm (`'left'` vs `'right'`) and both disjuncts `A` and `B` (`"<A> or <B>"`) from
  `robot.task.instruction`; move only `arm` and leave the idle arm untouched (3 eps, 24 demos).
- Picking and holding **either** one valid `A` target **or** one valid `B` target satisfies the
  task and ends the episode automatically; never try to pick both items (3 eps, 24 demos).

## Flow
1. Parse `arm` and clauses `A`, `B` (superordinate categories like `toy`, `stationery`, `beverage`,
   `fruit`, `cosmetics`, `cleaning tool`, `appliance`, or color/shape terms like `blue`/`green
   item`, `cube`/`triangular`/`rectangular block`) from `robot.task.instruction` (3 eps, 24 demos).
2. Inspect the start `head` and wrist pictures first (attaching a zoomed `robot.look('head',
   crop=..., zoom=2)` if needed) to inventory visible tabletop objects and map `A` and `B` to
   concrete visible nouns (e.g. `'red block'`/`'Rubik cube'` for `toy`, `'green pen'` for
   `stationery`, `'green can'`/`'bottle'` for `beverage`, `'sponge'` for `cleaning tool`,
   `'mouse'` for `appliance`, `'apple'` for `fruit`) (3 eps, 24 demos).
3. Usually only one clause is present on the table; if both `A` and `B` appear, choose whichever
   valid object is unambiguous, unoccluded, `< 0.08` m wide, and closer to `arm`'s side (`+y` left,
   `-y` right). Segment via `robot.find('head', concrete_noun)` and measure `t = robot.measure(m,
   cams=['head'])` (`max(t.size) < 0.20` m) (3 eps, 24 demos).
4. Verify IK `.ok` (`dry_run=True`, `pitch` in `[90, 75]`, `yaw=0` on round/cylindrical items else
   `t.grip_yaw`, `roll=0`), swing to `t.top + 0.10` m (`grip='open'`), optionally fuse ONLY an
   active-wrist mask whose single-cam `wt = robot.measure(wm)` has `max(wt.size) < 0.18` m and lies
   `< 0.06` m from `t.center` (keep `t` if `max(t_fused.size) > 0.20` m!), descend via `path='line'`
   omitting `pitch/yaw/roll`, close, lift `by=(0, 0, 0.23)`, and `wait(30)` (3 eps, 24 demos).

## Verified parameters
- Match `grasp_z` to height: `max(t.on_z + 0.035, t.top - 0.045)` m on standing cans/bottles,
  `max(t.on_z + 0.020, (t.top + t.on_z) / 2)` on fruit, and `max(t.on_z + 0.012, t.top - 0.022)`
  (`contact=True` if `< 0.03` m) on blocks, pens, or sponges (3 eps, 24 demos).
- Lift `>= 0.22..0.24` m above `t.on_z` (demo median `0.205` m) so completion fires on Turn 1
  (3 eps, 24 demos).

## Common failures and fixes
- Blindly fusing idle-wrist or unverified wrist `find()` masks merged a `0.95` m background object
  and pulled `.center` `0.48` m off the table: never include idle-wrist masks, and require
  `max(wt.size) < 0.18` m and `< 0.06` m XY agreement before fusing with `head` (3 eps).
- Querying SAM 3 with raw `'A or B'` strings wastes calls: pick one concrete noun visually (2 eps).

## Typical step costs
- Visual inventory (`0` steps) plus single-target approach, size-guarded refine, grasp, `0.23` m
  lift, and `wait(30)` takes `100..140` steps in `1..2` turns within `1200` steps (3 eps, 24 demos).
