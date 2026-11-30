# pick_billiards_color

## Judging
- Parse the active arm (`'left'` or `'right'`) and target billiard ball color (`red`, `yellow`,
  `green`, `blue`, `purple`, `orange`, `black`, etc.) from `robot.task.instruction`; leave the
  non-instructed arm untouched at home.
- Grasp a matching colored ball with the instructed arm, lift it clear of the table
  (`dz >= 0.18 m`), and hold steady within the tight stage step window (3 eps, 24 demos).

## Flow
1. Segment balls in `head` via `robot.find('head', f'{color} ball')` + `robot.find('head', 'ball')`,
   measure all tabletop balls (`max(t.size) < 0.10` m) to get `table_z = min(t.on_z for t in
   balls)`, and filter by median RGB on `pix = robot.image('head')[m.pixels]` (`m.pixels` is a
   boolean `(H, W)` array) excluding bright white (`R, G, B > 180`) number spots (3 eps).
2. Prefer vertical top-down `pitch=90`: test `dr.ok` (`dry_run=True`) at hover, grasp, and lift for
   `pitch=90`; if `not dr.ok` on far-forward balls, immediately lean the waist (`yaw_deg=20,
   pitch_deg=20` for `'right'`; `yaw_deg=-20, pitch_deg=20` for `'left'`), re-measure `balls`, and
   pick the first reachable `pitch` in `[90, 80, 75]` (`yaw` `0` or `90` for clearance) (3 eps).
3. Hover at `hover_z = ball.top + 0.09` (shifting hover `x` by `-(hover_z - grasp_z) *
   math.cos(math.radians(pitch))` when `pitch < 90` so the approach ray hits `(cx, cy, grasp_z)`),
   refine `(cx, cy, top)` from `[wrist_mask, head_mask]` while keeping `head`'s `table_z`, descend
   (`path='line', gentle=True`, omitting `pitch/yaw/roll`) to `grasp_z`, close, lift `by=(0, 0,
   0.21)`, and `wait(25)` (3 eps, 24 demos).

## Verified parameters
- Billiard balls (`diameter ~ 0.042 m`) hold securely at `grasp_z = max(table_z + 0.014,
  ball.top - 0.026)` (`opening ~ 0.30..0.40`); never use overhead wrist `on_z` (`+1.7 cm` high),
  which pinches near `ball.top` and lets smooth spheres pop out (3 eps, 24 demos).
- At `pitch=90`, `yaw=0` spreads fingers along `y` and `yaw=90` spreads fingers along `x`: pick
  whichever axis gives wider clearance to neighbouring balls (24 demos, 3 eps).

## Common failures and fixes
- Wasting turns inspecting `Mask` fields or skipping waist lean on far-forward balls burns the
  stage step window: index `robot.image(cam)[m.pixels]` directly, lean `waist` whenever `pitch=90`
  is `not dr.ok`, and always check `dr.ok` explicitly (never `try/except`) (3 eps).
- SAM 3 hue confusion (`'red ball'` scored purple `0.46` above red `0.45`): check RGB dominance on
  non-white interior pixels, allowing darker shadowed RGB in wrist views (2 eps).

## Typical step costs
- Turn-1 `m.pixels` color filtering, waist lean if needed, wrist `(cx, cy)` refine, `grasp_z` close,
  `0.21 m` lift, and `wait(25)` finishes in `115..165` steps in `1..2` turns (3 eps, 24 demos).
