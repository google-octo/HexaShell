# sorting_packages_continuous

## Judging
- Four packages start on the left table (`+y` ~ 0.5-0.7, `z` ~ 0.76); a scanner pad sits in
  front (`+x` ~ 0.65, `y` ~ -0.08, `z` ~ 0.80) and a blue crate on the right (`y` ~ -1.02).
- Scan each package on the pad and place all four upright inside the blue crate within 6000
  steps.

## Flow
1. Start at `waist_yaw=90°` facing the left table (20 demos); measure packages (`z_on` ~ 0.76)
   with head + right wrist (1 ep). Keep the left arm parked high (`z` 1.23-1.32 m) (20 demos).
2. Right arm picks one package (`z` 0.78-0.82) at `pitch` 50-82°, `yaw` 75-130° (or `grip_yaw`),
   closes, checks `holding`, and lifts to `z` ~ 0.95-1.15 (20 demos, 1 ep).
3. Turn `robot.waist(yaw_deg=0)` (to `15°`). Place/orient on the scanner crosshair (`x` 0.59-
   0.72, `y` -0.24 to -0.05, `z` 0.84-0.87) with right `pitch` 0-28°, `yaw` -22 to 44° (20
   demos).
4. Re-grasp with right at `z` ~ 0.85 (`pitch` 0-25°), lift, turn `robot.waist` to `-36°..-71°`,
   and release upright over the crate (`x` 0.14-0.25, `y` -0.89..-0.73, `z` 0.98-1.14, `pitch`
   -13 to 0°, `yaw` -67 to -49°); return `waist` to `90°` and repeat (20 demos).

## Verified parameters
- Left-table right TCP median `(0.30, 0.59, 0.80)` (20 demos); `pitch=82, yaw=81` at `(0.311,
  0.507, 0.799)` held 3.9 cm (1 ep). Waist limits: `yaw` `[-175, 175]`, `pitch` `[-25, 25]` (1
  ep).
- Scanner pad center `(0.656, -0.084, 0.811)`, top `0.824`; crate floor `(-0.02, -1.07, 0.74)`,
  rim top `0.93` (1 ep).

## Common failures and fixes
- `pitch=90` at `y > 0.50` on the left table or on the front scanner fails IK (1 ep): lower
  `pitch` to 50-82° (left table) and 0-28° (scanner), and use the right arm throughout.
- `robot.waist(pitch_deg=35)` raises `NotExecuted` (1 ep): keep `pitch_deg=0` (20 demos).
- Hundreds of `dry_run` IK calls in one cell hit the 15-min timeout (1 ep): test <=10 poses and
  process one package per reply.

## Typical step costs
- Full demos take 577-1878 steps, median 888 of 6000 (20 demos); a 90° waist turn takes ~45
  steps and right pick + lift ~55-70 steps (1 ep).
