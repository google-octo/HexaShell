# scoop_popcorn

## Judging
- Right hand starts holding a red scoop (`opening=0.14`), popcorn pile at right/center, bucket
  at left (`y` +0.15 to +0.25). VLM checks at end that popcorn is poured inside the bucket.

## Flow
1. Right gripper already holds the scoop (~1.3 cm handle); keep left arm parked near home
   (`(0.60, 0.28, 1.17)`) and do not open the right gripper (20 demos, 1 ep).
2. Locate the popcorn pile and bucket mouth via `robot.look` + `robot.to_world` from `head`
   (single-view `right_wrist` bucket centers are occluded) (1 ep).
3. Dip the scoop into the near side of the pile: right TCP `x` 0.68-0.75, `y` -0.26 to -0.15,
   `z` 1.09-1.12, `pitch=6..13, yaw=39..51, roll=-18..3` (`contact=True`) (20 demos).
4. Push 4-7 cm into the pile while curling `pitch` to `-10..-23` to retain kernels, then lift
   smoothly to `z` 1.26-1.32 (20 demos).
5. Move over the bucket (`x` 0.56-0.62, `y` -0.05 to +0.10, `z` 1.26-1.32, `yaw` 80-88), tilt
   `roll`/`pitch` to pour kernels inside, retract clear, and verify with `robot.look` (20
   demos).

## Verified parameters
- Start right TCP: `(0.58-0.62, -0.28 to -0.24, 1.15-1.21)`, `opening=0.142` (20 demos, 1 ep).
- Scoop lowest TCP: median `(0.730, -0.208, 1.102)` (`x` 0.63-0.77, `z` 1.086-1.131), median
  angles `pitch=10.5, yaw=39.3, roll=-3.4` (20 demos).
- Carry/pour peak TCP: `x` 0.56-0.72, `y` -0.27 to +0.02, `z` 1.26-1.32, `yaw` 55-88 (20 demos).

## Common failures and fixes
- Reaching `x >= 0.89` raises `NotExecuted` (IK off by 24.5 mm): keep scoop `x <= 0.78` (1 ep).
- `find('scoop')` on `head` returns `[]`; query `'red scoop'` or use the known pre-grasped TCP
  pose instead of spending turns searching (1 ep).
- Blind multi-scoop loops exhausted all 900 steps and ended `BLOCKED` on the bucket at
  `(0.64, 0.16, 1.16)`: inspect with `robot.look` after 1-2 clean pour cycles (1 ep).

## Typical step costs
- Budget 900 steps; demos take median 748 frames (570-1338) (20 demos). One scoop-and-pour
  cycle takes ~150-220 steps (12-35 steps per `goto`); run 1-2 verified cycles (1 ep).
