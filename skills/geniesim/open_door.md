# open_door

## Judging
- Facing the robot at `x ~ 0.78 m` is a closed door hinged on its left, with a horizontal
  lever handle on its right (`y ~ -0.31 m`, `z ~ 1.04 m`, shaft pointing right from pivot).
- Done when the right arm unlatches the handle downward, pushes the door forward to
  `x ~ 0.87-0.89 m`, opens, and backs off.

## Flow
1. Pre-grasp in front of the lever: `robot.goto('right', (0.65, -0.32, 1.06), pitch=0, yaw=0,
   roll=-90, path='swing')`, then `robot.look()` and `robot.to_world('right_wrist', u, v)` to
   locate the shaft (~5 cm closer in `x` than the panel) and its left pivot (1 ep).
2. Move straight onto the shaft 4-6 cm right of the pivot (`x ~ 0.74-0.76`, `y ~ -0.26..-0.32`,
   `z ~ 1.04`, `pitch=0`, `yaw=0..15`, `roll=-90`) and `robot.gripper('right', 0)` (20 demos).
3. Unlatch by rotating `roll` to `-115..-135` while lowering `z` by 3-6 cm (`z ~ 0.98-1.01`)
   around the pivot with `contact=True` (20 demos, 1 ep).
4. Keep the downward roll and push `+x` 10-14 cm (`x ~ 0.87-0.89`, `yaw ~ -10..10`,
   `contact=True`), then `robot.gripper('right', 1)` and back off 5-10 cm in `-x` (20 demos).

## Verified parameters
- Right grasp TCP median `(0.764, -0.307, 1.021)`, `x` 0.737-0.879, `y` -0.340 to -0.264,
  `z` 0.971-1.066; angles median `(6.4, 3.9, -100.9)` deg; min opening 0.09-0.13 (20 demos).
- Push release at `x = 0.83-0.89 m` succeeded with upright waist (`pitch=0, yaw=0`) (20 demos).

## Common failures and fixes
- Text queries `'door handle'`/`'doorknob'` match background handles at head image edges
  (`u < 180` or `u > 500`); select the door lever near head `u ~ 450-510` and confirm the ~5 cm
  depth step from panel (`x ~ 0.79`) to bar (`x ~ 0.74`) on `right_wrist` (1 ep).
- Targets past `x ~ 0.90 m` fail upright IK, and `robot.waist` rejects `abs(pitch) >= 25` deg;
  pushing to `x ~ 0.87-0.89 m` suffices, or keep waist pitch within `[-20, 20]` deg (1 ep).

## Typical step costs
- Budget 450 steps: 133 steps used—pre-grasp 32, grasp + turn + push 60, release + retreat 41
  (1 ep); demos span 226-575 frames, median 352, including full return home (20 demos).
