# hold_pot

## Judging
- Grasp both side handles of the round pot (~18 cm wide, ~11 cm tall) on the left counter,
  lift it upright, carry it to a stove burner (`x ~ 0.72, y ~ -0.05`), set it down upright on
  the grate (`z ~ 0.89`), and open both grippers (`LiftUp`, `InBBox`, `Upright`).

## Flow
1. Measure pot and stove, crop `head`, and pick <10 `robot.to_world` points for the two wire
   handles (~30 cm apart) and burner center (1 ep). Never run huge `to_world` pixel loops.
2. Open both grippers (`0.8`). Move `8-10 cm` above the handles with inward-yawed low-pitch
   poses (`left: pitch 27, yaw -66, roll 102`; `right: pitch 10, yaw 90, roll 78`) so the
   right arm crosses easily to `y > 0` (20 demos).
3. Lower to handle height (`z ~ 0.95-0.98`), close both (`robot.gripper('both', 0.0)`), and
   confirm wire capture via wrist `look` (thin wire may read closed/empty) (1 ep, 20 demos).
4. Lift together (`by=(0, 0, 0.12)`) to `z ~ 1.08-1.10` to clear the stove grates (20 demos).
5. Carry bimanually over the burner (`left ~(0.71, 0.13, 1.08)`, `right ~(0.76, -0.18, 1.08)`),
   letting right yaw relax toward `40-55` deg over the stove (20 demos).
6. Lower onto the grate (`z ~ 1.04-1.05`), open both grippers, and lift clear (20 demos).

## Verified parameters
- Handle grasps (20 demos): left TCP median `(0.555, 0.437, 0.954)` at `(pitch 27, yaw -66,
  roll 102)`; right TCP median `(0.584, 0.130, 0.978)` at `(pitch 7, yaw 91, roll 78)`.
- Burner release (20 demos): left TCP `x 0.70-0.75, y 0.12-0.14`, right TCP `x 0.75-0.79,
  y -0.20 to -0.17`, `z 1.04-1.07`, waist kept neutral (`pitch 0, yaw 0`).
- Counter `z ~ 0.85`, handle bars `z ~ 0.95-0.98`, stove grate `z ~ 0.88-0.89` (1 ep).

## Common failures and fixes
- Steep top-down poses (`pitch 65-90, yaw 0, roll 0`) fail IK when the right arm crosses to
  `y > 0` or reaches `x > 0.70` at `z = 1.12` (1 ep): use low-pitch inward-yawed poses
  (`pitch 10-30`, `yaw_L ~ -65`, `yaw_R ~ +85` at pick and `+45` at stove) (20 demos).
- `pitch 65-70, yaw 0` hit the rim (`BLOCKED` at `z = 0.993`) or missed the outer handle bars
  (1 ep): match demo roll (`80-105` deg) and inward yaw around the side loops (20 demos).
- Burning the 16-turn limit on pixel-grid `to_world` scans and IK sweeps (1 ep): sample <10
  targeted pixels and `dry_run=True` at most 1-2 candidate poses.

## Typical step costs
- Budget 1800 steps. Demos take 428-1022 steps (median 713, 20 demos): grasp 230-445, carry
  and place 200-340, retract 100-200. Bimanual approach+close took ~100 steps (1 ep); keep
  execution within 6-9 turns (untested).
