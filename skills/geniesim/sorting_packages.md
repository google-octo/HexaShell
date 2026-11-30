# sorting_packages

## Judging
- Grab the named package on the left table (`+y`, waist starts at `yaw_deg=90`) with `right`,
  turn waist right to the scanner (`+x`), place it on the black pad with barcode facing `+z`
  (`Inside` + `Upright`), re-grasp with `right`, turn waist further right (`-y`) to drop it in
  the target bin, then return waist (`yaw_deg=90`) and both arms to start posture.

## Flow
1. Find the named package on the left table (`z ~ 0.77`, `x ~ 0.25-0.39`, `y ~ 0.55-0.62`).
   Move `right` above (`pitch=75`, `yaw=64..120`), re-measure with `right_wrist`, check which
   face has the white barcode, pick at `z ~ 0.79-0.81`, and lift to `z ~ 1.00` (1 ep, 20 demos).
2. Call `robot.waist(yaw_deg=0)` (`15` to `-2` in 20 demos) to face the scanner and measure the
   black pad (`center ~ (0.60-0.66, -0.08, 0.81)`, `top ~ 0.825`: 1 ep).
3. Pick wrist `roll` (`0`, `90`, `-90`, or `180`) so the barcode points `+z`, place on the pad
   (`z ~ 0.84-0.87`, `pitch=10..28`), open, then re-measure (`head` + `left_wrist`), grasp with
   `right` (`pitch=0..25`, `yaw=-22..26`), lift, and turn `robot.waist(yaw_deg=-55)` (20 demos).
4. Measure the bin (`x ~ 0.14-0.25`, `y ~ -0.73..-0.89`), move `right` over it (`z ~ 0.98-1.14`,
   `pitch ~ -13..0`, `yaw ~ -50..-67`), open to drop, then call `robot.waist(yaw_deg=90)` and
   `robot.home('both')` with open grippers (20 demos).

## Verified parameters
- Left-table pick: `pitch=90` saturates wrist joints (19 mm error); `pitch=60..80`,
  `yaw=64..127`
  reaches cleanly, demo median TCP `(0.30, 0.59, 0.80)` (1 ep, 20 demos).
- Scanner pad place: TCP `(0.54-0.72, -0.05..-0.24, 0.84-0.87)` gave `Inside=1.0` and
  `Upright=1.0` when barcode roll faced `+z` (1 ep, 20 demos).
- Bin drop: waist `yaw_deg` `-36` to `-71`, TCP `(0.15-0.24, -0.73..-0.89, 0.98-1.14)` (20
  demos).

## Common failures and fixes
- Spending 10+ replies on dry-run IK grid sweeps hits `turn_limit` mid-episode (0.67 progress:
  1 ep): check at most 3-5 poses and chain pick/turn or grasp/turn/drop per reply.
- Arbitrary placement roll fails `Upright`: verify the barcode face normal points `+z` first;
  turn waist to `-50..-70` before measuring the bin so `head` sees it clearly (1 ep, 20 demos).

## Typical step costs
- Budget 3600 steps; demos span 577-1878 frames, median 888 (20 demos). Pick + turn ~140-200
  steps, scanner place + re-grasp ~200-350, bin drop + return home ~200-300 (1 ep, 20 demos).
