# place_block_into_box

## Judging
- Instruction names which arm (`left` or `right`), the shaped block (~3.5 cm wide, ~4 cm tall),
  and the matching cutout hole on the yellow-lidded sorting box (lid `z` ~0.876 m).
- Ends via `EpisodeOver` once the instructed arm picks the block, drops it inside, and clears.
  Note: the `Inside` stage has a 400-step `StepOut` timer starting right after pickup (~step 100).

## Flow
1. Find the block and box from `head` (`robot.find`, `robot.measure`, `robot.look(grid=True)`),
   ignoring the large ~6500 px yellow box-lid mask when searching for a yellow block (5 eps).
2. Hover at `z` 0.89 m (`pitch=90, yaw=0`), refine block `xy` in wrist `robot.to_world` so the
   grasp is centered within 1-2 mm, lower to `z` 0.752-0.770 m, close, verify `holding`, and
   lift/carry over the box at `z` 0.94 m (5 eps, 20 demos).
3. From wrist `robot.to_world` (~0.7 mm/px) at `z` 0.94 m, sample red/yellow lid rim points for
   `lid_z` (~0.876 m) and fit the dark round hole center `(hx, hy)` on plane `z=lid_z` (3 eps).
4. Align TCP `xy` directly to `(hx, hy)` at `z` 0.94 m (do not subtract any held-block offset,
   as gripper self-masking blanks held-block depth), lower (`contact=True`) to `z` 0.898 m,
   open gripper, retract up, and `home` (3 eps).

## Verified parameters
- Table `z` 0.735-0.745 m; block top `z` 0.768-0.781 m; grasp TCP `z` 0.751-0.773 m (20 demos).
- Box lid `z` 0.874-0.877 m; round hole radius ~20.6 mm vs ~17 mm block (~3 mm gap: 5 eps).
- Vertical insert at `pitch=90, yaw=0` to TCP `z` 0.898-0.899 m dropped cleanly (2 eps); demos
  also release at `z` 0.916-0.931 m with `pitch` 38-65 deg (20 demos).

## Common failures and fixes
- Head-only hole `xy` hit the ~3 mm rim (4 eps): fit the dark hole pixels in the wrist view on
  plane `z=lid_z` at `z` 0.94 m before lowering (3 eps).
- Never try to measure or plane-project the held block in the wrist view: capsule self-masking
  blanks depth near the TCP and creates a false 15 mm offset; use `(hx, hy)` directly (2 eps).
- If a cylinder tips flat or catches on the rim (`z` ~0.892-0.910 m), re-grasp it directly at
  its wrist-measured center (`z` 0.894 m), lift to `z` 0.93 m, align to `(hx, hy)`, lower to
  `z` 0.895 m, and open within the 400-step post-pickup `StepOut` budget (2 eps).

## Typical step costs
- Clean 1-shot: 200-230 steps in 5-7 turns (2 eps: pick+carry ~130, wrist align+insert+clear ~80);
  demos take 276-423 steps, median 333 (20 demos). With lid re-grasp: 335-585 steps (2 eps).
