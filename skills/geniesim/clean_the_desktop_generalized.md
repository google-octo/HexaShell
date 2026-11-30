# clean_the_desktop

## Judging
- Complete five ordered subtasks: (1) put pen in holder, (2) close laptop lid, (3) throw tissue
  in trash bin, (4) place mouse right of laptop, and (5) stand pencil box upright on its base.
- Stages are gated sequentially with per-stage step windows: leaving an earlier stage incomplete
  prevents later stages from scoring and ends the episode early; verify each in `head` (3 eps).

## Flow
1. Identify and locate all objects: segment `pen`, `pen holder`, `laptop`, `crumpled tissue`,
   `trash bin`, `mouse`, and `pencil box` in `head` via `robot.find` and `robot.measure` to get
   live `.center`, `.top`, `.on_z`, `.size`, and `.grip_yaw` (3 eps).
2. Pick-and-place items (pen -> holder, tissue -> trash bin, mouse -> right of laptop): compute
   `(dx, dy, dz)` from `.center` to goal, use the same-side arm (`y > 0` left, `y < 0` right),
   descend to `item.on_z` plus half thickness at `yaw=item.grip_yaw`, close, lift above `.top`,
   move to goal, lower, open, and stop to call `robot.look('head')` to confirm the moved pen/item
   itself is inside the target (not on the desk) before advancing (4 eps, 20 demos).
3. Laptop lid (push): approach from the side of the laptop (clear of the pen holder) so the gripper
   starts well behind the raised lid (`x` beyond rear edge, `z` near `laptop.top`), move forward to
   make contact (`pitch=15, yaw=-65, contact=True`), then STOP and call `robot.look` on `head` and
   the arm camera to verify the gripper is behind the screen on the back of the lid before pressing
   down and forward (`contact=True`) to `laptop.on_z` in the next cell (4 eps, 20 demos).
4. Overturned pencil box (stand upright): grasp across the cylinder's middle at `.center` and
   `.grip_yaw`, lift above `.on_z`, rotate from `pitch=90` to `pitch=0`, lower, and open (20 demos).

## Verified parameters
- Desk height comes from `item.on_z`; thin tabletop items hold reliably when lowering TCP `z` just
  above `item.on_z` (`contact=True`) aligned with `yaw=item.grip_yaw` (4 eps, 20 demos).
- For inserting the pen into the tall holder, tilt wrist (`pitch=15, yaw=0`) centered over the
  holder opening (`holder.top`), then lift straight up after release to avoid knocking it (4 eps).
- For the mouse goal pose, offset `y` to the right of `laptop.center[1]` by half `laptop.size[1]`
  plus a small clearance at `x = laptop.center[0]` and `z` near `mouse.on_z` (20 demos).

## Common failures and fixes
- Sweeping the laptop lid without stopping to check contact can catch the side edge and rotate the
  laptop: stop and call `robot.look` at contact behind the screen (`yaw=-65`) to confirm the arm
  camera sees the back of the lid before sweeping down in the next cell (4 eps, 20 demos).
- Mistaking a pre-existing pen in the cup for the moved pen: call `robot.look('head')` after
  release to ensure the moved pen is not on the desk near the holder; re-pick if it fell (4 eps).
- Cross-body reach to the trash bin: retract the idle arm outward first or rotate the waist toward
  `bin.center` so the resting arm never blocks the drop path (4 eps).

## Typical step costs
- Each object's full pick-lift-place or push sequence takes roughly a couple hundred steps across
  the five stages, completing well inside the horizon at 1-2 turns per stage (20 demos, 4 eps).
