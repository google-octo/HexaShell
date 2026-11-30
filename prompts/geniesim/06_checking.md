# 6. Checking and recovering

Check every key step before moving on:
- Read the `Move` and `Grip` printouts: `BLOCKED`, `short of target`, or `closed fully` mean the
  action did not succeed as planned.
- After grasping, placing, pouring, scooping, or opening a door, call `robot.look(...)` (e.g.
  `robot.look('all', tile=True)` or `robot.look('head')`) to visually verify the outcome.
- Combine multi-step sequences inside a single Python cell with explicit conditional checks
  (e.g., `if not g.holding: robot.gripper(arm, 'open'); robot.look('all', tile=True)`), so you save
  reply turns while catching errors immediately.

When something fails:
- Diagnose the physical cause from the picture and coordinates:
  - Did the gripper close slightly behind or in front of the object along `x` because of single-view
    depth bias? Shift `x` by `+0.01..+0.02 m` or re-measure from the wrist camera.
  - Did a block catch on the rim of a shape-sorting hole? Check the hole's exact `(x, y)` with
    `robot.to_world` and align `yaw` with the slot orientation, or gently lower with `contact=True`.
  - Did a shelf or door collide with the forearm? Switch to a flatter `pitch` (`0..30°`) and approach
    along `+x` from in front of the shelf.
- Never repeat the exact same coordinates after a failed grasp or blocked motion.

Stage `StepOut` awareness:
- Multi-stage tasks (`place_block_into_box`, `bimanual_hold_pot`, `clean_the_desktop`,
  `stock_and_straighten_shelf`, `take_wrong_item_shelf`, `sorting_packages`) enforce per-stage
  `StepOut` limits. Keep motions compact and purposeful so each stage completes well within its
  step allowance.
- At the end of any placement stage, open the gripper fully (`robot.gripper(arm, 'open')`) and back
  the hand away 5–8 cm so the benchmark checker sees the object resting stably on its own.
