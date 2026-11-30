# pour_workpiece

## Judging
- On the table at `z ~ 0.81`: a smaller container or cup holding four workpieces on the right
  side (`x ~ 0.45-0.55`, `y ~ -0.19 to -0.38`) and an open target box nearby (such as the
  front plastic bin around `x ~ 0.55`, `y ~ -0.21` or `+0.18`).
- Done when all four workpieces are poured inside the target box (`Inside` through `Inside_3`),
  using the instructed arm (right arm). Do not lift the large empty target bin by mistake.

## Flow
1. Inspect with `robot.look('head')` first; before moving arms, find the smaller cup/container
   holding the four workpieces on the right (`x ~ 0.45-0.51`, `y ~ -0.19 to -0.38`) rather than
   grasping a large plastic box wall (1 ep, 20 demos).
2. Measure both the source workpiece container and the target receiving box with `robot.find`
   and `robot.measure`, plus a right-wrist look if occluded by the arm at home (1 ep).
3. Approach the source container with the right arm open (`0.83`), `pitch=65..85`, `yaw=75..95`,
   `roll=0`, descend to `z ~ 0.90-0.93` at its graspable rim or body, and close (20 demos).
4. Lift to `z ~ 1.24-1.26` over the target box's near-right rim (`x ~ 0.50-0.54`,
   `y ~ -0.20 to -0.25`) while keeping upright so workpieces stay in (20 demos).
5. Tilt to pour over the box interior by rotating toward `pitch ~ 5-15`, `yaw ~ -10..15`,
   `roll ~ -135` (tipping the mouth over the box), wait 15-25 steps, then upright and place the
   empty container back at `z ~ 0.91-0.98` before opening (20 demos).

## Verified parameters
- Right-arm grasp TCP in demos: median `(0.473, -0.246, 0.909)`, range `x=0.447..0.512`,
  `y=-0.383..-0.185`, `z=0.896..0.934`, closed opening `0.01` (20 demos).
- Right-arm grasp orientation: median `pitch=68`, `yaw=79`, `roll=0` (range `pitch=59..88`,
  `yaw=37..109`); waist stays at `yaw=0, pitch=0` throughout (20 demos).
- Front plastic boxes measure ~`0.34 x 0.19 x 0.15 m` (`top ~ 0.96`, table `z ~ 0.81`) (1 ep).

## Common failures and fixes
- Confusing the large front blue box for the source container and pinching its outer wall at
  `(0.545, -0.375, 0.926)`: verify which vessel actually holds the workpieces first (1 ep).
- Commanding `pitch=90, yaw=0, roll=0` high at `z=1.32` hits `arm_r_joint7` IK saturation (off
  by 93 mm); use `pitch=65..85, yaw=60..95` on grasp and `pitch=5..20` when high/pouring (1 ep,
  20 demos).
- Spending 12+ turns on pixel grid scans and `dry_run` sweeps hits the 16-turn limit with zero
  progress; locate source + target in 1-2 turns and execute the pour directly (1 ep).

## Typical step costs
- Budget is 900 steps; human demos finish in 261-623 frames, median 391: grasp by frame 47-85,
  pour peak around frame 200-300, set-down and release by frame 214-372 (20 demos).
