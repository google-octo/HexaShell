# stock_and_straighten_shelf

## Judging
- Right arm has two goals: (1) pick the named bottle lying in the front basket and stand it
  in its matching shelf column; (2) stand the named tilted shelf bottle upright, then open.

## Flow
1. Measure the basket bottle (`x~0.44-0.55, z~0.79-0.85`) and call `robot.to_world` on cap
   and base so pitching forward to `pitch=0` brings the cap up, not upside down (1 ep).
2. Descend from `z=0.95` at `pitch=90` (or `42-68` in demos) aligned with the bottle, close,
   and lift clear of the basket rim (`z~0.97`) to `z=1.15-1.35` (20 demos).
3. Swing to `(0.66, y_slot, 1.15)` at `pitch=0, yaw=0, roll=0`, insert to `x~0.79-0.84`,
   lower to `z~1.10-1.13` (shelf `z~1.055`), open, and retract to `x~0.68` (1 ep).
4. Measure the tilted shelf bottle (`x~0.85, y~-0.34, z~1.12`) with `right_wrist`. When its
   cap leans left (`y_cap > y_bot`), use negative `roll` (`-36` to `-66`, NOT `+40`) so the
   finger line tilts right perpendicular to the bottle axis (20 demos).
5. Pre-grasp at `(0.71, y_mid, 1.12)` with `pitch=-5, yaw=6-20, roll=-36` to `-66`, advance
   to `x=0.85-0.86`, close, rotate upright (`roll=-5, pitch=-15`) at `z~1.14`, lower to
   `z~1.12`, open, and retract (20 demos).

## Verified parameters
- Basket pick TCP: `x=0.44-0.55, y=-0.04-0.05, z=0.79-0.85`; rim `z~0.965` (20 demos).
- Shelf surface `z~1.055`; stock release TCP `x=0.77-0.84, z=1.09-1.14` (1 ep).
- Tilted bottle grasp TCP: `x=0.848-0.859, y=-0.36` to `-0.33, z=1.108-1.124`, `pitch=-8`
  to `-3, yaw=6-20, roll=-66` to `-36` (20 demos).

## Common failures and fixes
- Wrong `roll` sign (`+40` vs `-40` to `-65`) on a left-leaning bottle hits its face and
  pushes it deeper (`x=0.856 -> 0.876+`): verify roll in `right_wrist` first (1 ep).
- `x >= 0.90` at `y=-0.33, yaw=0` fails IK (`NotExecuted`); use `yaw=10-20` to reach
  `x=0.86`, or positive `waist(yaw=8, pitch=8)` if pushed deeper (negative waist yaw pulls
  the right shoulder back: 1 ep). `Thing` has no `.mask`; pass `Thing` objects directly to
  `masks=` in `robot.look` (1 ep).

## Typical step costs
- Basket-to-shelf stocking took 278 steps in 8 turns (1 ep); full demos take 315-1014 steps,
  median 488 of 2100 budget (20 demos).
