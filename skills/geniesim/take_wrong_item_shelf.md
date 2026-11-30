# take_wrong_item_shelf

## Judging
- On a multi-tier shelf (`x` ~0.92-1.08 m, lips `z` ~0.82 m & ~1.11 m), one misplaced item
  sits among matching items; below (`x` ~0.60-0.75 m, `z` ~0.54-0.73 m) is a shopping basket.
- `Follow` checks the instructed arm (`left` or `right`); `Inside` checks releasing the wrong
  item inside the basket (~53x36x18 cm), ending during retract/home (1 ep).

## Flow
1. Inspect `robot.image()` to spot the odd-one-out item on the shelf (e.g. a red can among
   green cans) and measure both that item and the shopping basket below (1 ep).
2. Move the instructed arm (`path='swing'`) ~14 cm in front of the item (`x` ~0.84 m, `z` =
   item center) at `pitch` 8-20 (`left`: `yaw` -10 to -60, `roll` 180; `right`: `yaw` 10 to
   60, `roll` 0) and refine with 2-view `measure` (`head` + wrist camera) (1 ep, 20 demos).
3. Reach straight in (`+x`) to item center, close gripper, lift 2-3 cm to clear the lip, and
   pull straight back to `x` ~0.82 m before lowering (1 ep).
4. Carry over the basket (`x` ~0.61-0.72 m, `z` ~0.85 m), lower to `z` ~0.65-0.72 m, open
   gripper, retract up to `z` ~0.85 m, and `home()` (1 ep, 20 demos).

## Verified parameters
- Shelf grasp poses: `pitch` -10 to 35; `left` `yaw` -65 to -10, `roll` ~180 (or ~100);
  `right` `yaw` 40 to 60, `roll` ~0; TCP `x` 0.81-0.98 m, `z` 0.78-0.93 m (1 ep, 20 demos).
- Grasp opening: 0.46-0.63 (20 demos). Basket release TCP: `x` 0.61-0.72 m, `y` -0.19 to 0.08
  m, `z` 0.65-0.72 m, `pitch` 8-30 (1 ep, 20 demos).

## Common failures and fixes
- Top-down grasps (`pitch=90`) collide with the upper tier (`z` ~1.11 m) or fail IK at `x`
  ~0.98 m; approach horizontally (`pitch` 0-30) from in front of the shelf (1 ep).
- Lowering before pulling back past `x` ~0.84 m hits the shelf lip (`x` ~0.93 m, `z` ~0.82 m);
  retract straight out in `-x` before moving down (1 ep).
- `find` may match items on other tiers; verify the odd item on the target row in the image
  and refine with 2-view wrist `measure` (1 ep).

## Typical step costs
- Budget 700 steps (StepOut 300, 400). Clean run: 256 steps in 4 turns (pre-grasp 38, pick +
  place + retract + home 218) (1 ep); demos span 145-286 steps, median 206 (20 demos).
