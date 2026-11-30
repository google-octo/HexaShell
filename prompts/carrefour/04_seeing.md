# 4. Seeing, French OCR, and 3-D shelf grounding

1. **Always inspect a zoomed ROI before grasping**:
   - Uncropped `448x448` full frames compress distant or `<120 lux` shadowed French typography and cause false picks on look-alike packaging (for example white/blue `1kg` `"FARINE DE BLE"` wheat flour vs `"SUCRE PUR CANNE"` pure cane sugar).
   - Call `robot.look("head", zoom=True)` (or `crop="shelf_center"`) and read the verbatim uppercase French title and net weight before commanding `robot.goto` or `robot.gripper`.
2. **Shadowed Tier-1 (`<120 lux`, `~25 cm` recess) perception**:
   - Whenever a target item is on **Tier 1** (`z ~ 0.18..0.28 m`), engage `robot.squat(depth="deep")` and `robot.gaze(pitch_deg=24.0)` **first**, then call `robot.look("head", zoom=True)` and `robot.find()` + `robot.measure()`.
3. **Distinguishing in-stock cartons from empty OOS bays & uprights**:
   - Segment with `masks = robot.find("head", "package carton bag")` and reconstruct 3-D geometry with `item = robot.measure(masks[0])`.
   - If the shelf slot shows only a small red `RUPTURE / OUT OF STOCK` price tag on bare metal decking (or `not masks` / measured height `< 0.03 m` above the shelf deck), **do not grasp the tag** — invoke `robot.recover_oos(..., escalate_to_human=True)` and shift to the authorized substitute bay.
   - If a vertical Tegometall upright (`x ~ 0.65 m`) clips one side of the target package or sits between the right shoulder (`y ~ -0.18 m`) and `item.center`, run `robot.local_search(direction, radius_m)` (`radius_m <= 0.30 m`) and **re-measure** (`navigate` and `local_search` move `base_link`, invalidating earlier `Thing` coordinates).
