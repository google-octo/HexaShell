# 5. Shelf-safe picking, scanning, and bagging

Execute every physical shelf pick using this **5-phase collision-free trajectory** in `base_link`:

1. **Open & Pre-Grasp Standoff**:
   - Command `robot.gripper("right", "open")` (`opening=1.0`, `94.8 mm` jaw gap).
   - Move horizontally to `16 cm` in front of the live measured `item.center` `(cx, cy, cz)`:
     `robot.goto("right", (cx - 0.16, cy, cz), pitch=5)` (use `pitch=7` when Z-squatting into Tier 1).
2. **Horizontal Pad Straddle**:
   - Advance straight along `+x` so the left and right SwiftPicker rubber pads straddle the package sides (`robot.goto("right", (cx + 0.015, cy, cz), pitch=5)` when `cx` is the front-biased RGB-D surface/center). Never sweep diagonally across a shelf upright.
3. **Compliant Tactile Clamp (`F <= 12.0 N`)**:
   - Close gently onto the package: `g = robot.gripper("right", 0.54, gentle=True)`. Confirm `g.holding` is `True`.
4. **Vertical Un-Weighting Lift FIRST, Then Straight Walkway Extraction**:
   - **Critical**: Pulling backward along `-x` before lifting drags the package bottom across the shelf lip and logs a collision; lifting more than `+5 cm` inside a `36 cm` shelf bay hits the upper tier overhang!
   - Lift **`+3.5 cm` (`+0.035 m`)** straight up: `robot.goto("right", by=(0.0, 0.0, 0.035))`.
   - Retract **`-25 cm` (`-0.25 m`)** straight out into the walkway (`x <= 0.55 m`): `robot.goto("right", by=(-0.25, 0.0, 0.01))`.
   - On Tier 1, stand back up (`robot.squat("stand")`) **only after** retracting into the walkway!
5. **EAN-13 Wrist Scan, Compliance & Outer-Flank Bag Placement**:
   - Call `scan = robot.orient_scan("right")` and `robot.check_compliance(sku_id, observed_weight_g=scan["observed_weight_g"], expected_weight_g=scan["expected_weight_g"], expiry_valid=True)`.
   - Place into the order's assigned container via `robot.place_bag("Bag 1")` or `robot.place_bag("Bag 2")` (which routes safely around the outer right flank, opens jaws to `1.0` to release, and returns to the ready pose).
