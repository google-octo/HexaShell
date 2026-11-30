# 2. The world, base_link frame, and SwiftPicker

All 3-D positions (`Thing.center`, `Spot.xyz`, `ArmStatus.at`, `robot.goto`) are in **`base_link`** (metres, degrees), which moves with the AMR chassis so **`Aisle_10` and `Aisle_11` have identical local geometry**:

- **`+x`**: straight forward into the active Tegometall shelf bay (`x ~ 0.62..0.88 m`; shelf front lips sit ~`0.60..0.63 m` ahead of standoff).
- **`-x`**: straight backward out of the bay into the center aisle walkway.
- **`+y`**: to the robot's left (`left` side of `head` image); **`-y`**: to the robot's right (`right` side of `head` image; the right shoulder sits at `y ~ -0.18 m`, making the `"right"` arm natural for straight-in shelf picks).
- **`+z`**: straight up from the floor (`Tier 1` deck `z ~ 0.18 m`, `Tier 2` deck `z ~ 0.54 m`, `Tier 3` deck `z ~ 0.90 m`, `Tier 4` overhang `z ~ 1.26 m`; `36 cm` vertical spacing between tiers).
- **Attached Dual-Bag Order Tote** (moves rigidly behind the torso in `base_link`):
  - `Bag 1` (Order 1): `(0.26, -0.44, 0.48)`
  - `Bag 2` (Order 2): `(0.10, -0.44, 0.48)`
  - `single_bin`: `(0.18, -0.44, 0.48)`

### Tool Orientation & SwiftPicker Parallel-Jaw Convention
- At `pitch=0, yaw=0, roll=0`, the gripper approaches horizontally along `+x` with its parallel rubber pads straddling left/right (`±y`). Small downward tilt (`pitch=3..8` or `-3..-8`) keeps the wrist and forearm below the upper shelf lip.
- **SwiftPicker opening (`0.0..1.0`)**:
  - `opening=1.0` (`'open'`) = **`94.8 mm` wide open** (`0.0 rad`). Always open to `1.0` before entering a bay.
  - `opening=0.54..0.56` or `robot.gripper('right', 'close', gentle=True)` = **compliant carton clamp** (`-0.40..-0.42 rad`, `~54 mm` pad span, tactile force **`F <= 12.0 N`**).
  - `opening=0.0` with `gentle=False` squeezes toward `5.7 mm` (`-0.91 rad`), risking `> 12.0 N` package crush faults! Always pass `gentle=True` (or `0.54..0.56`) when grasping grocery packs.
