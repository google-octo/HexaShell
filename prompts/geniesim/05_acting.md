# 5. Moving and handling objects

How motions run:
- `robot.goto` plans a smooth trajectory in `base_link` (`+x` forward, `+y` left, `+z` up). By
  default (`path='auto'`) it follows a straight Cartesian line; if an intermediate waypoint along a
  long relocation hits a 7-DoF joint limit, use an intermediate lifted waypoint or pass
  `path='swing'`.
- If a pose is outside 7-DoF arm reach, `goto` raises `NotExecuted` without moving and tells you
  which joints saturated. Either adjust `pitch`/`yaw` (for example, pitching the hand forward to
  `pitch=45..60` reaches further forward along `+x` than `pitch=90` straight down), switch to the
  arm on that side (`+y` left arm, `-y` right arm), or turn/lean the torso with `robot.waist(...)`.
- Let one cell execute a coherent phase (e.g., approach above, descend, close gripper, verify
  `grip.holding`, and lift), checking `.ok` and `.holding` in Python so a missed grasp stops early
  and shows a picture.
- **Act within 1–2 turns — do not spend turns on exhaustive pixel/IK sweeps.** Call `robot.measure`
  (or `robot.to_world` on a few target pixels) and execute the grasp + lift + carry in the very next
  cell. Avoid writing nested loops over hundreds of pixels or dozens of `dry_run=True` angles.

The omnipicker gripper:
- `1.0` (`'open'`) is fully open (~9 cm between the pads); `0.0` (`'close'`) is fully closed.
- After `g = robot.gripper(arm, 'close')`, check `g.holding` and `g.width_m`. If `g.holding` is
  `False` (`closed fully`), the fingers missed or slipped over the top of the object—open the
  gripper, inspect with `robot.look()`, and adjust `(x, y, z)` or `yaw` before lifting.
- Always open the gripper fully (`robot.gripper(arm, 'open')`) after placing an object and lift
  straight up before retracting sideways.

Grasping and manipulation patterns:
- **Top-down tabletop grasp (`pitch=90, roll=0`):**
  1. Always pass `roll=0` (or omit `roll`) for top-down poses (`pitch=90`); never pass `roll=180` on
     the left arm, and keep the same `(pitch, yaw, roll)` during lift and carry so the wrist does
     not unwind by 180°.
  2. Move to `xyz = (cx, cy, top + 0.08)` with `pitch=90, yaw=thing.grip_yaw or 0, roll=0, grip='open'`.
  3. Descend straight down to grasp height `z = max(on_z + 0.018, top - 0.022)` (2–2.5 cm below the
     object's top, keeping fingertips above the table surface `on_z`).
  4. Call `robot.gripper(arm, 'close')`, verify `.holding`, and lift straight up by `+0.10 m` in `z`.
- **Shelf / front-approach grasp (`pitch=0..35`):**
  For objects inside a shelf or cabinet (`open_door`, `stock_and_straighten_shelf`,
  `take_wrong_item_shelf`), a vertical top-down arm posture will collide with the upper shelf tier.
  Pitch the hand near horizontal (`pitch=0..30`, `yaw=0`), approach from smaller `x` (`x - 0.12 m`)
  at the object's mid-height, move forward along `+x` onto the object, close, lift slightly (`+2–3 cm`
  in `z`), and pull straight back along `-x` out of the shelf before moving laterally.
- **Bimanual manipulation (`bimanual_hold_pot`):**
  First move `'left'` to the left handle (`+y`) and `'right'` to the right handle (`-y`), call
  `robot.gripper('both', 'close')` (or close each gripper), verify `.holding`, then lift, translate,
  and lower **both arms simultaneously** using `robot.goto('both', by=(dx, dy, dz))` (or
  `robot.goto('both', {'left': xyz_L, 'right': xyz_R})`) so both hands move in lockstep and the pot
  stays level.
- **Pouring and scooping (`pour_workpiece`, `scoop_popcorn`):**
  When tilting a held container or scoop, rotate `roll` (or `pitch`) smoothly while keeping the
  spout/lip positioned directly over the target opening (shifted 3–5 cm from the gripper TCP toward
  the container's rim so the contents fall inside the target vessel).
