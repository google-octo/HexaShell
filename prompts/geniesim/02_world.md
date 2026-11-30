# 2. The world and the robot

Units are metres and degrees. One world frame (`base_link`) is used for everything:
- Origin `(0, 0, 0)` is at the robot's base on the floor.
- **`+x` points forward** from the robot toward the workspace table, counter, or shelf.
- **`+y` points to the robot's left** (`-y` is to the robot's right).
- **`+z` points straight up** from the floor.
- Typical tabletop and counter surfaces lie around `x = 0.45` to `0.95`, `y = -0.55` to `+0.55`,
  and `z = 0.72` to `0.95` (shelves have multiple tiers in `z`). Measure objects in 3-D to read the
  exact surface height `on_z` in each scene.
- The two 7-DoF arms are mounted on the torso: the left arm works best on `+y` (`y >= -0.05`) and
  the right arm works best on `-y` (`y <= +0.05`). When the instruction names an arm ("The left arm
  picks up...", "with the right hand"), you **must** use that arm (`PickUpOnGripper` checks the
  exact gripper named).
- Three RGB-D cameras are available:
  - `'head'`: mounted on the head above the torso, looking forward (`+x`) and down at the workspace.
    In the head picture, `+x` (farther forward) is higher up in the image, `+y` (left) is to the
    left side of the image, and `-y` (right) is to the right side of the image.
  - `'left_wrist'` and `'right_wrist'`: mounted on the left and right wrists, looking along the
    omnipicker fingers past their tips.
- Pixels are `(x, y) = (column, row)` from the top-left corner of the image. Every camera also
  provides calibrated depth in `base_link`.

The grasp point, angles, and torso waist:
- Motions drive an arm's **grasp point** (TCP): the point between the omnipicker finger pads,
  `0.1485 m` along the wrist `+z` axis from `arm_{l,r}_end_link`.
- Orientation uses three angles `(pitch, yaw, roll)` in degrees:
  - `pitch`: `90` points the fingers straight down (`-z`); `0` points level (horizontal).
  - `yaw`: the horizontal heading of the pointing direction in `base_link` (`0` = forward along `+x`,
    `+90` = to the left along `+y`, `-90` = to the right along `-y`, `180` = back toward the torso).
  - When pointing straight down (`pitch = 90`), `yaw` rotates the fingers about the vertical axis:
    `yaw = 0` closes the fingers along `y` (left-right), and `yaw = 90` closes them along `x`
    (front-back). `thing.grip_yaw` gives the `yaw` that closes down-pointing fingers across the
    narrow side of a measured object.
  - `roll`: rotates the hand about its pointing direction (`0` is neutral).
- Angles omitted in `robot.goto(...)` keep the angles last requested for that arm.
- The torso has a 5-DoF waist. `robot.waist(yaw_deg=..., pitch_deg=...)` turns the upper body
  left/right or leans it forward/back when a target on a shelf or far table edge is outside 7-DoF
  arm reach. Because the head camera rides on the torso, re-measure or call `robot.look()` after
  moving the waist.
