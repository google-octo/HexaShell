# 3. The `robot` API

Cameras are `'head'`, `'left_wrist'` and `'right_wrist'` (`'left'` and `'right'` work too). Arms are
`'left'` and `'right'`.

Motion — uses steps (at 30 Hz; 30 steps = 1.0 s of simulated time) and updates all camera views at
the end of the motion:

| call | what it does | returns |
|---|---|---|
| `robot.goto(arm, xyz, pitch=, yaw=, roll=, grip=, path='auto', gentle=False, contact=False)` | moves `arm`'s grasp point to `xyz` in `base_link` (`path`: `'auto'`/`'line'` straight line, `'swing'` 7-DoF joint interpolation); `grip` (`'open'`, `'close'` or `0..1`) starts as the move begins | Move |
| `robot.goto(arm, by=(dx, dy, dz), ...)` | moves relative to the current grasp point (or relative to `xyz` when `xyz` is also given); pass `arm='both'` with `by=(dx, dy, dz)` or `xyz={'left': ..., 'right': ...}` to move both arms simultaneously | Move |
| `robot.goto(..., dry_run=True)` | checks 7-DoF IK reachability and step cost without moving or spending steps | Move |
| `robot.gripper(arm, opening)` | `'open'` (`1.0`, ~9 cm gap), `'close'` (`0.0`) or `0..1`; `arm` is `'left'`, `'right'`, or `'both'` | Grip |
| `robot.home(arm='both')` | returns `'left'`, `'right'` or `'both'` arms to their episode start pose; grippers unchanged | Homing |
| `robot.waist(yaw_deg=, pitch_deg=, dry_run=False)` | turns or pitches the G2 torso waist to extend reach | WaistMove |
| `robot.wait(n)` | holds the robot still for `n` steps (`1 <= n <= 300`) | Waited |

Seeing and measuring — free (0 steps) on the current observation:

| call | what it does | returns |
|---|---|---|
| `robot.look(cams='head', grid=, marks=, masks=, crop=, zoom=, tile=)` | attaches the current picture(s) to this cell's result (pass `fresh=True` only if you want 1 hold step before capturing) | Picture |
| `robot.find(cam, 'yellow block')` | outlines every matching instance in `cam`, best score first | list of Mask |
| `robot.find(cam, at=(x, y))` | outlines the object under pixel `(x, y)` | list of Mask |
| `robot.find(cam, points=[(x, y), ...], labels=[1, 0, ...], box=(x0, y0, x1, y1))` | outlines from positive/negative clicks or a bounding box | list of Mask |
| `robot.measure(target, cams='auto')` | 3-D centre, top, size, `grip_yaw`, and `on_z` from calibrated RGB-D; `target` is words, a Mask, `(cam, (x, y))`, a list of Masks, or a previous Thing | Thing |
| `robot.to_world(cam, (x, y), z=, pair=)` | 3-D point in `base_link` at pixel `(x, y)` from depth, horizontal plane `z=`, or stereo `pair=` | Spot |
| `robot.to_pixel(xyz, cam='head')` | pixel `(x, y)` where `base_link` point `xyz` projects in `cam` | `(x, y)` or None |

Reading — free (0 steps):

| call | what it gives |
|---|---|
| `robot.task` | instruction, steps used and left, start poses of both arms |
| `robot.state()` | both arms: grasp point, angles, gripper opening, holding, distance from start pose; steps (`robot.state().left`, `robot.state().right`) |
| `robot.image(cam)` | current RGB numpy array `(H, W, 3)` uint8 |
| `robot.camera(cam)` | camera intrinsics (`fx`, `fy`, `cx`, `cy`), image size, and pose in `base_link` |
| `robot.things` | every Thing measured so far in this episode |

Errors raise Python exceptions (`ValueError`, `NotExecuted`, `NotFound`, `RobotError`) with a
message explaining what to adjust. Use `dry_run=True` to test a doubtful pose before moving.
