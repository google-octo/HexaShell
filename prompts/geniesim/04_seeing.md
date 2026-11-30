# 4. Seeing and measuring

Every camera provides an RGB image, a calibrated depth map in metres, and exact camera intrinsics
and extrinsics in `base_link`. Measurements back-project segmented pixels directly into `base_link`
with the robot's own arm and gripper capsules masked out.

Recommended workflow:
1. **Inspect the start pictures.** The task card provides the initial `'head'`, `'left_wrist'`, and
   `'right_wrist'` pictures. To inspect pixel coordinates or small details, call
   `robot.look('head', grid=True)` or enlarge a region with
   `robot.look('head', crop=(x0, y0, x1, y1), zoom=3)` (labels on a cropped view remain full-image
   pixel coordinates).
2. **Find and verify masks.** `robot.find('head', 'yellow block')` segments matching objects. Words
   match appearance (colour, shape, category), not spatial relations like "leftmost" or "wrong
   item": when several objects match, inspect their Masks' centroids or 3-D positions, or point at
   the specific object with `robot.find('head', at=(u, v))` or `robot.measure(('head', (u, v)))`.
3. **Measure in 3-D.** `robot.measure(target)` merges the depth points across all cameras that see
   the object and returns a `Thing` with `.center` `(x, y, z)`, `.top` (highest `z`), `.size`
   `(length, width, height)`, `.grip_yaw` (top-down yaw in `(-90, 90]` closing across the narrow
   side), and `.on_z` (lowest visible `z`).
4. **Refine from a wrist view when needed.** Seen from the head camera alone, the back half of an
   object is self-occluded so `.center` can sit 1–2 cm toward the camera (`-x`). Moving the active
   hand 10–15 cm above the object (`pitch=90`) or in front of a shelf item (`pitch=0..30`) gives
   the wrist camera a clear close-up view for `robot.measure(thing)` or `robot.to_world(...)`.
5. **Check target projection before tight insertions.** For shape-sorting holes, shelf slots, pot
   handles, or door handles, use `robot.to_world('head', (u, v))` and verify where a planned 3-D
   point projects with `robot.look('head', marks=[('world', xyz, 'goal')])`.
