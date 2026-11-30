# pick_block_shape

## Judging
- Parse the active arm (`'left'` or `'right'`) and target 3D geometric shape (`cube`, `rectangular`,
  `cylindrical`, `triangular prism`, `pentagonal prism`, `hexagonal prism`, `octagonal prism`, etc.)
  from `robot.task.instruction`; leave the non-instructed arm untouched at home.
- Grasp only the block matching that 3D shape with the instructed arm, lift it well clear of the
  table (`dz >= 0.22 m`), and hold steady until automatic completion (2 eps, 24 demos).

## Flow
1. Do not rely on `robot.find('head', 'block')` alone (it misses small `2-3 cm` blocks on patterned
   tablecloths). In Turn 1, inspect a zoomed central tabletop crop in `head` (`zoom=3, grid=True`)
   plus zoomed start wrist crops (`tile=True`, 0 steps) to compare top-face polygon edges/vertices
   and side heights of every tabletop block and pick the target's pixel center `uv` (2 eps).
2. Segment at `uv` via `robot.find('head', at=uv)` and check `t = robot.measure(m)`: if
   `max(t.size[:2]) > 0.10` (tablecloth mask merge), discard the mask and read 3D `(cx, cy, cz)` via
   `sp = robot.to_world('head', uv)` (or segment with a tight `box=crop_box` around `uv`) (2 eps).
3. Hover `0.10 m` directly above `(cx, cy, cz)` (`pitch=90, yaw=0, roll=0, grip='open'`; check
   `dr.ok` first and lean `waist` if needed), project into the active wrist camera via
   `px = robot.to_pixel((cx, cy, cz), cam=wrist_cam)`, refine 3D center, `z_top`, `z_table`, and
   `grip_yaw` from the overhead wrist RGB-D view (`max(size[:2]) < 0.09`), descend (`gentle=True`)
   to `grasp_z`, close, lift `by=(0, 0, 0.24)`, and `wait(25)` (2 eps, 24 demos).

## Verified parameters
- Small geometric blocks (`2-6 cm` wide, `2-6 cm` tall) grasp cleanly at
  `grasp_z = max(z_table + 0.009, z_top - 0.016)` (`opening ~ 0.13..0.28`) aligned with
  `yaw = grip_yaw` across parallel prism/cube faces (`yaw = 0` on cylinders) (2 eps, 24 demos).
- Lifting to at least `z_top + 0.22` m (`dz = 0.22..0.26` m) ensures immediate completion even on
  low `2 cm` cubes (1 ep, 24 demos).

## Common failures and fixes
- Tablecloth mask merge on small blocks: `find('head', at=uv)` on floral/swirl cloth can return a
  `0.7 m` table mask shifting `.center` by `~0.19 m`; always enforce `max(t.size[:2]) < 0.10`
  (1 ep).
- Guessing wrist pixel coordinates manually can land `>0.20 m` off target (`NotExecuted`): always
  call `robot.to_pixel` after moving overhead, and pass `np.ascontiguousarray(pts_xy, np.float32)`
  before `cv2.minAreaRect` on elevated wrist depth points (1 ep).

## Typical step costs
- Zoomed visual shape identification, overhead wrist refinement, aligned grasp, `0.24 m` lift, and
  `wait(25)` completes in `120..165` steps across `2..3` turns (2 eps, 24 demos).
