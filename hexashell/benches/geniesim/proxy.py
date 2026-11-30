"""The ``robot`` object a cell sees in a GenieSim 3.5 / 3.6 manipulation episode (AgiBot G2 omnipicker).

Units: metres, degrees.  World frame (``base_link``): origin at the robot's base on the floor,
``+x`` forward (toward the workspace table/shelf), ``+y`` to the robot's left, ``+z`` up.
Pixels are ``(x, y) = (column, row)`` from the top-left corner.
"""

from __future__ import annotations

from ...robot import proxy as _dojo
from ...robot.proxy import Blocked, Dropped, NotExecuted, RobotError  # noqa: F401
from . import host as _host  # noqa: F401 (registers WaistMove for unpickling in the worker)


class Robot(_dojo.Robot):
    def goto(
        self,
        arm,
        xyz=None,
        *,
        by=None,
        pitch=None,
        yaw=None,
        roll=None,
        grip=None,
        path="auto",
        dry_run=False,
        contact=False,
        gentle=False,
        speed=None,
    ):
        """Move an arm's grasp point (between the omnipicker finger pads, 148.5 mm along the wrist +z axis)
        to ``xyz`` in ``base_link`` (+x forward, +y left, +z up) with the given angles.

        arm: 'left' or 'right'.  xyz: point (x, y, z), Thing, Spot, or ArmStatus; ``by=(dx, dy, dz)``
        adds an offset in ``base_link``.  pitch/yaw/roll (degrees) omitted keep the angles last asked
        for: ``pitch=90`` points the fingers straight down (-z), ``pitch=0, yaw=0`` points straight
        forward (+x), ``yaw=+90`` points to the left (+y).  Pointing straight down (pitch 90), ``yaw=0``
        closes the fingers along y and ``yaw=90`` closes them along x.  ``grip`` ('open', 'close' or 0..1)
        commands the gripper as the move begins.  ``path``: 'auto' or 'line' (Cartesian straight line)
        or 'swing' (7-DoF joint interpolation).  ``dry_run=True`` checks 7-DoF IK reachability without
        moving or spending steps.
        """
        return self._call(
            "goto",
            (arm, xyz),
            dict(
                by=by,
                pitch=pitch,
                yaw=yaw,
                roll=roll,
                grip=grip,
                path=path,
                dry_run=dry_run,
                contact=contact,
                gentle=gentle,
                speed=speed,
            ),
        )

    def gripper(self, arm, opening):
        """Open or close an omnipicker gripper: 'open' (1.0, ~9 cm gap), 'close' (0.0), or 0..1.
        Returns a Grip (.opening, .width_m, .holding, .steps).
        """
        return self._call("gripper", (arm, opening), {})

    def home(self, arm="both"):
        """Return 'left', 'right', or 'both' arms to their episode starting joint configuration.
        Returns a Homing.
        """
        return self._call("home", (arm,), {})

    def wait(self, n):
        """Hold the robot still for ``n`` simulator steps (30 Hz, 1..300)."""
        return self._call("wait", (n,), {})

    def waist(self, *, yaw_deg=None, pitch_deg=None, dry_run=False):
        """Turn or pitch the AgiBot G2 torso waist (``yaw_deg`` turns the upper body left/right;
        ``pitch_deg`` leans it forward/back).  Useful when a shelf or far table corner is just outside
        7-DoF arm reach.  After moving the waist, re-measure or call ``robot.look()`` because the head
        camera moves with the torso.
        """
        return self._call("waist", (), dict(yaw_deg=yaw_deg, pitch_deg=pitch_deg, dry_run=dry_run))

    def look(
        self,
        cams="head",
        *,
        grid=False,
        marks=None,
        masks=None,
        crop=None,
        zoom=None,
        tile=False,
        note=None,
        fresh=False,
    ):
        """Attach the current picture(s) of 'head', 'left_wrist', 'right_wrist', or 'all' to this cell's
        output.  Each motion call (`goto`, `gripper`, `home`, `wait`, `waist`) automatically refreshes
        all camera RGB-D images at the end of the motion, so `look()` after a motion is free (0 steps).
        Pass ``fresh=True`` only if you want to advance the simulator by 1 hold step before capturing.
        """
        return self._call(
            "look",
            (cams,),
            dict(grid=grid, marks=marks, masks=masks, crop=crop, zoom=zoom, tile=tile, note=note, fresh=fresh),
        )

    def __repr__(self) -> str:
        return (
            "robot: goto, gripper, home, wait, waist | find, measure, to_world, to_pixel | "
            "task, state, image, look, camera, things"
        )
