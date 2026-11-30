"""The `robot` object inside the sandboxed Python REPL worker for Carrefour VLA episodes.

Strict import invariant: imports ONLY `hexashell.robot.proxy` so Landlock worker confinement and
`HostUnpickler` succeed without `mujoco` or `sim_twin` in the sandboxed subprocess.
"""

from __future__ import annotations

from ...robot import proxy as _dojo
from ...robot.proxy import Blocked, Dropped, NotExecuted, RobotError  # noqa: F401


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
        """Move `arm` ('left' or 'right') in `base_link` (+x into shelf bay, +y left, +z up)."""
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

    def gripper(self, arm="right", opening="close", *, gentle=False, max_force_n=None):
        """Command SwiftPicker jaws: 'open' (1.0, 94.8 mm), 0.54 / gentle=True (<=12.0 N), or 'close'."""
        return self._call(
            "gripper",
            (arm, opening),
            dict(gentle=gentle, max_force_n=max_force_n),
        )

    def squat(self, depth="deep", *, theta_rad=None, lean_rad=None, dry_run=False):
        """Engage or release 3-joint Z-squat ('deep', 'medium', 'stand') for shadowed Tier-1 bays."""
        return self._call(
            "squat",
            (depth,),
            dict(theta_rad=theta_rad, lean_rad=lean_rad, dry_run=dry_run),
        )

    def waist(self, *, yaw_deg=None, pitch_deg=None, dry_run=False):
        """Turn or pitch the AgiBot G2 torso waist."""
        return self._call("waist", (), dict(yaw_deg=yaw_deg, pitch_deg=pitch_deg, dry_run=dry_run))

    def gaze(self, yaw_deg=None, pitch_deg=None, *, target=None, dry_run=False):
        """Aim the 3-DoF camera neck (+24 deg pitch looks down into Tier 1)."""
        return self._call(
            "gaze",
            (yaw_deg, pitch_deg),
            dict(target=target, dry_run=dry_run),
        )

    def navigate(self, waypoint_id=None, *, standoff_xy=None, heading_deg=None, sku_id=None, dry_run=False):
        """Drive AMR base to bay standoff (enforces monotonic single-pass aisle order)."""
        return self._call(
            "navigate",
            (waypoint_id,),
            dict(standoff_xy=standoff_xy, heading_deg=heading_deg, sku_id=sku_id, dry_run=dry_run),
        )

    def local_search(self, direction="left", radius_m=0.18, *, search_radius_m=None, dry_run=False):
        """Shift AMR base laterally ('left' or 'right', radius_m <= 0.30 m) to clear shelf uprights."""
        return self._call(
            "local_search",
            (direction, radius_m),
            dict(search_radius_m=search_radius_m, dry_run=dry_run),
        )

    def orient_scan(self, arm="right", *, scan_axis="barcode_side_gusset", delta_rad=1.15):
        """Rotate wrist J7 (+1.15 rad) in the walkway to expose EAN-13 barcode and read weight/DDM."""
        return self._call(
            "orient_scan",
            (arm,),
            dict(scan_axis=scan_axis, delta_rad=delta_rad),
        )

    def check_compliance(self, sku_id=None, *, observed_weight_g=None, expected_weight_g=None, expiry_valid=True):
        """Verify ±8% net weight tolerance and expiry validity."""
        return self._call(
            "check_compliance",
            (sku_id,),
            dict(
                observed_weight_g=observed_weight_g,
                expected_weight_g=expected_weight_g,
                expiry_valid=expiry_valid,
            ),
        )

    assess_compliance = check_compliance

    def check_reachability(self, xyz, arm="right"):
        """Check IK reachability in `base_link` without moving or spending steps."""
        return self._call("check_reachability", (xyz, arm), {})

    def place_bag(self, container_id="Bag 1", *, bag=None, target_bag_index=None, arm="right", gentle=True):
        """Route via outer-flank waypoint above 'Bag 1'/'Bag 2'/'single_bin', open jaws to release, and return."""
        return self._call(
            "place_bag",
            (container_id,),
            dict(bag=bag, target_bag_index=target_bag_index, arm=arm, gentle=gentle),
        )

    def recover_oos(
        self,
        failure_reason="OUT_OF_STOCK_EMPTY_FACING",
        substitute_sku=None,
        escalate_to_human=True,
    ):
        """Report an empty out-of-stock shelf facing with human escalation and retrieve substitute info."""
        return self._call(
            "recover_oos",
            (failure_reason, substitute_sku, escalate_to_human),
            {},
        )

    def reject_distractor(self, sku_id=None, *, ocr_text="", reason="LOOKALIKE_DISTRACTOR_MISMATCH"):
        """Reject a look-alike French packaging distractor with zero grasp motions."""
        return self._call(
            "reject_distractor",
            (sku_id,),
            dict(ocr_text=ocr_text, reason=reason),
        )

    def mission_info(self, mission_id="mission_001", *, multi_order=True):
        """Fetch observable multi-order manifest (SKUs, French titles, aisles, tiers, bags, substitutes)."""
        return self._call("mission_info", (mission_id,), dict(multi_order=multi_order))

    def reticle(self, cam="head"):
        """Detect emerald [0, 230, 118] affordance reticle in `cam` and back-project to `base_link`."""
        return self._call("reticle", (cam,), {})

    def home(self, arm="both"):
        """Return 'left', 'right', or 'both' arms (and torso Z-squat) to ready flank posture."""
        return self._call("home", (arm,), {})

    def wait(self, n=10):
        """Hold current joint targets for `n` steps (1..300 @ 30 Hz)."""
        return self._call("wait", (n,), {})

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
        """Attach camera picture(s) ('head', 'left_wrist', 'right_wrist', 'overview', 'all')."""
        return self._call(
            "look",
            (cams,),
            dict(
                grid=grid,
                marks=marks,
                masks=masks,
                crop=crop,
                zoom=zoom,
                tile=tile,
                note=note,
                fresh=fresh,
            ),
        )

    def find(self, cam="head", text=None, *, at=None, points=None, labels=None, box=None):
        """Segment objects in `cam` (supports `robot.find()`, `robot.find('carton')`, `robot.find('head', ...)`)."""
        return self._call(
            "find",
            (cam, text),
            dict(at=at, points=points, labels=labels, box=box),
        )

    def measure(self, target=None, *, cams="auto"):
        """Measure 3-D `Thing` in `base_link` from Mask, MaskList, label string, or None."""
        return self._call("measure", (target,), dict(cams=cams))

    def to_world(self, cam="head", xy=None, *, z=None, pair=None):
        """Back-project 2-D pixel (or reticle when `xy=None`) into `base_link`."""
        return self._call("to_world", (cam, xy), dict(z=z, pair=pair))

    def to_pixel(self, xyz, cam="head"):
        """Project 3-D `base_link` point onto `cam` image pixels."""
        return self._call("to_pixel", (xyz, cam), {})

    def __repr__(self) -> str:
        return (
            "robot: goto, gripper, squat, waist, gaze, navigate, local_search, orient_scan, "
            "check_compliance, place_bag, recover_oos, reject_distractor, home, wait | "
            "look, find, measure, reticle, to_world, to_pixel | mission_info, task, state, camera, image, things"
        )
