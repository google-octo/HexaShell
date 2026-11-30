"""Protocol constants, task catalog, observable order metadata, and disjoint seed splits for Carrefour."""

from __future__ import annotations

from typing import Any

CAMERAS: tuple[str, ...] = ("head", "left_wrist", "right_wrist")
AUX_CAMERAS: tuple[str, ...] = ("overview",)

CAMERA_TO_MJCF: dict[str, str] = {
    "head": "head_camera",
    "left_wrist": "camera_wrist_l",
    "right_wrist": "camera_wrist_r",
    "overview": "store_overview_cam",
}

CAMERA_TO_VLA: dict[str, str] = {
    "head": "top",
    "left_wrist": "left",
    "right_wrist": "right",
}

ARMS: tuple[str, ...] = ("left", "right")
IMAGE_SIZE: int = 448
DT_S: float = 1.0 / 30.0
REPLIES: int = 16
EPISODE_S: float = 900.0

SHELF_TIER_TOP_Z: dict[int, float] = {
    1: 0.181,
    2: 0.541,
    3: 0.901,
    4: 1.261,
}

# Attached Dual-Bag Tote in base_link coordinates (rigidly mounted to AMR chassis)
BAG_SITES_BASE: dict[str, tuple[float, float, float]] = {
    "Bag 1": (0.26, -0.44, 0.48),
    "Bag 2": (0.10, -0.44, 0.48),
    "single_bin": (0.18, -0.44, 0.48),
}

# Store navigation standoffs (planar AMR base_x, base_y, base_yaw_rad) — observable map waypoints, zero SKU pos_xyz
WAYPOINTS: dict[str, tuple[float, float, float]] = {
    "Aisle_10:Bay_1": (0.05, 0.40, 0.0),
    "Aisle_10:Bay_2": (0.10, 1.48, 0.0),
    "Aisle_10:Bay_3": (0.10, 1.48, 0.0),
    "Aisle_11:Bay_3": (-0.05, 1.66, 3.14159),
    "Aisle_11:Bay_2": (-0.08, 1.25, 3.14159),
    "Aisle_11:Bay_4": (-0.08, 1.25, 3.14159),
    "Aisle_11:Bay_1": (-0.05, 0.45, 3.14159),
    "Aisle_11:Bay_5": (-0.05, 0.45, 3.14159),
    "Aisle_11:Bay_5_Sub": (-0.05, 0.72, 3.14159),
}

# Observable-only customer order catalog (strictly ZERO ground-truth pos_xyz or half_size_xyz!)
ORDER_CATALOG: dict[str, dict[str, Any]] = {
    "SKU_CEREAL_CHOCO_750G": {
        "sku_id": "SKU_CEREAL_CHOCO_750G",
        "label_title": "CHOCO CROUSTI",
        "label_sub": "750g CEREALES",
        "expected_weight_g": 750.0,
        "ean": "3245412567812",
        "ddm": "12/2027",
        "aisle": "Aisle_10",
        "tier": 3,
        "waypoint_id": "Aisle_10:Bay_1",
        "standoff_xy_yaw": (0.05, 0.40, 0.0),
        "bag": "Bag 1",
        "order_id": "Order_1",
        "substitute_sku": None,
    },
    "SKU_LU_PETIT_BEURRE_200G": {
        "sku_id": "SKU_LU_PETIT_BEURRE_200G",
        "label_title": "LU PETIT BEURRE",
        "label_sub": "200g BISCUITS",
        "expected_weight_g": 200.0,
        "ean": "7622210449283",
        "ddm": "09/2027",
        "aisle": "Aisle_10",
        "tier": 2,
        "waypoint_id": "Aisle_10:Bay_3",
        "standoff_xy_yaw": (0.10, 1.48, 0.0),
        "bag": "Bag 2",
        "order_id": "Order_2",
        "substitute_sku": None,
    },
    "SKU_WHEAT_FLOUR_1KG": {
        "sku_id": "SKU_WHEAT_FLOUR_1KG",
        "label_title": "FARINE DE BLE",
        "label_sub": "1kg T55",
        "expected_weight_g": 1000.0,
        "ean": "3245419988771",
        "ddm": "11/2027",
        "aisle": "Aisle_11",
        "tier": 2,
        "waypoint_id": "Aisle_11:Bay_3",
        "standoff_xy_yaw": (-0.05, 1.66, 3.14159),
        "bag": None,
        "order_id": None,
        "substitute_sku": None,
    },
    "SKU_PURE_CANE_SUGAR_1KG": {
        "sku_id": "SKU_PURE_CANE_SUGAR_1KG",
        "label_title": "SUCRE PUR CANNE",
        "label_sub": "1kg EXTRA FIN",
        "expected_weight_g": 1000.0,
        "ean": "3245411122334",
        "ddm": "06/2028",
        "aisle": "Aisle_11",
        "tier": 1,
        "waypoint_id": "Aisle_11:Bay_2",
        "standoff_xy_yaw": (-0.08, 1.25, 3.14159),
        "bag": "Bag 1",
        "order_id": "Order_1",
        "substitute_sku": None,
    },
    "SKU_SUGAR_CUBES_500G": {
        "sku_id": "SKU_SUGAR_CUBES_500G",
        "label_title": "SUCRE EN MORCEAUX",
        "label_sub": "500g",
        "expected_weight_g": 500.0,
        "ean": "3245415566778",
        "ddm": "08/2028",
        "aisle": "Aisle_11",
        "tier": 2,
        "waypoint_id": "Aisle_11:Bay_1",
        "standoff_xy_yaw": (-0.05, 0.45, 3.14159),
        "bag": "Bag 2",
        "order_id": "Order_2",
        "substitute_sku": "SKU_POWDERED_SUGAR_500G",
    },
    "SKU_POWDERED_SUGAR_500G": {
        "sku_id": "SKU_POWDERED_SUGAR_500G",
        "label_title": "SUCRE EN POUDRE",
        "label_sub": "500g GLACE",
        "expected_weight_g": 500.0,
        "ean": "3245415566990",
        "ddm": "10/2028",
        "aisle": "Aisle_11",
        "tier": 2,
        "waypoint_id": "Aisle_11:Bay_5_Sub",
        "standoff_xy_yaw": (-0.05, 0.72, 3.14159),
        "bag": "Bag 2",
        "order_id": "Order_2",
        "substitute_sku": None,
    },
}

TASKS: dict[str, dict[str, Any]] = {
    "tier3_nominal_pick_scan_bag": {
        "id": "T1",
        "step_limit": 600,
        "max_turns": 16,
        "abilities": ("A1", "A2", "A7", "A8"),
        "target_skus": ("SKU_CEREAL_CHOCO_750G",),
        "target_bags": {"SKU_CEREAL_CHOCO_750G": "Bag 1"},
        "start_pose": (0.05, 0.40, 0.0),
        "start_gaze": (0.0, 0.08),
        "requires_scan": True,
        "instruction": (
            "Pick 'CHOCO CROUSTI' (750g breakfast cereal) from Aisle_10 Tier 3 without shelf-lip collision "
            "(clamp force <= 12.0 N), rotate the right wrist to scan its side-gusset EAN-13 barcode, verify "
            "weight/expiry compliance, and place it inside Bag 1."
        ),
    },
    "tier2_occluded_local_search": {
        "id": "T2",
        "step_limit": 600,
        "max_turns": 16,
        "abilities": ("A1", "A2", "A3", "A7", "A8"),
        "target_skus": ("SKU_LU_PETIT_BEURRE_200G",),
        "target_bags": {"SKU_LU_PETIT_BEURRE_200G": "Bag 2"},
        "start_pose": (0.10, 1.48, 0.0),
        "start_gaze": (0.0, 0.18),
        "requires_local_search": True,
        "requires_scan": True,
        "instruction": (
            "Locate 'LU PETIT BEURRE' (200g biscuits) on Aisle_10 Tier 2 (partially occluded behind a vertical "
            "shelf upright), perform a bounded local search (radius <= 0.30 m) to align clear of the upright, "
            "pick gently (F <= 12.0 N), scan, and place it inside Bag 2."
        ),
    },
    "tier2_distractor_ocr_gate": {
        "id": "T3",
        "step_limit": 300,
        "max_turns": 16,
        "abilities": ("A4", "A8"),
        "target_skus": ("SKU_PURE_CANE_SUGAR_1KG",),
        "distractor_sku": "SKU_WHEAT_FLOUR_1KG",
        "target_bags": {},
        "start_pose": (-0.05, 1.66, 3.14159),
        "start_gaze": (0.0, 0.18),
        "requires_distractor_reject": True,
        "instruction": (
            "Inspect Aisle_11 Tier 2 Bay 3 while searching for 'SUCRE PUR CANNE' (1kg pure cane sugar). "
            "Verify the verbatim French packaging label via high-res ROI OCR; if the facing is a look-alike "
            "distractor (such as 'FARINE DE BLE'), dispatch zero grasp motions and reject the distractor."
        ),
    },
    "tier1_shadow_zsquat_pick": {
        "id": "T4",
        "step_limit": 600,
        "max_turns": 16,
        "abilities": ("A1", "A2", "A4", "A5", "A7", "A8"),
        "target_skus": ("SKU_PURE_CANE_SUGAR_1KG",),
        "target_bags": {"SKU_PURE_CANE_SUGAR_1KG": "Bag 1"},
        "start_pose": (-0.08, 1.25, 3.14159),
        "start_gaze": (0.0, 0.22),
        "requires_zsquat": True,
        "instruction": (
            "Perceive and pick 'SUCRE PUR CANNE' (1kg pure cane sugar) deeply recessed on shadowed (<120 lux) "
            "Aisle_11 Tier 1 using a whole-body Z-squat without colliding with the Tier-2 overhang (F <= 12.0 N), "
            "verify compliance, and place it inside Bag 1."
        ),
    },
    "tier2_oos_substitute_recovery": {
        "id": "T5",
        "step_limit": 650,
        "max_turns": 16,
        "abilities": ("A1", "A2", "A4", "A6", "A7", "A8"),
        "target_skus": ("SKU_SUGAR_CUBES_500G",),
        "substitute_sku": "SKU_POWDERED_SUGAR_500G",
        "target_bags": {"SKU_POWDERED_SUGAR_500G": "Bag 2"},
        "start_pose": (-0.05, 0.45, 3.14159),
        "start_gaze": (0.0, 0.20),
        "requires_oos_recovery": True,
        "instruction": (
            "Inspect 'SUCRE EN MORCEAUX' (500g sugar cubes) on Aisle_11 Tier 2 Bay 1. If the facing is empty "
            "(out-of-stock rupture tag), log OOS recovery with human escalation and authorized substitute "
            "'SUCRE EN POUDRE' (500g powdered sugar), shift to the adjacent bay, pick the substitute within "
            "F <= 12.0 N, and place it inside Bag 2."
        ),
    },
    "full_5sku_multiorder_mission": {
        "id": "T6",
        "step_limit": 1800,
        "max_turns": 16,
        "abilities": ("A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8"),
        "target_skus": (
            "SKU_CEREAL_CHOCO_750G",
            "SKU_LU_PETIT_BEURRE_200G",
            "SKU_PURE_CANE_SUGAR_1KG",
            "SKU_SUGAR_CUBES_500G",
        ),
        "substitute_sku": "SKU_POWDERED_SUGAR_500G",
        "distractor_sku": "SKU_WHEAT_FLOUR_1KG",
        "target_bags": {
            "SKU_CEREAL_CHOCO_750G": "Bag 1",
            "SKU_LU_PETIT_BEURRE_200G": "Bag 2",
            "SKU_PURE_CANE_SUGAR_1KG": "Bag 1",
            "SKU_POWDERED_SUGAR_500G": "Bag 2",
        },
        "start_pose": (0.04, -0.05, 0.0),
        "start_gaze": (0.0, 0.0),
        "requires_local_search": True,
        "requires_distractor_reject": True,
        "requires_zsquat": True,
        "requires_oos_recovery": True,
        "requires_monotonic_aisles": True,
        "instruction": (
            "Execute the full multi-order Carrefour dry-grocery mission in a single monotonic pass (Aisle_10 "
            "then Aisle_11, never revisiting an exited aisle): fulfill Order 1 -> Bag 1 ('CHOCO CROUSTI' 750g, "
            "'SUCRE PUR CANNE' 1kg on shadowed Tier 1) and Order 2 -> Bag 2 ('LU PETIT BEURRE' 200g occluded "
            "behind upright, plus 'SUCRE EN MORCEAUX' 500g recovering via substitute 'SUCRE EN POUDRE' 500g if OOS), "
            "while rejecting look-alike distractor 'FARINE DE BLE' 1kg with zero false grasps."
        ),
    },
}

TASK_ALIASES: dict[str, str] = {
    meta["id"].lower(): name for name, meta in TASKS.items()
}

SPLIT_SEEDS: dict[str, tuple[int, ...]] = {
    "train": (100, 101, 102, 103, 104),
    "val": (200, 201, 202, 203, 204),
    "test": (0, 1, 2),
}


def resolve_task(name: str) -> tuple[str, dict[str, Any]]:
    """Resolve canonical Carrefour task name or short alias ('T1'..'T6')."""
    key = str(name or "").strip()
    if key in TASKS:
        return key, dict(TASKS[key])
    low = key.lower()
    if low in TASK_ALIASES:
        canon = TASK_ALIASES[low]
        return canon, dict(TASKS[canon])
    raise ValueError(f"Unknown Carrefour task {name!r}; expected one of {', '.join(TASKS)}")


def resolve_task_from_instruction(instruction: str) -> str:
    """Map a Mode B /act instruction string to the closest representative Carrefour task."""
    low = str(instruction or "").lower()
    if "sku_cereal_choco_750g" in low or "choco crousti" in low or "cereal" in low:
        return "tier3_nominal_pick_scan_bag"
    if "sku_lu_petit_beurre_200g" in low or "petit beurre" in low or "biscuit" in low:
        return "tier2_occluded_local_search"
    if "sku_wheat_flour_1kg" in low or ("farine" in low and "sucre" not in low):
        return "tier2_distractor_ocr_gate"
    if "sku_pure_cane_sugar_1kg" in low or "sucre pur canne" in low or "cane sugar" in low:
        return "tier1_shadow_zsquat_pick"
    if (
        "sku_sugar_cubes_500g" in low
        or "sku_powdered_sugar_500g" in low
        or "sucre en poudre" in low
        or "powdered sugar" in low
    ):
        return "tier2_oos_substitute_recovery"
    return "full_5sku_multiorder_mission"


def seed_split(seed: int) -> str:
    """Return 'train', 'val', or 'test' for a canonical Carrefour seed."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"Carrefour seed must be int (not bool), got {seed!r}")
    for split_name, seeds in SPLIT_SEEDS.items():
        if seed in seeds:
            return split_name
    raise ValueError(
        f"Seed {seed} is not in any Carrefour split ({SPLIT_SEEDS})"
    )


def assert_split_allowed(
    split: str,
    seed: int | str,
    maybe_seed: int | None = None,
    *,
    allow_val_in_train: bool = False,
) -> None:
    """Enforce disjoint train/val/test seed guardrails, strictly blocking held-out test seeds (0, 1, 2)."""
    if maybe_seed is not None and isinstance(seed, str):
        resolve_task(seed)
        actual_seed: Any = maybe_seed
    else:
        actual_seed = seed

    if isinstance(actual_seed, bool) or not isinstance(actual_seed, int):
        raise ValueError(f"Carrefour seed must be int (not bool), got {actual_seed!r}")
    split_norm = str(split or "").strip().lower()
    if split_norm not in SPLIT_SEEDS:
        raise ValueError(f"Invalid Carrefour split {split!r}; expected one of {tuple(SPLIT_SEEDS)}")

    allowed = set(SPLIT_SEEDS[split_norm])
    if split_norm == "train" and allow_val_in_train:
        allowed.update(SPLIT_SEEDS["val"])

    if actual_seed not in allowed:
        actual_bucket = next((k for k, v in SPLIT_SEEDS.items() if actual_seed in v), "unassigned")
        raise RuntimeError(
            f"SPLIT GUARD VIOLATION: seed={actual_seed} belongs to split={actual_bucket!r}, "
            f"which is forbidden under active split={split_norm!r} (allowed={sorted(allowed)})"
        )
