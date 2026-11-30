"""Task list, stage StepOut budgets, and stratified Train / Val / Test split guardrails for GenieSim g2op_manip."""

from __future__ import annotations

from typing import Any

CAMERAS = ("head", "left_wrist", "right_wrist")
CAMERA_TO_GENIESIM = {"head": "head", "left_wrist": "hand_left", "right_wrist": "hand_right"}
GENIESIM_TO_CAMERA = {v: k for k, v in CAMERA_TO_GENIESIM.items()}
ARMS = ("left", "right")

#: Control frequency in GenieSim PiEnv (30 Hz)
DT_S = 1.0 / 30.0
REPLIES = 60
EPISODE_S = 5400.0

#: Canonical CLI config name -> sub_task_name in llm_task/ and dataset folder
TASKS: dict[str, dict[str, Any]] = {
    "g2op_manip_place_block_into_box": {
        "sub_task": "place_block_into_box",
        "dataset": "place_block_into_box",
        "num_instances": 20,
        "problems_step_out": (200, 200, 400),
        "instructions_step_out": (400, 400),
        "step_limit": 800,
    },
    "g2op_manip_bimanual_hold_pot": {
        "sub_task": "hold_pot",
        "dataset": "hold_pot",
        "num_instances": 20,
        "problems_step_out": (900, 900),
        "instructions_step_out": (900, 900),
        "step_limit": 1800,
    },
    "g2op_manip_pour_workpiece": {
        "sub_task": "pour_workpiece",
        "dataset": "pour_workpiece",
        "num_instances": 20,
        "problems_step_out": (900,),
        "instructions_step_out": (900,),
        "step_limit": 900,
    },
    "g2op_manip_scoop_popcorn": {
        "sub_task": "scoop_popcorn",
        "dataset": "scoop_popcorn",
        "num_instances": 20,
        "problems_step_out": (900,),
        "instructions_step_out": (900,),
        "step_limit": 900,
    },
    "g2op_manip_open_door": {
        "sub_task": "open_door",
        "dataset": "open_door",
        "num_instances": 20,
        "problems_step_out": (450,),
        "instructions_step_out": (450,),
        "step_limit": 450,
    },
    "g2op_manip_clean_the_desktop": {
        "sub_task": "clean_the_desktop",
        "dataset": "clean_the_desktop",
        "num_instances": 10,
        "problems_step_out": (600, 600, 600, 600, 300),
        "instructions_step_out": (600, 600, 600, 600, 300),
        "step_limit": 2700,
    },
    "g2op_manip_stock_and_straighten_shelf": {
        "sub_task": "stock_and_straighten_shelf",
        "dataset": "stock_and_straighten_shelf",
        "num_instances": 10,
        "problems_step_out": (300, 300, 600, 600, 300),
        "instructions_step_out": (400, 600, 600),
        "step_limit": 2100,
    },
    "g2op_manip_take_wrong_item_shelf": {
        "sub_task": "take_wrong_item_shelf",
        "dataset": "take_wrong_item_shelf",
        "num_instances": 20,
        "problems_step_out": (300, 400),
        "instructions_step_out": (300, 400),
        "step_limit": 700,
    },
    "g2op_manip_sorting_packages": {
        "sub_task": "sorting_packages",
        "dataset": "sorting_packages",
        "num_instances": 10,
        "problems_step_out": (600, 300, 900, 900, 900),
        "instructions_step_out": (600, 900, 900, 900),
        "step_limit": 3600,
    },
    "g2op_manip_sorting_packages_continuous": {
        "sub_task": "sorting_packages_continuous",
        "dataset": "sorting_packages",
        "num_instances": 10,
        "problems_step_out": (1500, 1500, 1500, 1500),
        "instructions_step_out": (600, 900, 900, 900) * 4,
        "step_limit": 6000,
    },
    "g2op_if_pick_billiards_color": {
        "category": "if",
        "eval_task": "table_task_1_g2_op",
        "sub_task": "pick_billiards_color",
        "dataset": "pick_billards_color_500",
        "num_instances": 25,
        "step_limit": 1200,
        "splits": {
            "train": (0, 1, 2, 12, 13, 14),
            "val": (3, 4, 5, 15, 16, 17),
            "test": (6, 7, 8, 9, 10, 11, 18, 19, 20, 21, 22, 23, 24),
        },
    },
    "g2op_if_pick_block_color": {
        "category": "if",
        "eval_task": "table_task_1_g2_op",
        "sub_task": "pick_block_color",
        "dataset": "pick_block_color_500",
        "num_instances": 20,
        "step_limit": 1200,
        "splits": {
            "train": (0, 1, 2, 10, 11),
            "val": (3, 4, 12, 13, 14),
            "test": (5, 6, 7, 8, 9, 15, 16, 17, 18, 19),
        },
    },
    "g2op_if_pick_block_number": {
        "category": "if",
        "eval_task": "table_task_0_g2_op",
        "sub_task": "pick_block_number",
        "dataset": "pick_block_number_500",
        "num_instances": 19,
        "step_limit": 1200,
        "splits": {
            "train": (0, 1, 2, 10, 11),
            "val": (3, 4, 12, 13, 14),
            "test": (5, 6, 7, 8, 9, 15, 16, 17, 18),
        },
    },
    "g2op_if_pick_block_shape": {
        "category": "if",
        "eval_task": "table_task_0_g2_op",
        "sub_task": "pick_block_shape",
        "dataset": "pick_block_shape_500",
        "num_instances": 20,
        "step_limit": 1200,
        "splits": {
            "train": (0, 1, 2, 10, 11),
            "val": (3, 4, 12, 13, 14),
            "test": (5, 6, 7, 8, 9, 15, 16, 17, 18, 19),
        },
    },
    "g2op_if_pick_block_size": {
        "category": "if",
        "eval_task": "table_task_1_g2_op",
        "sub_task": "pick_block_size",
        "dataset": "pick_block_size_500",
        "num_instances": 50,
        "step_limit": 1200,
        "splits": {
            "train": (0, 1, 2, 3, 4, 5, 25, 26, 27, 28, 29, 30),
            "val": (6, 7, 8, 9, 10, 11, 31, 32, 33, 34, 35, 36),
            "test": tuple(range(12, 25)) + tuple(range(37, 50)),
        },
    },
    "g2op_if_pick_common_sense": {
        "category": "if",
        "eval_task": "table_task_0_g2_op",
        "sub_task": "pick_common_sense",
        "dataset": "pick_common_sense_500",
        "num_instances": 25,
        "step_limit": 1200,
        "splits": {
            "train": (0, 1, 2, 12, 13, 14),
            "val": (3, 4, 5, 15, 16, 17),
            "test": (6, 7, 8, 9, 10, 11, 18, 19, 20, 21, 22, 23, 24),
        },
    },
    "g2op_if_pick_follow_logic_or": {
        "category": "if",
        "eval_task": "table_task_0_g2_op",
        "sub_task": "pick_follow_logic_or",
        "dataset": "pick_follow_logic_(or)_500",
        "num_instances": 50,
        "step_limit": 1200,
        "splits": {
            "train": (0, 1, 2, 3, 4, 5, 25, 26, 27, 28, 29, 30),
            "val": (6, 7, 8, 9, 10, 11, 31, 32, 33, 34, 35, 36),
            "test": tuple(range(12, 25)) + tuple(range(37, 50)),
        },
    },
    "g2op_if_pick_object_type": {
        "category": "if",
        "eval_task": "table_task_0_g2_op",
        "sub_task": "pick_object_type",
        "dataset": "pick_object_type_500",
        "num_instances": 25,
        "step_limit": 1200,
        "splits": {
            "train": (0, 1, 2, 12, 13, 14),
            "val": (3, 4, 5, 15, 16, 17),
            "test": (6, 7, 8, 9, 10, 11, 18, 19, 20, 21, 22, 23, 24),
        },
    },
    "g2op_if_pick_specific_object": {
        "category": "if",
        "eval_task": "table_task_0_g2_op",
        "sub_task": "pick_specific_object",
        "dataset": "pick_specific_object_500",
        "num_instances": 25,
        "step_limit": 1200,
        "splits": {
            "train": (0, 1, 2, 12, 13, 14),
            "val": (3, 4, 5, 15, 16, 17),
            "test": (6, 7, 8, 9, 10, 11, 18, 19, 20, 21, 22, 23, 24),
        },
    },
    "g2op_if_straighten_object": {
        "category": "if",
        "eval_task": "table_task_0_g2_op",
        "sub_task": "straighten_object",
        "dataset": "straighten_object_500",
        "num_instances": 50,
        "step_limit": 1200,
        "splits": {
            "train": (0, 1, 2, 3, 4, 5, 25, 26, 27, 28, 29, 30),
            "val": (6, 7, 8, 9, 10, 11, 31, 32, 33, 34, 35, 36),
            "test": tuple(range(12, 25)) + tuple(range(37, 50)),
        },
    },
}

SUB_TO_TASK = {v["sub_task"]: k for k, v in TASKS.items()}

MANIP_TASKS: tuple[str, ...] = tuple(k for k, v in TASKS.items() if v.get("category", "manip") == "manip")
IF_TASKS: tuple[str, ...] = tuple(k for k, v in TASKS.items() if v.get("category") == "if")

#: Stratified instance splits (§ 4.1 of hexashell_geniesim_plan.md & § 2 of hexashell_geniesim_if_plan.md)
SPLIT_INSTANCES_20 = {
    "train": (0, 1, 2, 10, 11),
    "val": (3, 4, 12, 13, 14),
    "test": (5, 6, 7, 8, 9, 15, 16, 17, 18, 19),
}
SPLIT_INSTANCES_10 = {
    "train": (0, 1, 2),
    "val": (3, 4),
    "test": (5, 6, 7, 8, 9),
}
IF_SPLIT_INSTANCES_19 = TASKS["g2op_if_pick_block_number"]["splits"]
IF_SPLIT_INSTANCES_20 = SPLIT_INSTANCES_20
IF_SPLIT_INSTANCES_25 = TASKS["g2op_if_pick_billiards_color"]["splits"]
IF_SPLIT_INSTANCES_50 = TASKS["g2op_if_pick_block_size"]["splits"]

IF_STRATIFIED_EVAL_INSTANCES: dict[str, dict[str, tuple[int, int]]] = {
    "train": {
        "g2op_if_pick_billiards_color": (0, 12),
        "g2op_if_pick_block_color": (0, 10),
        "g2op_if_pick_block_number": (0, 10),
        "g2op_if_pick_block_shape": (0, 10),
        "g2op_if_pick_block_size": (0, 25),
        "g2op_if_pick_common_sense": (0, 12),
        "g2op_if_pick_follow_logic_or": (0, 25),
        "g2op_if_pick_object_type": (0, 12),
        "g2op_if_pick_specific_object": (0, 12),
        "g2op_if_straighten_object": (0, 25),
    },
    "test": {
        "g2op_if_pick_billiards_color": (6, 18),
        "g2op_if_pick_block_color": (5, 15),
        "g2op_if_pick_block_number": (5, 15),
        "g2op_if_pick_block_shape": (5, 15),
        "g2op_if_pick_block_size": (12, 37),
        "g2op_if_pick_common_sense": (6, 18),
        "g2op_if_pick_follow_logic_or": (12, 37),
        "g2op_if_pick_object_type": (6, 18),
        "g2op_if_pick_specific_object": (6, 18),
        "g2op_if_straighten_object": (12, 37),
    },
}

SPLIT_SEEDS = {"train": 100, "val": 200, "test": 1}


def resolve_task(name: str) -> tuple[str, dict[str, Any]]:
    """Return (canonical_task_name, task_meta) for a g2op_manip_*, g2op_if_*, or bare sub_task_name."""
    if name in TASKS:
        return name, TASKS[name]
    if name in SUB_TO_TASK:
        canon = SUB_TO_TASK[name]
        return canon, TASKS[canon]
    for prefix in ("g2op_manip_", "g2op_if_"):
        prefixed = f"{prefix}{name}"
        if prefixed in TASKS:
            return prefixed, TASKS[prefixed]
    raise ValueError(f"unknown GenieSim task {name!r}; expected one of {sorted(SUB_TO_TASK)}")


def allowed_instances(task: str, split: str) -> tuple[int, ...]:
    """Allowed scene_instance_ids for ``task`` under ``split`` ('train', 'val', or 'test')."""
    if split not in ("train", "val", "test"):
        raise ValueError(f"split must be 'train', 'val', or 'test', got {split!r}")
    _, meta = resolve_task(task)
    if "splits" in meta and meta["splits"] is not None:
        return tuple(meta["splits"][split])
    if meta["num_instances"] == 20:
        return SPLIT_INSTANCES_20[split]
    if meta["num_instances"] == 10:
        return SPLIT_INSTANCES_10[split]
    raise ValueError(f"no split table configured for task {task!r} (num_instances={meta['num_instances']})")


def instance_split(task: str, instance_id: int) -> str:
    """Return which split ('train', 'val', or 'test') owns ``instance_id`` for ``task``."""
    if isinstance(instance_id, bool):
        raise ValueError("instance_id must be int, not bool")
    iid = int(instance_id)
    for s in ("train", "val", "test"):
        if iid in allowed_instances(task, s):
            return s
    raise ValueError(f"instance_id {instance_id} is out of range for task {task!r}")


def assert_split_allowed(split: str, task: str, instance_id: int, *, allow_val_in_train: bool = False) -> None:
    """Abort if ``instance_id`` does not belong to ``split`` (hard guardrail against test-set leakage)."""
    if isinstance(instance_id, bool):
        raise ValueError("instance_id must be int, not bool")
    allowed = set(allowed_instances(task, split))
    if allow_val_in_train and split == "train":
        allowed |= set(allowed_instances(task, "val"))
    iid = int(instance_id)
    if iid not in allowed:
        actual = instance_split(task, iid)
        raise RuntimeError(
            f"SPLIT GUARD VIOLATION: task={task!r} instance_id={instance_id} belongs to split={actual!r}, "
            f"which is forbidden when running under split={split!r} (allowed={sorted(allowed)})."
        )
