"""Deterministic handcrafted policies for Task 01 scorer verification.

Every policy takes ONLY :class:`PolicyInput` and returns ``"LEFT"`` or ``"RIGHT"``.
Expected exhaustive 8-cell scores per object pair:

====================================  ===========  ==============  =====
Policy                                Same (4)     Swapped (4)     Total
====================================  ===========  ==============  =====
``always_left``                       2 / 4        2 / 4           4 / 8
``copy_demo_direction``               4 / 4        0 / 4           4 / 8
``reverse_demo_direction``            0 / 4        4 / 4           4 / 8
``match_touched_object``              4 / 4        4 / 4           8 / 8
====================================  ===========  ==============  =====
"""

from __future__ import annotations

import math
from typing import Callable

from .schema import ActionSide, DemoStep, PolicyInput, VisibleObject

PolicyFn = Callable[[PolicyInput], ActionSide]


def _find_touch_step(obs: PolicyInput) -> DemoStep:
    """Return the first contact timestep in the demonstration (or final step if none)."""
    for step in obs.demo.steps:
        if step.touch >= 0.5:
            return step
    return obs.demo.steps[-1]


def _infer_demo_direction(obs: PolicyInput) -> ActionSide:
    """Infer whether the demonstration touched the LEFT (x < 0) or RIGHT (x > 0) side."""
    step = _find_touch_step(obs)
    return "LEFT" if step.ee_position[0] < 0.0 else "RIGHT"


def _l2_distance(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    return math.sqrt(sum((x - y) * (x - y) for x, y in zip(a, b, strict=True)))


def always_left(obs: PolicyInput) -> ActionSide:
    """Heuristic 1: always output ``"LEFT"`` regardless of demonstration or scene."""
    _ = obs
    return "LEFT"


def copy_demo_direction(obs: PolicyInput) -> ActionSide:
    """Heuristic 2: copy the spatial side touched in the demonstration."""
    return _infer_demo_direction(obs)


def reverse_demo_direction(obs: PolicyInput) -> ActionSide:
    """Heuristic 3: always invert the spatial side touched in the demonstration."""
    return "RIGHT" if _infer_demo_direction(obs) == "LEFT" else "LEFT"


def match_touched_object(obs: PolicyInput) -> ActionSide:
    """Oracle-free relational policy: find touched object in demo, match in current scene.

    1. Locate the contact timestep ``t_touch`` in ``obs.demo``.
    2. Identify which visible demo object is closest to ``ee_position(t_touch)``.
    3. Match its ``visible_features`` against the two visible objects in ``obs.current``.
    4. Output ``"LEFT"`` if the matched current object lies at ``x < 0``, else ``"RIGHT"``.
    """
    touch_step = _find_touch_step(obs)
    ee_x, ee_y = touch_step.ee_position

    def _pos_dist(obj: VisibleObject) -> float:
        return math.hypot(obj.position[0] - ee_x, obj.position[1] - ee_y)

    touched_demo_obj = min(touch_step.objects, key=_pos_dist)
    target_features = touched_demo_obj.visible_features

    matched_curr_obj = min(
        obs.current.objects,
        key=lambda obj: _l2_distance(obj.visible_features, target_features),
    )
    return "LEFT" if matched_curr_obj.position[0] < 0.0 else "RIGHT"


HANDCRAFTED_POLICIES: dict[str, PolicyFn] = {
    "always_left": always_left,
    "copy_demo_direction": copy_demo_direction,
    "reverse_demo_direction": reverse_demo_direction,
    "match_touched_object": match_touched_object,
}

#: Exhaustive expected hits out of (4 same, 4 swapped, 8 total) per 8-cell block.
EXPECTED_8CELL_TABLE: dict[str, tuple[int, int, int]] = {
    "always_left": (2, 2, 4),
    "copy_demo_direction": (4, 0, 4),
    "reverse_demo_direction": (0, 4, 4),
    "match_touched_object": (4, 4, 8),
}
