from __future__ import annotations
from dataclasses import dataclass
from .errors import ExperimentError


@dataclass(frozen=True)
class TaskPreset:
    class_groups: dict[str, tuple[float, ...]]
    excluded_values: tuple[float, ...] = ()
    positive_class: str | None = None
    # Ordered boundaries for continuous targets.  When present, class_groups
    # supplies class names/order while numeric values are encoded by intervals.
    # np.searchsorted(..., side="right") makes every boundary left-inclusive.
    cut_points: tuple[float, ...] = ()


# Presets for targets measured on a 1--9 Self-Assessment Manikin (SAM) scale.
# Dictionary order is the encoded class order (0, 1, ...).
SAM_1_9_PRESETS: dict[str, TaskPreset] = {
    "binary": TaskPreset(
        class_groups={"low": (1, 2, 3, 4), "high": (6, 7, 8, 9)},
        excluded_values=(5,),
        positive_class="high",
    ),
    "ternary": TaskPreset(
        class_groups={
            "low": (1, 2, 3),
            "middle": (4, 5, 6),
            "high": (7, 8, 9),
        },
    ),
    "multiclass": TaskPreset(
        class_groups={f"sam_{value}": (value,) for value in range(1, 10)},
    ),
    "regression": TaskPreset(class_groups={}),
}


# DEAP ratings are continuous values on the same 1--9 SAM scale.  Fixed
# midpoints preserve the meaning of the original integer groups without
# rounding or deriving thresholds from the observed dataset.
SAM_CONTINUOUS_1_9_PRESETS: dict[str, TaskPreset] = {
    "binary": TaskPreset(
        class_groups={"low": (), "high": ()},
        excluded_values=(5.0,),
        positive_class="high",
        cut_points=(5.0,),
    ),
    "ternary": TaskPreset(
        class_groups={"low": (), "middle": (), "high": ()},
        cut_points=(3.5, 6.5),
    ),
    "multiclass": TaskPreset(
        class_groups={f"sam_{value}": () for value in range(1, 10)},
        cut_points=tuple(value + 0.5 for value in range(1, 9)),
    ),
    "regression": TaskPreset(class_groups={}),
}


TASK_PRESET_SETS: dict[str, dict[str, TaskPreset]] = {
    "sam_1_9": SAM_1_9_PRESETS,
    "sam_continuous_1_9": SAM_CONTINUOUS_1_9_PRESETS,
}


# الگوی تعریف برچسب‌ها را برای نوع مسئله پیدا می‌کند.
def get_task_preset(preset_set: str, kind: str) -> TaskPreset:
    """Return the declared preset or fail before any experiment is run."""

    try:
        presets = TASK_PRESET_SETS[preset_set]
    except KeyError as exc:
        available = ", ".join(sorted(TASK_PRESET_SETS))
        raise ExperimentError(
            f"Unknown task preset set {preset_set!r}; available: {available}"
        ) from exc
    try:
        return presets[kind]
    except KeyError as exc:
        available = ", ".join(sorted(presets))
        raise ExperimentError(
            f"Preset set {preset_set!r} does not define task kind {kind!r}; "
            f"available: {available}"
        ) from exc
