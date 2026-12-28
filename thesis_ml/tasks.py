from __future__ import annotations

from dataclasses import replace
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, make_scorer, mean_absolute_error

from .config_types import TaskConfig
from .errors import ExperimentError
from .task_presets import TaskPreset, get_task_preset


DEAP_INPUT_PREFIX = "deap"
CASE_INPUT_PREFIX = "case"
CONTINUOUS_SAM_PRESET_SET = "sam_continuous_1_9"


@dataclass(frozen=True)
class TaskDefinition:
    config: TaskConfig
    preset: TaskPreset

    # مشخص می‌کند مسئله از نوع طبقه‌بندی است یا نه.
    @property
    def is_classification(self) -> bool:
        return self.config.kind != "regression"

    # نام کلاس‌ها را به ترتیب کدگذاری برمی‌گرداند.
    @property
    def class_names(self) -> tuple[str, ...]:
        return tuple(self.preset.class_groups)

    # تعداد کلاس‌های تعریف‌شده را برمی‌گرداند.
    @property
    def class_count(self) -> int:
        return len(self.class_names) if self.is_classification else 1

    # معیار امتیازدهی مناسب مسئله را می‌سازد.
    @property
    def scorer(self) -> Any:
        if self.is_classification:
            return make_scorer(balanced_accuracy_score)
        return make_scorer(mean_absolute_error, greater_is_better=False)

    # مقادیر هدف را به برچسب کلاس یا مقدار عددی معتبر تبدیل می‌کند.
    def encode(self, values: pd.Series) -> pd.Series:
        numeric = pd.to_numeric(values, errors="coerce")
        valid = numeric.notna() & ~numeric.isin(self.preset.excluded_values)
        if not self.is_classification:
            return numeric.loc[valid].astype(float)

        if self.preset.cut_points:
            selected = numeric.loc[valid]
            if selected.empty:
                raise ExperimentError("Target encoding removed every sample")
            encoded_values = np.searchsorted(
                np.asarray(self.preset.cut_points, dtype=float),
                selected.to_numpy(dtype=float),
                side="right",
            )
            return pd.Series(
                encoded_values,
                index=selected.index,
                dtype="int64",
            )

        encoded = pd.Series(index=numeric.index, dtype="float64")
        for index, (_, members) in enumerate(self.preset.class_groups.items()):
            encoded.loc[numeric.isin(members)] = index
        encoded = encoded.loc[valid & encoded.notna()].astype(int)
        if encoded.empty:
            raise ExperimentError("Target encoding removed every sample")
        return encoded

    # شماره کلاس مثبت را در طبقه‌بندی دودویی پیدا می‌کند.
    def positive_index(self) -> int | None:
        if not self.is_classification or self.class_count != 2:
            return None
        if self.preset.positive_class is None:
            return 1
        try:
            return self.class_names.index(self.preset.positive_class)
        except ValueError as exc:
            raise ExperimentError(
                f"positive_class {self.preset.positive_class!r} is not in class_groups"
            ) from exc


# تعریف مسئله را از تنظیمات و الگوی برچسب‌ها می‌سازد.
def create_task(config: TaskConfig) -> TaskDefinition:
    return TaskDefinition(config, get_task_preset(config.preset_set, config.kind))


# بررسی می‌کند نام فایل با DEAP شروع شود.
def input_uses_deap(path: Path) -> bool:
    """Return True only when the input feature filename starts with ``deap``."""

    return path.name.casefold().startswith(DEAP_INPUT_PREFIX)


# بررسی می‌کند نام فایل با CASE شروع شود.
def input_uses_case(path: Path) -> bool:
    """Return True only when the input feature filename starts with ``case``."""

    return path.name.casefold().startswith(CASE_INPUT_PREFIX)


# مشخص می‌کند داده از برچسب‌های پیوسته SAM استفاده می‌کند.
def input_uses_continuous_sam(path: Path) -> bool:
    """Return True for datasets whose SAM labels are continuous on 1--9."""

    return input_uses_deap(path) or input_uses_case(path)


# الگوی برچسب‌ها را با توجه به نام فایل‌های ورودی تنظیم می‌کند.
def resolve_task_config_for_inputs(
    config: TaskConfig,
    input_paths: list[Path],
) -> TaskConfig:
    """Select continuous SAM when any input filename belongs to DEAP or CASE."""

    if any(input_uses_continuous_sam(path) for path in input_paths):
        return replace(config, preset_set=CONTINUOUS_SAM_PRESET_SET)
    return config
