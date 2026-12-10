"""Export the thesis model's per-trial aggregation before task filtering."""

import filecmp
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

FEATURE_COUNTS = {"hc_": 29, "nvg_": 48, "hvg_": 48}
TRIAL_COLUMNS = ["subject_id", "movie_order_index", "emotion"]
GROUP_COLUMNS = ["subject_id", "emotion", "movie_order_index", "trial_id"]
REQUIRED_RATINGS = ["sam_valence", "sam_arousal"]
TRIAL_METADATA = [
    "window_size_sec", "overlap_sec", "common_duration_sec",
    *REQUIRED_RATINGS, "sam_motivation", "sam_dominance", "sam_liking",
    "experiment_id", "presentation_trial", "label_source", "video_id", "video_label",
]


def aggregate_windows(windowed: Path) -> pd.DataFrame:
    frame = pd.read_csv(windowed, low_memory=False)
    required = {*TRIAL_COLUMNS, *REQUIRED_RATINGS, "window_id"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{windowed.name} is missing aggregation columns: {', '.join(sorted(missing))}.")
    if frame[TRIAL_COLUMNS].isna().any(axis=None):
        raise ValueError(f"{windowed.name} contains missing trial identifiers.")
    if frame.duplicated([*TRIAL_COLUMNS, "window_id"]).any():
        raise ValueError(f"{windowed.name} contains duplicate trial/window keys.")

    frame["subject_id"] = frame["subject_id"].astype(str)
    frame["trial_id"] = frame[TRIAL_COLUMNS].astype(str).agg("|".join, axis=1)
    feature_columns = [
        column for prefix in FEATURE_COUNTS
        for column in sorted(frame.columns) if column.startswith(prefix)
    ]
    numeric = frame[feature_columns + REQUIRED_RATINGS].apply(pd.to_numeric)
    if np.isinf(numeric.to_numpy(dtype=float)).any() or numeric[REQUIRED_RATINGS].isna().any(axis=None):
        raise ValueError(f"{windowed.name} contains non-finite features or invalid trial ratings.")
    frame[feature_columns + REQUIRED_RATINGS] = numeric

    grouped = frame.groupby(GROUP_COLUMNS, sort=False, dropna=False)
    metadata_columns = [column for column in TRIAL_METADATA if column in frame]
    if (grouped[metadata_columns].nunique() > 1).any(axis=None):
        raise ValueError(f"{windowed.name} contains conflicting labels or metadata within a trial.")
    metadata = grouped[metadata_columns].first()
    metadata["sample_id"] = metadata.index.get_level_values("trial_id")
    metadata["window_id"] = -1
    metadata["window_count"] = grouped.size()
    means = grouped[feature_columns].mean().add_suffix("__mean")
    stds = grouped[feature_columns].std(ddof=0).add_suffix("__std")
    return pd.concat([metadata, means, stds], axis=1).reset_index()


def publish_aggregate(windowed: Path, output: Path) -> bool:
    """Write the aggregate atomically and reuse an identical existing CSV."""
    table = aggregate_windows(windowed)
    with TemporaryDirectory(prefix=".aggregate-", dir=output.parent) as directory:
        temporary = Path(directory) / output.name
        table.to_csv(temporary, index=False)
        if output.is_file() and filecmp.cmp(temporary, output, shallow=False):
            return False
        temporary.replace(output)
    return True
