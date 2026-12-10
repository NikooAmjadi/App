"""Resolve Source model sample numbers to the app's cached signal windows."""

from functools import lru_cache
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from .features import FeatureSetting
from .preparation import DATASETS
from .vg_cache import cache_path, check_cache
from .weighted_vg_cache import check_weighted_cache, weighted_cache_path

KEY_COLUMNS = ["subject_id", "emotion", "movie_order_index", "window_id"]
TIME_COLUMNS = ["window_start_sec", "window_end_sec"]


@lru_cache(maxsize=8)
def graph_window_rows(csv_path: str, dataset_key: str, graph_cache_type: str = "binary") -> tuple[Path, np.ndarray]:
    path = Path(csv_path)
    dataset = next(dataset for dataset in DATASETS if dataset.key == dataset_key)
    columns = KEY_COLUMNS + TIME_COLUMNS + ["window_size_sec", "overlap_sec"]
    table = pd.read_csv(path, usecols=columns, dtype={"subject_id": str})
    if table.empty:
        raise ValueError(f"{path.name} has no graph windows.")
    window, overlap = table.iloc[0][["window_size_sec", "overlap_sec"]]
    setting = FeatureSetting(int(window), float(overlap * 100 / window))
    if not ((table["window_size_sec"] == setting.window) & (table["overlap_sec"] == setting.overlap)).all():
        raise ValueError("The feature CSV mixes window settings.")
    root = path.parent.parent
    weighted = graph_cache_type == "weighted"
    path_for = weighted_cache_path if weighted else cache_path
    validate = check_weighted_cache if weighted else check_cache
    cache = path_for(dataset, root, setting)
    if not cache.is_file():
        action = "Create Weighted VG caches" if weighted else "Create VG caches"
        raise FileNotFoundError(f"Create {cache.name} with {action} before running GCN or GAT.")
    validate(cache, dataset, dataset.output_path(root), setting)
    with h5py.File(cache, "r") as hdf:
        rows = pd.DataFrame(hdf["windows"][:]).rename(columns=dict(zip(("start_sec", "end_sec"), TIME_COLUMNS)))
    for column in ("subject_id", "emotion"):
        rows[column] = rows[column].str.decode("utf-8")
    cache_index = pd.MultiIndex.from_frame(rows[KEY_COLUMNS])
    csv_index = pd.MultiIndex.from_frame(table[KEY_COLUMNS])
    if not cache_index.is_unique or not csv_index.is_unique:
        raise ValueError("The feature CSV or graph cache has duplicate window keys.")
    indices = cache_index.get_indexer(csv_index)
    if np.any(indices < 0) or not np.allclose(rows[TIME_COLUMNS].to_numpy()[indices],
                                              table[TIME_COLUMNS].to_numpy(), rtol=0, atol=1e-6):
        raise ValueError(f"{path.name} does not match the cached graph windows in {cache.name}.")
    return cache, indices
