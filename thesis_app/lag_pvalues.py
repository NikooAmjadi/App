"""Screen-level lag scans across prepared dataset windows."""

from dataclasses import dataclass
from pathlib import Path
from threading import Event

import h5py
import numpy as np

from . import lag
from .preparation import Dataset, check_output
from .vg_cache import participant_trials

TOP_COUNT = 5


@dataclass(frozen=True)
class Candidate:
    pair: tuple[str, str]
    rank: int
    lag_sec: float
    r: float
    raw_p: float
    adjusted_p: float


@dataclass(frozen=True)
class DatasetScan:
    candidates: list[Candidate]
    windows: int
    skipped_windows: int
    skipped_trials: int


def window_candidates(trial, start: float, settings: lag.Settings) -> list[Candidate]:
    values = lag.window_values(trial, start, settings.sampling_rate_hz)
    prepared = {}
    for channel, signal in values.items():
        try:
            prepared[channel] = lag.prepare_ccf_signal(signal, settings)
        except (lag.LagError, ValueError, np.linalg.LinAlgError):
            continue
    max_samples = round(settings.max_lag_sec * settings.sampling_rate_hz)
    scans = {}
    for pair in lag.SIGNAL_PAIRS:
        x, y = pair
        if x in prepared and y in prepared:
            scans[pair] = lag.scan_lags(prepared[x], prepared[y], max_samples)

    tests_in_window = sum(map(len, scans.values()))
    return [
        Candidate(pair, rank, index / settings.sampling_rate_hz, r, p, min(1.0, p * tests_in_window))
        for pair, records in scans.items()
        for rank, (index, r, p, _) in enumerate(
            sorted(records, key=lambda record: -abs(record[1]))[:TOP_COUNT], 1,
        )
    ]


def scan_dataset(dataset: Dataset, root: Path, stop: Event, progress) -> DatasetScan:
    from .extractors import extract_emognition_features as common

    path = dataset.output_path(root)
    check_output(dataset, path)
    settings = lag.Settings()
    audit = common.Audit()
    candidates = []
    windows = skipped_windows = 0
    with h5py.File(path, "r") as hdf:
        participants = hdf["participants"]
        for position, subject in enumerate(common.ordered_participants(participants), 1):
            if stop.is_set():
                break
            progress(f"{dataset.name} · participant {position}/{len(participants)} · {windows:,} usable windows")
            for _, trial, _ in participant_trials(
                dataset.key, path, participants[subject], audit, case_padtype=lag.CASE_LAG_PADTYPE,
            ):
                if stop.is_set():
                    break
                for start in lag.window_starts(trial):
                    if stop.is_set():
                        break
                    try:
                        selected = window_candidates(trial, start, settings)
                    except (lag.LagError, ValueError, np.linalg.LinAlgError):
                        selected = []
                    if selected:
                        windows += 1
                        candidates.extend(selected)
                    else:
                        skipped_windows += 1
    return DatasetScan(candidates, windows, skipped_windows, len(audit.skipped_trials))
