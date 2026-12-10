#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = [
#   "h5py==3.14.0",
#   "networkx==3.4.2",
#   "neurokit2==0.2.13",
#   "numpy==2.2.6",
#   "pandas==2.2.3",
#   "scipy==1.15.3",
#   "ts2vg==1.2.4",
# ]
# ///
"""Extract CASE features with the Emognition feature contract.

The input must be an HDF5 file created by ``build_case_hdf5.py``.  CASE BVP,
EDA, and TEMP are regularised and anti-aliased to the Empatica/Emognition
rates (64, 4, and 4 Hz), then passed through the exact shared preprocessing
and feature functions in ``extract_emognition_features.py``.

For every trial, continuous CASE valence and arousal samples are averaged and
affinely mapped from CASE's 0.5--9.5 scale to 1--9.  The same trial-level
values are attached to all windows from that trial.  CASE has no motivation
rating, so ``sam_motivation`` is retained as NaN to preserve the exact
Emognition output-column schema.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd

if __package__:
    from . import extract_emognition_features as common
else:
    import extract_emognition_features as common


GENERATOR_NAME = "extract_case_features.py"
GENERATOR_VERSION = "1.0.0"
EXPECTED_SCHEMA = "case_continuous_affect"
SUPPORTED_SCHEMA_MAJOR = 1

SCRIPT_DIR = Path(__file__).resolve().parent
# Running this script without arguments reads this HDF5 file.
DEFAULT_INPUT = SCRIPT_DIR / "case_raw_continuous.h5"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "features"
DEFAULT_WINDOW_SEC = 60.0
DEFAULT_OVERLAP_SEC = 30.0

# Native Empatica rates used by the Emognition extractor.
TARGET_RATES_HZ = {"BVP": 64.0, "EDA": 4.0, "TEMP": 4.0}
SOURCE_CHANNELS = {"BVP": "BVP", "EDA": "EDA", "TEMP": "TEMP"}
ANNOTATION_CHANNELS = ("valence", "arousal")
CASE_LABEL_MIN = 0.5
CASE_LABEL_MAX = 9.5
SAM_LABEL_MIN = 1.0
SAM_LABEL_MAX = 9.0

# These aliases are deliberate: the final CSV contract must be byte-for-byte
# compatible in column names and ordering with the Emognition feature CSV.
METADATA_COLUMNS = list(common.METADATA_COLUMNS)
QC_COLUMNS = list(common.QC_COLUMNS)


class CaseExtractionError(common.ExtractionError):
    """Raised when CASE input or derived output violates the contract."""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Create CASE handcrafted, NVG, and HVG features with the same "
            "columns, preprocessing, and effective sensor rates as Emognition."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input-hdf5", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--output-prefix", default="case_features")
    parser.add_argument(
        "--setting",
        action="append",
        type=common.parse_setting,
        help=(
            "Repeatable WINDOW:OVERLAP pair in seconds; default is "
            f"{DEFAULT_WINDOW_SEC:g}:{DEFAULT_OVERLAP_SEC:g}."
        ),
    )
    parser.add_argument(
        "--vg-sampling-rate",
        type=float,
        default=4.0,
        help="Common anti-aliased sampling rate used by both graph families.",
    )
    parser.add_argument(
        "--include-emotions",
        action="append",
        help="Optional comma-separated CASE emotion names; repeatable.",
    )
    parser.add_argument(
        "--exclude-emotions",
        action="append",
        help="Optional comma-separated CASE emotion names; repeatable.",
    )
    parser.add_argument(
        "--include-participants",
        action="append",
        help="Optional comma-separated participant IDs; repeatable.",
    )
    parser.add_argument(
        "--include-video-ids",
        action="append",
        help="Optional comma-separated emotional video IDs (1--8); repeatable.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Stop instead of recording and skipping an unusable trial/window.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing CSV/manifest files atomically.",
    )
    return parser


def parse_video_filter(values: list[str] | None) -> set[int] | None:
    if not values:
        return None
    try:
        result = {
            int(item.strip())
            for value in values
            for item in value.split(",")
            if item.strip()
        }
    except ValueError as exc:
        raise CaseExtractionError("Video IDs must be integers from 1 through 8") from exc
    invalid = sorted(value for value in result if value < 1 or value > 8)
    if invalid:
        raise CaseExtractionError(f"Video IDs must be in [1, 8]: {invalid}")
    return result or None


def unique_settings(
    settings: list[common.WindowSetting] | None,
) -> list[common.WindowSetting]:
    requested = settings or [
        common.WindowSetting(DEFAULT_WINDOW_SEC, DEFAULT_OVERLAP_SEC)
    ]
    return list(dict.fromkeys(requested))


def output_paths(
    output_dir: Path,
    output_prefix: str,
    settings: list[common.WindowSetting],
) -> dict[str, tuple[Path, Path]]:
    return {
        setting.slug: (
            output_dir / f"{output_prefix}_{setting.slug}.csv",
            output_dir / f"{output_prefix}_{setting.slug}.manifest.json",
        )
        for setting in settings
    }


def json_attribute(group: h5py.Group, name: str) -> list[str]:
    value = group.attrs.get(name)
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    if not isinstance(value, str):
        raise CaseExtractionError(f"Missing/invalid {group.name} attribute {name!r}")
    try:
        decoded = json.loads(value)
    except json.JSONDecodeError as exc:
        raise CaseExtractionError(
            f"Invalid JSON in {group.name} attribute {name!r}"
        ) from exc
    if not isinstance(decoded, list) or not all(isinstance(item, str) for item in decoded):
        raise CaseExtractionError(
            f"{group.name} attribute {name!r} must be a JSON string list"
        )
    return decoded


def validate_input(h5: h5py.File) -> None:
    schema = str(h5.attrs.get("schema_name", ""))
    version = str(h5.attrs.get("schema_version", ""))
    if schema != EXPECTED_SCHEMA:
        raise CaseExtractionError(
            f"Unsupported HDF5 schema {schema!r}; expected {EXPECTED_SCHEMA!r}"
        )
    try:
        major = int(version.split(".", maxsplit=1)[0])
    except ValueError as exc:
        raise CaseExtractionError(f"Invalid HDF5 schema version {version!r}") from exc
    if major != SUPPORTED_SCHEMA_MAJOR:
        raise CaseExtractionError(f"Unsupported HDF5 schema version {version!r}")
    if "participants" not in h5:
        raise CaseExtractionError("HDF5 does not contain /participants")


def ordered_participants(participants: h5py.Group) -> list[str]:
    def key(value: str) -> tuple[int, int | str]:
        return (0, int(value)) if value.isdigit() else (1, value)

    return sorted(participants.keys(), key=key)


def ordered_trials(trials: h5py.Group) -> list[h5py.Group]:
    groups = [trials[name] for name in trials]
    return sorted(groups, key=lambda group: int(group.attrs["movie_order_index"]))


def _strictly_increasing_samples(
    timestamps: np.ndarray,
    values: np.ndarray,
    audit: common.Audit,
    warning_prefix: str,
) -> tuple[np.ndarray, np.ndarray]:
    timestamps = np.asarray(timestamps, dtype=float).reshape(-1)
    values = np.asarray(values, dtype=float).reshape(-1)
    if len(timestamps) != len(values) or len(values) < 4:
        raise CaseExtractionError(
            f"Invalid {warning_prefix} timestamp/value shape: "
            f"{len(timestamps)} timestamps, {len(values)} values"
        )
    if not np.isfinite(timestamps).all():
        raise CaseExtractionError(f"{warning_prefix} timestamps contain non-finite values")
    values, bad = common.finite_interpolate(values)
    audit.warn(f"{warning_prefix}_nonfinite_values_interpolated", bad)
    order = np.argsort(timestamps, kind="stable")
    if not np.array_equal(order, np.arange(len(order))):
        audit.warn(f"{warning_prefix}_timestamps_sorted")
        timestamps = timestamps[order]
        values = values[order]
    unique_times, first = np.unique(timestamps, return_index=True)
    duplicates = len(timestamps) - len(unique_times)
    audit.warn(f"{warning_prefix}_duplicate_timestamps_removed", duplicates)
    values = values[first]
    if len(unique_times) < 4 or np.any(np.diff(unique_times) <= 0):
        raise CaseExtractionError(f"{warning_prefix} has too few unique timestamps")
    return unique_times, values


def regularize_and_resample(
    timestamps: np.ndarray,
    values: np.ndarray,
    source_rate_hz: float,
    target_rate_hz: float,
    audit: common.Audit,
    warning_prefix: str,
    *,
    padtype: str = "constant",
) -> np.ndarray:
    """Regularise CASE time stamps, then anti-alias to an Empatica rate."""
    if not math.isfinite(source_rate_hz) or source_rate_hz <= 0:
        raise CaseExtractionError(f"Invalid source sampling rate for {warning_prefix}")
    timestamps, values = _strictly_increasing_samples(
        timestamps, values, audit, warning_prefix
    )
    relative = timestamps - timestamps[0]
    positive_deltas = np.diff(relative)
    observed_step = float(np.median(positive_deltas))
    nominal_step = 1.0 / source_rate_hz
    # The final observation represents one sample interval, just as
    # common.recording_end() treats the Emognition signals.
    final_step = observed_step if math.isfinite(observed_step) and observed_step > 0 else nominal_step
    duration_s = float(relative[-1] + final_step)
    source_samples = max(4, int(round(duration_s * source_rate_hz)))
    source_times = np.arange(source_samples, dtype=float) / source_rate_hz
    regular = np.interp(source_times, relative, values)

    target_samples = max(4, int(round(duration_s * target_rate_hz)))
    ratio = Fraction(target_rate_hz / source_rate_hz).limit_denominator(10000)
    result = common.scipy_signal.resample_poly(
        regular, ratio.numerator, ratio.denominator, padtype=padtype
    )
    if len(result) != target_samples:
        result = common.scipy_signal.resample(result, target_samples)
    result = np.asarray(result, dtype=float)
    if len(result) != target_samples or not np.isfinite(result).all():
        raise CaseExtractionError(
            f"Invalid {warning_prefix} resampling result: expected "
            f"{target_samples} finite values, got {len(result)}"
        )
    return result


def make_signal(
    timestamps: np.ndarray,
    values: np.ndarray,
    source_rate_hz: float,
    signal_name: str,
    audit: common.Audit,
    *,
    padtype: str = "constant",
) -> common.SignalData:
    rate = TARGET_RATES_HZ[signal_name]
    resampled = regularize_and_resample(
        timestamps,
        values,
        source_rate_hz,
        rate,
        audit,
        signal_name.lower(),
        padtype=padtype,
    )
    return common.SignalData(
        timestamps=np.arange(len(resampled), dtype=float) / rate,
        raw=resampled,
        processed=resampled.copy(),
        sampling_rate_hz=rate,
    )


def process_case_trial(
    physiological: h5py.Group,
    trial_group: h5py.Group,
    channel_indices: dict[str, int],
    audit: common.Audit,
    *,
    padtype: str = "constant",
) -> common.TrialData:
    start = int(trial_group.attrs["physio_start"])
    stop = int(trial_group.attrs["physio_stop"])
    if start < 0 or stop <= start or stop > len(physiological["timestamps_session_s"]):
        raise CaseExtractionError(
            f"Invalid physiological slice [{start}:{stop}] in {trial_group.name}"
        )
    timestamps = np.asarray(
        physiological["timestamps_session_s"][start:stop], dtype=float
    )
    values = np.asarray(physiological["values"][start:stop, :], dtype=float)
    source_rate = float(physiological.attrs.get("nominal_sampling_rate_hz", 1000.0))
    signals = {
        name: make_signal(
            timestamps,
            values[:, channel_indices[source_name]],
            source_rate,
            name,
            audit,
            padtype=padtype,
        )
        for name, source_name in SOURCE_CHANNELS.items()
    }
    bvp, eda, temp = signals["BVP"], signals["EDA"], signals["TEMP"]

    with common.capture_warnings("neurokit_ppg_warnings", audit):
        ppg_signals, _ = common.nk.ppg_process(
            bvp.raw, sampling_rate=bvp.sampling_rate_hz
        )
    bvp.processed, bad = common.finite_interpolate(
        ppg_signals["PPG_Clean"].to_numpy()
    )
    audit.warn("ppg_clean_nonfinite_values_interpolated", bad)
    ppg_peaks = np.flatnonzero(
        np.asarray(ppg_signals["PPG_Peaks"], dtype=int) == 1
    )

    with common.capture_warnings("neurokit_eda_warnings", audit):
        eda_signals, _ = common.nk.eda_process(
            eda.raw, sampling_rate=eda.sampling_rate_hz
        )
    eda.processed, bad = common.finite_interpolate(
        eda_signals["EDA_Clean"].to_numpy()
    )
    audit.warn("eda_clean_nonfinite_values_interpolated", bad)
    scr_peaks = np.flatnonzero(
        np.asarray(eda_signals["SCR_Peaks"], dtype=int) == 1
    )
    scr_amplitudes = np.asarray(
        eda_signals["SCR_Amplitude"], dtype=float
    )[scr_peaks]

    temp.processed = common.scipy_signal.detrend(temp.raw, type="linear")
    common_end = min(
        common.recording_end(bvp),
        common.recording_end(eda),
        common.recording_end(temp),
    )
    if common_end <= 0:
        raise CaseExtractionError(f"No usable signal duration in {trial_group.name}")
    return common.TrialData(
        bvp=bvp,
        eda=eda,
        temp=temp,
        scr_peaks=scr_peaks,
        scr_amplitudes=scr_amplitudes,
        ppg_peaks=ppg_peaks,
        common_start_epoch_s=0.0,
        common_end_epoch_s=float(common_end),
    )


def normalize_case_mean(value: float) -> float:
    if not math.isfinite(value):
        raise CaseExtractionError("CASE trial label mean is not finite")
    tolerance = 1e-5
    if value < CASE_LABEL_MIN - tolerance or value > CASE_LABEL_MAX + tolerance:
        raise CaseExtractionError(
            f"CASE label mean {value:g} is outside [{CASE_LABEL_MIN}, {CASE_LABEL_MAX}]"
        )
    value = float(np.clip(value, CASE_LABEL_MIN, CASE_LABEL_MAX))
    normalized = SAM_LABEL_MIN + (
        (value - CASE_LABEL_MIN)
        * (SAM_LABEL_MAX - SAM_LABEL_MIN)
        / (CASE_LABEL_MAX - CASE_LABEL_MIN)
    )
    return float(np.clip(normalized, SAM_LABEL_MIN, SAM_LABEL_MAX))


def trial_labels(
    annotations: h5py.Group,
    trial_group: h5py.Group,
) -> tuple[float, float, float, float, int]:
    start = int(trial_group.attrs["annotation_start"])
    stop = int(trial_group.attrs["annotation_stop"])
    dataset = annotations["values"]
    if start < 0 or stop <= start or stop > len(dataset):
        raise CaseExtractionError(
            f"Invalid annotation slice [{start}:{stop}] in {trial_group.name}"
        )
    values = np.asarray(dataset[start:stop, :], dtype=float)
    if values.ndim != 2 or values.shape[1] != 2 or not np.isfinite(values).all():
        raise CaseExtractionError(f"Invalid continuous labels in {trial_group.name}")
    means = np.mean(values, axis=0)
    return (
        normalize_case_mean(float(means[0])),
        normalize_case_mean(float(means[1])),
        float(means[0]),
        float(means[1]),
        len(values),
    )


def participant_temperature_baseline(
    participant: h5py.Group,
    channel_indices: dict[str, int],
    audit: common.Audit,
) -> tuple[float, float]:
    physiological = participant["recordings/physiological"]
    timestamps_dataset = physiological["timestamps_session_s"]
    values_dataset = physiological["values"]
    source_rate = float(physiological.attrs.get("nominal_sampling_rate_hz", 1000.0))
    slices: set[tuple[int, int]] = set()
    for trial in ordered_trials(participant["trials"]):
        if bool(trial.attrs.get("baseline_available", False)):
            start = int(trial.attrs["baseline_physio_start"])
            stop = int(trial.attrs["baseline_physio_stop"])
            if start >= 0 and stop > start:
                slices.add((start, stop))
    retained: list[np.ndarray] = []
    for start, stop in sorted(slices):
        timestamps = np.asarray(timestamps_dataset[start:stop], dtype=float)
        values = np.asarray(
            values_dataset[start:stop, channel_indices["TEMP"]], dtype=float
        )
        retained.append(
            regularize_and_resample(
                timestamps,
                values,
                source_rate,
                TARGET_RATES_HZ["TEMP"],
                audit,
                "temperature_baseline",
            )
        )
    if not retained:
        audit.warn("missing_temperature_baseline")
        return math.nan, math.nan
    pooled = np.concatenate(retained)
    return float(np.mean(pooled)), common.sample_std(pooled)


def channel_indices(physiological: h5py.Group) -> dict[str, int]:
    names = json_attribute(physiological, "channel_names_json")
    missing = [name for name in SOURCE_CHANNELS.values() if name not in names]
    if missing:
        raise CaseExtractionError(
            f"{physiological.name} is missing required channel(s): {missing}"
        )
    return {name: names.index(name) for name in SOURCE_CHANNELS.values()}


def validate_participant(participant: h5py.Group) -> tuple[h5py.Group, h5py.Group, dict[str, int]]:
    for path in ("recordings/physiological", "recordings/annotations", "trials"):
        if path not in participant:
            raise CaseExtractionError(f"{participant.name} lacks {path}")
    physiological = participant["recordings/physiological"]
    annotations = participant["recordings/annotations"]
    for group, required in (
        (physiological, ("timestamps_session_s", "values")),
        (annotations, ("timestamps_session_s", "values")),
    ):
        missing = [name for name in required if name not in group]
        if missing:
            raise CaseExtractionError(f"{group.name} lacks dataset(s): {missing}")
    annotation_names = [name.lower() for name in json_attribute(annotations, "channel_names_json")]
    if tuple(annotation_names) != ANNOTATION_CHANNELS:
        raise CaseExtractionError(
            f"Unexpected annotation channels {annotation_names}; "
            f"expected {list(ANNOTATION_CHANNELS)}"
        )
    return physiological, annotations, channel_indices(physiological)


def feature_columns_and_counts(table: pd.DataFrame) -> tuple[list[str], dict[str, int]]:
    features = sorted(
        column
        for column in table.columns
        if column.startswith(("hc_", "nvg_", "hvg_"))
    )
    counts = {
        "handcrafted": sum(column.startswith("hc_") for column in features),
        "nvg": sum(column.startswith("nvg_") for column in features),
        "hvg": sum(column.startswith("hvg_") for column in features),
    }
    if counts != common.EXPECTED_FEATURE_COUNTS:
        raise CaseExtractionError(
            "Feature-schema mismatch: "
            f"expected {common.EXPECTED_FEATURE_COUNTS}, got {counts}"
        )
    return features, counts


def print_startup(
    input_path: Path,
    output_dir: Path,
    settings: list[common.WindowSetting],
    graph_rate: float,
) -> None:
    print("=" * 72)
    print("CASE feature extraction matched to the Emognition pipeline")
    print("Feature schema: 29 handcrafted + 48 NVG + 48 HVG = 125")
    print(f"Input:          {input_path}")
    print(f"Output folder:  {output_dir}")
    print(
        "Sensor rates:   "
        + ", ".join(f"{name}={rate:g}Hz" for name, rate in TARGET_RATES_HZ.items())
    )
    print(
        "Settings:       "
        + ", ".join(
            f"{setting.window_sec:g}s/{setting.overlap_sec:g}s"
            for setting in settings
        )
    )
    print(f"VG sample rate: {graph_rate:g} Hz")
    print("Labels:         trial mean of continuous CASE labels, mapped 0.5--9.5 to 1--9")
    print("=" * 72, flush=True)


def dependency_versions() -> dict[str, str]:
    versions = common.dependency_versions()
    versions["python"] = platform.python_version()
    return versions


def run(args: argparse.Namespace) -> int:
    input_path = args.input_hdf5.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if not input_path.is_file():
        raise CaseExtractionError(f"Input HDF5 does not exist: {input_path}")
    if not math.isfinite(args.vg_sampling_rate) or args.vg_sampling_rate <= 0:
        raise CaseExtractionError("--vg-sampling-rate must be positive and finite")

    settings = unique_settings(args.setting)
    include_emotions = common.parse_emotion_filter(args.include_emotions)
    exclude_emotions = common.parse_emotion_filter(args.exclude_emotions) or set()
    included_participants = common.parse_identifier_filter(args.include_participants)
    included_videos = parse_video_filter(args.include_video_ids)
    if include_emotions and include_emotions & exclude_emotions:
        overlap = ", ".join(sorted(include_emotions & exclude_emotions))
        raise CaseExtractionError(f"Emotion(s) both included and excluded: {overlap}")

    paths = output_paths(output_dir, args.output_prefix, settings)
    existing = [path for pair in paths.values() for path in pair if path.exists()]
    if existing and not args.overwrite:
        raise CaseExtractionError(
            "Output already exists; use --overwrite or another prefix:\n  "
            + "\n  ".join(str(path) for path in existing)
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    print_startup(input_path, output_dir, settings, args.vg_sampling_rate)

    audit = common.Audit()
    rows_by_setting: dict[str, list[dict[str, Any]]] = {
        setting.slug: [] for setting in settings
    }
    started = time.perf_counter()
    input_hash = common.sha256_file(input_path)
    source_schema_version = "unknown"
    source_generator_version = "unknown"
    label_audit: list[dict[str, Any]] = []

    with h5py.File(input_path, "r") as h5:
        validate_input(h5)
        source_schema_version = str(h5.attrs["schema_version"])
        source_generator_version = str(h5.attrs.get("generator_version", "unknown"))
        participants = h5["participants"]
        participant_ids = ordered_participants(participants)
        if included_participants is not None:
            missing = included_participants - set(participant_ids)
            if missing:
                raise CaseExtractionError(
                    "Requested participant(s) absent from HDF5: "
                    + ", ".join(sorted(missing))
                )
            participant_ids = [
                value for value in participant_ids if value in included_participants
            ]
        if not participant_ids:
            raise CaseExtractionError("No participants selected")

        for participant_position, subject_id in enumerate(participant_ids, start=1):
            participant_started = time.perf_counter()
            participant = participants[subject_id]
            physiological, annotations, indices = validate_participant(participant)
            baseline_mean, baseline_std = participant_temperature_baseline(
                participant, indices, audit
            )
            rows_before = sum(len(rows) for rows in rows_by_setting.values())

            for trial_group in ordered_trials(participant["trials"]):
                emotion = str(trial_group.attrs["emotion"])
                emotion_upper = emotion.upper()
                video_id = int(trial_group.attrs["video_id"])
                if include_emotions is not None and emotion_upper not in include_emotions:
                    continue
                if emotion_upper in exclude_emotions:
                    continue
                if included_videos is not None and video_id not in included_videos:
                    continue
                trial_id = trial_group.name.rsplit("/", maxsplit=1)[-1]
                try:
                    sam_valence, sam_arousal, case_valence, case_arousal, label_count = trial_labels(
                        annotations, trial_group
                    )
                    trial = process_case_trial(
                        physiological, trial_group, indices, audit
                    )
                except (common.ExtractionError, ValueError, TypeError, IndexError) as exc:
                    reason = f"{type(exc).__name__}: {exc}"
                    if args.strict:
                        raise CaseExtractionError(
                            f"{subject_id}/{trial_id}: {reason}"
                        ) from exc
                    audit.skip(subject_id, emotion, reason)
                    continue

                label_audit.append(
                    {
                        "subject_id": int(subject_id) if subject_id.isdigit() else subject_id,
                        "video_id": video_id,
                        "emotion": emotion,
                        "annotation_samples": label_count,
                        "case_valence_mean_0_5_to_9_5": case_valence,
                        "case_arousal_mean_0_5_to_9_5": case_arousal,
                        "sam_valence_1_to_9": sam_valence,
                        "sam_arousal_1_to_9": sam_arousal,
                    }
                )

                for setting in settings:
                    target_points = int(round(setting.window_sec * args.vg_sampling_rate))
                    if target_points < 5:
                        raise CaseExtractionError(
                            f"{setting.slug} produces only {target_points} graph points"
                        )
                    starts = list(common.window_starts(trial.common_duration_sec, setting))
                    if not starts:
                        audit.no_window_trials[setting.slug].append(
                            f"{subject_id}/{trial_id}"
                        )
                        continue
                    for window_id, relative_start in enumerate(starts):
                        end = relative_start + setting.window_sec
                        masks = {
                            "BVP": common.mask_for_window(
                                trial.bvp.timestamps, relative_start, end
                            ),
                            "EDA": common.mask_for_window(
                                trial.eda.timestamps, relative_start, end
                            ),
                            "TEMP": common.mask_for_window(
                                trial.temp.timestamps, relative_start, end
                            ),
                        }
                        if any(int(mask.sum()) < 4 for mask in masks.values()):
                            audit.warn("windows_with_insufficient_signal_samples")
                            continue
                        row: dict[str, Any] = {
                            "subject_id": int(subject_id) if subject_id.isdigit() else subject_id,
                            "emotion": emotion,
                            "movie_order_index": int(trial_group.attrs["movie_order_index"]),
                            "window_id": window_id,
                            "window_size_sec": setting.window_sec,
                            "overlap_sec": setting.overlap_sec,
                            "window_start_sec": relative_start,
                            "window_end_sec": end,
                            "common_duration_sec": trial.common_duration_sec,
                            "sam_valence": sam_valence,
                            "sam_arousal": sam_arousal,
                            "sam_motivation": math.nan,
                            "qc_bvp_samples": int(masks["BVP"].sum()),
                            "qc_eda_samples": int(masks["EDA"].sum()),
                            "qc_temp_samples": int(masks["TEMP"].sum()),
                            "qc_vg_points": target_points,
                        }
                        try:
                            row.update(
                                common.handcrafted_features(
                                    trial,
                                    masks,
                                    baseline_mean,
                                    baseline_std,
                                    audit,
                                )
                            )
                            row.update(
                                common.visibility_features(
                                    trial,
                                    masks,
                                    args.vg_sampling_rate,
                                    target_points,
                                    audit,
                                )
                            )
                        except (
                            ValueError,
                            TypeError,
                            IndexError,
                            common.nx.NetworkXException,
                        ) as exc:
                            reason = (
                                f"window {window_id} failed: {type(exc).__name__}: {exc}"
                            )
                            if args.strict:
                                raise CaseExtractionError(
                                    f"{subject_id}/{trial_id}/{setting.slug}: {reason}"
                                ) from exc
                            audit.warn(f"window_failed_{type(exc).__name__}")
                            continue
                        rows_by_setting[setting.slug].append(row)

            created = sum(len(rows) for rows in rows_by_setting.values()) - rows_before
            elapsed = time.perf_counter() - participant_started
            percent = participant_position * 100.0 / len(participant_ids)
            print(
                f"[{participant_position:02d}/{len(participant_ids):02d} | "
                f"{percent:5.1f}%] participant {subject_id}: "
                f"{created} rows in {elapsed:.1f}s",
                flush=True,
            )

    elapsed_total = time.perf_counter() - started
    script_path = Path(__file__).resolve()
    core_path = Path(common.__file__).resolve()
    for setting in settings:
        rows = rows_by_setting[setting.slug]
        if not rows:
            raise CaseExtractionError(
                f"No rows were produced for {setting.slug}; check filters/settings"
            )
        table = pd.DataFrame(rows)
        feature_columns, family_counts = feature_columns_and_counts(table)
        zero_std_features = []
        for column in feature_columns:
            values = pd.to_numeric(table[column], errors="coerce").to_numpy(float)
            finite = values[np.isfinite(values)]
            if len(finite) and float(np.std(finite, ddof=0)) == 0.0:
                zero_std_features.append(column)
        ordered_columns = METADATA_COLUMNS + QC_COLUMNS + feature_columns
        table = table[ordered_columns].sort_values(
            ["subject_id", "movie_order_index", "window_id"], kind="stable"
        )
        if list(table.columns) != ordered_columns:
            raise CaseExtractionError("Internal output-column ordering mismatch")
        if not table["sam_valence"].between(1.0, 9.0).all():
            raise CaseExtractionError("Output valence contains values outside [1, 9]")
        if not table["sam_arousal"].between(1.0, 9.0).all():
            raise CaseExtractionError("Output arousal contains values outside [1, 9]")

        csv_path, manifest_path = paths[setting.slug]
        common.atomic_write_csv(table, csv_path)
        manifest = {
            "generator": {"name": GENERATOR_NAME, "version": GENERATOR_VERSION},
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "command_argv": [str(script_path), *sys.argv[1:]],
            "input": {
                "path_hint": input_path.name,
                "sha256": input_hash,
                "schema_name": EXPECTED_SCHEMA,
                "schema_version": source_schema_version,
                "builder_version": source_generator_version,
            },
            "code": {
                "script_sha256": common.sha256_file(script_path),
                "shared_feature_core": core_path.name,
                "shared_feature_core_sha256": common.sha256_file(core_path),
            },
            "output": {
                "csv": csv_path.name,
                "row_count": len(table),
                "column_count": len(table.columns),
                "feature_count": len(feature_columns),
                "feature_counts_by_family": family_counts,
                "feature_columns": feature_columns,
                "zero_standard_deviation_features": zero_std_features,
                "metadata_columns": METADATA_COLUMNS,
                "qc_columns": QC_COLUMNS,
            },
            "parameters": {
                "target_sampling_rates_hz": TARGET_RATES_HZ,
                "window_sec": setting.window_sec,
                "overlap_sec": setting.overlap_sec,
                "step_sec": setting.step_sec,
                "vg_sampling_rate_hz": args.vg_sampling_rate,
                "vg_points_per_window": int(
                    round(setting.window_sec * args.vg_sampling_rate)
                ),
                "included_participants": (
                    sorted(included_participants) if included_participants else None
                ),
                "included_video_ids": (
                    sorted(included_videos) if included_videos else None
                ),
                "included_emotions": (
                    sorted(include_emotions) if include_emotions else None
                ),
                "excluded_emotions": sorted(exclude_emotions),
                "strict": bool(args.strict),
            },
            "methods": {
                "source_channels": {
                    "BVP": "CASE BVP calibrated physical-unit channel",
                    "EDA": "CASE EDA calibrated physical-unit channel",
                    "TEMP": "CASE TEMP calibrated Celsius channel",
                },
                "rate_matching": (
                    "irregular CASE samples are linearly regularised at the HDF "
                    "nominal rate, then scipy resample_poly anti-aliasing matches "
                    "Emognition rates BVP=64 Hz, EDA=4 Hz, TEMP=4 Hz"
                ),
                "alignment": "all three resampled signals use trial-relative time",
                "window_interval": "left-closed and right-open [start, end)",
                "bvp_preprocessing": (
                    "same shared NeuroKit2 ppg_process implementation as Emognition; "
                    "applied once per complete CASE trial"
                ),
                "eda_preprocessing": (
                    "same shared NeuroKit2 eda_process implementation as Emognition; "
                    "applied once per complete CASE trial"
                ),
                "temperature_preprocessing": (
                    "same shared full-trial linear detrend as Emognition"
                ),
                "temperature_baseline": (
                    "participant-level mean and sample SD pooled from unique "
                    "preceding CASE blue-screen baseline segments"
                ),
                "feature_schema": (
                    "identical to Emognition: 29 handcrafted + 48 NVG + 48 HVG"
                ),
                "vg_resampling_scaling_and_graph_metrics": (
                    "identical shared functions from extract_emognition_features.py"
                ),
                "label_policy": (
                    "arithmetic mean of every continuous annotation sample inside "
                    "each trial; affine mapping x -> 1 + (x - 0.5) * 8 / 9; "
                    "same trial label copied to all its windows; motivation is NaN"
                ),
            },
            "trial_label_audit": label_audit,
            "audit": {
                "warning_counts_all_settings": dict(
                    sorted(audit.warning_counts.items())
                ),
                "skipped_trials": audit.skipped_trials,
                "trials_too_short_for_this_setting": audit.no_window_trials.get(
                    setting.slug, []
                ),
                "graph_count_all_settings": dict(audit.graph_count),
                "graph_build_seconds_all_settings": {
                    name: round(value, 6)
                    for name, value in audit.graph_seconds.items()
                },
                "total_run_seconds_all_settings": round(elapsed_total, 6),
            },
            "dependencies": dependency_versions(),
        }
        common.atomic_write_json(manifest, manifest_path)
        print(
            f"Created: {csv_path} ({len(table)} rows, "
            f"{len(feature_columns)} features)"
        )
        print(f"Manifest: {manifest_path}")
        if zero_std_features:
            print(
                "Zero-SD features in this complete output (filter inside each "
                "training fold): " + ", ".join(zero_std_features)
            )

    print(f"Completed successfully in {elapsed_total:.1f} seconds.")
    return 0


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        return run(args)
    except CaseExtractionError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nCancelled; final output files were not published.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
