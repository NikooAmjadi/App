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
"""Extract DEAP features with the same feature pipeline as Emognition.

Signals and audited ratings are read from the prepared DEAP HDF5.
The retained three-second pre-stimulus baseline is excluded from model windows.
Before feature computation, BVP, EDA, and TEMP are anti-aliased and resampled
to the native Empatica rates used by ``extract_emognition_features.py``.
"""

from __future__ import annotations

import argparse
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


GENERATOR_NAME = "extract_deap_features.py"
GENERATOR_VERSION = "1.1.0"
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = SCRIPT_DIR.parents[1] / "data"
DEFAULT_INPUT = DEFAULT_OUTPUT_DIR / "deap.h5"

SOURCE_RATE_HZ = 128.0
BASELINE_SECONDS = 3.0
STIMULUS_SECONDS = 60.0
BASELINE_SAMPLES = int(BASELINE_SECONDS * SOURCE_RATE_HZ)
STIMULUS_SAMPLES = int(STIMULUS_SECONDS * SOURCE_RATE_HZ)
EXPECTED_DATA_SHAPE = (40, 40, BASELINE_SAMPLES + STIMULUS_SAMPLES)
EXPECTED_LABEL_SHAPE = (40, 4)
RATINGS_SOURCE = "Metadata/participant_ratings.xls"

# DEAP channel numbers 37, 39, and 40 become Python indices 36, 38, and 39.
CHANNEL_INDICES = {"BVP": 38, "EDA": 36, "TEMP": 39}

# These fixed target rates are the actual native rates in the Emognition HDF5.
TARGET_RATES_HZ = {"BVP": 64.0, "EDA": 4.0, "TEMP": 4.0}

METADATA_COLUMNS = [
    "subject_id",
    "emotion",
    "movie_order_index",
    "window_id",
    "window_size_sec",
    "overlap_sec",
    "window_start_sec",
    "window_end_sec",
    "common_duration_sec",
    "sam_valence",
    "sam_arousal",
    "sam_motivation",
    "experiment_id",
    "presentation_trial",
    "sam_dominance",
    "sam_liking",
    "label_source",
]
QC_COLUMNS = list(common.QC_COLUMNS)


class DeapExtractionError(common.ExtractionError):
    """Raised when DEAP input or derived output violates the expected contract."""


def parse_int_filter(
    values: list[str] | None,
    *,
    minimum: int,
    maximum: int,
    label: str,
) -> set[int] | None:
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
        raise argparse.ArgumentTypeError(f"{label} values must be integers") from exc
    invalid = sorted(value for value in result if not minimum <= value <= maximum)
    if invalid:
        raise argparse.ArgumentTypeError(
            f"{label} values must be between {minimum} and {maximum}: {invalid}"
        )
    return result or None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Create DEAP handcrafted, NVG, and HVG features with the same "
            "feature definitions and effective sensor rates as Emognition."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input-hdf5", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--output-prefix", default="deap_features")
    parser.add_argument(
        "--setting",
        action="append",
        type=common.parse_setting,
        help="Repeatable WINDOW:OVERLAP pair in seconds; default is 60:30.",
    )
    parser.add_argument(
        "--vg-sampling-rate",
        type=float,
        default=4.0,
        help="Common anti-aliased sampling rate used by both graph families.",
    )
    parser.add_argument(
        "--include-participants",
        action="append",
        help="Optional participant numbers (1--32), comma-separated or repeatable.",
    )
    parser.add_argument(
        "--include-experiments",
        action="append",
        help="Optional Experiment_id values (1--40), comma-separated or repeatable.",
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


def resample_exact(
    values: np.ndarray,
    source_rate_hz: float,
    target_rate_hz: float,
    audit: common.Audit,
    warning_prefix: str,
) -> np.ndarray:
    cleaned, bad = common.finite_interpolate(values)
    audit.warn(f"{warning_prefix}_nonfinite_values_interpolated", bad)
    target_samples = int(round(len(cleaned) * target_rate_hz / source_rate_hz))
    ratio = Fraction(target_rate_hz / source_rate_hz).limit_denominator(1000)
    result = common.scipy_signal.resample_poly(
        cleaned, ratio.numerator, ratio.denominator
    )
    if len(result) != target_samples:
        result = common.scipy_signal.resample(result, target_samples)
    result = np.asarray(result, dtype=float)
    if len(result) != target_samples or not np.isfinite(result).all():
        raise DeapExtractionError(
            f"Invalid {warning_prefix} resampling result: "
            f"expected {target_samples} finite values, got {len(result)}"
        )
    return result


def signal_data(
    values: np.ndarray,
    name: str,
    audit: common.Audit,
) -> common.SignalData:
    target_rate = TARGET_RATES_HZ[name]
    resampled = resample_exact(
        values,
        SOURCE_RATE_HZ,
        target_rate,
        audit,
        name.lower(),
    )
    timestamps = np.arange(len(resampled), dtype=float) / target_rate
    return common.SignalData(
        timestamps=timestamps,
        raw=resampled,
        processed=resampled.copy(),
        sampling_rate_hz=target_rate,
    )


def process_deap_trial(
    trial_values: np.ndarray,
    audit: common.Audit,
) -> common.TrialData:
    if trial_values.shape != EXPECTED_DATA_SHAPE[1:]:
        raise DeapExtractionError(
            f"Trial shape is {trial_values.shape}; expected {EXPECTED_DATA_SHAPE[1:]}"
        )
    stimulus = trial_values[:, BASELINE_SAMPLES:]
    bvp = signal_data(stimulus[CHANNEL_INDICES["BVP"]], "BVP", audit)
    eda = signal_data(stimulus[CHANNEL_INDICES["EDA"]], "EDA", audit)
    temp = signal_data(stimulus[CHANNEL_INDICES["TEMP"]], "TEMP", audit)

    with common.capture_warnings("neurokit_ppg_warnings", audit):
        ppg_signals, _ppg_info = common.nk.ppg_process(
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
        eda_signals, _eda_info = common.nk.eda_process(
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
    if not math.isclose(common_end, STIMULUS_SECONDS, abs_tol=1e-6):
        raise DeapExtractionError(
            f"Resampled trial duration is {common_end:g}s; expected 60s"
        )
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


def participant_temperature_baseline(
    data: np.ndarray,
    audit: common.Audit,
) -> tuple[float, float]:
    retained_baselines = []
    for trial_values in data:
        baseline = trial_values[CHANNEL_INDICES["TEMP"], :BASELINE_SAMPLES]
        retained_baselines.append(
            resample_exact(
                baseline,
                SOURCE_RATE_HZ,
                TARGET_RATES_HZ["TEMP"],
                audit,
                "temperature_baseline",
            )
        )
    pooled = np.concatenate(retained_baselines)
    return float(np.mean(pooled)), common.sample_std(pooled)


def validate_hdf_input(path: Path) -> None:
    with h5py.File(path, "r") as hdf:
        expected = {
            "schema_name": "deap_preprocessed",
            "schema_version": "1.0.0",
            "sample_rate_hz": SOURCE_RATE_HZ,
            "baseline_samples": BASELINE_SAMPLES,
            "signal_axes": "experiment, channel, sample",
            "ratings_source": RATINGS_SOURCE,
        }
        for key, value in expected.items():
            if hdf.attrs.get(key) != value:
                raise DeapExtractionError(f"Unexpected DEAP HDF5 metadata for {key}: {path}")
        if hdf["experiment_ids"][:].tolist() != list(range(1, 41)):
            raise DeapExtractionError("DEAP experiment IDs must be in experiment order (1–40).")
        if hdf["rating_names"].asstr()[:].tolist() != ["valence", "arousal", "dominance", "liking"]:
            raise DeapExtractionError("Unexpected DEAP rating names or order.")
        channels = hdf["channel_names"].asstr()[:].tolist()
        if len(channels) != EXPECTED_DATA_SHAPE[1] or any(
            channels[index] != name for name, index in CHANNEL_INDICES.items()
        ):
            raise DeapExtractionError("Unexpected DEAP signal channel order.")


def load_hdf_subject(path: Path, participant_id: int) -> tuple[np.ndarray, pd.DataFrame]:
    name = f"s{participant_id:02d}"
    with h5py.File(path, "r") as hdf:
        subject = hdf[f"participants/{name}"]
        if subject["signals"].shape != EXPECTED_DATA_SHAPE:
            raise DeapExtractionError(f"Unexpected DEAP signal dimensions for {name}.")
        data = np.asarray(subject["signals"], dtype=float)
        values = subject["ratings"][:]
        order = subject["presentation_trials"][:]

    if not np.isfinite(data).all():
        raise DeapExtractionError(f"Non-finite DEAP signal values for {name}.")
    if values.shape != EXPECTED_LABEL_SHAPE or not np.all((1 <= values) & (values <= 9)):
        raise DeapExtractionError(f"Invalid audited DEAP ratings for {name}.")
    if order.shape != (40,) or sorted(order.tolist()) != list(range(1, 41)):
        raise DeapExtractionError(f"Invalid DEAP presentation order for {name}.")
    ratings = pd.DataFrame(
        values, columns=["sam_valence", "sam_arousal", "dominance", "liking"],
        index=range(1, 41),
    )
    ratings["presentation_trial"] = order
    ratings["label_source"] = RATINGS_SOURCE
    return data, ratings


def unique_settings(
    settings: list[common.WindowSetting] | None,
) -> list[common.WindowSetting]:
    requested = settings or [common.WindowSetting(60.0, 30.0)]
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
        raise DeapExtractionError(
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
    print("DEAP feature extraction matched to the Emognition pipeline")
    print("Handcrafted features + Natural VG (NVG) + Horizontal VG (HVG)")
    print("Feature schema: 29 handcrafted + 48 NVG + 48 HVG = 125")
    print(f"Input HDF5:     {input_path}")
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
    print("=" * 72, flush=True)


def dependency_versions() -> dict[str, str]:
    versions = common.dependency_versions()
    versions["python"] = platform.python_version()
    return versions


def run(args: argparse.Namespace) -> int:
    input_path = args.input_hdf5.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if not math.isfinite(args.vg_sampling_rate) or args.vg_sampling_rate <= 0:
        raise DeapExtractionError("--vg-sampling-rate must be positive and finite")

    try:
        participants = parse_int_filter(
            args.include_participants,
            minimum=1,
            maximum=32,
            label="Participant",
        )
        experiments = parse_int_filter(
            args.include_experiments,
            minimum=1,
            maximum=40,
            label="Experiment",
        )
    except argparse.ArgumentTypeError as exc:
        raise DeapExtractionError(str(exc)) from exc
    participant_numbers = sorted(participants or set(range(1, 33)))
    experiment_numbers = sorted(experiments or set(range(1, 41)))
    settings = unique_settings(args.setting)
    paths = output_paths(output_dir, args.output_prefix, settings)
    existing = [path for pair in paths.values() for path in pair if path.exists()]
    if existing and not args.overwrite:
        raise DeapExtractionError(
            "Output already exists; use --overwrite or another prefix:\n  "
            + "\n  ".join(str(path) for path in existing)
        )

    validate_hdf_input(input_path)
    input_metadata = {
        "hdf5_path_hint": input_path.name,
        "hdf5_sha256": common.sha256_file(input_path),
        "ratings_source": RATINGS_SOURCE,
        "embedded_dat_labels_used": False,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    print_startup(
        input_path,
        output_dir,
        settings,
        args.vg_sampling_rate,
    )

    audit = common.Audit()
    rows_by_setting: dict[str, list[dict[str, Any]]] = {
        setting.slug: [] for setting in settings
    }
    started = time.perf_counter()

    for participant_position, participant_id in enumerate(participant_numbers, start=1):
        participant_started = time.perf_counter()
        data, ratings = load_hdf_subject(input_path, participant_id)
        baseline_mean, baseline_std = participant_temperature_baseline(data, audit)
        rows_before = sum(len(rows) for rows in rows_by_setting.values())

        for experiment_id in experiment_numbers:
            rating = ratings.loc[experiment_id]
            try:
                trial = process_deap_trial(data[experiment_id - 1], audit)
            except (common.ExtractionError, ValueError, TypeError, IndexError) as exc:
                reason = f"{type(exc).__name__}: {exc}"
                if args.strict:
                    raise DeapExtractionError(
                        f"participant {participant_id}/experiment {experiment_id}: {reason}"
                    ) from exc
                audit.skip(str(participant_id), str(experiment_id), reason)
                continue

            for setting in settings:
                target_points = int(round(setting.window_sec * args.vg_sampling_rate))
                if target_points < 5:
                    raise DeapExtractionError(
                        f"{setting.slug} produces only {target_points} graph points"
                    )
                starts = list(common.window_starts(trial.common_duration_sec, setting))
                if not starts:
                    audit.no_window_trials[setting.slug].append(
                        f"{participant_id}/{experiment_id}"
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
                        "subject_id": participant_id,
                        "emotion": "STIMULUS",
                        "movie_order_index": int(rating["presentation_trial"]),
                        "window_id": window_id,
                        "window_size_sec": setting.window_sec,
                        "overlap_sec": setting.overlap_sec,
                        "window_start_sec": relative_start,
                        "window_end_sec": end,
                        "common_duration_sec": trial.common_duration_sec,
                        "sam_valence": float(rating["sam_valence"]),
                        "sam_arousal": float(rating["sam_arousal"]),
                        "sam_motivation": math.nan,
                        "experiment_id": experiment_id,
                        "presentation_trial": int(rating["presentation_trial"]),
                        "sam_dominance": float(rating["dominance"]),
                        "sam_liking": float(rating["liking"]),
                        "label_source": str(rating["label_source"]),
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
                            raise DeapExtractionError(
                                f"participant {participant_id}/experiment "
                                f"{experiment_id}/{setting.slug}: {reason}"
                            ) from exc
                        audit.warn(f"window_failed_{type(exc).__name__}")
                        continue
                    rows_by_setting[setting.slug].append(row)

        created = sum(len(rows) for rows in rows_by_setting.values()) - rows_before
        elapsed = time.perf_counter() - participant_started
        percent = participant_position * 100.0 / len(participant_numbers)
        print(
            f"[{participant_position:02d}/{len(participant_numbers):02d} | "
            f"{percent:5.1f}%] participant {participant_id:02d}: "
            f"{created} rows in {elapsed:.1f}s",
            flush=True,
        )

    elapsed_total = time.perf_counter() - started
    script_path = Path(__file__).resolve()
    core_path = Path(common.__file__).resolve()
    for setting in settings:
        rows = rows_by_setting[setting.slug]
        if not rows:
            raise DeapExtractionError(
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
        table = table[METADATA_COLUMNS + QC_COLUMNS + feature_columns].sort_values(
            ["subject_id", "movie_order_index", "experiment_id", "window_id"],
            kind="stable",
        )
        csv_path, manifest_path = paths[setting.slug]
        common.atomic_write_csv(table, csv_path)
        manifest = {
            "generator": {"name": GENERATOR_NAME, "version": GENERATOR_VERSION},
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "command_argv": [str(script_path), *sys.argv[1:]],
            "inputs": input_metadata,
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
                "source_sampling_rate_hz": SOURCE_RATE_HZ,
                "target_sampling_rates_hz": TARGET_RATES_HZ,
                "baseline_seconds_excluded_from_windows": BASELINE_SECONDS,
                "stimulus_seconds": STIMULUS_SECONDS,
                "window_sec": setting.window_sec,
                "overlap_sec": setting.overlap_sec,
                "step_sec": setting.step_sec,
                "vg_sampling_rate_hz": args.vg_sampling_rate,
                "vg_points_per_window": int(
                    round(setting.window_sec * args.vg_sampling_rate)
                ),
                "included_participants": participant_numbers,
                "included_experiments": experiment_numbers,
                "strict": bool(args.strict),
            },
            "methods": {
                "source_channels": {
                    "BVP": "DEAP Plethysmograph, channel 39 / Python index 38",
                    "EDA": "DEAP GSR, channel 37 / Python index 36",
                    "TEMP": "DEAP Temperature, channel 40 / Python index 39",
                },
                "stimulus_selection": (
                    "samples 384:8064 only; retained three-second baseline is "
                    "excluded from every model window"
                ),
                "rate_matching": (
                    "scipy resample_poly anti-aliasing from DEAP 128 Hz to the "
                    "Emognition native sensor rates before cleaning/features"
                ),
                "alignment": "all three resampled signals cover exactly [0, 60) seconds",
                "window_interval": "left-closed and right-open [start, end)",
                "bvp_preprocessing": (
                    "same shared NeuroKit2 ppg_process implementation as Emognition; "
                    "applied once per complete stimulus"
                ),
                "eda_preprocessing": (
                    "same shared NeuroKit2 eda_process implementation as Emognition; "
                    "DEAP GSR polarity and device units are retained"
                ),
                "temperature_preprocessing": (
                    "same shared full-stimulus linear detrend as Emognition"
                ),
                "temperature_baseline": (
                    "participant-level mean and sample SD pooled from the forty "
                    "retained three-second pre-stimulus DEAP baselines"
                ),
                "feature_schema": (
                    "shared with Emognition: 29 handcrafted + 48 NVG + 48 HVG"
                ),
                "vg_resampling_scaling_and_graph_metrics": (
                    "identical shared functions from extract_emognition_features.py"
                ),
                "label_policy": (
                    "Valence/Arousal/Dominance/Liking come from the HDF5 audited "
                    "ratings derived from Metadata/participant_ratings.xls"
                ),
                "comparability_limitations": (
                    "DEAP peripheral channels retain DEAP device units and its "
                    "preprocessed baseline correction; matching rates and feature "
                    "code does not make sensor hardware or physical units identical"
                ),
            },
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
    except (DeapExtractionError, OSError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nCancelled; final output files were not published.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
