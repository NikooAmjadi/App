"""Package the preprocessed DEAP signals and the thesis's audited ratings."""

import argparse
import csv
import pickle
from pathlib import Path

import h5py
import numpy as np

SCHEMA_NAME = "deap_preprocessed"
SCHEMA_VERSION = "1.0.0"
SUBJECT_IDS = range(1, 33)
TRIAL_IDS = range(1, 41)
SAMPLE_RATE_HZ = 128
BASELINE_SAMPLES = 384
DATA_SHAPE = (40, 40, 8064)
RATINGS_SHAPE = (40, 4)
RATINGS_SOURCE = "Metadata/participant_ratings.xls"
RATINGS_CSV = "deap_labels_from_metadata.csv"
RATING_COLUMNS = ("sam_valence", "sam_arousal", "dominance", "liking")
CHANNEL_NAMES = (
    "Fp1", "AF3", "F3", "F7", "FC5", "FC1", "C3", "T7",
    "CP5", "CP1", "P3", "P7", "PO3", "O1", "Oz", "Pz",
    "Fp2", "AF4", "Fz", "F4", "F8", "FC6", "FC2", "Cz",
    "C4", "T8", "CP6", "CP2", "P4", "P8", "PO4", "O2",
    "hEOG", "vEOG", "zEMG", "tEMG", "EDA", "Respiration", "BVP", "TEMP",
)


def load_audited_ratings(path: Path) -> dict[tuple[int, int], tuple[int, tuple[float, ...]]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing audited DEAP ratings CSV: {path}")
    expected = {(subject, trial) for subject in SUBJECT_IDS for trial in TRIAL_IDS}
    ratings = {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for line, row in enumerate(csv.DictReader(stream), start=2):
            try:
                key = (int(row["participant_id"]), int(row["experiment_id"]))
                order = int(row["presentation_trial"])
                values = tuple(float(row[column]) for column in RATING_COLUMNS)
                if key not in expected or key in ratings or order not in TRIAL_IDS:
                    raise ValueError("invalid or duplicate trial identifier")
                if row["label_source"] != RATINGS_SOURCE or not all(1 <= v <= 9 for v in values):
                    raise ValueError("invalid rating value or source")
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{path.name}, line {line}: {error}") from error
            ratings[key] = (order, values)

    if ratings.keys() != expected:
        raise ValueError(f"{path.name} must contain one rating for every DEAP subject and trial")
    for subject in SUBJECT_IDS:
        if {ratings[subject, trial][0] for trial in TRIAL_IDS} != set(TRIAL_IDS):
            raise ValueError(f"Invalid presentation order for DEAP subject s{subject:02d}")
    return ratings


def load_subject(path: Path) -> tuple[np.ndarray, np.ndarray]:
    # DEAP distributes NumPy arrays as Python pickles. Use trusted releases only.
    with path.open("rb") as stream:
        payload = pickle.load(stream, encoding="latin1")
    if not isinstance(payload, dict) or not {"data", "labels"} <= payload.keys():
        raise ValueError(f"{path.name} must contain data and labels arrays")
    signals = np.asarray(payload["data"], dtype=np.float64)
    ratings = np.asarray(payload["labels"], dtype=np.float64)
    if signals.shape != DATA_SHAPE or ratings.shape != RATINGS_SHAPE:
        raise ValueError(f"{path.name}: unexpected data or ratings shape")
    if not np.isfinite(signals).all() or not np.isfinite(ratings).all():
        raise ValueError(f"{path.name}: non-finite signal or rating")
    return signals, ratings


def build(input_dir: Path, output: Path) -> None:
    dat_dir = input_dir / "data_preprocessed_python"
    if not dat_dir.is_dir():
        dat_dir = input_dir
    paths = {
        subject: dat_dir / f"s{subject:02d}.dat"
        for subject in SUBJECT_IDS
    }
    missing = [path.name for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing DEAP files in {dat_dir}: {', '.join(missing)}")
    ratings = load_audited_ratings(input_dir / RATINGS_CSV)

    with h5py.File(output, "x") as hdf:
        hdf.attrs.update(
            schema_name=SCHEMA_NAME, schema_version=SCHEMA_VERSION,
            sample_rate_hz=SAMPLE_RATE_HZ, baseline_samples=BASELINE_SAMPLES,
            signal_axes="experiment, channel, sample", ratings_source=RATINGS_SOURCE,
            ratings_csv=RATINGS_CSV,
        )
        hdf.create_dataset("channel_names", data=np.asarray(CHANNEL_NAMES, dtype="S"))
        hdf.create_dataset("rating_names", data=np.asarray(
            ("valence", "arousal", "dominance", "liking"), dtype="S",
        ))
        hdf.create_dataset("experiment_ids", data=np.asarray(TRIAL_IDS))
        participants = hdf.create_group("participants")
        for subject, path in paths.items():
            print(f"Packaging DEAP subject {path.stem} ({subject}/{len(paths)})", flush=True)
            signals, embedded = load_subject(path)
            order, corrected = zip(*(ratings[subject, trial] for trial in TRIAL_IDS))
            group = participants.create_group(path.stem)
            group.attrs["source_file"] = path.relative_to(input_dir).as_posix()
            group.create_dataset("signals", data=signals, chunks=(1, 1, DATA_SHAPE[2]),
                                 compression="lzf", shuffle=True, fletcher32=True)
            group.create_dataset("ratings", data=corrected)
            group.create_dataset("embedded_ratings", data=embedded)
            group.create_dataset("presentation_trials", data=order)

    with h5py.File(output, "r") as hdf:
        participants = hdf["participants"]
        for path in paths.values():
            group = participants[path.stem]
            if (group["signals"].shape != DATA_SHAPE
                    or group["ratings"].shape != RATINGS_SHAPE
                    or group["embedded_ratings"].shape != RATINGS_SHAPE
                    or group["presentation_trials"].shape != (len(TRIAL_IDS),)):
                raise ValueError(f"{path.stem}: unexpected HDF5 dataset shape")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        build(args.input_dir, args.output)
    except Exception as error:
        parser.exit(1, f"ERROR: {error}\n")


if __name__ == "__main__":
    main()
