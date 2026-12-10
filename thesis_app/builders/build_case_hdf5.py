#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = [
#   "h5py==3.14.0",
#   "numpy==2.2.6",
# ]
# ///
"""Build a validated HDF5 representation of the raw CASE dataset.

The original tab-delimited physiological and joystick files remain the source
of truth.  Each participant is stored once as a continuous recording, while
segment and emotional-trial groups contain stop-exclusive row slices into that
recording.  This avoids copying multi-million-sample signals for every trial.

Both source values and calibrated values are retained:

* physiological ``raw_values`` are DAQ volts and ``values`` use the physical
  units published with CASE;
* annotation ``raw_values`` are joystick X/Y integers and ``values`` are the
  continuous valence/arousal coordinates on the original 0.5--9.5 scale.

Only trusted CASE files should be supplied.  The builder hashes every consumed
source file, validates the completed temporary HDF5 file, and publishes it with
an atomic replacement.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import sys
import zipfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

try:
    import h5py
    import numpy as np
except ModuleNotFoundError as exc:
    raise SystemExit(
        "Missing a required package. Install with Python 3.11--3.13:\n"
        "  python -m pip install h5py==3.14.0 numpy==2.2.6\n"
        f"Original import error: {exc}"
    ) from exc


SCHEMA_NAME = "case_continuous_affect"
SCHEMA_VERSION = "1.0.0"
GENERATOR_NAME = "build_case_hdf5.py"
GENERATOR_VERSION = "1.0.0"

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT_DIR = SCRIPT_DIR.parent / "case_dataset" / "CASE_full"
DEFAULT_OUTPUT = SCRIPT_DIR / "case_raw_continuous.h5"

PHYSIOLOGICAL_CHANNELS = (
    "ECG",
    "BVP",
    "EDA",
    "RSP",
    "TEMP",
    "EMG_ZYGO",
    "EMG_CORU",
    "EMG_TRAP",
)
PHYSIOLOGICAL_UNITS = (
    "millivolts",
    "percent",
    "microsiemens",
    "percent",
    "degrees_Celsius",
    "microvolts_RMS",
    "microvolts_RMS",
    "microvolts_RMS",
)
ANNOTATION_CHANNELS = ("VALENCE", "AROUSAL")
ANNOTATION_UNITS = ("CASE_0.5_to_9.5", "CASE_0.5_to_9.5")

VIDEO_INFO: dict[int, tuple[str, str]] = {
    1: ("amusing-1", "AMUSING"),
    2: ("amusing-2", "AMUSING"),
    3: ("boring-1", "BORING"),
    4: ("boring-2", "BORING"),
    5: ("relaxing-1", "RELAXING"),
    6: ("relaxing-2", "RELAXING"),
    7: ("scary-1", "SCARY"),
    8: ("scary-2", "SCARY"),
    10: ("startVid", "START"),
    11: ("bluVid", "BASELINE"),
    12: ("endVid", "END"),
}
EMOTIONAL_VIDEO_IDS = frozenset(range(1, 9))

HDF5_README = """CASE raw + calibrated HDF5 schema (v1.0.0)

participants/<id>/metadata
    Participant sex, age group, and video-sequence identifier from
    metadata/participants.xlsx.

participants/<id>/recordings/physiological
    timestamps_session_s: original LabVIEW time in seconds.
    timestamps_relative_s: seconds relative to the first physiological sample.
    raw_values: float32 DAQ voltages, columns ECG/BVP/GSR/RSP/SKT/three EMGs.
    values: float32 calibrated physical values.  GSR is named EDA and SKT TEMP
    in channel_names_json so downstream code can share BVP/EDA/TEMP names with
    Emognition and DEAP.
    video_id: uint8 CASE video identifier for every sample; zero means that an
    unlabelled tail remained after the published sequence durations.

participants/<id>/recordings/annotations
    timestamps_session_s and timestamps_relative_s as above.
    raw_values: int32 joystick X/Y coordinates in the original range.
    values: float32 continuous valence/arousal on the CASE 0.5--9.5 scale.
    video_id: uint8 CASE video identifier for every annotation sample.

participants/<id>/segments/<position>
    One group for every entry in that participant's complete published video
    sequence.  All start/stop attributes are zero-based, stop-exclusive slices
    into the two continuous recordings.

participants/<id>/trials/video_<id>
    One group for each emotional video ID 1--8.  Attributes include stimulus
    and immediately preceding blue-screen baseline slices.  Continuous labels
    are summarized with mean/median/std.  The compatibility attributes
    sam_valence and sam_arousal are trial medians affinely mapped from CASE
    0.5--9.5 to 1--9; the original CASE summaries are retained alongside them.

index/segments, index/trials, index/signals
    Flat indexes for discovery without walking the complete group hierarchy.

provenance/source_files
    Relative path, SHA-256, byte size, and source kind for every consumed file.

Minimal access example:

    import h5py
    with h5py.File("case_raw_continuous.h5", "r") as h5:
        participant = h5["participants/1"]
        trial = participant["trials/video_01"]
        start = int(trial.attrs["physio_start"])
        stop = int(trial.attrs["physio_stop"])
        channels = participant["recordings/physiological"]
        bvp = channels["values"][start:stop, 1]
        valence = float(trial.attrs["sam_valence"])
"""


class DatasetBuildError(RuntimeError):
    """Raised when CASE source data violates the expected contract."""


@dataclass(frozen=True)
class SourceRecord:
    relative_path: str
    sha256: str
    size_bytes: int
    kind: str


@dataclass(frozen=True)
class Segment:
    sequence_position: int
    video_id: int
    video_label: str
    emotion: str
    start: int
    stop: int
    start_time_s: float
    end_time_s: float


@dataclass(frozen=True)
class MetadataBundle:
    participants: dict[int, dict[str, Any]]
    sequences: dict[int, list[int]]
    durations_ms: dict[int, float]
    video_labels: dict[int, str]
    source_records: tuple[SourceRecord, ...]


@dataclass
class BuildStats:
    participant_count: int = 0
    trial_count: int = 0
    segment_count: int = 0
    signal_count: int = 0
    physiological_samples: int = 0
    annotation_samples: int = 0
    source_records: list[SourceRecord] = field(default_factory=list)
    missing_expected_files: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    trial_rows: list[tuple[Any, ...]] = field(default_factory=list)
    segment_rows: list[tuple[Any, ...]] = field(default_factory=list)
    signal_rows: list[tuple[Any, ...]] = field(default_factory=list)


def parse_identifier_filter(values: list[str] | None) -> set[int] | None:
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
        raise argparse.ArgumentTypeError(
            "--include-participants values must be integers"
        ) from exc
    invalid = sorted(value for value in result if value <= 0)
    if invalid:
        raise argparse.ArgumentTypeError(
            f"Participant IDs must be positive integers: {invalid}"
        )
    return result or None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create a validated HDF5 file from the original CASE raw "
            "physiological/joystick logs and published metadata."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--compression",
        choices=("gzip", "lzf", "none"),
        default="gzip",
        help="HDF5 numeric dataset compression",
    )
    parser.add_argument(
        "--compression-level",
        type=int,
        default=4,
        help="gzip compression level, ignored for lzf/none",
    )
    parser.add_argument(
        "--include-participants",
        action="append",
        help="Optional comma-separated participant IDs; repeatable",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing output only after the new file validates",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help=(
            "Require all selected source files and, for an unfiltered build, "
            "the complete 30-participant CASE cohort"
        ),
    )
    parser.add_argument(
        "--validate-only",
        type=Path,
        metavar="HDF5",
        help="Validate an existing generated HDF5 file without rebuilding it",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"{GENERATOR_NAME} {GENERATOR_VERSION}",
    )
    args = parser.parse_args(argv)
    if not 0 <= args.compression_level <= 9:
        parser.error("--compression-level must be between 0 and 9")
    try:
        args.include_participants = parse_identifier_filter(
            args.include_participants
        )
    except argparse.ArgumentTypeError as exc:
        parser.error(str(exc))
    return args


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def fixed_bytes(value: str, length: int) -> bytes:
    encoded = value.encode("utf-8")
    if len(encoded) > length:
        raise DatasetBuildError(
            f"Value is too long for an HDF5 index field ({length} bytes): {value!r}"
        )
    return encoded


def decode_fixed(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8").rstrip("\x00")
    return str(value)


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def source_record(path: Path, input_dir: Path, kind: str) -> SourceRecord:
    return SourceRecord(
        relative_path=path.relative_to(input_dir).as_posix(),
        sha256=sha256_file(path),
        size_bytes=path.stat().st_size,
        kind=kind,
    )


def numeric_dataset_options(
    array: np.ndarray,
    compression: str,
    compression_level: int,
) -> dict[str, Any]:
    if array.size == 0 or compression == "none":
        return {"track_times": False}
    options: dict[str, Any] = {
        "compression": compression,
        "shuffle": True,
        "fletcher32": True,
        "track_times": False,
    }
    if compression == "gzip":
        options["compression_opts"] = compression_level
    return options


def write_utf8_dataset(group: h5py.Group, name: str, value: str) -> None:
    dtype = h5py.string_dtype(encoding="utf-8")
    group.create_dataset(name, data=value, dtype=dtype, track_times=False)


def write_scalar(group: h5py.Group, name: str, value: Any) -> None:
    if value is None:
        write_utf8_dataset(group, name, "")
        group[name].attrs["source_value_was_null"] = True
    elif isinstance(value, bool):
        group.create_dataset(name, data=np.bool_(value), track_times=False)
    elif isinstance(value, int):
        group.create_dataset(name, data=np.int64(value), track_times=False)
    elif isinstance(value, float):
        group.create_dataset(name, data=np.float64(value), track_times=False)
    else:
        write_utf8_dataset(group, name, str(value))


def require_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise DatasetBuildError(f"Missing {label}: {path}")


def workbook_rows(path: Path) -> list[tuple[Any, ...]]:
    main_ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    relationship_ns = (
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    )
    package_relationship_ns = (
        "http://schemas.openxmlformats.org/package/2006/relationships"
    )
    try:
        with zipfile.ZipFile(path) as archive:
            names = set(archive.namelist())
            shared_strings: list[str] = []
            if "xl/sharedStrings.xml" in names:
                shared_root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
                shared_strings = [
                    "".join(node.text or "" for node in item.iter(f"{{{main_ns}}}t"))
                    for item in shared_root.findall(f"{{{main_ns}}}si")
                ]

            workbook_root = ET.fromstring(archive.read("xl/workbook.xml"))
            first_sheet = workbook_root.find(
                f"{{{main_ns}}}sheets/{{{main_ns}}}sheet"
            )
            if first_sheet is None:
                raise DatasetBuildError(f"Workbook has no worksheets: {path}")
            relationship_id = first_sheet.get(f"{{{relationship_ns}}}id")
            if not relationship_id:
                raise DatasetBuildError(f"Worksheet relationship is missing: {path}")

            relationships_root = ET.fromstring(
                archive.read("xl/_rels/workbook.xml.rels")
            )
            target = None
            for relationship in relationships_root.findall(
                f"{{{package_relationship_ns}}}Relationship"
            ):
                if relationship.get("Id") == relationship_id:
                    target = relationship.get("Target")
                    break
            if not target:
                raise DatasetBuildError(f"Cannot resolve first worksheet: {path}")
            worksheet_name = target.lstrip("/")
            if not worksheet_name.startswith("xl/"):
                worksheet_name = f"xl/{worksheet_name}"
            worksheet_root = ET.fromstring(archive.read(worksheet_name))

            rows: list[tuple[Any, ...]] = []
            for row in worksheet_root.findall(
                f".//{{{main_ns}}}sheetData/{{{main_ns}}}row"
            ):
                values: dict[int, Any] = {}
                for cell in row.findall(f"{{{main_ns}}}c"):
                    reference = cell.get("r", "")
                    match = re.match(r"([A-Z]+)", reference)
                    if match is None:
                        raise DatasetBuildError(
                            f"Invalid cell reference {reference!r} in {path}"
                        )
                    column = 0
                    for character in match.group(1):
                        column = column * 26 + (ord(character) - ord("A") + 1)
                    column -= 1

                    cell_type = cell.get("t", "n")
                    value_node = cell.find(f"{{{main_ns}}}v")
                    if cell_type == "inlineStr":
                        value = "".join(
                            node.text or ""
                            for node in cell.iter(f"{{{main_ns}}}t")
                        )
                    elif value_node is None or value_node.text is None:
                        value = None
                    elif cell_type == "s":
                        shared_index = int(value_node.text)
                        try:
                            value = shared_strings[shared_index]
                        except IndexError as exc:
                            raise DatasetBuildError(
                                f"Invalid shared-string index in {path}: {shared_index}"
                            ) from exc
                    elif cell_type == "b":
                        value = value_node.text == "1"
                    elif cell_type in {"str", "e"}:
                        value = value_node.text
                    else:
                        numeric = float(value_node.text)
                        value = int(numeric) if numeric.is_integer() else numeric
                    values[column] = value
                if values:
                    last_column = max(values)
                    rows.append(
                        tuple(values.get(column) for column in range(last_column + 1))
                    )
            return rows
    except (OSError, KeyError, ValueError, zipfile.BadZipFile, ET.ParseError) as exc:
        raise DatasetBuildError(f"Cannot read workbook {path}: {exc}") from exc


def integer_cell(value: Any, context: str) -> int:
    if isinstance(value, bool) or value is None:
        raise DatasetBuildError(f"Expected integer in {context}, received {value!r}")
    try:
        converted = int(value)
    except (TypeError, ValueError) as exc:
        raise DatasetBuildError(
            f"Expected integer in {context}, received {value!r}"
        ) from exc
    if float(value) != converted:
        raise DatasetBuildError(f"Non-integral value in {context}: {value!r}")
    return converted


def load_metadata(input_dir: Path) -> MetadataBundle:
    metadata_dir = input_dir / "metadata"
    paths = {
        "participants": metadata_dir / "participants.xlsx",
        "sequences": metadata_dir / "seqs_order_num.xlsx",
        "durations": metadata_dir / "videos_duration_num.xlsx",
        "videos": metadata_dir / "videos.xlsx",
    }
    for label, path in paths.items():
        require_file(path, f"CASE metadata workbook ({label})")

    participant_rows = workbook_rows(paths["participants"])
    if not participant_rows or len(participant_rows[0]) < 4:
        raise DatasetBuildError("participants.xlsx has an unexpected shape")
    participants: dict[int, dict[str, Any]] = {}
    for row_number, row in enumerate(participant_rows[1:], start=2):
        if not row or row[0] is None:
            continue
        participant_id = integer_cell(row[0], f"participants.xlsx row {row_number}")
        if participant_id in participants:
            raise DatasetBuildError(f"Duplicate participant ID {participant_id}")
        participants[participant_id] = {
            "participant_id": participant_id,
            "sex": "" if row[1] is None else str(row[1]).strip(),
            "age_group": "" if row[2] is None else str(row[2]).strip(),
            "video_sequence_id": integer_cell(
                row[3], f"participants.xlsx row {row_number} sequence"
            ),
        }

    sequence_rows = workbook_rows(paths["sequences"])
    if len(sequence_rows) < 2:
        raise DatasetBuildError("seqs_order_num.xlsx has no sequence rows")
    headers = sequence_rows[0]
    sequences: dict[int, list[int]] = {}
    for column, header in enumerate(headers):
        if header is None:
            continue
        match = re.fullmatch(r"sub_(\d+)", str(header).strip())
        if match is None:
            raise DatasetBuildError(
                f"Unexpected sequence header {header!r} in column {column + 1}"
            )
        participant_id = int(match.group(1))
        sequence = [
            integer_cell(row[column], f"sequence participant {participant_id}")
            for row in sequence_rows[1:]
            if column < len(row) and row[column] is not None
        ]
        sequences[participant_id] = sequence

    duration_rows = workbook_rows(paths["durations"])
    durations_ms: dict[int, float] = {}
    for row_number, row in enumerate(duration_rows[1:], start=2):
        if len(row) < 2 or row[0] is None:
            continue
        video_id = integer_cell(row[0], f"duration row {row_number}")
        try:
            duration = float(row[1])
        except (TypeError, ValueError) as exc:
            raise DatasetBuildError(
                f"Invalid duration for video {video_id}: {row[1]!r}"
            ) from exc
        if not math.isfinite(duration) or duration <= 0:
            raise DatasetBuildError(f"Invalid duration for video {video_id}: {duration}")
        durations_ms[video_id] = duration

    video_rows = workbook_rows(paths["videos"])
    video_labels: dict[int, str] = {}
    for row_number, row in enumerate(video_rows[1:], start=2):
        if len(row) < 2 or row[1] is None:
            continue
        video_id = integer_cell(row[1], f"videos.xlsx row {row_number}")
        label = "" if row[0] is None else str(row[0]).strip()
        if label:
            video_labels[video_id] = label

    if not participants:
        raise DatasetBuildError("No participants found in participants.xlsx")
    if set(participants) != set(sequences):
        raise DatasetBuildError(
            "Participant IDs differ between participants.xlsx and seqs_order_num.xlsx"
        )
    required_video_ids = set().union(*(set(sequence) for sequence in sequences.values()))
    missing_durations = sorted(required_video_ids - set(durations_ms))
    if missing_durations:
        raise DatasetBuildError(
            f"Missing durations for video IDs: {missing_durations}"
        )
    missing_labels = sorted(required_video_ids - set(video_labels) - set(VIDEO_INFO))
    if missing_labels:
        raise DatasetBuildError(f"Missing labels for video IDs: {missing_labels}")

    records = tuple(
        source_record(path, input_dir, f"metadata_{label}")
        for label, path in paths.items()
    )
    return MetadataBundle(
        participants=participants,
        sequences=sequences,
        durations_ms=durations_ms,
        video_labels=video_labels,
        source_records=records,
    )


def load_numeric_table(path: Path, expected_columns: int) -> np.ndarray:
    try:
        table = np.loadtxt(path, delimiter="\t", dtype=np.float64, ndmin=2)
    except (OSError, ValueError) as exc:
        raise DatasetBuildError(f"Cannot parse numeric source file {path}: {exc}") from exc
    if table.ndim != 2 or table.shape[1] != expected_columns:
        raise DatasetBuildError(
            f"Unexpected shape for {path}: {table.shape}; "
            f"expected (*, {expected_columns})"
        )
    if table.shape[0] < 2:
        raise DatasetBuildError(f"Source file has too few rows: {path}")
    if not np.isfinite(table).all():
        raise DatasetBuildError(f"Source file contains NaN or infinity: {path}")
    if np.any(np.diff(table[:, 0]) < 0):
        raise DatasetBuildError(f"Timestamps are not monotonic: {path}")
    return table


def calibrate_physiological(raw_volts: np.ndarray) -> np.ndarray:
    if raw_volts.ndim != 2 or raw_volts.shape[1] != 8:
        raise DatasetBuildError(
            f"Expected eight physiological voltage columns, got {raw_volts.shape}"
        )
    raw = np.asarray(raw_volts, dtype=np.float64)
    calibrated = np.empty(raw.shape, dtype=np.float32)
    calibrated[:, 0] = ((raw[:, 0] - 2.8) / 50.0 * 1000.0).astype(np.float32)
    calibrated[:, 1] = (58.962 * raw[:, 1] - 115.09).astype(np.float32)
    calibrated[:, 2] = (24.0 * raw[:, 2] - 49.2).astype(np.float32)
    calibrated[:, 3] = (58.923 * raw[:, 3] - 115.01).astype(np.float32)
    calibrated[:, 4] = (21.341 * raw[:, 4] - 32.085).astype(np.float32)
    calibrated[:, 5:] = ((raw[:, 5:] - 2.0) / 4000.0 * 1_000_000.0).astype(
        np.float32
    )
    if not np.isfinite(calibrated).all():
        raise DatasetBuildError("Calibrated physiological values are not finite")
    return calibrated


def scale_annotations(raw_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if raw_xy.ndim != 2 or raw_xy.shape[1] != 2:
        raise DatasetBuildError(
            f"Expected two joystick columns, got {raw_xy.shape}"
        )
    rounded = np.rint(raw_xy)
    if not np.allclose(raw_xy, rounded, atol=1e-9, rtol=0.0):
        raise DatasetBuildError("Joystick coordinates contain non-integral values")
    raw_int = rounded.astype(np.int32)
    if np.any(raw_int < -26225) or np.any(raw_int > 26225):
        raise DatasetBuildError("Joystick coordinates are outside -26225..26225")
    scaled = (0.5 + 9.0 * (raw_int.astype(np.float64) + 26225.0) / 52450.0).astype(
        np.float32
    )
    if np.any(scaled < 0.5 - 1e-6) or np.any(scaled > 9.5 + 1e-6):
        raise DatasetBuildError("Scaled annotations are outside 0.5..9.5")
    return raw_int, scaled


def estimate_sampling_rate(timestamps: np.ndarray) -> float:
    differences = np.diff(timestamps)
    positive = differences[differences > 0]
    if not len(positive):
        return math.nan
    return float(1.0 / np.median(positive))


def closest_index(timestamps: np.ndarray, target_s: float) -> int:
    insertion = int(np.searchsorted(timestamps, target_s, side="left"))
    candidates = []
    if insertion < len(timestamps):
        candidates.append(insertion)
    if insertion > 0:
        candidates.append(insertion - 1)
    if not candidates:
        raise DatasetBuildError("Cannot find a closest timestamp in an empty vector")
    return min(candidates, key=lambda index: (abs(timestamps[index] - target_s), index))


def build_segments(
    timestamps: np.ndarray,
    sequence: list[int],
    durations_ms: dict[int, float],
    video_labels: dict[int, str],
) -> tuple[list[Segment], np.ndarray, int]:
    if not len(timestamps):
        raise DatasetBuildError("Cannot segment an empty timestamp vector")
    start = 0
    last_time_found = 0.0
    segments: list[Segment] = []
    video_ids = np.zeros(len(timestamps), dtype=np.uint8)

    for sequence_position, video_id in enumerate(sequence):
        if start >= len(timestamps):
            raise DatasetBuildError(
                "Published video sequence extends beyond the recorded samples"
            )
        target_s = last_time_found + durations_ms[video_id] / 1000.0
        end = closest_index(timestamps, target_s)
        if end < start:
            raise DatasetBuildError(
                f"Invalid segment boundary at sequence position {sequence_position}"
            )
        stop = end + 1
        fallback_label, fallback_emotion = VIDEO_INFO.get(
            video_id, (f"video-{video_id}", "UNKNOWN")
        )
        label = video_labels.get(video_id, fallback_label)
        segments.append(
            Segment(
                sequence_position=sequence_position,
                video_id=video_id,
                video_label=label,
                emotion=fallback_emotion,
                start=start,
                stop=stop,
                start_time_s=float(timestamps[start]),
                end_time_s=float(timestamps[end]),
            )
        )
        video_ids[start:stop] = video_id
        start = stop
        last_time_found = float(timestamps[end])

    return segments, video_ids, len(timestamps) - start


def case_to_sam_1_9(value: float) -> float:
    return float(1.0 + (value - 0.5) * (8.0 / 9.0))


def find_preceding_baseline(
    segments: list[Segment],
    sequence_position: int,
) -> Segment | None:
    for segment in reversed(segments[:sequence_position]):
        if segment.video_id == 11:
            return segment
    return None


def segment_group_name(segment: Segment) -> str:
    safe_label = re.sub(r"[^A-Za-z0-9]+", "_", segment.video_label).strip("_")
    return f"{segment.sequence_position:02d}_{safe_label or segment.video_id}"


def write_recordings(
    participant_group: h5py.Group,
    physiological_time: np.ndarray,
    physiological_raw: np.ndarray,
    physiological_values: np.ndarray,
    physiological_video_ids: np.ndarray,
    annotation_time: np.ndarray,
    annotation_raw: np.ndarray,
    annotation_values: np.ndarray,
    annotation_video_ids: np.ndarray,
    physiological_source: SourceRecord,
    annotation_source: SourceRecord,
    compression: str,
    compression_level: int,
) -> None:
    recordings = participant_group.create_group("recordings", track_order=True)

    phys = recordings.create_group("physiological", track_order=True)
    phys_relative = physiological_time - physiological_time[0]
    for name, array in (
        ("timestamps_session_s", physiological_time),
        ("timestamps_relative_s", phys_relative),
        ("raw_values", physiological_raw),
        ("values", physiological_values),
        ("video_id", physiological_video_ids),
    ):
        phys.create_dataset(
            name,
            data=array,
            **numeric_dataset_options(array, compression, compression_level),
        )
    phys.attrs["channel_names_json"] = canonical_json(PHYSIOLOGICAL_CHANNELS)
    phys.attrs["raw_units_json"] = canonical_json(("volts",) * 8)
    phys.attrs["units_json"] = canonical_json(PHYSIOLOGICAL_UNITS)
    phys.attrs["n_samples"] = len(physiological_time)
    phys.attrs["n_channels"] = 8
    phys.attrs["regular_sampling"] = False
    phys.attrs["nominal_sampling_rate_hz"] = 1000.0
    phys.attrs["estimated_sampling_rate_hz"] = estimate_sampling_rate(
        physiological_time
    )
    phys.attrs["source_relative_path"] = physiological_source.relative_path
    phys.attrs["source_sha256"] = physiological_source.sha256

    annotations = recordings.create_group("annotations", track_order=True)
    annotation_relative = annotation_time - annotation_time[0]
    for name, array in (
        ("timestamps_session_s", annotation_time),
        ("timestamps_relative_s", annotation_relative),
        ("raw_values", annotation_raw),
        ("values", annotation_values),
        ("video_id", annotation_video_ids),
    ):
        annotations.create_dataset(
            name,
            data=array,
            **numeric_dataset_options(array, compression, compression_level),
        )
    annotations.attrs["channel_names_json"] = canonical_json(ANNOTATION_CHANNELS)
    annotations.attrs["raw_units_json"] = canonical_json(
        ("joystick_integer", "joystick_integer")
    )
    annotations.attrs["units_json"] = canonical_json(ANNOTATION_UNITS)
    annotations.attrs["n_samples"] = len(annotation_time)
    annotations.attrs["n_channels"] = 2
    annotations.attrs["regular_sampling"] = False
    annotations.attrs["nominal_sampling_rate_hz"] = 20.0
    annotations.attrs["estimated_sampling_rate_hz"] = estimate_sampling_rate(
        annotation_time
    )
    annotations.attrs["source_relative_path"] = annotation_source.relative_path
    annotations.attrs["source_sha256"] = annotation_source.sha256


def write_segments_and_trials(
    participant_group: h5py.Group,
    participant_id: int,
    physiological_segments: list[Segment],
    annotation_segments: list[Segment],
    annotation_values: np.ndarray,
    stats: BuildStats,
) -> None:
    if len(physiological_segments) != len(annotation_segments):
        raise DatasetBuildError(
            f"Physiological/annotation segment counts differ for participant {participant_id}"
        )

    segments_group = participant_group.create_group("segments", track_order=True)
    for phys, annotation in zip(physiological_segments, annotation_segments):
        if (phys.sequence_position, phys.video_id) != (
            annotation.sequence_position,
            annotation.video_id,
        ):
            raise DatasetBuildError(
                f"Segment identity mismatch for participant {participant_id}"
            )
        group = segments_group.create_group(segment_group_name(phys), track_order=True)
        for key, value in (
            ("sequence_position", phys.sequence_position),
            ("video_id", phys.video_id),
            ("video_label", phys.video_label),
            ("emotion", phys.emotion),
            ("physio_start", phys.start),
            ("physio_stop", phys.stop),
            ("annotation_start", annotation.start),
            ("annotation_stop", annotation.stop),
            ("physio_start_time_s", phys.start_time_s),
            ("physio_end_time_s", phys.end_time_s),
            ("annotation_start_time_s", annotation.start_time_s),
            ("annotation_end_time_s", annotation.end_time_s),
        ):
            group.attrs[key] = value

        stats.segment_rows.append(
            (
                participant_id,
                phys.sequence_position,
                phys.video_id,
                fixed_bytes(phys.video_label, 24),
                fixed_bytes(phys.emotion, 16),
                phys.start,
                phys.stop,
                annotation.start,
                annotation.stop,
                phys.start_time_s,
                phys.end_time_s,
                annotation.start_time_s,
                annotation.end_time_s,
            )
        )
        stats.segment_count += 1

    trials_group = participant_group.create_group("trials", track_order=True)
    emotional_order = 0
    for phys, annotation in zip(physiological_segments, annotation_segments):
        if phys.video_id not in EMOTIONAL_VIDEO_IDS:
            continue
        values = annotation_values[annotation.start : annotation.stop]
        if not len(values):
            raise DatasetBuildError(
                f"Empty annotation slice for participant {participant_id}, "
                f"video {phys.video_id}"
            )
        means = np.mean(values, axis=0)
        medians = np.median(values, axis=0)
        standard_deviations = np.std(values, axis=0, ddof=0)
        if not np.isfinite(
            np.concatenate((means, medians, standard_deviations))
        ).all():
            raise DatasetBuildError(
                f"Invalid annotation summary for participant {participant_id}, "
                f"video {phys.video_id}"
            )

        phys_baseline = find_preceding_baseline(
            physiological_segments, phys.sequence_position
        )
        annotation_baseline = find_preceding_baseline(
            annotation_segments, annotation.sequence_position
        )
        if (phys_baseline is None) != (annotation_baseline is None):
            raise DatasetBuildError(
                f"Baseline mismatch for participant {participant_id}, video {phys.video_id}"
            )
        baseline_available = phys_baseline is not None
        if not baseline_available:
            stats.warnings.append(
                f"Participant {participant_id}, video {phys.video_id} has no preceding "
                "blue-screen baseline."
            )

        trial_name = f"video_{phys.video_id:02d}"
        trial = trials_group.create_group(trial_name, track_order=True)
        trial.attrs["trial_name"] = trial_name
        trial.attrs["video_id"] = phys.video_id
        trial.attrs["video_label"] = phys.video_label
        trial.attrs["emotion"] = phys.emotion
        trial.attrs["movie_order_index"] = emotional_order
        trial.attrs["sequence_position"] = phys.sequence_position
        trial.attrs["label_source"] = "continuous_joystick_trial_summary"
        trial.attrs["physio_start"] = phys.start
        trial.attrs["physio_stop"] = phys.stop
        trial.attrs["annotation_start"] = annotation.start
        trial.attrs["annotation_stop"] = annotation.stop
        trial.attrs["baseline_available"] = baseline_available
        trial.attrs["baseline_physio_start"] = (
            phys_baseline.start if phys_baseline is not None else -1
        )
        trial.attrs["baseline_physio_stop"] = (
            phys_baseline.stop if phys_baseline is not None else -1
        )
        trial.attrs["baseline_annotation_start"] = (
            annotation_baseline.start if annotation_baseline is not None else -1
        )
        trial.attrs["baseline_annotation_stop"] = (
            annotation_baseline.stop if annotation_baseline is not None else -1
        )
        trial.attrs["case_valence_mean"] = float(means[0])
        trial.attrs["case_arousal_mean"] = float(means[1])
        trial.attrs["case_valence_median"] = float(medians[0])
        trial.attrs["case_arousal_median"] = float(medians[1])
        trial.attrs["case_valence_std"] = float(standard_deviations[0])
        trial.attrs["case_arousal_std"] = float(standard_deviations[1])
        trial.attrs["sam_valence"] = case_to_sam_1_9(float(medians[0]))
        trial.attrs["sam_arousal"] = case_to_sam_1_9(float(medians[1]))
        trial.attrs["sam_motivation"] = math.nan

        stats.trial_rows.append(
            (
                participant_id,
                fixed_bytes(trial_name, 16),
                phys.video_id,
                fixed_bytes(phys.video_label, 24),
                fixed_bytes(phys.emotion, 16),
                emotional_order,
                phys.sequence_position,
                phys.start,
                phys.stop,
                annotation.start,
                annotation.stop,
                phys_baseline.start if phys_baseline is not None else -1,
                phys_baseline.stop if phys_baseline is not None else -1,
                annotation_baseline.start if annotation_baseline is not None else -1,
                annotation_baseline.stop if annotation_baseline is not None else -1,
                float(means[0]),
                float(means[1]),
                float(medians[0]),
                float(medians[1]),
                float(standard_deviations[0]),
                float(standard_deviations[1]),
                case_to_sam_1_9(float(medians[0])),
                case_to_sam_1_9(float(medians[1])),
                baseline_available,
            )
        )
        stats.trial_count += 1
        emotional_order += 1

    if emotional_order != 8:
        raise DatasetBuildError(
            f"Participant {participant_id} has {emotional_order} emotional trials; "
            "expected 8"
        )


def append_signal_index_rows(
    stats: BuildStats,
    participant_id: int,
    physiological_samples: int,
    annotation_samples: int,
    physiological_rate: float,
    annotation_rate: float,
) -> None:
    for column, (signal, unit) in enumerate(
        zip(PHYSIOLOGICAL_CHANNELS, PHYSIOLOGICAL_UNITS)
    ):
        stats.signal_rows.append(
            (
                participant_id,
                fixed_bytes(signal, 16),
                fixed_bytes("physiological", 16),
                column,
                physiological_samples,
                1000.0,
                physiological_rate,
                fixed_bytes(unit, 24),
                fixed_bytes(
                    f"participants/{participant_id}/recordings/physiological/values",
                    96,
                ),
            )
        )
        stats.signal_count += 1
    for column, (signal, unit) in enumerate(zip(ANNOTATION_CHANNELS, ANNOTATION_UNITS)):
        stats.signal_rows.append(
            (
                participant_id,
                fixed_bytes(signal, 16),
                fixed_bytes("annotations", 16),
                column,
                annotation_samples,
                20.0,
                annotation_rate,
                fixed_bytes(unit, 24),
                fixed_bytes(
                    f"participants/{participant_id}/recordings/annotations/values",
                    96,
                ),
            )
        )
        stats.signal_count += 1


def write_indexes(index_group: h5py.Group, stats: BuildStats) -> None:
    trial_dtype = np.dtype(
        [
            ("participant_id", "<i4"),
            ("trial_name", "S16"),
            ("video_id", "u1"),
            ("video_label", "S24"),
            ("emotion", "S16"),
            ("movie_order_index", "<i2"),
            ("sequence_position", "<i2"),
            ("physio_start", "<i8"),
            ("physio_stop", "<i8"),
            ("annotation_start", "<i8"),
            ("annotation_stop", "<i8"),
            ("baseline_physio_start", "<i8"),
            ("baseline_physio_stop", "<i8"),
            ("baseline_annotation_start", "<i8"),
            ("baseline_annotation_stop", "<i8"),
            ("case_valence_mean", "<f4"),
            ("case_arousal_mean", "<f4"),
            ("case_valence_median", "<f4"),
            ("case_arousal_median", "<f4"),
            ("case_valence_std", "<f4"),
            ("case_arousal_std", "<f4"),
            ("sam_valence", "<f4"),
            ("sam_arousal", "<f4"),
            ("baseline_available", "?"),
        ]
    )
    segment_dtype = np.dtype(
        [
            ("participant_id", "<i4"),
            ("sequence_position", "<i2"),
            ("video_id", "u1"),
            ("video_label", "S24"),
            ("emotion", "S16"),
            ("physio_start", "<i8"),
            ("physio_stop", "<i8"),
            ("annotation_start", "<i8"),
            ("annotation_stop", "<i8"),
            ("physio_start_time_s", "<f8"),
            ("physio_end_time_s", "<f8"),
            ("annotation_start_time_s", "<f8"),
            ("annotation_end_time_s", "<f8"),
        ]
    )
    signal_dtype = np.dtype(
        [
            ("participant_id", "<i4"),
            ("signal", "S16"),
            ("recording", "S16"),
            ("column_index", "<i2"),
            ("n_samples", "<i8"),
            ("nominal_sampling_rate_hz", "<f8"),
            ("estimated_sampling_rate_hz", "<f8"),
            ("unit", "S24"),
            ("dataset_path", "S96"),
        ]
    )
    for name, rows, dtype in (
        ("trials", stats.trial_rows, trial_dtype),
        ("segments", stats.segment_rows, segment_dtype),
        ("signals", stats.signal_rows, signal_dtype),
    ):
        array = np.asarray(rows, dtype=dtype)
        index_group.create_dataset(
            name,
            data=array,
            compression="gzip" if array.size else None,
            compression_opts=4 if array.size else None,
            shuffle=bool(array.size),
            fletcher32=bool(array.size),
            track_times=False,
        )


def write_source_manifest(
    provenance_group: h5py.Group,
    source_records: Iterable[SourceRecord],
) -> str:
    records = sorted(source_records, key=lambda item: item.relative_path)
    paths = [record.relative_path for record in records]
    if len(paths) != len(set(paths)):
        raise DatasetBuildError("Source manifest contains duplicate paths")
    group = provenance_group.create_group("source_files", track_order=True)
    string_dtype = h5py.string_dtype(encoding="utf-8")
    group.create_dataset(
        "relative_path",
        data=np.asarray(paths, dtype=object),
        dtype=string_dtype,
        track_times=False,
    )
    group.create_dataset(
        "sha256",
        data=np.asarray([record.sha256.encode("ascii") for record in records], dtype="S64"),
        track_times=False,
    )
    group.create_dataset(
        "size_bytes",
        data=np.asarray([record.size_bytes for record in records], dtype=np.int64),
        track_times=False,
    )
    group.create_dataset(
        "kind",
        data=np.asarray([fixed_bytes(record.kind, 32) for record in records], dtype="S32"),
        track_times=False,
    )
    digest_input = "".join(
        f"{record.sha256}  {record.relative_path}\n" for record in records
    ).encode("utf-8")
    return hashlib.sha256(digest_input).hexdigest()


def participant_paths(input_dir: Path, participant_id: int) -> tuple[Path, Path]:
    physiological = (
        input_dir / "data" / "raw" / "physiological" / f"sub{participant_id}_DAQ.txt"
    )
    annotations = (
        input_dir / "data" / "raw" / "annotations" / f"sub{participant_id}_joystick.txt"
    )
    return physiological, annotations


def build_hdf5(
    input_dir: Path,
    output_path: Path,
    compression: str,
    compression_level: int,
    strict: bool,
    include_participants: set[int] | None,
) -> BuildStats:
    input_dir = input_dir.resolve()
    if not input_dir.is_dir():
        raise DatasetBuildError(f"Input directory does not exist: {input_dir}")
    metadata = load_metadata(input_dir)
    available_ids = sorted(metadata.participants)
    if strict and include_participants is None and available_ids != list(range(1, 31)):
        raise DatasetBuildError(
            f"Strict full build expected participants 1..30; found {available_ids}"
        )
    if include_participants is not None:
        unknown = sorted(include_participants - set(available_ids))
        if unknown:
            raise DatasetBuildError(f"Unknown participant IDs requested: {unknown}")
        selected_ids = sorted(include_participants)
    else:
        selected_ids = available_ids

    stats = BuildStats(source_records=list(metadata.source_records))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(
        f"Discovered {len(selected_ids)} selected CASE participants. "
        "Beginning raw conversion...",
        flush=True,
    )

    with h5py.File(output_path, "w", libver="earliest", track_order=True) as h5:
        h5.attrs["schema_name"] = SCHEMA_NAME
        h5.attrs["schema_version"] = SCHEMA_VERSION
        h5.attrs["generator_name"] = GENERATOR_NAME
        h5.attrs["generator_version"] = GENERATOR_VERSION
        h5.attrs["source_dataset"] = "CASE"
        h5.attrs["source_variant"] = "CASE_full/raw"
        h5.attrs["sensor_value_policy"] = "raw_and_published_calibration"
        h5.attrs["annotation_policy"] = "raw_joystick_and_continuous_0.5_to_9.5"
        h5.attrs["trial_target_policy"] = (
            "trial_median_mapped_affinely_from_CASE_0.5_9.5_to_SAM_1_9"
        )
        h5.attrs["timestamp_basis"] = "seconds from the CASE LabVIEW session clock"
        write_utf8_dataset(h5, "README", HDF5_README)
        participants_group = h5.create_group("participants", track_order=True)

        for number, participant_id in enumerate(selected_ids, start=1):
            physiological_path, annotation_path = participant_paths(
                input_dir, participant_id
            )
            missing = [
                path
                for path in (physiological_path, annotation_path)
                if not path.is_file()
            ]
            if missing:
                relative_missing = [
                    path.relative_to(input_dir).as_posix() for path in missing
                ]
                stats.missing_expected_files.extend(relative_missing)
                if strict:
                    raise DatasetBuildError(
                        f"Missing raw files for participant {participant_id}: "
                        f"{relative_missing}"
                    )
                stats.warnings.append(
                    f"Skipped participant {participant_id}; missing {relative_missing}."
                )
                continue

            print(
                f"[{number:>2}/{len(selected_ids)} | "
                f"{100.0 * number / len(selected_ids):>6.2f}%] "
                f"Participant {participant_id}: hashing and loading raw logs...",
                flush=True,
            )
            physiological_record = source_record(
                physiological_path, input_dir, "raw_physiological"
            )
            annotation_record = source_record(
                annotation_path, input_dir, "raw_annotation"
            )
            stats.source_records.extend((physiological_record, annotation_record))

            physiological_table = load_numeric_table(physiological_path, 9)
            annotation_table = load_numeric_table(annotation_path, 3)
            physiological_time = physiological_table[:, 0].copy()
            physiological_raw = physiological_table[:, 1:].astype(np.float32)
            del physiological_table
            annotation_time = annotation_table[:, 0].copy()
            annotation_source_values = annotation_table[:, 1:]
            del annotation_table

            physiological_values = calibrate_physiological(physiological_raw)
            annotation_raw, annotation_values = scale_annotations(
                annotation_source_values
            )
            del annotation_source_values

            sequence = metadata.sequences[participant_id]
            physiological_segments, physiological_video_ids, phys_tail = build_segments(
                physiological_time,
                sequence,
                metadata.durations_ms,
                metadata.video_labels,
            )
            annotation_segments, annotation_video_ids, annotation_tail = build_segments(
                annotation_time,
                sequence,
                metadata.durations_ms,
                metadata.video_labels,
            )
            if phys_tail:
                stats.warnings.append(
                    f"Participant {participant_id} has {phys_tail} unlabelled "
                    "physiological tail samples."
                )
            if annotation_tail:
                stats.warnings.append(
                    f"Participant {participant_id} has {annotation_tail} unlabelled "
                    "annotation tail samples."
                )

            participant = participants_group.create_group(
                str(participant_id), track_order=True
            )
            participant.attrs["participant_id"] = participant_id
            participant.attrs["physiological_source_relative_path"] = (
                physiological_record.relative_path
            )
            participant.attrs["physiological_source_sha256"] = (
                physiological_record.sha256
            )
            participant.attrs["annotation_source_relative_path"] = (
                annotation_record.relative_path
            )
            participant.attrs["annotation_source_sha256"] = annotation_record.sha256
            metadata_group = participant.create_group("metadata", track_order=True)
            for key, value in metadata.participants[participant_id].items():
                write_scalar(metadata_group, key, value)
            sequence_array = np.asarray(sequence, dtype=np.uint8)
            metadata_group.create_dataset(
                "video_sequence",
                data=sequence_array,
                track_times=False,
            )

            write_recordings(
                participant,
                physiological_time,
                physiological_raw,
                physiological_values,
                physiological_video_ids,
                annotation_time,
                annotation_raw,
                annotation_values,
                annotation_video_ids,
                physiological_record,
                annotation_record,
                compression,
                compression_level,
            )
            write_segments_and_trials(
                participant,
                participant_id,
                physiological_segments,
                annotation_segments,
                annotation_values,
                stats,
            )
            physiological_rate = estimate_sampling_rate(physiological_time)
            annotation_rate = estimate_sampling_rate(annotation_time)
            append_signal_index_rows(
                stats,
                participant_id,
                len(physiological_time),
                len(annotation_time),
                physiological_rate,
                annotation_rate,
            )
            stats.participant_count += 1
            stats.physiological_samples += len(physiological_time)
            stats.annotation_samples += len(annotation_time)

            del (
                physiological_time,
                physiological_raw,
                physiological_values,
                physiological_video_ids,
                annotation_time,
                annotation_raw,
                annotation_values,
                annotation_video_ids,
            )

        if not stats.participant_count:
            raise DatasetBuildError("No participant could be built")

        print("Creating indexes and provenance manifest...", flush=True)
        index_group = h5.create_group("index", track_order=True)
        write_indexes(index_group, stats)
        provenance = h5.create_group("provenance", track_order=True)
        source_tree_digest = write_source_manifest(provenance, stats.source_records)
        provenance.attrs["source_tree_sha256"] = source_tree_digest
        provenance.attrs["source_root_hint"] = "case_dataset/CASE_full"
        provenance.attrs["generator_source_sha256"] = hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest()
        provenance.attrs["build_parameters_json"] = canonical_json(
            {
                "compression": compression,
                "compression_level": compression_level,
                "strict": strict,
                "include_participants": selected_ids,
            }
        )
        provenance.attrs["build_environment_json"] = canonical_json(
            {
                "python": platform.python_version(),
                "implementation": platform.python_implementation(),
                "numpy": np.__version__,
                "h5py": h5py.__version__,
                "hdf5": h5py.version.hdf5_version,
            }
        )
        string_dtype = h5py.string_dtype(encoding="utf-8")
        provenance.create_dataset(
            "missing_expected_files",
            data=np.asarray(sorted(stats.missing_expected_files), dtype=object),
            dtype=string_dtype,
            track_times=False,
        )
        provenance.create_dataset(
            "warnings",
            data=np.asarray(sorted(stats.warnings), dtype=object),
            dtype=string_dtype,
            track_times=False,
        )

        h5.attrs["participant_count"] = stats.participant_count
        h5.attrs["trial_count"] = stats.trial_count
        h5.attrs["segment_count"] = stats.segment_count
        h5.attrs["signal_count"] = stats.signal_count
        h5.attrs["physiological_sample_count"] = stats.physiological_samples
        h5.attrs["annotation_sample_count"] = stats.annotation_samples
        h5.attrs["source_file_count"] = len(stats.source_records)
        h5.attrs["missing_expected_file_count"] = len(
            stats.missing_expected_files
        )
        h5.attrs["warning_count"] = len(stats.warnings)
        h5.flush()

    return stats


def validate_hdf5(path: Path) -> dict[str, int]:
    path = path.resolve()
    if not path.is_file():
        raise DatasetBuildError(f"HDF5 file does not exist: {path}")

    with h5py.File(path, "r") as h5:
        if h5.attrs.get("schema_name") != SCHEMA_NAME:
            raise DatasetBuildError(
                f"Unexpected schema_name: {h5.attrs.get('schema_name')!r}"
            )
        if h5.attrs.get("schema_version") != SCHEMA_VERSION:
            raise DatasetBuildError(
                f"Unsupported schema_version: {h5.attrs.get('schema_version')!r}"
            )
        for required in (
            "README",
            "participants",
            "index/trials",
            "index/segments",
            "index/signals",
            "provenance/source_files/relative_path",
            "provenance/source_files/sha256",
            "provenance/missing_expected_files",
            "provenance/warnings",
        ):
            if required not in h5:
                raise DatasetBuildError(f"Missing required HDF5 object: {required}")

        participants = h5["participants"]
        trials = h5["index/trials"]
        segments = h5["index/segments"]
        signals = h5["index/signals"]
        if len(participants) != int(h5.attrs["participant_count"]):
            raise DatasetBuildError("Participant count does not match root metadata")
        if len(trials) != int(h5.attrs["trial_count"]):
            raise DatasetBuildError("Trial count does not match root metadata")
        if len(segments) != int(h5.attrs["segment_count"]):
            raise DatasetBuildError("Segment count does not match root metadata")
        if len(signals) != int(h5.attrs["signal_count"]):
            raise DatasetBuildError("Signal count does not match root metadata")

        physiological_total = 0
        annotation_total = 0
        for participant_id in participants:
            participant = participants[participant_id]
            for recording_name, channels in (
                ("physiological", 8),
                ("annotations", 2),
            ):
                recording_path = f"recordings/{recording_name}"
                if recording_path not in participant:
                    raise DatasetBuildError(
                        f"Missing {recording_path} for participant {participant_id}"
                    )
                recording = participant[recording_path]
                required_datasets = (
                    "timestamps_session_s",
                    "timestamps_relative_s",
                    "raw_values",
                    "values",
                    "video_id",
                )
                for name in required_datasets:
                    if name not in recording:
                        raise DatasetBuildError(
                            f"Missing {recording.name}/{name}"
                        )
                n_samples = len(recording["timestamps_session_s"])
                if recording["timestamps_relative_s"].shape != (n_samples,):
                    raise DatasetBuildError(
                        f"Relative timestamp shape mismatch at {recording.name}"
                    )
                if recording["raw_values"].shape != (n_samples, channels):
                    raise DatasetBuildError(
                        f"Raw value shape mismatch at {recording.name}"
                    )
                if recording["values"].shape != (n_samples, channels):
                    raise DatasetBuildError(
                        f"Calibrated value shape mismatch at {recording.name}"
                    )
                if recording["video_id"].shape != (n_samples,):
                    raise DatasetBuildError(
                        f"Video-ID shape mismatch at {recording.name}"
                    )
                timestamps = recording["timestamps_session_s"][:]
                if np.any(np.diff(timestamps) < 0):
                    raise DatasetBuildError(
                        f"Non-monotonic timestamps at {recording.name}"
                    )
                if not np.isclose(
                    float(recording["timestamps_relative_s"][0]), 0.0, atol=1e-9
                ):
                    raise DatasetBuildError(
                        f"Relative timestamps do not start at zero: {recording.name}"
                    )
                if recording_name == "physiological":
                    physiological_total += n_samples
                else:
                    annotation_total += n_samples

            if len(participant["trials"]) != 8:
                raise DatasetBuildError(
                    f"Participant {participant_id} does not have eight emotional trials"
                )

        for row in trials:
            participant_id = str(int(row["participant_id"]))
            trial_name = decode_fixed(row["trial_name"])
            trial_path = f"participants/{participant_id}/trials/{trial_name}"
            if trial_path not in h5:
                raise DatasetBuildError(
                    f"Trial index points to missing group: {trial_path}"
                )
            trial = h5[trial_path]
            if int(trial.attrs["video_id"]) != int(row["video_id"]):
                raise DatasetBuildError(f"Video-ID mismatch at {trial_path}")
            for prefix, recording_name in (
                ("physio", "physiological"),
                ("annotation", "annotations"),
            ):
                start = int(row[f"{prefix}_start"])
                stop = int(row[f"{prefix}_stop"])
                limit = len(
                    h5[
                        f"participants/{participant_id}/recordings/"
                        f"{recording_name}/video_id"
                    ]
                )
                if not 0 <= start < stop <= limit:
                    raise DatasetBuildError(
                        f"Invalid {prefix} slice at {trial_path}: {start}:{stop}"
                    )
            for field in (
                "case_valence_mean",
                "case_arousal_mean",
                "case_valence_median",
                "case_arousal_median",
            ):
                value = float(row[field])
                if not 0.5 - 1e-5 <= value <= 9.5 + 1e-5:
                    raise DatasetBuildError(
                        f"CASE label {field} is out of range at {trial_path}: {value}"
                    )
            for field in ("sam_valence", "sam_arousal"):
                value = float(row[field])
                if not 1.0 - 1e-5 <= value <= 9.0 + 1e-5:
                    raise DatasetBuildError(
                        f"Mapped label {field} is out of range at {trial_path}: {value}"
                    )

        for row in signals:
            participant_id = int(row["participant_id"])
            dataset_path = decode_fixed(row["dataset_path"])
            if dataset_path not in h5:
                raise DatasetBuildError(
                    f"Signal index points to missing dataset: {dataset_path}"
                )
            dataset = h5[dataset_path]
            if dataset.shape[0] != int(row["n_samples"]):
                raise DatasetBuildError(
                    f"Signal sample count mismatch at {dataset_path}"
                )
            column = int(row["column_index"])
            if dataset.ndim != 2 or not 0 <= column < dataset.shape[1]:
                raise DatasetBuildError(
                    f"Invalid signal column for participant {participant_id}: {column}"
                )

        if physiological_total != int(h5.attrs["physiological_sample_count"]):
            raise DatasetBuildError("Physiological sample total does not match")
        if annotation_total != int(h5.attrs["annotation_sample_count"]):
            raise DatasetBuildError("Annotation sample total does not match")

        sources = h5["provenance/source_files"]
        source_count = len(sources["relative_path"])
        if not (
            source_count
            == len(sources["sha256"])
            == len(sources["size_bytes"])
            == len(sources["kind"])
        ):
            raise DatasetBuildError("Source manifest columns have different lengths")
        if any(len(decode_fixed(value)) != 64 for value in sources["sha256"][:]):
            raise DatasetBuildError("Source manifest contains an invalid SHA-256")

        return {
            "participants": len(participants),
            "trials": len(trials),
            "segments": len(segments),
            "signals": len(signals),
            "physiological_samples": physiological_total,
            "annotation_samples": annotation_total,
            "source_files": source_count,
            "missing_expected_files": len(h5["provenance/missing_expected_files"]),
            "warnings": len(h5["provenance/warnings"]),
        }


def print_build_start(args: argparse.Namespace) -> None:
    compression = (
        f"gzip (level {args.compression_level})"
        if args.compression == "gzip"
        else args.compression
    )
    print("=" * 72)
    print("CASE raw + continuous-label HDF5 builder")
    print(f"Generator version: {GENERATOR_VERSION}")
    print(f"Input directory:   {args.input_dir.resolve()}")
    print(f"Output file:       {args.output.resolve()}")
    print(f"Compression:       {compression}")
    print(f"Strict mode:       {'enabled' if args.strict else 'disabled'}")
    if args.include_participants:
        print(
            "Participants:      "
            + ", ".join(str(value) for value in sorted(args.include_participants))
        )
    else:
        print("Participants:      all")
    print("=" * 72, flush=True)


def print_validation(path: Path, summary: dict[str, int]) -> None:
    print(f"Validated: {path.resolve()}")
    print(f"  Participants:          {summary['participants']}")
    print(f"  Emotional trials:      {summary['trials']}")
    print(f"  Video segments:        {summary['segments']}")
    print(f"  Indexed signals:       {summary['signals']}")
    print(f"  Physiological samples: {summary['physiological_samples']}")
    print(f"  Annotation samples:    {summary['annotation_samples']}")
    print(f"  Consumed source files: {summary['source_files']}")
    print(f"  Missing source files:  {summary['missing_expected_files']}")
    print(f"  Data warnings:         {summary['warnings']}")


def publish_build(args: argparse.Namespace) -> tuple[BuildStats, dict[str, int]]:
    output = args.output.resolve()
    if output.exists() and not args.overwrite:
        raise DatasetBuildError(
            f"Output already exists: {output}\nUse --overwrite to replace it safely."
        )
    temporary = output.with_name(f".{output.name}.building")
    if temporary.exists():
        temporary.unlink()
    try:
        stats = build_hdf5(
            input_dir=args.input_dir,
            output_path=temporary,
            compression=args.compression,
            compression_level=args.compression_level,
            strict=args.strict,
            include_participants=args.include_participants,
        )
        print("Writing finished. Validating the complete HDF5 file...", flush=True)
        summary = validate_hdf5(temporary)
        print("Validation passed. Publishing the final output atomically...", flush=True)
        os.replace(temporary, output)
    except Exception:
        if temporary.exists():
            temporary.unlink()
        raise
    return stats, summary


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.validate_only is not None:
            print("=" * 72)
            print("CASE HDF5 validation")
            summary = validate_hdf5(args.validate_only)
            print_validation(args.validate_only, summary)
            return 0

        print_build_start(args)
        stats, summary = publish_build(args)
        print_validation(args.output, summary)
        if stats.warnings:
            print("\nWarnings were retained in /provenance/warnings.")
            for warning in sorted(stats.warnings)[:10]:
                print(f"  warning: {warning}")
            if len(stats.warnings) > 10:
                print(f"  ... and {len(stats.warnings) - 10} more")
        print("\nBuild completed successfully.")
        return 0
    except (DatasetBuildError, OSError, ValueError, MemoryError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
