"""Cache per-window visibility graph topology from prepared signal HDF5 files."""

from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from .features import FeatureSetting
from .preparation import DATASETS, Dataset, check_output, publish_output

SCHEMA = "thesis_visibility_graphs"
VERSION = 1
GRAPH_RATE = 4
MODALITIES = ("eda", "ppg", "skt")
FAMILIES = ("hvg", "nvg")
WINDOW_DTYPE = np.dtype([
    ("subject_id", "S24"), ("trial", "S64"), ("emotion", "S64"),
    ("movie_order_index", "<i4"), ("window_id", "<i4"), ("start_sec", "<f8"), ("end_sec", "<f8"),
])


def cache_path(dataset: Dataset, root: Path, setting: FeatureSetting) -> Path:
    windowed = setting.path(root / "data", dataset)
    return windowed.with_name(windowed.name.replace("_features_", "_vg_")).with_suffix(".h5")


def cache_metadata(dataset: Dataset, setting: FeatureSetting) -> dict:
    return dict(schema_name=SCHEMA, schema_version=VERSION, dataset=dataset.key,
                window_sec=setting.window, overlap_sec=setting.overlap, graph_rate_hz=GRAPH_RATE)


def source_metadata(source: Path) -> dict:
    stat = source.stat()
    return dict(source_file=source.name, source_bytes=stat.st_size, source_mtime_ns=stat.st_mtime_ns)


def check_cache(path: Path, dataset: Dataset, source: Path | None, setting: FeatureSetting) -> None:
    expected = cache_metadata(dataset, setting)
    if source is not None and source.is_file():
        expected.update(source_metadata(source))
    with h5py.File(path, "r") as hdf:
        if any(hdf.attrs.get(key) != value for key, value in expected.items()):
            raise ValueError("Cache metadata differs from the selected settings or current HDF5 input.")
        windows = hdf["windows"]
        count = len(windows)
        if windows.ndim != 1 or windows.dtype != WINDOW_DTYPE or count == 0 or count != hdf.attrs.get("window_count"):
            raise ValueError("Cache window index is empty or incomplete.")
        for modality in MODALITIES:
            if hdf[f"{modality}/nodes"].shape != (count, setting.window * GRAPH_RATE):
                raise ValueError(f"Invalid {modality} node table.")
            for family in FAMILIES:
                group = hdf[f"{modality}/{family}"]
                offsets = group["edge_offsets"][:]
                edges = group["edge_index"]
                if (offsets.shape != (count + 1,) or offsets[0] != 0
                        or np.any(np.diff(offsets) < setting.window * GRAPH_RATE - 1)
                        or edges.shape != (offsets[-1], 2) or edges.dtype.kind not in "iu"
                        or set(group) != {"edge_index", "edge_offsets"}):
                    raise ValueError(f"Incomplete {modality}/{family} edge table.")


def read_cached_graph(path: Path, row: int, modality: str, family: str) -> tuple[np.ndarray, np.ndarray]:
    """Read one window's node values and undirected edge pairs from its cache."""
    with h5py.File(path, "r") as cache:
        return read_binary_layers(cache, row, family, (modality,))[modality]


def read_binary_layers(cache, row, family, modalities=MODALITIES):
    layers = {}
    for modality in modalities:
        nodes = cache[f"{modality}/nodes"][row]
        graph = cache[f"{modality}/{family}"]
        start, stop = graph["edge_offsets"][row:row + 2]
        edges = graph["edge_index"][start:stop]
        if not np.isfinite(nodes).all() or np.any(edges < 0) or np.any(edges >= len(nodes)):
            raise ValueError("The cached graph contains invalid node values or edge endpoints.")
        layers[modality] = nodes, edges
    return layers


def participant_trials(key, source, participant, audit, *, case_padtype="constant"):
    from .extractors import extract_case_features as case
    from .extractors import extract_deap_features as deap
    from .extractors import extract_emognition_features as common

    subject = participant.name.rsplit("/", 1)[-1]
    if key == "deap":
        number = int(subject[1:])
        data, ratings = deap.load_hdf_subject(source, number)
        for experiment in range(1, len(data) + 1):
            try:
                trial = deap.process_deap_trial(data[experiment - 1], audit)
            except (common.ExtractionError, ValueError, TypeError, IndexError) as error:
                audit.skip(str(number), str(experiment), str(error))
                continue
            yield (str(number), str(experiment), "STIMULUS",
                   int(ratings.loc[experiment, "presentation_trial"])), trial, 0.0
        return

    groups = sorted(participant["trials"].values(), key=lambda group: group.attrs["movie_order_index"])
    if key == "case":
        physiological = participant["recordings/physiological"]
        indices = case.channel_indices(physiological)
    for group in groups:
        emotion = str(group.attrs["emotion"])
        try:
            if key == "case":
                trial = case.process_case_trial(physiological, group, indices, audit, padtype=case_padtype)
                origin = 0.0
            else:
                phase = group.get("phases/STIMULUS")
                if phase is None or not phase.attrs.get("available", False) or "signals" not in phase:
                    raise common.ExtractionError("Stimulus signals unavailable")
                trial = common.process_trial(phase["signals"], audit)
                origin = trial.common_start_epoch_s
        except (common.ExtractionError, ValueError, TypeError, IndexError) as error:
            audit.skip(subject, emotion, str(error))
            continue
        trial_key = group.name.rsplit("/", 1)[-1]
        yield (subject, trial_key, emotion, int(group.attrs["movie_order_index"])), trial, origin


def append_rows(dataset: h5py.Dataset, rows) -> None:
    first = len(dataset)
    dataset.resize(first + len(rows), axis=0)
    dataset[first:] = rows


def create_cache(dataset: Dataset, source: Path, path: Path, setting: FeatureSetting,
                 emit: Callable[[str], None]) -> None:
    from .extractors import extract_deap_features as deap
    from .extractors import extract_emognition_features as common

    if dataset.key == "deap":
        deap.validate_hdf_input(source)
    graph_types = {"hvg": common.HorizontalVG, "nvg": common.NaturalVG}
    points = setting.window * GRAPH_RATE
    window_setting = common.WindowSetting(setting.window, setting.overlap)
    fingerprint = source_metadata(source)
    audit = common.Audit()

    with h5py.File(source, "r") as raw, h5py.File(path, "x") as cache:
        cache.attrs.update(cache_metadata(dataset, setting))
        cache.attrs.update(fingerprint)
        windows = cache.create_dataset("windows", (0,), maxshape=(None,), dtype=WINDOW_DTYPE,
                                       compression="lzf", fletcher32=True)
        for modality in MODALITIES:
            group = cache.create_group(modality)
            group.create_dataset("nodes", (0, points), maxshape=(None, points), dtype="f8",
                                 compression="lzf", fletcher32=True)
            for family in FAMILIES:
                graph = group.create_group(family)
                graph.create_dataset("edge_index", (0, 2), maxshape=(None, 2), dtype="i4",
                                     compression="lzf", fletcher32=True)
                graph.create_dataset("edge_offsets", data=[0], maxshape=(None,), dtype="i8",
                                     compression="lzf", fletcher32=True)

        participants = raw["participants"]
        for position, subject in enumerate(common.ordered_participants(participants), 1):
            rows = []
            nodes = {modality: [] for modality in MODALITIES}
            edges = {(modality, family): [] for modality in MODALITIES for family in FAMILIES}
            for identity, trial, origin in participant_trials(dataset.key, source, participants[subject], audit):
                traces = (trial.eda, trial.bvp, trial.temp)
                for window_id, start in enumerate(common.window_starts(trial.common_duration_sec, window_setting)):
                    stop = origin + start + setting.window
                    masks = [common.mask_for_window(trace.timestamps, origin + start, stop) for trace in traces]
                    if any(np.count_nonzero(mask) < 4 for mask in masks):
                        audit.warn("windows_with_insufficient_signal_samples")
                        continue
                    rows.append((*[value.encode("utf-8") for value in identity[:3]], identity[3],
                                 window_id, start, start + setting.window))
                    for modality, trace, mask in zip(MODALITIES, traces, masks):
                        values = common.resample_for_graph(trace.processed[mask], trace.sampling_rate_hz,
                                                           GRAPH_RATE, points)
                        nodes[modality].append(values)
                        for family, graph_type in graph_types.items():
                            graph = graph_type()
                            graph.build(values)
                            edges[modality, family].append(np.asarray(graph.edges, dtype=np.int32).reshape(-1, 2))
            if rows:
                append_rows(windows, np.asarray(rows, dtype=WINDOW_DTYPE))
                for modality, series in nodes.items():
                    append_rows(cache[f"{modality}/nodes"], np.asarray(series))
                for (modality, family), arrays in edges.items():
                    group = cache[f"{modality}/{family}"]
                    edge_table = group["edge_index"]
                    last = len(edge_table)
                    append_rows(edge_table, np.concatenate(arrays))
                    append_rows(group["edge_offsets"], last + np.cumsum([len(array) for array in arrays]))
            emit(f"{dataset.name}: participant {subject} ({position}/{len(participants)}), {len(rows)} windows.")
        cache.attrs["window_count"] = len(windows)
        cache.attrs["skipped_trials"] = len(audit.skipped_trials)
        cache.attrs["insufficient_windows"] = audit.warning_counts["windows_with_insufficient_signal_samples"]
        if source_metadata(source) != fingerprint:
            raise ValueError("The prepared HDF5 changed during graph caching.")
        emit(f"{dataset.name}: {len(windows):,} windows, {6 * len(windows):,} graphs, "
             f"{len(audit.skipped_trials)} unusable trials.")


def build_vg_caches(root: Path, setting: FeatureSetting, emit: Callable[[str], None]) -> bool:
    complete = True
    for dataset in DATASETS:
        source = dataset.output_path(root)
        output = cache_path(dataset, root, setting)
        try:
            if output.exists():
                try:
                    check_cache(output, dataset, source, setting)
                except (OSError, KeyError, ValueError) as error:
                    raise ValueError(f"Move {output.name} out of data before rebuilding. {error}") from error
                emit(f"{dataset.name}: using existing {output.name}.")
                continue
            if not source.is_file():
                raise FileNotFoundError(f"Prepare {source.name} from the main menu first.")
            check_output(dataset, source)
            emit(f"{dataset.name}: building {output.name}.")
            with TemporaryDirectory(prefix=f".{dataset.key}-vg-", dir=output.parent) as directory:
                temporary = Path(directory) / output.name
                create_cache(dataset, source, temporary, setting, emit)
                check_cache(temporary, dataset, source, setting)
                try:
                    publish_output(temporary, output)
                except FileExistsError:
                    check_cache(output, dataset, source, setting)
            emit(f"{dataset.name}: ready at {output}.")
        except Exception as error:
            complete = False
            emit(f"{dataset.name}: {error}")
    return complete
