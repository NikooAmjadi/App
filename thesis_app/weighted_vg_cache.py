"""Persist unfiltered multilayer WHVG and WNVG graphs by window."""

from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import networkx as nx
import numpy as np

from .preparation import DATASETS, publish_output
from .vg_cache import (FAMILIES, GRAPH_RATE, MODALITIES, WINDOW_DTYPE, append_rows, cache_metadata,
                       cache_path, check_cache, read_binary_layers, source_metadata)
from .weighted_graph import add_signal_nodes, build_multilayer_graph

WEIGHTED_CACHE_VERSION = 2
EDGE_KINDS = ("temporal", "visibility", "cross")
EDGE_DTYPE = np.dtype([("left", "<i4"), ("right", "<i4"), ("weight", "<f8"), ("kind", "u1")])


def weighted_cache_path(dataset, root, setting):
    base = cache_path(dataset, root, setting)
    return base.with_name(base.name.replace("_vg_", f"_wvg_ccf_plus_one_v{WEIGHTED_CACHE_VERSION}_"))


def metadata(dataset, setting):
    return {
        **cache_metadata(dataset, setting),
        "schema_name": "thesis_weighted_visibility_graphs",
        "schema_version": WEIGHTED_CACHE_VERSION,
        "cross_weighting": "one_plus_absolute_ccf_at_edge_lag",
    }


def check_weighted_cache(path, dataset, source, setting):
    expected = metadata(dataset, setting)
    if source is not None and source.is_file():
        expected.update(source_metadata(source))
    with h5py.File(path, "r") as cache:
        if any(cache.attrs.get(key) != value for key, value in expected.items()):
            raise ValueError("The weighted cache schema, settings, or prepared dataset do not match.")
        windows = cache["windows"]
        count = len(windows)
        points = setting.window * GRAPH_RATE
        if not count or windows.dtype != WINDOW_DTYPE or count != cache.attrs.get("window_count"):
            raise ValueError("The weighted cache window index is empty or incomplete.")
        for channel in MODALITIES:
            if cache[f"nodes/{channel}"].shape != (count, points):
                raise ValueError(f"Invalid weighted cache node table for {channel}.")
        for family in FAMILIES:
            offsets = cache[f"{family}/edge_offsets"][:]
            edges = cache[f"{family}/edges"]
            if (offsets.shape != (count + 1,) or offsets[0] != 0 or np.any(np.diff(offsets) < 3 * points)
                    or edges.shape != (offsets[-1],) or edges.dtype != EDGE_DTYPE):
                raise ValueError(f"Incomplete W{family.upper()} edge table.")


def read_weighted_graph(path, row, family):
    with h5py.File(path, "r") as cache:
        if cache.attrs.get("schema_version") != WEIGHTED_CACHE_VERSION:
            raise ValueError("Create an updated cache with Create Weighted VG caches.")
        start_sec = float(cache["windows"][row]["start_sec"])
        nodes = {channel: cache[f"nodes/{channel}"][row] for channel in MODALITIES}
        start, stop = cache[f"{family}/edge_offsets"][row:row + 2]
        edges = cache[f"{family}/edges"][start:stop]
    graph = nx.Graph(name=f"Three-layer W{family.upper()}", family=f"w{family}", topology_family=family,
                     layer_count=3, graph_rate_hz=GRAPH_RATE, source_cache=Path(path).name, window_row=row)
    add_signal_nodes(graph, nodes, start_sec)
    if (any(not np.isfinite(values).all() for values in nodes.values())
            or not np.isfinite(edges["weight"]).all() or np.any(edges["weight"] < 0)
            or np.any(edges["kind"] >= len(EDGE_KINDS)) or np.any(edges["left"] < 0)
            or np.any(edges["right"] < 0) or np.any(edges["left"] >= len(graph))
            or np.any(edges["right"] >= len(graph))):
        raise ValueError("The weighted graph contains invalid node or edge data.")
    graph.add_edges_from((int(left), int(right), {"kind": EDGE_KINDS[kind], "weight": float(weight)})
                         for left, right, weight, kind in edges)
    return graph


def create_weighted_cache(base, target, dataset, source, setting, emit):
    fingerprint = source_metadata(source)
    check_cache(base, dataset, source, setting)
    with h5py.File(base, "r") as binary, h5py.File(target, "x") as output:
        windows = binary["windows"]
        output.attrs.update(metadata(dataset, setting), **fingerprint, window_count=len(windows))
        binary.copy(windows, output)
        nodes = output.create_group("nodes")
        for channel in MODALITIES:
            binary.copy(binary[f"{channel}/nodes"], nodes, name=channel)
        for family in FAMILIES:
            group = output.create_group(family)
            edge_table = group.create_dataset("edges", (0,), maxshape=(None,), dtype=EDGE_DTYPE,
                                              compression="lzf", fletcher32=True)
            offsets = np.zeros(len(windows) + 1, dtype=np.int64)
            batch = []
            for row, window in enumerate(windows):
                layers = read_binary_layers(binary, row, family)
                graph = build_multilayer_graph(layers, family, float(window["start_sec"]), weighted=True)
                packed = np.fromiter(((left, right, edge["weight"], EDGE_KINDS.index(edge["kind"]))
                                      for left, right, edge in graph.edges(data=True)), dtype=EDGE_DTYPE,
                                     count=graph.number_of_edges())
                offsets[row + 1] = offsets[row] + len(packed)
                batch.append(packed)
                if len(batch) == 16 or row + 1 == len(windows):
                    append_rows(edge_table, np.concatenate(batch))
                    batch.clear()
                if row % 50 == 0 or row + 1 == len(windows):
                    emit(f"{dataset.name}: W{family.upper()} window {row + 1:,}/{len(windows):,}.")
            group.create_dataset("edge_offsets", data=offsets, fletcher32=True)
    if source_metadata(source) != fingerprint:
        raise ValueError("The prepared HDF5 changed during weighted graph caching.")


def build_weighted_vg_caches(root, setting, emit):
    complete = True
    for dataset in DATASETS:
        source = dataset.output_path(root)
        base = cache_path(dataset, root, setting)
        destination = weighted_cache_path(dataset, root, setting)
        try:
            if destination.exists():
                check_weighted_cache(destination, dataset, source, setting)
                emit(f"{dataset.name}: using existing {destination.name}.")
                continue
            if not base.is_file():
                raise FileNotFoundError(f"Create {base.name} with Create VG caches first.")
            if not source.is_file():
                raise FileNotFoundError(f"Prepare {source.name} first.")
            with TemporaryDirectory(prefix=f".{dataset.key}-wvg-", dir=destination.parent) as directory:
                staged = Path(directory) / destination.name
                create_weighted_cache(base, staged, dataset, source, setting, emit)
                check_weighted_cache(staged, dataset, source, setting)
                try:
                    publish_output(staged, destination)
                except FileExistsError:
                    check_weighted_cache(destination, dataset, source, setting)
            emit(f"{dataset.name}: ready at {destination}.")
        except (OSError, KeyError, ValueError) as error:
            complete = False
            emit(f"{dataset.name}: {error}")
    return complete
