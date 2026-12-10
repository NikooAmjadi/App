"""Build a single unfiltered multilayer WVG from cached visibility edges."""

import math
from itertools import combinations
from pathlib import Path

import networkx as nx
import numpy as np

from .vg_cache import FAMILIES, GRAPH_RATE, read_cached_graph

# Node order matches the Source multilayer builder.
MODALITIES = ("BVP", "EDA", "TEMP")
CACHE_CHANNELS = {"BVP": "ppg", "EDA": "eda", "TEMP": "skt"}
DISPLAY_NAMES = {"BVP": "PPG / BVP", "EDA": "EDA", "TEMP": "SKT / TEMP", "FUSION": "Fusion"}
EPSILON = np.finfo(float).eps


def below_threshold_edges(graph: nx.Graph, visibility: float, cross: float) -> set[tuple[int, int]]:
    """Return visibility and cross-layer edges below their thresholds."""
    if not 0 <= visibility <= 1 or not math.isfinite(cross) or cross < 0:
        raise ValueError("Use a visibility threshold from 0 to 1 and a finite nonnegative cross-layer threshold.")
    thresholds = {"visibility": visibility, "cross": cross}
    return {
        (min(left, right), max(left, right)) for left, right, edge in graph.edges(data=True)
        if edge["kind"] in thresholds and edge["weight"] < thresholds[edge["kind"]]
    }


def _minmax(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    span = float(np.ptp(values))
    if span <= EPSILON:
        return np.zeros_like(values)
    return (values - float(np.min(values))) / span


def _euclidean_weight(
    left_index: int,
    right_index: int,
    left_value: float,
    right_value: float,
    point_count: int,
) -> tuple[float, float]:
    """Return normalized Euclidean distance and its bounded similarity.

    Time and amplitude are both mapped to [0, 1].  The stored edge weight is
    1 / (1 + distance), so a larger weight means a closer/stronger link.
    """
    time_distance = abs(right_index - left_index) / max(point_count - 1, 1)
    amplitude_distance = abs(float(right_value) - float(left_value))
    distance = math.hypot(time_distance, amplitude_distance)
    return float(distance), float(1.0 / (1.0 + distance))


def _node_id(modality: str, local_index: int, point_count: int) -> int:
    return MODALITIES.index(modality) * point_count + local_index


def _cross_correlation(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Compute Mitsis et al. Eq. (1) with full-window SDs and overlap counts."""
    point_count = len(left)
    left_sd = float(np.std(left))
    right_sd = float(np.std(right))
    if left_sd <= EPSILON or right_sd <= EPSILON:
        return np.zeros(2 * point_count - 1)

    # Cached signals are centered over the full window. Positive lag means right follows left.
    products = np.correlate(right / right_sd, left / left_sd, mode="full")
    lags = np.arange(1 - point_count, point_count)
    return products / (point_count - np.abs(lags))


def _raw_cross_edges(
    left: np.ndarray,
    right: np.ndarray,
) -> dict[tuple[int, int, int], float]:
    """Return (orientation, earlier_index, later_index) -> Cross-HV margin.

    orientation 0 is left[i]--right[j], orientation 1 is right[i]--left[j].
    Follow Algorithm 1 of the Multilayer HVG paper, scanning right then left.
    The margin is additional metadata for the app's weighted graph.
    """
    if len(left) != len(right):
        raise ValueError("Cross-HV requires equal-length synchronized signals")
    point_count = len(left)
    maximum_series = np.maximum(left, right)
    result: dict[tuple[int, int, int], float] = {}

    for i in range(point_count - 1):
        between = np.r_[-np.inf, np.maximum.accumulate(maximum_series[i + 1:-1])]
        for orientation, (earlier, later) in enumerate(((left, right), (right, left))):
            tips = np.minimum(earlier[i], later[i + 1:])
            for offset in np.flatnonzero(between < tips):
                result[(orientation, i, i + 1 + int(offset))] = float(tips[offset] - between[offset])

    return result


def build_weighted_graph(path: Path, row: int, family: str, start_sec: float) -> nx.Graph:
    """Combine cached HVGs or NVGs with CCF-weighted cross-layer edges."""
    if family not in FAMILIES:
        raise ValueError(f"Unsupported visibility graph family: {family}")
    cached = {channel: read_cached_graph(path, row, channel, family) for channel in CACHE_CHANNELS.values()}
    graph = build_multilayer_graph(cached, family, start_sec, weighted=True)
    graph.graph.update(source_cache=path.name, window_row=row)
    return graph


def add_signal_nodes(graph, signals, start_sec):
    for name in MODALITIES:
        nodes = signals[CACHE_CHANNELS[name]]
        for index, (value, scaled) in enumerate(zip(nodes, _minmax(nodes))):
            graph.add_node(_node_id(name, index, len(nodes)), modality=name, modality_label=DISPLAY_NAMES[name],
                           local_index=index, time_seconds=start_sec + index / GRAPH_RATE,
                           value=float(value), scaled_value=float(scaled))


def add_fusion_node(graph, point_count, start_sec):
    midpoint = point_count // 2
    fusion = 3 * point_count
    graph.add_node(fusion, modality="FUSION", modality_label=DISPLAY_NAMES["FUSION"], local_index=-1,
                   time_seconds=start_sec + midpoint / GRAPH_RATE, value=0.0, scaled_value=0.5, virtual=True)
    return fusion


def build_multilayer_graph(layers, family, start_sec, *, weighted):
    cached = {name: layers[channel] for name, channel in CACHE_CHANNELS.items()}
    point_count = len(cached["BVP"][0])
    if point_count < 2 or any(len(nodes) != point_count for nodes, _ in cached.values()):
        raise ValueError("Weighted visibility graphs require three synchronized signal layers.")

    graph = nx.Graph(
        name=f"Three-layer {'W' if weighted else ''}{family.upper()}",
        family=f"w{family}" if weighted else family, topology_family=family,
        layer_count=3, graph_rate_hz=GRAPH_RATE,
    )
    add_signal_nodes(graph, {channel: nodes for channel, (nodes, _) in layers.items()}, start_sec)
    if not weighted:
        for name, (_, edges) in cached.items():
            offset = _node_id(name, 0, point_count)
            graph.add_edges_from((offset + int(left), offset + int(right), {"weight": 1.0})
                                 for left, right in edges)
        return graph
    scaled = {name: _minmax(nodes) for name, (nodes, _) in cached.items()}
    for name, (_, edges) in cached.items():
        for left, right in edges:
            earlier, later = sorted((int(left), int(right)))
            lag = later - earlier
            distance, weight = _euclidean_weight(
                earlier, later, scaled[name][earlier], scaled[name][later], point_count,
            )
            graph.add_edge(
                _node_id(name, earlier, point_count), _node_id(name, later, point_count),
                kind="temporal" if lag == 1 else "visibility", family=f"w{family}",
                topology_family=family, euclidean_distance=distance, geometric_similarity=weight,
                weight=weight, lag_points=lag, lag_seconds=lag / GRAPH_RATE,
            )

    for left, right in combinations(MODALITIES, 2):
        correlations = _cross_correlation(cached[left][0], cached[right][0])
        for (orientation, earlier, later), margin in _raw_cross_edges(scaled[left], scaled[right]).items():
            source, target = (left, right) if orientation == 0 else (right, left)
            lag = later - earlier
            signed_lag = lag if orientation == 0 else -lag
            correlation = float(correlations[point_count - 1 + signed_lag])
            graph.add_edge(
                _node_id(source, earlier, point_count), _node_id(target, later, point_count),
                kind="cross", family="weighted_cross_hv", modality_pair=f"{left}-{right}",
                source_modality=source, target_modality=target,
                margin=None if math.isinf(margin) else margin, adjacent_cross=lag == 1,
                cross_correlation=correlation, weight=abs(correlation),
                lag_points=lag, lag_seconds=lag / GRAPH_RATE,
            )

    midpoint = point_count // 2
    fusion = add_fusion_node(graph, point_count, start_sec)
    for name in MODALITIES:
        graph.add_edge(
            fusion, _node_id(name, midpoint, point_count), kind="fusion", family="structural",
            weight=1.0, euclidean_distance=0.0, geometric_similarity=1.0, lag_points=0, lag_seconds=0.0,
        )
    return graph


