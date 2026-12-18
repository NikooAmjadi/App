"""Explore saved visibility graphs by participant, trial, and window."""

import math
import tkinter as tk
from collections import Counter
from tkinter import ttk

import h5py
import networkx as nx
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from .features import FeatureSetting, OVERLAP_PERCENT, WINDOW_SECONDS
from .preparation import DATASETS, PROJECT_ROOT
from .vg_cache import GRAPH_RATE, cache_path, check_cache, read_cached_graph
from .weighted_graph import DISPLAY_NAMES, MODALITIES, below_threshold_edges
from .weighted_vg_cache import check_weighted_cache, read_weighted_graph, weighted_cache_path

CHANNELS = {"EDA": "eda", "PPG / BVP": "ppg", "SKT / TEMP": "skt"}
SIGNAL_PAIRS = {
    "All": MODALITIES,
    "PPG - EDA": ("BVP", "EDA"),
    "PPG - SKT": ("BVP", "TEMP"),
    "EDA - SKT": ("EDA", "TEMP"),
}
GRAPH_SETTINGS = tuple(FeatureSetting(seconds, overlap)
                       for seconds in WINDOW_SECONDS for overlap in OVERLAP_PERCENT)
EDGE_STYLES = {
    "temporal": ("#286a9e", 0.65),
    "visibility": ("#20826e", 0.26),
    "cross": ("#7a529e", 0.15),
}
BELOW_COLOR = "#c72936"


class GraphViewer(ttk.Frame):
    def __init__(self, parent, back, *, weighted=False) -> None:
        super().__init__(parent)
        self.weighted = weighted
        self.cache_path = weighted_cache_path if weighted else cache_path
        self.check_cache = check_weighted_cache if weighted else check_cache
        self.colorbar = None
        self.path = None
        self.windows = None
        self.window_rows = {}
        self.graph = None
        self.display_graph = None
        self.below_threshold = set()
        header = ttk.Frame(self)
        header.pack(fill="x", pady=(0, 10))
        title = "Weighted visibility graph" if weighted else "Visibility graph viewer"
        ttk.Label(header, text=title, style="Title.TLabel").pack(side="left")
        ttk.Button(header, text="Main menu", command=back).pack(side="right")

        selectors = ttk.Frame(self)
        selectors.pack(fill="x")
        self.dataset = self.selector(selectors, "Dataset", 0, 0, 14, self.select_dataset)
        self.cache = self.selector(selectors, "Cached settings", 0, 1, 21, self.select_cache)
        self.participant = self.selector(selectors, "Participant", 0, 2, 10, self.select_participant)
        self.trial = self.selector(selectors, "Trial / video", 0, 3, 22, self.select_trial)
        self.window = self.selector(selectors, "Window", 2, 0, 15, self.select_graph)
        if weighted:
            self.family = self.selector(selectors, "Graph type", 2, 1, 15, self.select_graph)
            self.view = self.selector(selectors, "View", 2, 2, 22, self.draw)
            self.pair = self.selector(selectors, "Signal pair", 2, 3, 15, self.refresh_filter)
            self.set_options(self.pair, SIGNAL_PAIRS)
            self.set_options(self.family, ["WHVG", "WNVG"])
            self.set_options(self.view, ["Layers & edges", "Weighted adjacency matrix"])
        else:
            self.channel = self.selector(selectors, "Signal", 2, 1, 15, self.select_graph)
            self.family = self.selector(selectors, "Graph type", 2, 2, 8, self.select_graph)
            self.view = self.selector(selectors, "View", 2, 3, 22, self.draw)
            self.set_options(self.channel, CHANNELS)
            self.set_options(self.family, ["HVG", "NVG"])
            self.set_options(self.view, ["Signal & edges", "Adjacency matrix"])
        self.set_options(self.dataset, [dataset.name for dataset in DATASETS])
        if weighted:
            self.cross_threshold = 0.0
            self.remove_below = tk.BooleanVar(value=False)
            controls = ttk.Frame(self)
            controls.pack(fill="x", pady=(3, 0))
            ttk.Label(controls, text="Cross-layer threshold").pack(side="left", padx=(0, 4))
            self.cross_threshold_input = ttk.Entry(controls, width=6)
            self.cross_threshold_input.insert(0, "0.00")
            self.cross_threshold_input.pack(side="left", padx=(0, 8))
            self.cross_threshold_input.bind("<Return>", self.apply_thresholds)
            ttk.Button(controls, text="Apply", command=self.apply_thresholds).pack(side="left", padx=(0, 8))
            ttk.Checkbutton(controls, text="Remove below threshold", variable=self.remove_below,
                            command=self.refresh_filter).pack(side="left")

        self.status = tk.StringVar()
        ttk.Label(self, textvariable=self.status, wraplength=620).pack(anchor="w", pady=6)
        figure = Figure(figsize=(6, 2), dpi=100, layout="tight")
        self.axes = figure.add_subplot()
        self.canvas = FigureCanvasTkAgg(figure, master=self)
        self.toolbar = NavigationToolbar2Tk(self.canvas, self, pack_toolbar=False)
        self.toolbar.pack(side="bottom", fill="x")
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    @staticmethod
    def selector(parent, label, row, column, width, callback):
        ttk.Label(parent, text=label).grid(row=row, column=column, sticky="w", pady=(3, 0))
        box = ttk.Combobox(parent, state="readonly", width=width)
        box.grid(row=row + 1, column=column, sticky="ew", padx=(0, 6), pady=(0, 4))
        parent.columnconfigure(column, weight=1)
        box.bind("<<ComboboxSelected>>", callback)
        return box

    @staticmethod
    def set_options(box, options):
        options = list(options)
        current = box.get()
        box.configure(values=options)
        if current not in options:
            box.set(options[0] if options else "")

    def refresh(self):
        self.select_dataset()

    def select_dataset(self, _event=None):
        dataset = DATASETS[self.dataset.current()]
        self.settings = {
            f"{setting.window} s · {setting.percent:g}% overlap": setting
            for setting in GRAPH_SETTINGS if self.cache_path(dataset, PROJECT_ROOT, setting).is_file()
        }
        self.set_options(self.cache, self.settings)
        self.select_cache()

    def select_cache(self, _event=None):
        self.path = None
        self.windows = None
        if not self.cache.get():
            task = "Create Weighted VG caches" if self.weighted else "Create VG caches"
            self.clear(f"No cache for this dataset. Use {task} from the main menu.")
            return
        dataset = DATASETS[self.dataset.current()]
        setting = self.settings[self.cache.get()]
        path = self.cache_path(dataset, PROJECT_ROOT, setting)
        try:
            self.check_cache(path, dataset, None, setting)
            with h5py.File(path, "r") as cache:
                self.windows = cache["windows"][:]
        except (OSError, ValueError, KeyError) as error:
            self.clear(f"Cannot open {path.name}. {error}")
            return
        self.path = path
        self.set_options(self.participant, dict.fromkeys(value.decode() for value in self.windows["subject_id"]))
        self.select_participant()

    def select_participant(self, _event=None):
        subject = self.participant.get().encode()
        trials = self.windows[self.windows["subject_id"] == subject]
        dataset = DATASETS[self.dataset.current()].key
        self.trials = {}
        for window in trials:
            trial = window["trial"].decode()
            emotion = window["emotion"].decode().replace("_", " ").title()
            if dataset == "deap":
                label = f"Experiment {int(trial):02d}"
            elif dataset == "case":
                label = f"Video {trial.removeprefix('video_')} · {emotion}"
            else:
                label = emotion
            self.trials[label] = window["trial"]
        self.set_options(self.trial, self.trials)
        self.select_trial()

    def select_trial(self, _event=None):
        selected = ((self.windows["subject_id"] == self.participant.get().encode())
                    & (self.windows["trial"] == self.trials[self.trial.get()]))
        self.window_rows = {}
        for row in np.flatnonzero(selected):
            window = self.windows[row]
            label = f"{window['window_id']} · {window['start_sec']:g}–{window['end_sec']:g} s"
            self.window_rows[label] = int(row)
        self.set_options(self.window, self.window_rows)
        self.select_graph()

    def select_graph(self, _event=None):
        if self.path is None or not self.window.get():
            return
        row = self.window_rows[self.window.get()]
        try:
            family = self.family.get().lower()
            if self.weighted:
                self.graph = read_weighted_graph(self.path, row, family.removeprefix("w"))
            else:
                self.graph = read_cached_graph(self.path, row, CHANNELS[self.channel.get()], family)
        except (OSError, ValueError, KeyError, IndexError) as error:
            self.graph = None
            self.display_graph = None
            self.status.set(f"Cannot read the selected graph. {error}")
            self.draw()
            return
        if self.weighted:
            self.refresh_filter()
        else:
            nodes, edges = self.graph
            self.status.set(f"{self.path.name}  ·  {len(nodes):,} nodes  ·  {len(edges):,} undirected edges")
            self.draw()

    def apply_thresholds(self, _event=None):
        try:
            cross = float(self.cross_threshold_input.get())
            if not math.isfinite(cross) or cross < 0:
                raise ValueError
        except ValueError:
            self.status.set("Use a finite nonnegative cross-layer threshold.")
            return
        self.cross_threshold = cross
        self.refresh_filter()

    def refresh_filter(self, _event=None):
        if self.graph is None:
            return
        modalities = SIGNAL_PAIRS[self.pair.get()]
        selected = self.graph.subgraph(
            node for node, attributes in self.graph.nodes(data=True)
            if attributes["modality"] in modalities
        )
        below = below_threshold_edges(selected, 0.0, self.cross_threshold)
        removed = self.remove_below.get()
        self.below_threshold = set() if removed else below
        self.display_graph = selected
        if removed and below:
            self.display_graph = nx.subgraph_view(
                selected, filter_edge=lambda left, right: (min(left, right), max(left, right)) not in below,
            )
        counts = Counter(edge["kind"] for _, _, edge in self.display_graph.edges(data=True))
        intra = counts["temporal"] + counts["visibility"]
        action = "removed" if removed else "marked red"
        self.status.set(
            f"{self.family.get()}  ·  {len(self.display_graph):,} nodes  ·  "
            f"{self.display_graph.number_of_edges():,} edges  "
            f"({intra:,} within layers, {counts['cross']:,} cross-layer)"
            f"  ·  {len(below):,} {action}"
        )
        self.draw()

    def clear(self, message):
        for box in (self.participant, self.trial, self.window):
            self.set_options(box, [])
        self.graph = None
        self.display_graph = None
        self.status.set(message)
        self.draw()

    def draw(self, _event=None):
        axes = self.axes
        if self.colorbar is not None:
            self.colorbar.remove()
            self.colorbar = None
        axes.clear()
        if self.graph is None:
            axes.set_axis_off()
        elif self.weighted:
            self.draw_weighted()
        else:
            nodes, edges = self.graph
            if self.view.get() == "Adjacency matrix":
                adjacency = np.zeros((len(nodes), len(nodes)), dtype=bool)
                left, right = edges.T
                adjacency[left, right] = adjacency[right, left] = True
                axes.imshow(adjacency, origin="lower", interpolation="nearest", cmap="Blues")
                axes.set(xlabel="Node index", ylabel="Node index")
            else:
                row = self.window_rows[self.window.get()]
                time = self.windows[row]["start_sec"] + np.arange(len(nodes)) / GRAPH_RATE
                positions = np.column_stack((time, nodes))
                axes.add_collection(LineCollection(positions[edges], colors="#337b95", alpha=0.25,
                                                   linewidths=0.65))
                axes.scatter(time, nodes, s=6, color="#154459", zorder=3)
                axes.set(xlabel="Elapsed trial time (s)", ylabel="Normalized signal")
                axes.grid(alpha=0.15)
        self.toolbar.update()
        self.canvas.draw_idle()

    def draw_weighted(self):
        axes = self.axes
        graph = self.display_graph
        modalities = SIGNAL_PAIRS[self.pair.get()]
        nodes = sorted(graph)
        indices = {node: index for index, node in enumerate(nodes)}
        if self.view.get() == "Weighted adjacency matrix":
            order = len(graph)
            adjacency = np.ma.masked_all((order, order), dtype=float)
            for left, right, edge in graph.edges(data=True):
                i, j = indices[left], indices[right]
                adjacency[i, j] = adjacency[j, i] = edge["weight"]
            image = axes.imshow(adjacency, origin="upper", interpolation="nearest",
                                cmap="viridis", vmin=0, vmax=max(1.0, float(adjacency.max())))
            if self.below_threshold:
                marked = np.zeros((order, order), dtype=bool)
                left, right = np.asarray([(indices[left], indices[right])
                                          for left, right in self.below_threshold]).T
                marked[left, right] = marked[right, left] = True
                axes.imshow(np.ma.masked_equal(marked, False), origin="upper", interpolation="nearest",
                            cmap=ListedColormap([BELOW_COLOR]), vmin=0, vmax=1)
            points = order // len(modalities)
            ticks = [index * points + (points - 1) / 2 for index in range(len(modalities))]
            labels = [DISPLAY_NAMES[name] for name in modalities]
            axes.set_xticks(ticks, labels, rotation=20)
            axes.set_yticks(ticks, labels)
            self.colorbar = axes.figure.colorbar(image, ax=axes, label="Edge weight")
            return

        layers = {name: len(modalities) - 1 - index for index, name in enumerate(modalities)}
        positions = np.empty((len(graph), 2))
        for node, attributes in graph.nodes(data=True):
            positions[indices[node]] = (attributes["time_seconds"],
                               layers[attributes["modality"]] + 0.56 * (attributes["scaled_value"] - 0.5))
        segments = {kind: [] for kind in EDGE_STYLES}
        marked_segments = []
        for left, right, edge in graph.edges(data=True):
            segment = positions[[indices[left], indices[right]]]
            if (min(left, right), max(left, right)) in self.below_threshold:
                marked_segments.append(segment)
            else:
                segments[edge["kind"]].append(segment)
        for kind, (color, alpha) in EDGE_STYLES.items():
            axes.add_collection(LineCollection(segments[kind], colors=color, alpha=alpha,
                                               linewidths=0.65))
        legend = [Line2D([], [], color=color, label=kind.title()) for kind, (color, _) in EDGE_STYLES.items()]
        if marked_segments:
            axes.add_collection(LineCollection(marked_segments, colors=BELOW_COLOR, alpha=0.65, linewidths=0.9))
            legend.append(Line2D([], [], color=BELOW_COLOR, label="Below threshold"))
        axes.scatter(*positions.T, s=4, color="#17394c", zorder=3)
        axes.set_yticks(list(layers.values()), [DISPLAY_NAMES[name] for name in layers])
        axes.set(xlabel="Elapsed trial time (s)", ylim=(-0.42, len(layers) - 0.58))
        axes.legend(handles=legend, loc="upper right", ncol=len(legend), fontsize="small")
