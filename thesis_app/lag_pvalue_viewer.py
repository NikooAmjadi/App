"""Explore p-value distributions for the strongest lag candidates."""

import queue
import threading
import tkinter as tk
from tkinter import ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from . import lag
from .lag_pvalues import TOP_COUNT, scan_dataset
from .preparation import DATASETS, PROJECT_ROOT

ADJUSTED = "Within-window adjusted p"
RAW = "Raw p"


class LagPValueViewer(ttk.Frame):
    def __init__(self, parent, back):
        super().__init__(parent)
        self.results = {}
        self.events = queue.Queue()
        self.stop = threading.Event()
        self.running = False
        self.threshold = .05
        header = ttk.Frame(self)
        header.pack(fill="x", pady=(0, 8))
        ttk.Label(header, text="Lag p-values", style="Title.TLabel").pack(side="left")
        ttk.Button(header, text="Main menu", command=back).pack(side="right")

        actions = ttk.Frame(self)
        actions.pack(fill="x", pady=(0, 6))
        self.dataset = self.choice(actions, ("All datasets", *(dataset.name for dataset in DATASETS)), 14)
        self.start_button = ttk.Button(actions, text="Scan lag candidates", command=self.start)
        self.start_button.pack(side="left", padx=(0, 6))
        self.stop_button = ttk.Button(actions, text="Stop", command=self.stop_scan, state="disabled")
        self.stop_button.pack(side="left")

        filters = ttk.Frame(self)
        filters.pack(fill="x")
        self.metric = self.choice(filters, (ADJUSTED, RAW), 23)
        self.pair = self.choice(filters, ("All pairs", *(" → ".join(pair) for pair in lag.SIGNAL_PAIRS)), 12)
        self.rank = self.choice(filters, ("All ranks", *(f"Rank {i}" for i in range(1, TOP_COUNT + 1))), 9)
        for box in (self.metric, self.pair, self.rank):
            box.bind("<<ComboboxSelected>>", self.draw)
        ttk.Label(filters, text="Threshold").pack(side="left")
        self.threshold_entry = ttk.Entry(filters, width=8)
        self.threshold_entry.insert(0, "0.05")
        self.threshold_entry.pack(side="left", padx=5)
        self.threshold_entry.bind("<Return>", self.update_threshold)
        ttk.Button(filters, text="Apply", command=self.update_threshold).pack(side="left")
        self.status = tk.StringVar(value="Select a dataset and start the scan.")
        ttk.Label(self, textvariable=self.status, wraplength=620).pack(anchor="w", pady=6)

        figure = Figure(figsize=(6, 2.8), dpi=100, layout="constrained")
        self.axes = figure.add_subplot()
        self.canvas = FigureCanvasTkAgg(figure, master=self)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        ttk.Label(self, text="Exploratory comparison. Adjusted p accounts for lags and pairs within each window. "
                            "Overlapping windows can share observations.", wraplength=620).pack(anchor="w", pady=(4, 0))
        self.draw()

    @staticmethod
    def choice(parent, values, width):
        box = ttk.Combobox(parent, values=values, width=width, state="readonly")
        box.current(0)
        box.pack(side="left", padx=(0, 6))
        return box

    def start(self):
        if self.running:
            return
        selected = self.dataset.get()
        datasets = tuple(dataset for dataset in DATASETS if selected in ("All datasets", dataset.name))
        self.results.clear()
        self.stop.clear()
        self.running = True
        self.start_button.state(["disabled"])
        self.stop_button.state(["!disabled"])
        self.dataset.state(["disabled"])
        self.status.set("Reading the prepared HDF5…")
        self.draw()
        threading.Thread(target=self.worker, args=(datasets,), daemon=True).start()
        self.after(100, self.poll)

    def stop_scan(self):
        self.stop.set()
        self.stop_button.state(["disabled"])
        self.status.set("Stopping…")

    def worker(self, datasets):
        errors = []
        for dataset in datasets:
            if self.stop.is_set():
                break
            try:
                result = scan_dataset(dataset, PROJECT_ROOT, self.stop,
                                      lambda message: self.events.put(("progress", message)))
                self.events.put(("result", (dataset.name, result)))
            except Exception as error:
                errors.append(f"{dataset.name}: {error}")
        self.events.put(("done", errors))

    def poll(self):
        while True:
            try:
                event, payload = self.events.get_nowait()
            except queue.Empty:
                self.after(100, self.poll)
                return
            if event == "progress" and not self.stop.is_set():
                self.status.set(payload)
            elif event == "result":
                name, result = payload
                self.results[name] = result
                self.draw()
            elif event == "done":
                self.running = False
                self.start_button.state(["!disabled"])
                self.stop_button.state(["disabled"])
                self.dataset.state(["!disabled"])
                windows = sum(result.windows for result in self.results.values())
                skipped = sum(result.skipped_windows for result in self.results.values())
                skipped_trials = sum(result.skipped_trials for result in self.results.values())
                prefix = "Stopped · partial results" if self.stop.is_set() else "Scan complete"
                self.status.set(f"{prefix} · {windows:,} usable windows · {skipped:,} unusable windows"
                                f" · {skipped_trials:,} trials skipped"
                                + ("\n" + "\n".join(payload) if payload else ""))
                return

    def update_threshold(self, _event=None):
        try:
            value = float(self.threshold_entry.get())
            if not 0 <= value <= 1:
                raise ValueError
        except ValueError:
            self.status.set("Enter a threshold from 0 to 1.")
            return
        self.threshold = value
        self.draw()

    def draw(self, _event=None):
        axes = self.axes
        axes.clear()
        axes.set_xscale("symlog", linthresh=1e-4)
        axes.set(xlim=(0, 1), ylim=(0, 100), xlabel=self.metric.get(),
                 ylabel="Candidates at or below p (%)")
        axes.grid(alpha=.2)
        pair = None if self.pair.current() == 0 else lag.SIGNAL_PAIRS[self.pair.current() - 1]
        rank = self.rank.current()
        raw = self.metric.get() == RAW
        plotted = False
        for index, dataset in enumerate(DATASETS):
            result = self.results.get(dataset.name)
            if result is None:
                continue
            values = np.sort([item.raw_p if raw else item.adjusted_p for item in result.candidates
                              if (pair is None or item.pair == pair) and (rank == 0 or item.rank == rank)])
            if values.size:
                passing = int(np.searchsorted(values, self.threshold, side="right"))
                axes.step(np.r_[0, values, 1], np.r_[0, np.arange(1, len(values) + 1) * 100 / len(values), 100],
                          where="post", color=f"C{index}", label=f"{dataset.name} · {passing:,}/{len(values):,}")
                plotted = True
        if plotted:
            axes.axvline(self.threshold, color="#55555e", linestyle="--", label=f"Threshold {self.threshold:g}")
            axes.legend(loc="best", fontsize="small")
        self.canvas.draw_idle()
