"""Display ranked lag candidates for one signal pair and window."""

import math
import tkinter as tk
from tkinter import ttk

import h5py
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from . import lag, signals
from .preparation import DATASETS, PROJECT_ROOT

SIGNAL_COLORS = {"EDA": "#166b85", "IBI": "#bd6244", "SKT": "#007557"}
ACCEPTED_COLOR = "#b42133"
CANDIDATE_COLOR = "#186996"
STATUS = {
    "valid": "Accepted lag",
    "boundary_peak": "Peak at search boundary",
    "ambiguous_peak": "Ambiguous peak",
    "insignificant": "Statistically insignificant peak",
    "constant_signal": "Constant signal after detrending",
    "insufficient_data": "Insufficient samples for correlation",
}


class LagViewer(ttk.Frame):
    def __init__(self, parent, back):
        super().__init__(parent)
        self.trial = None
        self.analysis = None
        self.settings = lag.Settings()
        header = ttk.Frame(self)
        header.pack(fill="x", pady=(0, 8))
        ttk.Label(header, text="Signal lag and CCF", style="Title.TLabel").pack(side="left")
        ttk.Button(header, text="Main menu", command=back).pack(side="right")

        selectors = ttk.Frame(self)
        selectors.pack(fill="x")
        self.boxes = {}
        for column, (key, title, width, callback) in enumerate((
            ("dataset", "Dataset", 12, self.select_dataset),
            ("participant", "Participant", 8, self.select_participant),
            ("trial", "Trial / video", 19, self.select_trial),
            ("window", "Window", 13, self.select_window),
            ("pair", "Signal pair", 13, self.draw),
        )):
            ttk.Label(selectors, text=title).grid(row=0, column=column, sticky="w")
            box = ttk.Combobox(selectors, state="readonly", width=width)
            box.grid(row=1, column=column, sticky="ew", padx=(0, 6), pady=(2, 0))
            selectors.columnconfigure(column, weight=1)
            box.bind("<<ComboboxSelected>>", callback)
            self.boxes[key] = box
        self.options("dataset", [dataset.name for dataset in DATASETS])
        self.pairs = {" → ".join(pair): pair for pair in lag.SIGNAL_PAIRS}
        self.options("pair", self.pairs)

        self.status = tk.StringVar()
        ttk.Label(self, textvariable=self.status, wraplength=620).pack(anchor="w", pady=6)
        figure = Figure(figsize=(8, 4), dpi=100, layout="constrained")
        self.signal_axes, self.ccf_axes = figure.subplots(2, 1)
        self.canvas = FigureCanvasTkAgg(figure, master=self)
        self.toolbar = NavigationToolbar2Tk(self.canvas, self, pack_toolbar=False)
        self.toolbar.pack(side="bottom", fill="x")
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    def value(self, key):
        return self.boxes[key].get()

    def options(self, key, values, preferred=None):
        box = self.boxes[key]
        values = list(values)
        current = box.get()
        box.configure(values=values)
        if current not in values:
            box.set(preferred if preferred in values else values[0] if values else "")

    @property
    def dataset(self):
        return DATASETS[self.boxes["dataset"].current()]

    def open_dataset(self):
        return h5py.File(self.dataset.output_path(PROJECT_ROOT), "r")

    def refresh(self):
        self.select_dataset()

    def select_dataset(self, _event=None):
        try:
            with self.open_dataset() as hdf:
                participants = sorted(hdf["participants"], key=lambda name: int(name.lstrip("s")))
        except FileNotFoundError:
            self.clear("Prepare this dataset from the main menu first.", "participant", "trial", "window")
            return
        except (OSError, KeyError, ValueError) as error:
            self.clear(str(error), "participant", "trial", "window")
            return
        self.options("participant", participants)
        self.select_participant()

    def select_participant(self, _event=None):
        try:
            with self.open_dataset() as hdf:
                self.trials = signals.trials(hdf, self.dataset.key, self.value("participant"))
        except (OSError, KeyError, ValueError) as error:
            self.clear(str(error), "trial", "window")
            return
        if not self.trials:
            self.clear("No trials available for this participant.", "trial", "window")
            return
        preferred = next((name for name in self.trials if name != "Baseline"), None)
        self.options("trial", self.trials, preferred)
        self.select_trial()

    def select_trial(self, _event=None):
        try:
            with self.open_dataset() as hdf:
                self.trial = lag.load_trial(self.dataset.key, hdf, self.value("participant"),
                                            self.trials[self.value("trial")])
            starts = lag.window_starts(self.trial)
        except (OSError, KeyError, ValueError, RuntimeError) as error:
            self.clear(str(error), "window")
            return
        if not starts:
            self.clear("This trial has no complete 60-second stimulus window.", "window")
            return
        self.windows = {f"{start:g}–{start + lag.WINDOW_SEC:g} s": start for start in starts}
        self.options("window", self.windows)
        self.select_window()

    def select_window(self, _event=None):
        if self.trial is None or not self.value("window"):
            return
        try:
            start = self.windows[self.value("window")]
            self.analysis = lag.analyse_window(self.trial, start, self.settings)
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
            self.clear(str(error))
            return
        self.draw()

    def clear(self, message, *keys):
        for key in keys:
            self.options(key, [])
        self.analysis = None
        self.status.set(message)
        self.draw()

    def draw(self, _event=None):
        for axes in (self.signal_axes, self.ccf_axes):
            axes.clear()
            if self.analysis is None:
                axes.set_axis_off()
            else:
                axes.set_axis_on()
        if self.analysis is not None:
            values, pairs = self.analysis
            pair = self.pairs[self.value("pair")]
            start = self.windows[self.value("window")]
            for name in pair:
                data = values[name]
                time = start + np.arange(len(data)) / self.settings.sampling_rate_hz
                finite = data[np.isfinite(data)]
                if finite.size:
                    center = finite.mean()
                    centered = data - center
                    scale = np.max(np.abs(finite - center))
                    data = centered / scale if scale else centered
                self.signal_axes.plot(time, data, color=SIGNAL_COLORS[name], label=name, linewidth=1)
            self.signal_axes.set(xlabel="Stimulus time (s)", ylabel="Normalized signal", ylim=(-1, 1))
            self.signal_axes.legend(loc="upper right", ncols=2, fontsize="small")
            self.signal_axes.grid(alpha=0.15)

            result = pairs[pair]
            self.draw_candidates(result)
            self.show_status(pair, result)
        self.toolbar.update()
        self.canvas.draw_idle()

    def draw_candidates(self, result):
        axes = self.ccf_axes
        peak = result.peak
        max_lag = self.settings.max_lag_sec
        axes.set(xlim=(-max_lag, max_lag), ylim=(-1.05, 1.05), xlabel="Lag (s)", ylabel="W-CCF (r)")
        axes.plot(peak.lags_sec, peak.correlations, color="#4d4983", linewidth=1.1)
        axes.axhline(0, color="0.75", linewidth=0.8)
        axes.axvline(0, color="0.75", linewidth=0.8)
        candidates = lag.rank_lag_candidates(peak, self.settings)
        accepted = peak.candidate_lag_sec if result.status == "valid" else None
        for rank, (seconds, correlation) in enumerate(candidates, 1):
            valid = seconds == accepted
            label = f"{rank} · {seconds:+g} s · r = {correlation:.3f}"
            if valid:
                label += " · Accepted"
            axes.scatter([seconds], [correlation], color=ACCEPTED_COLOR if valid else CANDIDATE_COLOR,
                         label=label, s=35, zorder=4, clip_on=False)
        # A strong negative correlation can pass the lag test outside the signed top three.
        if accepted is not None and all(seconds != accepted for seconds, _ in candidates):
            axes.scatter([accepted], [peak.peak_corr], color=ACCEPTED_COLOR, marker="D", s=35, zorder=4,
                         label=f"Accepted · {accepted:+g} s · r = {peak.peak_corr:.3f}")
        if candidates or accepted is not None:
            axes.legend(loc="upper center", bbox_to_anchor=(0.5, -0.26), ncols=2, fontsize="small")

    def show_status(self, pair, result):
        peak = result.peak
        caption = f"Positive lag means {pair[1]} follows {pair[0]}. "
        if math.isfinite(peak.candidate_lag_sec):
            caption += (f"Strongest |r|: {peak.candidate_lag_sec:+g} s, r = {peak.peak_corr:.3f}. "
                        f"{STATUS[result.status]}. Adjusted p = {result.adjusted_p:.3g}.")
            if peak.ci:
                low, high = map(float, peak.ci.strip("[]").split(","))
                caption += f" 99% CI [{low:.3f}, {high:.3f}]."
        else:
            caption += STATUS[result.status] + "."
        self.status.set(caption)
