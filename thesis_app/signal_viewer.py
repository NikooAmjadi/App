"""Desktop signal chart, trial metadata, and window navigation."""

import tkinter as tk
from tkinter import ttk

import h5py
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from . import signals
from .preparation import DATASETS, PROJECT_ROOT


class SignalViewer(ttk.Frame):
    def __init__(self, parent, back) -> None:
        super().__init__(parent)
        self.signal = None
        self.windows = None
        self.trials = {}
        self.channels = []

        header = ttk.Frame(self)
        header.pack(fill="x", pady=(0, 8))
        ttk.Label(header, text="Signal viewer", style="Title.TLabel").pack(side="left")
        ttk.Button(header, text="Main menu", command=back).pack(side="right")

        selectors = ttk.Frame(self)
        selectors.pack(fill="x")
        self.dataset = self.selector(selectors, "Dataset", 0, 13, self.select_dataset)
        self.person = self.selector(selectors, "Participant", 1, 10, self.select_person)
        self.trial = self.selector(selectors, "Trial / video", 2, 19, self.select_trial)
        self.phase = self.selector(selectors, "Phase", 3, 15, self.select_phase)
        self.channel = self.selector(selectors, "Channel", 4, 14, self.select_channel)
        self.dataset.configure(values=[dataset.name for dataset in DATASETS])

        controls = ttk.Frame(self)
        controls.pack(fill="x", pady=(8, 0))
        self.length = tk.StringVar(value="30")
        self.overlap = tk.StringVar(value="15")
        for label, variable in (("Window (s)", self.length), ("Overlap (s)", self.overlap)):
            ttk.Label(controls, text=label).pack(side="left")
            ttk.Entry(controls, width=6, textvariable=variable).pack(side="left", padx=(4, 8))
        ttk.Button(controls, text="Create windows", command=self.segment).pack(side="left")
        ttk.Button(controls, text="Full signal", command=self.full_signal).pack(side="left", padx=6)
        self.window_index = ttk.Spinbox(controls, from_=1, to=1, width=7, state="disabled",
                                        command=self.show_window)
        self.window_index.pack(side="left", padx=(4, 0))
        self.window_index.bind("<Return>", self.show_window)
        self.window_count = ttk.Label(controls)
        self.window_count.pack(side="left", padx=4)
        self.message = tk.StringVar()
        ttk.Label(self, textvariable=self.message).pack(anchor="w", pady=(3, 0))

        details = ttk.Notebook(self)
        details.pack(side="bottom", fill="x", pady=(4, 0))
        self.stats = self.detail_text(details, "Statistics")
        self.labels = self.detail_text(details, "Labels & ratings")

        plot = ttk.Frame(self)
        plot.pack(fill="both", expand=True)
        figure = Figure(figsize=(6, 2), dpi=100, layout="tight")
        self.axes = figure.add_subplot()
        self.canvas = FigureCanvasTkAgg(figure, master=plot)
        self.toolbar = NavigationToolbar2Tk(self.canvas, plot, pack_toolbar=False)
        self.toolbar.pack(side="bottom", fill="x")
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.plot()

    @staticmethod
    def selector(parent, label, column, width, callback):
        ttk.Label(parent, text=label).grid(row=0, column=column, sticky="w")
        box = ttk.Combobox(parent, state="readonly", width=width)
        box.grid(row=1, column=column, sticky="ew", padx=(0, 5))
        parent.columnconfigure(column, weight=1)
        box.bind("<<ComboboxSelected>>", callback)
        return box

    @staticmethod
    def detail_text(notebook, label):
        panel = ttk.Frame(notebook)
        notebook.add(panel, text=label)
        scrollbar = ttk.Scrollbar(panel)
        scrollbar.pack(side="right", fill="y")
        widget = tk.Text(panel, height=4, wrap="word", state="disabled", padx=6,
                         font=("Segoe UI", 9), yscrollcommand=scrollbar.set)
        widget.pack(fill="x", expand=True)
        scrollbar.configure(command=widget.yview)
        return widget

    @staticmethod
    def write(widget, text):
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", text)
        widget.configure(state="disabled")

    @staticmethod
    def options(box, values, preferred=None):
        values = list(values)
        box.configure(values=values)
        box.set(preferred if preferred in values else values[0] if values else "")

    def open_dataset(self):
        return h5py.File(DATASETS[self.dataset.current()].output_path(PROJECT_ROOT), "r")

    @property
    def key(self):
        return DATASETS[self.dataset.current()].key

    def refresh(self):
        if self.dataset.current() < 0:
            self.dataset.current(0)
            self.select_dataset()
        elif self.signal is None:
            self.select_dataset()

    def update_selection(self, loader, following, *stale):
        self.message.set("")
        for box in stale:
            self.options(box, [])
        try:
            with self.open_dataset() as hdf:
                loader(hdf)
        except FileNotFoundError:
            self.clear("Prepare this dataset from the main menu first.")
        except (OSError, KeyError, ValueError, IndexError) as error:
            self.clear(f"Could not read the selected dataset. {error}")
        else:
            following()

    def select_dataset(self, _event=None):
        def load(hdf):
            people = sorted(hdf["participants"], key=lambda person: int(person.lstrip("s")))
            self.options(self.person, people)
        self.update_selection(load, self.select_person, self.person, self.trial, self.phase, self.channel)

    def select_person(self, _event=None):
        if not self.person.get():
            self.clear("No participants available.")
            return

        def load(hdf):
            self.trials = signals.trials(hdf, self.key, self.person.get())
            default = next((name for name in self.trials if name != "Baseline"), None)
            self.options(self.trial, self.trials, default)
        self.update_selection(load, self.select_trial, self.trial, self.phase, self.channel)

    def select_trial(self, _event=None):
        if not self.trial.get():
            self.clear("No trials available.")
            return

        def load(hdf):
            trial = self.trials[self.trial.get()]
            self.options(self.phase, signals.phases(hdf, self.key, trial))
            self.write(self.labels, signals.trial_labels(hdf, self.key, self.person.get(), trial))
        self.update_selection(load, self.select_phase, self.phase, self.channel)

    def select_phase(self, _event=None):
        if not self.phase.get():
            self.clear("No recorded signals for this trial.", keep_labels=True)
            return
        preferred = self.channel.get() or "BVP"

        def load(hdf):
            self.channels = signals.channels(hdf, self.key, self.person.get(),
                                             self.trials[self.trial.get()], self.phase.get())
            self.options(self.channel, [channel.name for channel in self.channels], preferred)
        self.update_selection(load, self.select_channel, self.channel)

    def select_channel(self, _event=None):
        if self.channel.current() < 0:
            self.clear("No channels available.", keep_labels=True)
            return

        def load(hdf):
            self.signal = signals.read_signal(hdf, self.key, self.trials[self.trial.get()],
                                              self.channels[self.channel.current()])
        self.update_selection(load, self.full_signal)

    def clear(self, message, *, keep_labels=False):
        self.signal = None
        self.full_signal()
        if not keep_labels:
            self.write(self.labels, "")
        self.message.set(message)

    def full_signal(self):
        self.windows = None
        self.window_index.set("")
        self.window_index.configure(state="disabled")
        self.window_count.configure(text="")
        self.message.set("")
        self.plot()

    def segment(self):
        if self.signal is None or not self.signal.time.size:
            self.message.set("Select a signal with samples first.")
            return
        try:
            length, overlap = float(self.length.get()), float(self.overlap.get())
        except ValueError:
            self.message.set("Enter numeric window and overlap values in seconds.")
            return
        try:
            windows = signals.Windows.create(self.signal.duration, length, overlap)
        except ValueError as error:
            self.message.set(str(error))
            return
        self.windows = windows
        self.window_index.configure(to=windows.count, state="normal")
        self.window_index.set("1")
        self.window_count.configure(text=f"of {windows.count:,}")
        self.show_window()

    def show_window(self, _event=None):
        if self.windows is None:
            return
        try:
            number = int(self.window_index.get())
            if not 1 <= number <= self.windows.count:
                raise ValueError
        except ValueError:
            self.message.set(f"Enter a window number from 1 to {self.windows.count:,}.")
            return
        start, stop = self.windows.bounds(number - 1)
        self.message.set(f"Window {number:,}  ·  {start:.6g} to {stop:.6g} s")
        self.plot((start, stop))

    def plot(self, bounds=None):
        axes = self.axes
        axes.clear()
        axes.set_xlabel("Elapsed time within phase (s)")
        axes.grid(alpha=0.22)
        stats = ""
        if self.signal is not None:
            signal = self.signal
            time, values = signal.time, signal.values
            context = "Full signal"
            if bounds is not None:
                # Round binary floating point noise at the window edges only.
                edges = np.asarray(bounds)
                first, last = time.searchsorted(edges - np.spacing(edges) * 4)
                time, values = time[first:last], values[first:last]
                axes.set_xlim(*bounds)
                context = "Current window"
            axes.set_ylabel(f"{self.channel.get()} ({signal.units})")
            axes.plot(time, np.where(np.isfinite(values), values, np.nan),
                      color="#176c86", linewidth=0.9, marker="." if len(time) < 100 else None)
            finite = values[np.isfinite(values)]
            duration = signal.duration if bounds is None else bounds[1] - bounds[0]
            rate = f"{signal.rate:.4g} Hz" if np.isfinite(signal.rate) else "unavailable"
            rate_kind = "Nominal rate" if signal.regular else "Estimated rate (irregular)"
            stats = (f"{context}  ·  {duration:.4g} s  ·  Samples {len(values):,}  ·  "
                     f"Missing or non-finite {len(values) - len(finite):,}  ·  {rate_kind} {rate}\n")
            if finite.size:
                stats += (f"Mean {np.mean(finite, dtype=np.float64):.5g}  |  "
                          f"Population SD {np.std(finite, dtype=np.float64):.5g}  |  "
                          f"Median {np.median(finite):.5g}  |  "
                          f"Min {finite.min():.5g}  |  Max {finite.max():.5g}")
            else:
                axes.text(0.5, 0.5, "No finite samples in this view",
                          transform=axes.transAxes, ha="center")
        self.write(self.stats, stats)
        self.toolbar.update()
        self.canvas.draw_idle()
