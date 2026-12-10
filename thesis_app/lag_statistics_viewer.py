"""Display filterable statistics from prepared lag results."""

import tkinter as tk
from collections import Counter
from tkinter import ttk

from .lag import SIGNAL_PAIRS
from .lag_export import lag_data_path
from .lag_statistics import STATUS_LABELS, lead_direction, load_lag_data, overall_order, summarize
from .preparation import DATASETS, PROJECT_ROOT

ALL_DATASETS = "All datasets"
ALL_TRIALS = "All trial types"
NEUTRAL_FILTERS = {"All classifications": None, "Neutral trials": True, "Non-neutral trials": False}
DATASET_KEYS = {ALL_DATASETS: None, **{dataset.name: dataset.key for dataset in DATASETS}}


def pair_name(pair):
    return " → ".join(pair)


def count_and_share(count, total):
    return f"{count:,} ({count / total:.1%})" if total else "0 (—)"


class LagStatisticsViewer(ttk.Frame):
    def __init__(self, parent, back):
        super().__init__(parent)
        self.root = PROJECT_ROOT
        self.observations = []

        header = ttk.Frame(self)
        header.pack(fill="x", pady=(0, 10))
        ttk.Label(header, text="Lag statistics", style="Title.TLabel").pack(side="left")
        ttk.Button(header, text="Main menu", command=back).pack(side="right")

        self.message = tk.StringVar()
        self.notice = ttk.Label(self, textvariable=self.message, wraplength=620)

        self.statistics = ttk.Frame(self)
        filters = ttk.Frame(self.statistics)
        filters.pack(fill="x")
        self.dataset_box = self.add_filter(filters, 0, "Dataset", DATASET_KEYS, self.select_dataset)
        self.trial_box = self.add_filter(filters, 1, "Trial type", [ALL_TRIALS], self.draw)
        self.neutral_box = self.add_filter(filters, 2, "Neutral classification", NEUTRAL_FILTERS, self.draw)
        self.coverage = tk.StringVar()
        ttk.Label(self.statistics, textvariable=self.coverage).pack(anchor="w", pady=(10, 4))

        self.statuses = self.make_table(self.statistics, ("Status", "All pairs", *map(pair_name, SIGNAL_PAIRS)), 4)
        self.sequence = tk.StringVar()
        ttk.Label(self.statistics, textvariable=self.sequence).pack(anchor="w", pady=(10, 4))
        self.averages = self.make_table(self.statistics, ("Signal pair", "Valid windows", "Mean lag (s)", "Lead → follow"), 3)
        ttk.Label(self.statistics, text="Means use valid lags only. Positive lag means the second signal follows the first.",
                  wraplength=620).pack(anchor="w", pady=(6, 0))

    def add_filter(self, parent, column, label, values, callback):
        ttk.Label(parent, text=label).grid(row=0, column=column, sticky="w")
        box = ttk.Combobox(parent, values=list(values), state="readonly", width=19)
        box.current(0)
        box.grid(row=1, column=column, sticky="ew", padx=(0, 8), pady=(2, 0))
        parent.columnconfigure(column, weight=1)
        box.bind("<<ComboboxSelected>>", callback)
        return box

    def make_table(self, parent, headings, height):
        columns = tuple(range(len(headings)))
        table = ttk.Treeview(parent, columns=columns, show="headings", height=height, selectmode="none")
        for column, heading in zip(columns, headings):
            table.heading(column, text=heading)
            table.column(column, width=128, anchor="w" if column == 0 else "center")
        table.pack(fill="x")
        return table

    def refresh(self):
        self.statistics.pack_forget()
        self.observations = []
        try:
            self.observations = load_lag_data(lag_data_path(self.root))
        except FileNotFoundError:
            self.message.set("Use Prepare lag data in the main menu to create the results.")
        except (OSError, ValueError) as error:
            self.message.set(f"Could not read the prepared lag data. {error}")
        else:
            self.notice.pack_forget()
            self.statistics.pack(fill="both", expand=True)
            self.select_dataset()
            return
        self.notice.pack(anchor="w")

    def dataset_rows(self):
        key = DATASET_KEYS[self.dataset_box.get()]
        return self.observations if key is None else [row for row in self.observations if row.dataset == key]

    def select_dataset(self, _event=None):
        types = [ALL_TRIALS, *sorted({row.trial_type for row in self.dataset_rows()})]
        self.trial_box.configure(values=types)
        if self.trial_box.get() not in types:
            self.trial_box.current(0)
        self.draw()

    def draw(self, _event=None):
        trial_type = self.trial_box.get()
        neutral = NEUTRAL_FILTERS[self.neutral_box.get()]
        rows = [row for row in self.dataset_rows()
                if (trial_type == ALL_TRIALS or row.trial_type == trial_type)
                and (neutral is None or row.neutral == neutral)]
        results = summarize(rows)
        counts = Counter()
        for result in results.values():
            counts.update(result.counts)
        windows = len({row.window_key for row in rows})
        self.coverage.set(f"{windows:,} distinct windows · {len(rows):,} window–pair results")
        self.statuses.delete(*self.statuses.get_children())
        displayed = 0
        for index, (status, label) in enumerate(STATUS_LABELS.items()):
            if index < 4 or counts[status]:
                shares = [count_and_share(result.counts[status], result.total) for result in results.values()]
                self.statuses.insert("", "end", values=(label, count_and_share(counts[status], len(rows)), *shares))
                displayed += 1
        self.statuses.configure(height=displayed)

        self.sequence.set(f"Signal order from mean lags · {overall_order(results)}")
        self.averages.delete(*self.averages.get_children())
        for pair, result in results.items():
            seconds = result.average_seconds
            direction = lead_direction(pair, seconds)
            ordering = pair_name(direction) if direction else ("—" if seconds is None else "Tie")
            self.averages.insert("", "end", values=(pair_name(pair), f"{result.counts['valid']:,}",
                                                   "—" if seconds is None else f"{seconds:+.3f}", ordering))
