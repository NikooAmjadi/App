"""Tkinter browser for saved app model results."""

import csv
import tkinter as tk
from statistics import median, stdev
from tkinter import ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.ticker import AutoMinorLocator

from .preparation import PROJECT_ROOT
from .run_statistics import LOWER_IS_BETTER, METRICS, comparison_groups, number, read_results

ALL = "All"


def display(value):
    return "—" if value is None or value == "" else f"{value:.4g}" if isinstance(value, float) else str(value)


class RunStatisticsViewer(ttk.Frame):
    def __init__(self, parent, back):
        super().__init__(parent)
        header = ttk.Frame(self)
        header.pack(fill="x", pady=(0, 8))
        ttk.Label(header, text="Run statistics", style="Title.TLabel").pack(side="left")
        ttk.Button(header, text="Main menu", command=back).pack(side="right")
        ttk.Button(header, text="Refresh", command=self.refresh).pack(side="right", padx=8)
        filters = ttk.Frame(self)
        filters.pack(fill="x")
        self.filters = {}
        self.fields = (
            ("Dataset", lambda result: result.dataset),
            ("Window / overlap", lambda result: result.window), ("Input mode", lambda result: result.row["input_mode"]),
            ("Target", lambda result: result.row["target"]), ("Task", lambda result: result.row["task_kind"]),
            ("Model", lambda result: result.row["model"]), ("Representation", lambda result: result.row["representation"]),
            ("Graph", lambda result: result.graph), ("Run status", lambda result: result.status.title()),
        )
        for index, (name, _) in enumerate(self.fields):
            self.filters[name] = self.choice(filters, name, index, (ALL,))
        self.metric = self.choice(filters, "Compare by", len(self.fields), tuple(METRICS.values()))
        self.mode = self.choice(filters, "Show", len(self.fields) + 1, ("All candidates", "Best per group"))
        self.notice = tk.StringVar()
        ttk.Label(self, textvariable=self.notice, wraplength=660).pack(anchor="w", pady=6)

        pages = ttk.Notebook(self)
        pages.pack(fill="both", expand=True)
        results = ttk.Frame(pages)
        pages.add(results, text="Comparison")
        headings = ("Overall Rank", "Rank", "Model", "Representation", "Score", "Gap to best in group", "Gap to best", "Dataset", "Target",
                    "Graph", "Task", "Window / overlap", "Input mode", "Folds", "Preset", "Run")
        self.table = ttk.Treeview(results, columns=headings, show="headings", selectmode="browse", height=7)
        self.headings = headings
        self.sort_column = "Overall Rank"
        self.sort_descending = False
        self.sort_values = {}
        for name, width in zip(headings, (90, 50, 65, 103, 70, 145, 85, 85, 67, 73, 78, 118, 91, 66, 122, 200)):
            self.table.heading(name, text=name, command=lambda column=name: self.sort_table(column))
            self.table.column(name, width=width, stretch=False, anchor="center")
        ybar = ttk.Scrollbar(results, command=self.table.yview)
        xbar = ttk.Scrollbar(results, command=self.table.xview, orient="horizontal")
        self.table.configure(yscrollcommand=ybar.set, xscrollcommand=xbar.set)
        self.table.grid(row=0, column=0, sticky="nsew")
        ybar.grid(row=0, column=1, sticky="ns")
        xbar.grid(row=1, column=0, sticky="ew")
        results.columnconfigure(0, weight=1)
        results.rowconfigure(0, weight=1)
        self.table.tag_configure("best", background="#e4f2e9")
        self.table.bind("<<TreeviewSelect>>", self.show_selection)

        details = ttk.Frame(pages)
        pages.add(details, text="Selected run")
        self.details = tk.Text(details, wrap="word", state="disabled", padx=10, pady=8)
        self.details.pack(side="left", fill="both", expand=True)
        scrollbar = ttk.Scrollbar(details, command=self.details.yview)
        scrollbar.pack(side="right", fill="y")
        self.details.configure(yscrollcommand=scrollbar.set)
        chart = ttk.Frame(pages)
        pages.add(chart, text="Comparison chart")
        self.figure = Figure(figsize=(6, 3), dpi=100, layout="constrained")
        self.canvas = FigureCanvasTkAgg(self.figure, master=chart)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.rows, self.groups = {}, {}

    def choice(self, parent, name, index, values):
        row, column = divmod(index, 6)
        ttk.Label(parent, text=name).grid(row=row * 2, column=column, sticky="w")
        box = ttk.Combobox(parent, values=values, state="readonly", width=10)
        box.current(0)
        box.grid(row=row * 2 + 1, column=column, sticky="ew", padx=(0, 6), pady=(2, 4))
        parent.columnconfigure(column, weight=1)
        box.bind("<<ComboboxSelected>>", self.render)
        return box

    def refresh(self):
        self.results, self.issues = read_results({
            "App": PROJECT_ROOT / "model_results",
        })
        for name, getter in self.fields:
            box = self.filters[name]
            choices = (ALL, *sorted({getter(result) for result in self.results}))
            box.configure(values=choices)
            if box.get() not in choices:
                box.current(0)
        self.render()

    def render(self, _event=None):
        metric = next(key for key, label in METRICS.items() if label == self.metric.get())
        visible = [result for result in self.results if all(
            self.filters[name].get() in (ALL, getter(result)) for name, getter in self.fields)]
        self.groups = comparison_groups(visible, metric)
        self.current_metric = metric
        self.table.delete(*self.table.get_children())
        self.rows.clear()
        self.sort_values.clear()
        for group in self.groups.values():
            best = group[0][1]
            rank, previous = 0, None
            for index, (result, value) in enumerate(group, 1):
                if value != previous:
                    rank = index
                previous = value
                if rank > 1 and self.mode.get() == "Best per group":
                    break
                row = result.row
                values = ("", rank, row["model"], row["representation"], display(value), display(abs(value - best)), "",
                          result.dataset, row["target"], result.graph, row["task_kind"], result.window, row["input_mode"],
                          result.coverage, result.preset,
                          result.folder.name)
                item = self.table.insert("", "end", values=values, tags=("best",) if rank == 1 else ())
                self.rows[item] = result
                sortable = dict(zip(self.headings, values))
                sortable["Score"] = value
                sortable["Gap to best in group"] = abs(value - best)
                sortable["Folds"] = number(row.get("outer_folds_run"))
                self.sort_values[item] = sortable
        # Rank the displayed scores globally in descending order, sharing ranks for ties.
        ordered = sorted(self.sort_values, key=lambda item: self.sort_values[item]["Score"], reverse=True)
        previous, overall_rank = None, 0
        overall_best = self.sort_values[ordered[0]]["Score"] if ordered else None
        for position, item in enumerate(ordered, 1):
            score = self.sort_values[item]["Score"]
            if score != previous:
                overall_rank = position
                previous = score
            gap = overall_best - score
            self.sort_values[item]["Overall Rank"] = overall_rank
            self.sort_values[item]["Gap to best"] = gap
            self.table.set(item, "Overall Rank", overall_rank)
            self.table.set(item, "Gap to best", display(gap))
        if self.sort_column is not None:
            self.sort_table(self.sort_column, toggle=False)
        missing = len(visible) - sum(map(len, self.groups.values()))
        message = f"{len(self.rows):,} results · {len(self.groups):,} comparison groups"
        if missing:
            message += f" · {missing:,} without {self.metric.get()}"
        if self.issues:
            message += f" · {len(self.issues)} unreadable summaries"
        self.notice.set(message)
        items = self.table.get_children()
        if items:
            self.table.selection_set(items[0])
        self.show_selection()

    def sort_table(self, column, *, toggle=True):
        if toggle:
            self.sort_descending = not self.sort_descending if column == self.sort_column else False
        self.sort_column = column
        items = self.table.get_children()

        def sort_key(item):
            value = self.sort_values[item].get(column)
            return value.casefold() if isinstance(value, str) else value

        present = [item for item in items if sort_key(item) is not None]
        missing = [item for item in items if sort_key(item) is None]
        for index, item in enumerate(sorted(present, key=sort_key, reverse=self.sort_descending) + missing):
            self.table.move(item, "", index)
        for heading in self.headings:
            marker = (" ▼" if self.sort_descending else " ▲") if heading == column else ""
            self.table.heading(heading, text=heading + marker)

    def show_selection(self, _event=None):
        selection = self.table.selection()
        result = self.rows.get(selection[0]) if selection else None
        self.details.configure(state="normal")
        self.details.delete("1.0", "end")
        if result:
            self.details.insert("end", self.describe(result))
        elif self.issues:
            self.details.insert("end", "\n".join(self.issues))
        else:
            self.details.insert("end", "Select a result from the Comparison tab.")
        self.details.configure(state="disabled")
        self.draw_chart(result)

    def describe(self, result):
        row = result.row
        lines = [
            str(result.folder), "",
            f"{row['model']} · {row['representation']} · {result.graph} · {result.status.title()}",
            f"{result.dataset} · {result.window} window / overlap · {row['input_mode']} · {row['task_kind']} · {row['target']}",
            f"Label preset  {result.preset}    Grid  {'Quick' if row.get('quick_grid', '').lower() == 'true' else 'Full' if row.get('quick_grid', '').lower() == 'false' else 'Unknown'}",
            f"Outer folds  {result.coverage}    Trials  {display(row.get('common_trial_count'))}",
            f"Evaluable subjects  {display(row.get('primary_evaluable_subjects'))}    Excluded  {display(row.get('primary_excluded_subjects'))}",
            f"Primary metric  {display(row.get('primary_metric'))}", "",
        ]
        for key, label in METRICS.items():
            value = result.value(key)
            if value is None:
                continue
            low, high = (result.value(f"{key}_ci_{end}") for end in ("low", "high"))
            interval = f"    95% CI [{display(low)}, {display(high)}]" if low is not None and high is not None else ""
            lines.append(f"{label}  {display(value)}{interval}")
        scores = self.subject_scores(result)
        if scores:
            lines.extend(("", f"Held-out subject scores · {len(scores)} evaluable",
                          f"Median  {display(median(scores))}    SD  {display(stdev(scores) if len(scores) > 1 else None)}",
                          f"Range  {display(min(scores))} to {display(max(scores))}"))
        stability = result.value("parameter_stability_fraction")
        if stability is not None:
            lines.append(f"Most frequent parameter set selected in {stability:.1%} of folds")
        parameters = row.get("most_frequent_parameters_json")
        if parameters:
            lines.append(parameters)
        return "\n".join(lines)

    def subject_scores(self, result):
        try:
            with (result.folder / "subject_results.csv").open(encoding="utf-8-sig", newline="") as stream:
                return [score for row in csv.DictReader(stream)
                        if row.get("experiment_id") == result.row.get("experiment_id")
                        and row.get("subject_primary_evaluable", "").lower() not in {"false", "0"}
                        and (score := number(row.get("subject_primary_score"))) is not None]
        except (OSError, ValueError, csv.Error):
            return []

    def draw_chart(self, result):
        self.figure.clear()
        metric = self.current_metric
        rankings = {}
        for group in self.groups.values():
            for item, value in group:
                lower = metric in LOWER_IS_BETTER or (
                    metric == "primary_score" and item.row["task_kind"] == "regression"
                )
                label = METRICS[metric]
                if metric == "primary_score":
                    label = item.row.get("primary_metric") or label
                rankings.setdefault((label, lower), []).append((item, value))
        if not rankings:
            axes = self.figure.add_subplot()
            axes.set_axis_off()
            self.canvas.draw_idle()
            return
        for index, ((label, lower), candidates) in enumerate(rankings.items(), 1):
            axes = self.figure.add_subplot(1, len(rankings), index)
            candidates.sort(key=lambda item: item[1], reverse=not lower)
            self.draw_ranking(axes, candidates, result, metric, label)
        self.canvas.draw_idle()

    def draw_ranking(self, axes, candidates, result, metric, label):
        rows = candidates[:10]
        values = [value for _, value in rows]
        labels = [self.chart_label(item) for item, _ in rows]
        axes.barh(range(len(rows)), values, color=["#156c84" if item is result else "#9abac4" for item, _ in rows])
        for index, (item, value) in enumerate(rows):
            low, high = (item.value(f"{metric}_ci_{end}") for end in ("low", "high"))
            label_at = value
            if low is not None and high is not None and low <= high:
                axes.hlines(index, low, high, color="#263d44", linewidth=1.5)
                label_at = max(value, high) if value >= 0 else min(value, low)
            side = 1 if value >= 0 else -1
            axes.annotate(display(value), (label_at, index), xytext=(5 * side, 0), textcoords="offset points",
                          ha="left" if side > 0 else "right", va="center", fontsize=8, color="#303030")
        axes.margins(x=0.20)
        axes.set_yticks(range(len(labels)), labels, fontsize=8)
        axes.invert_yaxis()
        axes.set_xlabel(f"{label.replace('_', ' ')} · top {len(rows)} of {len(candidates)} filtered results")
        axes.set_axisbelow(True)
        axes.xaxis.set_minor_locator(AutoMinorLocator(2))
        axes.grid(axis="x", which="major", color="#b5b5b5", linewidth=0.7)
        axes.grid(axis="x", which="minor", color="#dedede", linewidth=0.5)

    def chart_label(self, result):
        getters = dict(self.fields)
        lines = []
        for fields in (("Model", "Representation", "Graph"),
                       ("Dataset", "Target", "Task", "Window / overlap", "Input mode")):
            parts = [getters[field](result) for field in fields if self.filters[field].get() == ALL]
            if parts:
                lines.append(" · ".join(parts))
        return "\n".join(lines) or result.folder.name
