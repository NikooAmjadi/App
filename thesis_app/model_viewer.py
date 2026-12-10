"""Read-only view of the default model search grids."""

import json
import tkinter as tk
from itertools import product
from pathlib import Path
from tkinter import ttk

CATALOG_PATH = Path(__file__).with_name("model_catalog.json")
MODEL_NAMES = {
    "gat": "Graph Attention Network",
    "gcn": "Graph Convolutional Network",
    "knn": "K-Nearest Neighbors",
    "mlp": "Multilayer Perceptron",
    "rf": "Random Forest",
    "svm": "Support Vector Machine",
    "torch_mlp": "PyTorch Multilayer Perceptron",
    "xgboost": "XGBoost",
}


def format_value(value):
    if isinstance(value, list):
        return repr(tuple(value))
    return str(value)


class ModelViewer(ttk.Frame):
    def __init__(self, parent, back):
        super().__init__(parent)
        self.models = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
        header = ttk.Frame(self)
        header.pack(fill="x", pady=(0, 8))
        ttk.Label(header, text="Models and search grids", style="Title.TLabel").pack(side="left")
        ttk.Button(header, text="Main menu", command=back).pack(side="right")

        controls = ttk.Frame(self)
        controls.pack(fill="x", pady=(0, 10))
        self.quick = tk.BooleanVar(value=False)
        ttk.Checkbutton(controls, text="Show Quick grid", variable=self.quick,
                        command=self.show_model).pack(side="right")

        body = ttk.Frame(self)
        body.pack(fill="both", expand=True)
        self.model_list = ttk.Treeview(body, columns=("model",), show="headings", selectmode="browse")
        self.model_list.heading("model", text="Model ID")
        self.model_list.column("model", width=122, stretch=False)
        self.model_list.pack(side="left", fill="y", padx=(0, 12))
        for key in self.models:
            self.model_list.insert("", "end", iid=key, values=(key,))
        self.model_list.bind("<<TreeviewSelect>>", self.show_model)

        detail = ttk.Frame(body)
        detail.pack(side="left", fill="both", expand=True)
        self.title = ttk.Label(detail, style="Dataset.TLabel")
        self.title.pack(anchor="w", pady=(0, 7))
        tabs = ttk.Notebook(detail)
        tabs.pack(fill="both", expand=True)
        self.parameters = self.table(tabs, "Parameter values")
        self.combinations = self.table(tabs, "Combinations")
        selection = next(iter(self.models))
        self.model_list.selection_set(selection)
        self.model_list.focus(selection)
        self.show_model()

    @staticmethod
    def table(notebook, title):
        panel = ttk.Frame(notebook)
        notebook.add(panel, text=title)
        table = ttk.Treeview(panel, show="headings", selectmode="none")
        vertical = ttk.Scrollbar(panel, orient="vertical", command=table.yview)
        horizontal = ttk.Scrollbar(panel, orient="horizontal", command=table.xview)
        table.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
        table.grid(row=0, column=0, sticky="nsew")
        vertical.grid(row=0, column=1, sticky="ns")
        horizontal.grid(row=1, column=0, sticky="ew")
        panel.rowconfigure(0, weight=1)
        panel.columnconfigure(0, weight=1)
        return table

    @staticmethod
    def populate(table, headings, rows):
        table.delete(*table.get_children())
        columns = tuple(f"column{index}" for index in range(len(headings)))
        table.configure(columns=columns)
        for column, heading in zip(columns, headings):
            table.heading(column, text=heading)
            table.column(column, width=max(105, 8 * len(heading)), minwidth=92)
        for row in rows:
            table.insert("", "end", values=row)

    def show_model(self, _event=None):
        selection = self.model_list.selection()
        if not selection:
            return
        key = selection[0]
        mode = "Quick" if self.quick.get() else "Full"
        grid = self.models[key][mode]
        names = sorted(grid)
        options = [[format_value(value) for value in grid[name]] for name in names]
        combinations = list(product(*options))
        count = len(combinations)
        label = "combination" if count == 1 else "combinations"
        self.title.configure(text=f"{MODEL_NAMES.get(key, key)}  ·  {mode} grid  ·  {count} {label}")
        self.populate(self.parameters, ("Parameter", "Candidate values"),
                      ((name, ", ".join(values)) for name, values in zip(names, options)))
        self.parameters.column("column0", width=155)
        self.parameters.column("column1", width=220)
        self.populate(self.combinations, ("#", *names),
                      ((index, *row) for index, row in enumerate(combinations, 1)))
        self.combinations.column("column0", width=44, minwidth=44, stretch=False)
