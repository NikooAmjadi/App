"""Model evaluation form and live log."""

import json
import queue
import threading
import tkinter as tk
from dataclasses import asdict
from tkinter import ttk

from .model_run import (DEFAULT_THREADS, GRAPH_MODELS, GRAPH_REPRESENTATIONS, MAX_THREADS,
                        REPRESENTATIONS, TASKS, RunRequest, available_inputs)
from .model_viewer import CATALOG_PATH
from .preparation import PROJECT_ROOT, WorkerCancelled, run_worker
from .unfinished_runs import unfinished_runs

ANALYSIS_NUMBERS = {
    "bootstrap_repeats": ("Bootstrap repeats (blank = auto, 0 = off)", ""),
    "seed": ("Random seed", "42"),
    "inner_splits": ("Inner CV folds", "3"),
    "shap_background_size": ("SHAP background samples", "100"),
    "shap_max_test_samples": ("SHAP test samples (0 = all)", "0"),
    "permutation_repeats": ("Permutation importance repeats", "10"),
    "statistical_repeats": ("Paired test permutations", "10000"),
}
ANALYSIS_FLAGS = {
    "shap": "SHAP feature importance",
    "shap_local_values": "Save individual SHAP values",
    "permutation": "Permutation feature importance",
    "correlations": "Feature correlations",
    "class_distribution": "Label distribution",
    "statistical_tests": "Paired statistical tests (all representations)",
    "save_fold_explanations": "Save fold-level importance",
    "save_window_predictions": "Save sample-level predictions",
    "save_split_assignments": "Save cross-validation assignments",
}


class ModelRunViewer(ttk.Frame):
    def __init__(self, parent, back):
        super().__init__(parent)
        self.catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
        self.running = False
        self.cancel_run = threading.Event()
        self.events = queue.Queue()
        self.boxes = {}
        self.entries = {}
        self.analysis_numbers = {key: tk.StringVar(value=value) for key, (_, value) in ANALYSIS_NUMBERS.items()}
        self.analysis_flags = {key: tk.BooleanVar(value=False) for key in ANALYSIS_FLAGS}
        header = ttk.Frame(self)
        header.pack(fill="x", pady=(0, 8))
        ttk.Label(header, text="Run model", style="Title.TLabel").pack(side="left")
        ttk.Button(header, text="Main menu", command=back).pack(side="right")
        self.resume_button = ttk.Button(header, text="Resume unfinished run", command=self.show_unfinished)
        self.resume_button.pack(side="right", padx=(0, 8))

        selectors = ttk.Frame(self)
        selectors.pack(fill="x")
        options = (
            ("input", "Feature dataset", 27, ()),
            ("model", "Model", 11, sorted(self.catalog)),
            ("representation", "Representation", 13, (*REPRESENTATIONS, "all")),
            ("input_mode", "Input mode", 13, ("windowed", "aggregated")),
            ("task", "Task", 13, TASKS),
            ("targets", "Target", 18, ("valence", "arousal", "valence + arousal")),
        )
        for index, (key, label, width, values) in enumerate(options):
            row, column = divmod(index, 3)
            ttk.Label(selectors, text=label).grid(row=2 * row, column=column, sticky="w")
            box = ttk.Combobox(selectors, width=width, values=values, state="readonly")
            if values:
                box.current(0)
            box.grid(row=2 * row + 1, column=column, sticky="ew", padx=(0, 8), pady=(2, 6))
            selectors.columnconfigure(column, weight=1)
            self.boxes[key] = box
        self.boxes["model"].set("svm")
        self.boxes["model"].bind("<<ComboboxSelected>>", self.model_changed)

        settings = ttk.Frame(self)
        settings.pack(fill="x", pady=(2, 4))
        self.quick = tk.BooleanVar(value=False)
        self.quick_button = ttk.Checkbutton(settings, text="Quick grid", variable=self.quick, command=self.show_grid)
        self.quick_button.pack(side="left", padx=(0, 12))
        self.entry(settings, "folds", "Outer folds (0 = all)", "0")
        self.entry(settings, "epochs", "Neural epochs", "25")
        ttk.Label(settings, text="CPU threads").pack(side="left", padx=(0, 4))
        threads = ttk.Spinbox(settings, from_=1, to=MAX_THREADS, width=4)
        threads.set(DEFAULT_THREADS)
        threads.pack(side="left")
        self.entries["threads"] = threads
        self.graph_settings = ttk.Frame(self)
        ttk.Label(self.graph_settings, text="Graph cache").pack(side="left", padx=(0, 4))
        self.boxes["graph_cache"] = ttk.Combobox(self.graph_settings, width=12, state="readonly",
                                                values=("Binary", "Weighted"))
        self.boxes["graph_cache"].current(0)
        self.boxes["graph_cache"].pack(side="left", padx=(0, 12))
        self.boxes["graph_cache"].bind("<<ComboboxSelected>>", self.graph_cache_changed)
        self.entry(self.graph_settings, "cross", "Cross-layer threshold", "0")

        override = ttk.Frame(self)
        override.pack(fill="x", pady=(3, 0))
        ttk.Label(override, text="Grid overrides (JSON)").pack(side="left", padx=(0, 8))
        self.overrides = ttk.Entry(override)
        self.overrides.pack(side="left", fill="x", expand=True)
        self.overrides.bind("<Return>", lambda _event: self.start())
        self.grid_values = tk.StringVar()
        grid_label = ttk.Label(self, textvariable=self.grid_values, wraplength=660)
        grid_label.pack(anchor="w", pady=(3, 6))
        self.bind("<Configure>", lambda event: grid_label.configure(wraplength=max(200, event.width - 4)))

        actions = ttk.Frame(self)
        actions.pack(fill="x", pady=(2, 6))
        self.run_button = ttk.Button(actions, text="Run evaluation", command=self.start)
        self.run_button.pack(side="left")
        self.stop_button = ttk.Button(actions, text="Stop run", command=self.stop, state="disabled")
        self.stop_button.pack(side="left", padx=(6, 0))
        self.analysis_button = ttk.Button(actions, text="Analysis options", command=self.show_analysis)
        self.analysis_button.pack(side="left", padx=(6, 0))
        self.status = tk.StringVar(value="Results are saved under model_results.")
        ttk.Label(actions, textvariable=self.status, wraplength=350).pack(side="left", padx=8)
        panel = ttk.Frame(self)
        panel.pack(fill="both", expand=True)
        self.log = tk.Text(panel, height=6, wrap="word", state="disabled", font=("Consolas", 9))
        bar = ttk.Scrollbar(panel, command=self.log.yview)
        self.log.configure(yscrollcommand=bar.set)
        bar.pack(side="right", fill="y")
        self.log.pack(side="left", fill="both", expand=True)
        self.model_changed()

    def entry(self, parent, key, label, initial):
        ttk.Label(parent, text=label).pack(side="left", padx=(0, 4))
        entry = ttk.Entry(parent, width=5)
        entry.insert(0, initial)
        entry.pack(side="left", padx=(0, 12))
        self.entries[key] = entry

    def refresh(self):
        if self.running:
            return
        options = list(available_inputs(PROJECT_ROOT))
        box = self.boxes["input"]
        box.configure(values=options)
        if box.get() not in options:
            box.set(options[0] if options else "")
        if not options:
            self.status.set("Build feature CSVs before starting a model run.")
        self.run_button.state(["!disabled"] if options else ["disabled"])

    def model_changed(self, _event=None):
        model = self.boxes["model"].get()
        graph = model in GRAPH_MODELS
        self.entries["epochs"].state(["!disabled"] if graph or model == "torch_mlp" else ["disabled"])
        if graph:
            self.graph_settings.pack(fill="x", after=self.quick_button.master)
        else:
            self.graph_settings.pack_forget()
        representations = GRAPH_REPRESENTATIONS if graph else REPRESENTATIONS
        for key, options in (("representation", (*representations, "all")),
                             ("input_mode", ("windowed",) if graph else ("windowed", "aggregated"))):
            box = self.boxes[key]
            box.configure(values=options)
            if box.get() not in options:
                box.current(0)
        self.overrides.delete(0, "end")
        self.graph_cache_changed()
        self.show_grid()

    def graph_cache_changed(self, _event=None):
        weighted = self.boxes["graph_cache"].get() == "Weighted"
        self.entries["cross"].state(["!disabled"] if weighted else ["disabled"])

    def show_grid(self):
        mode = "Quick" if self.quick.get() else "Full"
        grid = self.catalog[self.boxes["model"].get()][mode]
        self.grid_values.set(f"{mode} defaults  ·  " + "   |   ".join(f"{key} = {values}" for key, values in grid.items()))

    def show_analysis(self):
        dialog = tk.Toplevel(self)
        dialog.title("Model analysis options")
        dialog.transient(self.winfo_toplevel())
        content = ttk.Frame(dialog, padding=16)
        content.pack(fill="both", expand=True)
        groups = (
            ("Evaluation", ("bootstrap_repeats", "seed", "inner_splits"), ()),
            ("Feature importance", ("shap_background_size", "shap_max_test_samples", "permutation_repeats"),
             ("shap", "shap_local_values", "permutation", "save_fold_explanations")),
            ("Reports", ("statistical_repeats",),
             ("correlations", "class_distribution", "statistical_tests",
              "save_window_predictions", "save_split_assignments")),
        )
        graph = self.boxes["model"].get() in GRAPH_MODELS
        paired = self.boxes["representation"].get() == "all"
        for title, numbers, flags in groups:
            group = ttk.LabelFrame(content, text=title, padding=(8, 4))
            group.pack(fill="x", pady=(0, 7))
            for row, key in enumerate(numbers):
                ttk.Label(group, text=ANALYSIS_NUMBERS[key][0]).grid(row=row, column=0, sticky="w")
                field = ttk.Entry(group, textvariable=self.analysis_numbers[key], width=8)
                field.grid(row=row, column=1, padx=(8, 0), pady=1, sticky="w")
                if (graph and title == "Feature importance") or (key == "statistical_repeats" and not paired):
                    field.state(["disabled"])
            for row, key in enumerate(flags, start=len(numbers)):
                box = ttk.Checkbutton(group, text=ANALYSIS_FLAGS[key], variable=self.analysis_flags[key])
                box.grid(row=row, column=0, columnspan=2, sticky="w")
                if (graph and title == "Feature importance") or (key == "statistical_tests" and not paired):
                    box.state(["disabled"])
        if graph:
            ttk.Label(content, text="SHAP and feature permutation importance are available for tabular models.",
                      wraplength=360).pack(anchor="w", pady=(0, 6))
        ttk.Button(content, text="Done", command=dialog.destroy).pack(anchor="e")
        dialog.bind("<Escape>", lambda _event: dialog.destroy())
        dialog.grab_set()

    def analysis_request(self, graph, paired):
        flags = {key: variable.get() for key, variable in self.analysis_flags.items()}
        if graph:
            flags.update(shap=False, permutation=False, shap_local_values=False, save_fold_explanations=False)
        flags["statistical_tests"] &= paired
        flags["shap_local_values"] &= flags["shap"]
        numbers = {}
        active = {
            "shap_background_size": flags["shap"], "shap_max_test_samples": flags["shap"],
            "permutation_repeats": flags["permutation"], "statistical_repeats": flags["statistical_tests"],
        }
        for key, variable in self.analysis_numbers.items():
            label, default = ANALYSIS_NUMBERS[key]
            value = variable.get().strip() if active.get(key, True) else default
            try:
                numbers[key] = None if key == "bootstrap_repeats" and not value else int(value)
            except ValueError as error:
                raise ValueError(f"{label} requires an integer.") from error
        return {**flags, **numbers}

    def request(self):
        values = {key: box.get() for key, box in self.boxes.items()}
        text = self.overrides.get().strip()
        overrides = json.loads(text) if text else {}
        if not isinstance(overrides, dict):
            raise ValueError('Enter overrides as a JSON object, for example {"C": [0.5, 1]}.')
        neural = values["model"] in GRAPH_MODELS or values["model"] == "torch_mlp"
        graph = values["model"] in GRAPH_MODELS
        graph_cache_type = values["graph_cache"].lower() if graph else "binary"
        weighted = graph_cache_type == "weighted"
        try:
            threads = int(self.entries["threads"].get())
        except ValueError as error:
            raise ValueError(f"CPU threads must be a whole number from 1 to {MAX_THREADS}.") from error
        return RunRequest(
            values["input"], values["model"], values["representation"], values["input_mode"], values["task"],
            tuple(values["targets"].split(" + ")), quick=self.quick.get(), overrides=overrides,
            outer_folds=int(self.entries["folds"].get()),
            epochs=int(self.entries["epochs"].get()) if neural else 25,
            cross_threshold=float(self.entries["cross"].get()) if weighted else 0,
            graph_cache_type=graph_cache_type,
            threads=threads,
            **self.analysis_request(graph, values["representation"] == "all"),
        )

    def show_unfinished(self):
        if self.running:
            return
        if self.master.running:
            self.status.set("Wait for the current task to finish before resuming.")
            return
        dialog = tk.Toplevel(self)
        dialog.title("Unfinished model runs")
        dialog.transient(self.winfo_toplevel())
        frame = ttk.Frame(dialog, padding=16)
        frame.pack(fill="both", expand=True)
        columns = ("Run folder", "Dataset", "Model", "Task", "Representation")
        table = ttk.Treeview(frame, columns=columns, show="headings", selectmode="browse", height=10)
        for column, width in zip(columns, (235, 105, 85, 100, 125)):
            table.heading(column, text=column)
            table.column(column, width=width, minwidth=60)
        scroll = ttk.Scrollbar(frame, command=table.yview)
        table.configure(yscrollcommand=scroll.set)
        table.grid(row=0, column=0, sticky="nsew")
        scroll.grid(row=0, column=1, sticky="ns")
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(0, weight=1)
        runs = {}
        for folder, request, status in unfinished_runs(PROJECT_ROOT):
            values = (folder.name, "—", "—", "—", "—")
            if request:
                values = (folder.name, request.input_name.split(" · ")[0], request.model,
                          request.task, request.representation)
            runs[table.insert("", "end", values=values)] = folder, request, status
        detail = tk.StringVar(value="Select a run to see its checkpoints." if runs else "No unfinished runs found.")
        ttk.Label(frame, textvariable=detail, wraplength=620).grid(row=1, column=0, sticky="w", pady=10)

        def selected(_event):
            selection = table.selection()
            if not selection:
                resume.state(["disabled"])
                return
            _, request, status = runs[selection[0]]
            if request:
                status = f"{request.input_name} · {', '.join(request.targets)}\n{status}"
            detail.set(status)
            resume.state(["!disabled"] if request else ["disabled"])

        def resume_selected():
            if not table.selection() or self.running or self.master.running:
                return
            folder, request, _ = runs[table.selection()[0]]
            if request is None:
                return
            dialog.destroy()
            self.restore_settings(request)
            self.launch_worker(["--resume", folder.name], f"Resuming {folder.name}…")

        actions = ttk.Frame(frame)
        actions.grid(row=2, column=0, sticky="e")
        ttk.Button(actions, text="Cancel", command=dialog.destroy).pack(side="left", padx=8)
        resume = ttk.Button(actions, text="Resume selected run", command=resume_selected, state="disabled")
        resume.pack(side="left")
        table.bind("<<TreeviewSelect>>", selected)
        table.bind("<Return>", lambda _event: resume_selected())
        dialog.bind("<Escape>", lambda _event: dialog.destroy())
        dialog.grab_set()
        table.focus_set()

    def restore_settings(self, request):
        self.boxes["model"].set(request.model)
        self.model_changed()
        self.boxes["input"].set(request.input_name)
        self.boxes["targets"].set(" + ".join(request.targets))
        for key in ("representation", "input_mode", "task"):
            self.boxes[key].set(getattr(request, key))
        self.boxes["graph_cache"].set(request.graph_cache_type.title())
        self.quick.set(request.quick)
        self.show_grid()
        if request.overrides:
            self.overrides.insert(0, json.dumps(request.overrides))
        for key, value in (("folds", request.outer_folds), ("epochs", request.epochs),
                           ("threads", request.threads), ("cross", request.cross_threshold)):
            entry = self.entries[key]
            entry.state(["!disabled"])
            entry.delete(0, "end")
            entry.insert(0, str(value))
        for key, variable in {**self.analysis_flags, **self.analysis_numbers}.items():
            variable.set(getattr(request, key))

    def start(self):
        if self.running or not self.boxes["input"].get():
            return
        if self.master.running:
            self.status.set("Wait for the current dataset task to finish.")
            return
        try:
            request = self.request()
        except ValueError as error:
            self.status.set(f"Check the run settings. {error}")
            return
        self.launch_worker(["--request", json.dumps(asdict(request))], "Running model…")

    def launch_worker(self, arguments, message):
        self.running = True
        self.cancel_run.clear()
        self.lock_controls(True)
        self.status.set(message)
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")
        threading.Thread(target=self.worker, args=(arguments,), daemon=True).start()
        self.after(80, self.drain_events)

    def stop(self):
        if self.running and not self.cancel_run.is_set():
            self.cancel_run.set()
            self.stop_button.state(["disabled"])
            self.status.set("Stopping run…")

    def lock_controls(self, locked):
        state = ["disabled" if locked else "!disabled"]
        for control in (*self.boxes.values(), *self.entries.values(),
                        self.run_button, self.resume_button, self.analysis_button, self.quick_button, self.overrides):
            control.state(state)
        self.stop_button.state(["!disabled" if locked else "disabled"])
        if not locked and self.boxes["model"].get() not in GRAPH_MODELS | {"torch_mlp"}:
            self.entries["epochs"].state(["disabled"])
        if not locked:
            self.graph_cache_changed()

    def worker(self, arguments):
        try:
            run_worker(["-m", "thesis_app.model_run", *arguments],
                       self.events.put, cwd=PROJECT_ROOT, cancel=self.cancel_run)
        except WorkerCancelled:
            self.events.put(("stopped", "Run stopped. Any partial results remain in the output folder."))
        except Exception as error:
            self.events.put(str(error))
            self.events.put(("failed", "Run failed. See the log."))
        else:
            self.events.put(("complete", "Run complete. See Results in the log."))

    def drain_events(self):
        self.log.configure(state="normal")
        try:
            for _ in range(150):
                event = self.events.get_nowait()
                if isinstance(event, tuple):
                    outcome, message = event
                    self.running = False
                    self.lock_controls(False)
                    self.status.set(message)
                    if outcome == "stopped":
                        self.log.insert("end", message + "\n")
                    return
                self.log.insert("end", event + "\n")
        except queue.Empty:
            pass
        finally:
            self.log.see("end")
            self.log.configure(state="disabled")
        self.after(80, self.drain_events)
