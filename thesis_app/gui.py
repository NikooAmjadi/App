"""Tkinter screens for the thesis workflow."""

import queue
import threading
import tkinter as tk
from tkinter import messagebox, ttk

from .features import FeatureSetting, OVERLAP_PERCENT, WINDOW_SECONDS, build_feature_files
from .preparation import DATASETS, PROJECT_ROOT, dataset_status, prepare_datasets
from .vg_cache import build_vg_caches, cache_path
from .weighted_vg_cache import build_weighted_vg_caches, weighted_cache_path

TASK_PAGES = {
    "datasets": ("Datasets", "Prepare missing datasets", "Preparation log",
                 "Preparing datasets…", "All datasets ready", "Preparation incomplete"),
    "features": ("Feature extraction", "Build feature CSVs", "Extraction log",
                 "Building feature CSVs…", "All feature CSVs ready", "Extraction incomplete"),
    "graphs": ("Binary visibility graph caches", "Create VG caches", "Graph cache log",
               "Building binary visibility graphs…", "All VG caches ready", "Graph caching incomplete"),
    "weighted": ("Weighted visibility graph caches", "Create Weighted VG caches", "Weighted graph cache log",
                 "Building weighted visibility graphs…", "All weighted caches ready", "Weighted caching incomplete"),
    "lag": ("Prepare lag data", "Prepare lag files", "Lag preparation log",
            "Preparing lag data…", "Lag data ready", "Lag preparation incomplete"),
}


class ThesisApp(ttk.Frame):
    def __init__(self, window: tk.Tk) -> None:
        super().__init__(window, padding=28)
        self.window = window
        self.window.title("Emotion Detection Thesis")
        self.window.geometry("860x580")
        self.window.minsize(720, 500)
        self.window.protocol("WM_DELETE_WINDOW", self.close)
        self.pack(fill="both", expand=True)
        self.events = queue.Queue()
        self.running = False
        self.task_mode = "datasets"

        style = ttk.Style(window)
        style.configure("Title.TLabel", font=("Segoe UI", 22, "bold"))
        style.configure("Dataset.TLabel", font=("Segoe UI", 10, "bold"))
        style.configure("Menu.TButton", font=("Segoe UI", 10), padding=(18, 7), anchor="w")
        style.configure("Menu.TLabelframe.Label", font=("Segoe UI", 11, "bold"))

        self.menu = ttk.Frame(self)
        self.build_menu()
        self.task_buttons = {
            "features": self.menu_features, "graphs": self.menu_graphs,
            "weighted": self.menu_weighted_caches, "lag": self.menu_lag_prepare,
        }
        self.signal_viewer = None
        self.graph_viewer = None
        self.weighted_viewer = None
        self.lag_viewer = None
        self.lag_pvalue_viewer = None
        self.lag_statistics_viewer = None
        self.run_statistics_viewer = None
        self.model_viewer = None
        self.model_run_viewer = None

        self.datasets = ttk.Frame(self)
        header = ttk.Frame(self.datasets)
        header.pack(fill="x")
        self.page_title = ttk.Label(header, text="Datasets", style="Title.TLabel")
        self.page_title.pack(side="left")
        ttk.Button(header, text="Main menu", command=self.show_menu).pack(side="right")

        self.feature_options = ttk.Frame(self.datasets, padding=(0, 10, 0, 0))
        self.window_size = tk.StringVar(value="30")
        self.overlap_percent = tk.StringVar(value="50")
        self.option_boxes = []
        for label, variable, values in (
            ("Window (s)", self.window_size, WINDOW_SECONDS),
            ("Overlap (%)", self.overlap_percent, OVERLAP_PERCENT),
        ):
            ttk.Label(self.feature_options, text=label).pack(side="left", padx=(0, 6))
            box = ttk.Combobox(self.feature_options, textvariable=variable, values=values,
                               state="readonly", width=6)
            box.pack(side="left", padx=(0, 16))
            box.bind("<<ComboboxSelected>>", lambda _event: self.refresh_statuses())
            self.option_boxes.append(box)

        self.table = ttk.Frame(self.datasets, padding=(0, 14))
        self.table.pack(fill="x")
        self.table.columnconfigure(1, weight=1)
        self.statuses = {}
        self.file_labels = {}
        for row, dataset in enumerate(DATASETS):
            ttk.Label(self.table, text=dataset.name, style="Dataset.TLabel").grid(row=row, column=0, sticky="w")
            file_label = ttk.Label(self.table)
            file_label.grid(row=row, column=1, sticky="w", padx=20, pady=5)
            self.file_labels[dataset.key] = file_label
            status = tk.StringVar()
            self.statuses[dataset.key] = status
            ttk.Label(self.table, textvariable=status).grid(row=row, column=2, sticky="e")

        self.lag_files = ttk.Frame(self.datasets, padding=(0, 14))
        ttk.Label(self.lag_files, text="All three datasets", style="Dataset.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(self.lag_files, text="data/lag_results.csv\ndata/lag_results.xlsx").grid(row=0, column=1, padx=20)
        self.lag_file_status = tk.StringVar()
        ttk.Label(self.lag_files, textvariable=self.lag_file_status).grid(row=0, column=2, sticky="e")

        actions = ttk.Frame(self.datasets)
        actions.pack(fill="x", pady=(0, 10))
        self.prepare_button = ttk.Button(actions, command=self.start_current_task)
        self.prepare_button.pack(side="left")
        self.summary = tk.StringVar(value="Preparation log")
        ttk.Label(actions, textvariable=self.summary).pack(side="left", padx=12)

        log_frame = ttk.Frame(self.datasets)
        log_frame.pack(fill="both", expand=True)
        scrollbar = ttk.Scrollbar(log_frame)
        scrollbar.pack(side="right", fill="y")
        self.log = tk.Text(log_frame, state="disabled", wrap="word", padx=10, pady=8,
                           yscrollcommand=scrollbar.set, font=("Consolas", 10))
        self.log.pack(side="left", fill="both", expand=True)
        scrollbar.configure(command=self.log.yview)
        self.show_menu()

    def build_menu(self) -> None:
        ttk.Label(self.menu, text="Emotion Detection Thesis", style="Title.TLabel").pack(anchor="w", pady=(0, 18))
        groups = ttk.Frame(self.menu)
        groups.pack(fill="x")
        for column in range(2):
            groups.columnconfigure(column, weight=1, uniform="menu")

        sections = (
            ("Data Preparation", (
                ("menu_prepare", "Identify and prepare datasets", self.start_preparation),
                ("menu_features", "Build feature CSVs", self.show_features),
                ("menu_graphs", "Create VG caches", self.show_graphs),
                ("menu_weighted_caches", "Create Weighted VG caches", lambda: self.show_task_page("weighted")),
                ("menu_lag_prepare", "Prepare lag data", lambda: self.show_task_page("lag")),
            )),
            ("Data View", (
                ("menu_signals", "Explore dataset signals", self.show_signal_viewer),
                ("menu_graph_viewer", "View cached graphs", self.show_graph_viewer),
                ("menu_weighted", "View weighted graphs", lambda: self.show_graph_viewer(weighted=True)),
                ("menu_lag", "Analyze signal lag", self.show_lag_viewer),
            )),
            ("Statistics View", (
                ("menu_lag_statistics", "View lag statistics", self.show_lag_statistics),
                ("menu_lag_pvalues", "Compare lag p-values", self.show_lag_pvalues),
                ("menu_run_statistics", "View run statistics", self.show_run_statistics),
            )),
            ("Run Models", (
                ("menu_models", "View models and search grids", self.show_models),
                ("menu_run", "Run model", self.show_model_run),
                ("menu_resume", "Resume unfinished run", lambda: self.show_model_run(resume=True)),
            )),
        )
        for index, (title, actions) in enumerate(sections):
            row, column = divmod(index, 2)
            section = ttk.LabelFrame(groups, text=title, style="Menu.TLabelframe", padding=(10, 8))
            section.grid(row=row, column=column, sticky="nsew", padx=(0, 12) if column == 0 else 0,
                         pady=(0, 12) if row == 0 else 0)
            for name, label, command in actions:
                button = ttk.Button(section, text=label, style="Menu.TButton", command=command)
                button.pack(fill="x", pady=2)
                setattr(self, name, button)

    def show_menu(self) -> None:
        self.datasets.pack_forget()
        if self.signal_viewer is not None:
            self.signal_viewer.pack_forget()
        if self.graph_viewer is not None:
            self.graph_viewer.pack_forget()
        if self.weighted_viewer is not None:
            self.weighted_viewer.pack_forget()
        if self.lag_viewer is not None:
            self.lag_viewer.pack_forget()
        if self.lag_pvalue_viewer is not None:
            self.lag_pvalue_viewer.pack_forget()
        if self.lag_statistics_viewer is not None:
            self.lag_statistics_viewer.pack_forget()
        if self.run_statistics_viewer is not None:
            self.run_statistics_viewer.pack_forget()
        if self.model_viewer is not None:
            self.model_viewer.pack_forget()
        if self.model_run_viewer is not None:
            self.model_run_viewer.pack_forget()
        self.menu.pack(fill="both", expand=True)

    def show_signal_viewer(self) -> None:
        if self.signal_viewer is None:
            try:
                from .signal_viewer import SignalViewer
            except ImportError as error:
                messagebox.showerror("Signal viewer", f"{error}\nInstall dependencies from requirements.txt.",
                                     parent=self.window)
                return
            self.signal_viewer = SignalViewer(self, self.show_menu)
        self.menu.pack_forget()
        self.signal_viewer.pack(fill="both", expand=True)
        self.signal_viewer.refresh()

    def show_datasets(self) -> None:
        self.show_task_page("datasets")

    def show_graph_viewer(self, *, weighted=False) -> None:
        attribute = "weighted_viewer" if weighted else "graph_viewer"
        viewer = getattr(self, attribute)
        if viewer is None:
            try:
                from .graph_viewer import GraphViewer
            except ImportError as error:
                messagebox.showerror("Graph viewer", f"{error}\nInstall dependencies from requirements.txt.",
                                     parent=self.window)
                return
            viewer = GraphViewer(self, self.show_menu, weighted=weighted)
            setattr(self, attribute, viewer)
        self.menu.pack_forget()
        viewer.pack(fill="both", expand=True)
        viewer.refresh()

    def show_features(self) -> None:
        self.show_task_page("features")

    def show_lag_viewer(self) -> None:
        if self.lag_viewer is None:
            try:
                from .lag_viewer import LagViewer
            except ImportError as error:
                messagebox.showerror("Signal lag", f"{error}\nInstall dependencies from requirements.txt.",
                                     parent=self.window)
                return
            self.lag_viewer = LagViewer(self, self.show_menu)
        self.menu.pack_forget()
        self.lag_viewer.pack(fill="both", expand=True)
        self.lag_viewer.refresh()

    def show_lag_pvalues(self) -> None:
        if self.lag_pvalue_viewer is None:
            from .lag_pvalue_viewer import LagPValueViewer

            self.lag_pvalue_viewer = LagPValueViewer(self, self.show_menu)
        self.menu.pack_forget()
        self.lag_pvalue_viewer.pack(fill="both", expand=True)

    def show_lag_statistics(self) -> None:
        if self.lag_statistics_viewer is None:
            from .lag_statistics_viewer import LagStatisticsViewer

            self.lag_statistics_viewer = LagStatisticsViewer(self, self.show_menu)
        self.menu.pack_forget()
        self.lag_statistics_viewer.pack(fill="both", expand=True)
        self.lag_statistics_viewer.refresh()

    def show_graphs(self) -> None:
        self.show_task_page("graphs")

    def show_models(self) -> None:
        if self.model_viewer is None:
            from .model_viewer import ModelViewer

            try:
                self.model_viewer = ModelViewer(self, self.show_menu)
            except (OSError, ValueError) as error:
                messagebox.showerror("Model catalog", str(error), parent=self.window)
                return
        self.menu.pack_forget()
        self.model_viewer.pack(fill="both", expand=True)

    def show_run_statistics(self) -> None:
        if self.run_statistics_viewer is None:
            from .run_statistics_viewer import RunStatisticsViewer

            self.run_statistics_viewer = RunStatisticsViewer(self, self.show_menu)
        self.menu.pack_forget()
        self.run_statistics_viewer.pack(fill="both", expand=True)
        self.run_statistics_viewer.refresh()

    def show_model_run(self, *, resume=False) -> None:
        if self.model_run_viewer is None:
            from .model_run_viewer import ModelRunViewer

            try:
                self.model_run_viewer = ModelRunViewer(self, self.show_menu)
            except (OSError, ValueError) as error:
                messagebox.showerror("Run model", str(error), parent=self.window)
                return
        self.menu.pack_forget()
        self.model_run_viewer.pack(fill="both", expand=True)
        self.model_run_viewer.refresh()
        if resume:
            self.model_run_viewer.show_unfinished()

    def show_task_page(self, mode: str) -> None:
        if self.running and mode != self.task_mode:
            return
        title, action, log_title, *_ = TASK_PAGES[mode]
        if mode != self.task_mode:
            self.clear_log()
            self.summary.set(log_title)
        self.task_mode = mode
        self.menu.pack_forget()
        self.datasets.pack(fill="both", expand=True)
        if mode == "lag":
            self.table.pack_forget()
            self.lag_files.pack(fill="x", before=self.prepare_button.master)
        else:
            self.lag_files.pack_forget()
            self.table.pack(fill="x", before=self.prepare_button.master)
        if mode in {"features", "graphs", "weighted"}:
            self.feature_options.pack(fill="x", before=self.table)
        else:
            self.feature_options.pack_forget()
        self.page_title.configure(text=title)
        self.prepare_button.configure(text=action)
        self.refresh_statuses()

    def feature_setting(self) -> FeatureSetting:
        return FeatureSetting(int(self.window_size.get()), float(self.overlap_percent.get()))

    def refresh_statuses(self) -> None:
        if self.task_mode == "lag":
            path = PROJECT_ROOT / "data" / "lag_results.csv"
            count = sum(file.is_file() for file in (path, path.with_suffix(".xlsx")))
            self.lag_file_status.set(f"{count}/2 files present")
            return
        setting = self.feature_setting() if self.task_mode != "datasets" else None
        for dataset in DATASETS:
            if setting is None:
                status = dataset_status(dataset, PROJECT_ROOT)
                filename = f"datasets/{dataset.key}  →  data/{dataset.key}.h5"
            elif self.task_mode == "features":
                folder = PROJECT_ROOT / "data"
                paths = (setting.path(folder, dataset), setting.aggregate_path(folder, dataset))
                status = f"{sum(path.is_file() for path in paths)}/2 CSVs present"
                filename = "\n".join(f"data/{path.name}" for path in paths)
            else:
                path_for = weighted_cache_path if self.task_mode == "weighted" else cache_path
                path = path_for(dataset, PROJECT_ROOT, setting)
                present = path.is_file()
                status = "Cache present" if present else "Cache missing"
                if (self.task_mode == "weighted" and not present
                        and not cache_path(dataset, PROJECT_ROOT, setting).is_file()):
                    status = "Create matching binary cache first"
                filename = f"data/{path.name}"
            self.statuses[dataset.key].set(status)
            self.file_labels[dataset.key].configure(text=filename)

    def start_preparation(self) -> None:
        self.show_datasets()
        self.start_current_task()

    def start_current_task(self) -> None:
        if self.running:
            return
        if self.model_run_viewer is not None and self.model_run_viewer.running:
            self.summary.set("Wait for the model run to finish.")
            return
        mode = self.task_mode
        setting = self.feature_setting() if mode in {"features", "graphs", "weighted"} else None
        self.running = True
        self.prepare_button.state(["disabled"])
        self.menu_prepare.state(["disabled"])
        for task, button in self.task_buttons.items():
            button.state(["!disabled"] if task == mode else ["disabled"])
        for box in self.option_boxes:
            box.state(["disabled"])
        self.summary.set(TASK_PAGES[mode][3])
        self.clear_log()
        threading.Thread(target=self.run_task, args=(mode, setting), daemon=True).start()
        self.after(80, self.drain_events)

    def clear_log(self) -> None:
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")

    def run_task(self, mode: str, setting: FeatureSetting | None) -> None:
        try:
            if mode == "datasets":
                success = prepare_datasets(PROJECT_ROOT, self.events.put)
            elif mode == "lag":
                from .lag_export import lag_data_path, prepare_lag_data
                from .lag_statistics import load_lag_data

                path = lag_data_path(PROJECT_ROOT)
                ready = path.is_file() and path.with_suffix(".xlsx").is_file()
                if ready:
                    try:
                        load_lag_data(path)
                    except ValueError as error:
                        ready = False
                        self.events.put(str(error))
                if not ready:
                    prepare_lag_data(PROJECT_ROOT, self.events.put)
                    self.events.put("Saved lag_results.csv and lag_results.xlsx in data.")
                else:
                    self.events.put("Using existing lag_results.csv and lag_results.xlsx.")
                success = True
            elif mode == "features":
                success = build_feature_files(PROJECT_ROOT, setting, self.events.put)
            elif mode == "weighted":
                success = build_weighted_vg_caches(PROJECT_ROOT, setting, self.events.put)
            else:
                success = build_vg_caches(PROJECT_ROOT, setting, self.events.put)
        except Exception as error:
            self.events.put(str(error))
            success = False
        self.events.put(success)

    def drain_events(self) -> None:
        received_log = False
        while True:
            try:
                event = self.events.get_nowait()
            except queue.Empty:
                if received_log:
                    self.refresh_statuses()
                self.after(80, self.drain_events)
                return
            if isinstance(event, bool):
                self.running = False
                self.prepare_button.state(["!disabled"])
                self.menu_prepare.state(["!disabled"])
                for button in self.task_buttons.values():
                    button.state(["!disabled"])
                for box in self.option_boxes:
                    box.state(["!disabled"])
                _, _, _, _, ready, incomplete = TASK_PAGES[self.task_mode]
                self.summary.set(ready if event else f"{incomplete}. See the log.")
                self.refresh_statuses()
                return
            received_log = True
            self.log.configure(state="normal")
            self.log.insert("end", event + "\n")
            self.log.see("end")
            self.log.configure(state="disabled")

    def close(self) -> None:
        if self.running or (self.model_run_viewer is not None and self.model_run_viewer.running):
            messagebox.showinfo("Task in progress", "Keep this window open until the current task finishes.",
                                parent=self.window)
            return
        self.window.destroy()


def launch() -> None:
    window = tk.Tk()
    ThesisApp(window)
    window.mainloop()
