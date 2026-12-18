"""Recover app run settings from the pipeline's existing manifests."""

import json
import sqlite3
from contextlib import closing

from .model_run import RunRequest, available_inputs


def saved_request(folder, root, *, manifest=None):
    if folder.resolve().parent != (root / "model_results").resolve() or folder.name.startswith("[C]"):
        raise ValueError("Select an unfinished run in model_results.")
    if manifest is None:
        manifest = json.loads((folder / "run_manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] == "complete" or not manifest.get("resumable", True):
        raise ValueError("This run cannot be resumed.")
    config = manifest["configuration"]
    models, evaluation = config["models"], config["evaluation"]
    analyses, output = config["analyses"], config["output"]
    shap, permutation = analyses["shap"], analyses["permutation_importance"]
    model, = models["enabled"]
    source, = manifest["inputs"]
    filename = source["path_hint"]
    inputs = {path.name: label for label, path in available_inputs(root).items()}
    if filename not in inputs:
        raise ValueError(f"Missing input file in data: {filename}")
    representations = models["representations"]
    return RunRequest(
        input_name=inputs[filename], model=model,
        representation=representations[0] if len(representations) == 1 else "all",
        input_mode=config["data"]["input_modes"][0], task=config["task"]["kind"],
        targets=tuple(config["task"]["targets"]), quick=evaluation["quick"],
        overrides=models["parameter_overrides"].get(model, {}), outer_folds=evaluation["max_outer_folds"],
        epochs=models["graph_max_epochs"], graph_cache_type=models.get("graph_cache_type", "binary"),
        visibility_threshold=models["graph_visibility_weight_threshold"],
        cross_threshold=models["graph_cross_weight_threshold"], threads=evaluation["n_jobs"],
        bootstrap_repeats=evaluation["bootstrap_repeats"], seed=evaluation["seed"],
        inner_splits=evaluation["inner_splits"], shap=shap["enabled"],
        shap_background_size=shap["background_size"], shap_max_test_samples=shap["max_test_samples"],
        shap_local_values=shap["save_local_values"], permutation=permutation["enabled"],
        permutation_repeats=permutation["repeats"], correlations=analyses["correlations"],
        class_distribution=analyses["class_distribution"], statistical_tests=analyses["statistical_tests"],
        statistical_repeats=analyses["statistical_permutation_repeats"],
        save_fold_explanations=output["save_explainability_fold_details"],
        save_window_predictions=output["save_window_predictions"],
        save_split_assignments=output["save_split_assignments"],
    )


def checkpoint_status(folder):
    path = folder / "checkpoint.sqlite"
    if path.is_file():
        try:
            with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=0.2)) as database:
                counts = dict(database.execute("SELECT stage, COUNT(*) FROM checkpoints GROUP BY stage"))
        except sqlite3.Error:
            return "Checkpoint details unavailable. The runner will check the database on resume."
        if counts:
            return f"Saved grid searches {counts.get('inner', 0)} · Saved evaluations {counts.get('outer', 0)}"
    return "No checkpoints · starts from the beginning"


def unfinished_runs(root):
    parent = root / "model_results"
    if not parent.is_dir():
        return
    for folder in sorted(parent.iterdir(), reverse=True):
        if not folder.is_dir() or folder.name.startswith("[C]") or folder.is_symlink():
            continue
        path = folder / "run_manifest.json"
        if not path.is_file():
            continue
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
            if manifest["status"] == "complete":
                continue
            request = saved_request(folder, root, manifest=manifest)
            status = checkpoint_status(folder)
        except (OSError, ValueError, TypeError, IndexError, KeyError, AttributeError) as error:
            yield folder, None, f"Unavailable · {error}"
        else:
            yield folder, request, status
