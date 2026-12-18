"""Read run summaries and compare candidates within evaluation settings."""

import csv
import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

METRICS = {
    "primary_score": "Primary score", "accuracy": "Accuracy", "balanced_accuracy": "Balanced accuracy",
    "macro_precision": "Macro precision", "macro_recall": "Macro recall", "macro_f1": "Macro F1",
    "mcc": "Matthews correlation", "roc_auc": "ROC AUC", "average_precision": "Average precision",
    "mae": "MAE", "rmse": "RMSE", "r2": "R²", "spearman_rho": "Spearman correlation",
    "inner_fit_seconds": "Inner fit time (s)", "outer_fit_seconds": "Outer fit time (s)",
    "experiment_seconds": "Experiment time (s)",
}
LOWER_IS_BETTER = {"mae", "rmse", "inner_fit_seconds", "outer_fit_seconds", "experiment_seconds"}


def number(value):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


@dataclass(frozen=True)
class RunResult:
    folder: Path
    source: str
    status: str
    preset: str
    row: dict
    window: str
    dataset: str
    graph: str

    @property
    def coverage(self):
        return f"{self.row.get('outer_folds_run') or '?'} / {self.row.get('subjects_total') or '?'}"

    def value(self, metric):
        return number(self.row.get(metric))

    def cohort(self, metric):
        fields = ("input_id", "task_kind", "target", "input_mode", "evaluation_unit", "quick_grid",
                  "outer_folds_run", "subjects_total", "complete_loso", "common_trial_count")
        key = (self.status, self.preset, *(self.row.get(field, "") for field in fields))
        return (*key, self.row.get("primary_metric"), self.row.get("primary_evaluable_subjects")) if metric == "primary_score" else key


def read_results(roots):
    results, issues = [], []
    for source, root in roots.items():
        for path in sorted(root.glob("*/summary.csv"), reverse=True):
            manifest_path = path.with_name("run_manifest.json")
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig")) if manifest_path.is_file() else {}
                with path.open(encoding="utf-8-sig", newline="") as stream:
                    reader = csv.DictReader(stream)
                    headers = set(reader.fieldnames or ())
                    required = {"input_id", "target", "input_mode", "model", "representation"}
                    legacy = "task_kind" not in headers and {"n_low", "n_high", "balanced_accuracy_fixed"} <= headers
                    if not required <= headers or ("task_kind" not in headers and not legacy):
                        raise ValueError("Missing summary columns")
                    for row in reader:
                        if not all(row.get(field) for field in required):
                            continue
                        if legacy:
                            normalize_legacy_binary(row, manifest)
                        if not row.get("task_kind"):
                            continue
                        results.append(make_result(source, path.parent, manifest, row))
            except (OSError, ValueError, TypeError, AttributeError, csv.Error) as error:
                issues.append(f"{source} / {path.parent.name} · {error}")
    return results, issues


def normalize_legacy_binary(row, manifest):
    row.update(task_kind="binary", evaluation_unit="legacy")
    for metric in ("balanced_accuracy", "macro_precision", "macro_recall", "macro_f1"):
        for suffix in ("", "_ci_low", "_ci_high"):
            fixed = f"{metric}_fixed{suffix}"
            if fixed in row:
                row[metric + suffix] = row[fixed]
    primary = manifest.get("analysis_contract", {}).get("primary_metric", "")
    if "pooled out-of-fold binary balanced accuracy" in primary:
        row["primary_metric"] = "Pooled binary balanced accuracy"
        for suffix in ("", "_ci_low", "_ci_high"):
            row["primary_score" + suffix] = row.get("balanced_accuracy" + suffix)


def make_result(source, folder, manifest, row):
    config = manifest.get("configuration") or {}
    preset = config.get("task", {}).get("preset_set") or "Unknown"
    status = manifest.get("status") or ("complete" if folder.name.startswith("[C]") else "unknown")
    dataset = row["input_id"].split("_", 1)[0].title()
    if dataset == "Deap":
        dataset = "DEAP"
    match = re.search(r"_w(\d+)_o(\d+(?:p\d+)?)(?:_|$)", row["input_id"])
    window = f"{match[1]} s / {match[2].replace('p', '.')} s" if match else "Unknown"
    graph = "Tabular"
    if row["model"] in {"gcn", "gat"}:
        flag = str(row.get("weighted_graph", "")).lower()
        cache = config.get("models", {}).get("graph_cache_type")
        graph = {"true": "Weighted", "false": "Binary"}.get(flag)
        graph = graph or {"weighted": "Weighted", "binary": "Binary"}.get(cache, "Unknown")
    return RunResult(folder, source, status, preset, row, window, dataset, graph)


def comparison_groups(results, metric):
    groups = defaultdict(list)
    for result in results:
        value = result.value(metric)
        if value is not None:
            groups[result.cohort(metric)].append((result, value))
    for rows in groups.values():
        lower = metric in LOWER_IS_BETTER or (
            metric == "primary_score" and rows[0][0].row["task_kind"] == "regression"
        )
        rows.sort(key=lambda item: item[1], reverse=not lower)
    return groups
