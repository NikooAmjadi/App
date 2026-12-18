"""Configure and run one thesis model using an app feature setting."""

import argparse
import json
import os
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path

from .features import OVERLAP_PERCENT, WINDOW_SECONDS, FeatureSetting, validate_csv
from .preparation import DATASETS, PROJECT_ROOT

GRAPH_MODELS = {"gcn", "gat"}
MAX_THREADS = os.cpu_count() or 1
DEFAULT_THREADS = min(4, MAX_THREADS)
REPRESENTATIONS = ("hc", "nvg", "hvg", "hc+nvg", "hc+hvg")
GRAPH_REPRESENTATIONS = ("hvg", "nvg")
TASKS = ("regression", "binary", "ternary", "multiclass")


def available_inputs(root: Path) -> dict[str, Path]:
    folder = root / "data"
    return {
        f"{dataset.name} · {seconds} s · {percent:g}% overlap": path
        for dataset in DATASETS for seconds in WINDOW_SECONDS for percent in OVERLAP_PERCENT
        if (path := FeatureSetting(seconds, percent).path(folder, dataset)).is_file()
    }


@dataclass(frozen=True)
class RunRequest:
    input_name: str
    model: str
    representation: str
    input_mode: str
    task: str
    targets: tuple[str, ...]
    quick: bool = False
    overrides: dict = field(default_factory=dict)
    outer_folds: int = 0
    epochs: int = 25
    visibility_threshold: float = 0.0
    cross_threshold: float = 0.0
    bootstrap_repeats: int | None = None
    seed: int = 42
    inner_splits: int = 3
    shap: bool = False
    shap_background_size: int = 100
    shap_max_test_samples: int = 0
    shap_local_values: bool = False
    permutation: bool = False
    permutation_repeats: int = 10
    correlations: bool = False
    class_distribution: bool = False
    statistical_tests: bool = False
    statistical_repeats: int = 10_000
    save_fold_explanations: bool = False
    save_window_predictions: bool = False
    save_split_assignments: bool = False
    graph_cache_type: str = "binary"
    threads: int = DEFAULT_THREADS

    def __post_init__(self):
        if type(self.threads) is not int or not 1 <= self.threads <= MAX_THREADS:
            raise ValueError(f"CPU threads must be a whole number from 1 to {MAX_THREADS}.")


def resolve_grid(default_grid: dict, overrides: dict) -> dict:
    if not isinstance(overrides, dict):
        raise ValueError("Parameter overrides must be a JSON object.")
    grid = {name.removeprefix("clf__"): tuple(values) for name, values in default_grid.items()}
    for label, values in overrides.items():
        name = label.removeprefix("clf__")
        if name not in grid and f"estimator__{name}" in grid:
            name = f"estimator__{name}"
        if name not in grid:
            raise ValueError(f"{label!r} is not a grid parameter for this model. Options: {', '.join(grid)}.")
        values = values if isinstance(values, list) else [values]
        if not values or any(isinstance(value, dict) for value in values):
            raise ValueError(f"{label!r} needs at least one parameter value.")
        grid[name] = tuple(tuple(value) if isinstance(value, list) else value for value in values)
    return grid


def run_model(request: RunRequest, root: Path = PROJECT_ROOT, *, resume_from: Path | None = None) -> Path:
    from thesis_ml.config_types import (
        AnalysisConfig, AppConfig, CandidateConfig, DataConfig, EvaluationConfig, ModelConfig,
        NestedSelectionConfig, OutputConfig, PathsConfig, PermutationImportanceConfig, ShapConfig, TaskConfig,
    )
    from thesis_ml.models.registry import available_models, build_model
    from thesis_ml.pipeline import run_pipeline
    from thesis_ml.tasks import create_task, resolve_task_config_for_inputs

    path = available_inputs(root).get(request.input_name)
    if path is None:
        raise ValueError("Choose an existing feature CSV in data.")
    if request.model not in available_models():
        raise ValueError(f"Unknown model: {request.model}")
    if (request.task not in TASKS or not request.targets
            or not set(request.targets) <= {"valence", "arousal"}):
        raise ValueError("Choose a supported task and at least one target.")
    if request.outer_folds < 0 or request.epochs < 1:
        raise ValueError("Outer folds must be at least zero and epochs must be positive.")
    is_graph = request.model in GRAPH_MODELS
    supported = GRAPH_REPRESENTATIONS if is_graph else REPRESENTATIONS
    representations = supported if request.representation == "all" else (request.representation,)
    if request.input_mode not in ("windowed", "aggregated") or not set(representations) <= set(supported):
        raise ValueError("Choose a supported input mode and representation.")
    if is_graph and request.input_mode != "windowed":
        raise ValueError("GCN and GAT require windowed input and an HVG or NVG cache.")
    if is_graph and (request.shap or request.permutation):
        raise ValueError("SHAP and feature permutation importance require a tabular model.")
    if request.statistical_tests and len(representations) < 2:
        raise ValueError("Choose all representations for paired statistical tests.")
    if request.shap_max_test_samples < 0 or request.seed < 0 or request.seed >= 2**32:
        raise ValueError("SHAP test samples must be nonnegative and the seed must fit in an unsigned 32-bit integer.")
    if request.permutation and request.permutation_repeats < 1:
        raise ValueError("Permutation importance needs at least one repeat.")
    repeats = request.bootstrap_repeats
    if repeats is None:
        repeats = 0 if request.quick or request.outer_folds else 1000

    _, length, overlap = request.input_name.split(" · ")
    validate_csv(path, FeatureSetting(int(length.removesuffix(" s")), float(overlap.split("%")[0])))
    candidates = tuple(
        CandidateConfig(name=f"{request.model}__{request.input_mode}__{representation}", input_id="*",
                        input_mode=request.input_mode, representation=representation, model_name=request.model)
        for representation in representations
    )
    config = AppConfig(
        paths=PathsConfig(input_files=(path,), input_globs=(), output_dir=root / "model_results",
                          resume_from=resume_from),
        data=DataConfig(input_modes=(request.input_mode,)),
        task=resolve_task_config_for_inputs(TaskConfig(kind=request.task, targets=tuple(request.targets)), [path]),
        models=ModelConfig(enabled=(request.model,), representations=representations,
                           graph_max_epochs=request.epochs, graph_min_epochs=min(5, request.epochs),
                           graph_device="cpu", graph_cache_type=request.graph_cache_type,
                           graph_visibility_weight_threshold=request.visibility_threshold,
                           graph_cross_weight_threshold=request.cross_threshold),
        evaluation=EvaluationConfig(quick=request.quick, max_outer_folds=request.outer_folds,
                                    bootstrap_repeats=repeats, seed=request.seed, inner_splits=request.inner_splits,
                                    n_jobs=request.threads),
        selection=NestedSelectionConfig(candidates=candidates),
        analyses=AnalysisConfig(
            shap=ShapConfig(enabled=request.shap, models=(request.model,),
                            background_size=request.shap_background_size,
                            max_test_samples=request.shap_max_test_samples, save_local_values=request.shap_local_values),
            permutation_importance=PermutationImportanceConfig(
                enabled=request.permutation, models=(request.model,), repeats=request.permutation_repeats,
            ),
            correlations=request.correlations, class_distribution=request.class_distribution,
            statistical_tests=request.statistical_tests, statistical_permutation_repeats=request.statistical_repeats,
        ),
        output=OutputConfig(
            save_descriptive_reports=request.correlations or request.class_distribution,
            save_inner_search_details=True, save_explainability_fold_details=request.save_fold_explanations,
            save_window_predictions=request.save_window_predictions, save_split_assignments=request.save_split_assignments,
        ),
    )
    config.validate()
    family = representations[0].split("+", 1)[0]
    features = [f"{family}_{channel}_edges" for channel in config.schema.graph_node_tokens]
    bundle = build_model(request.model, create_task(config.task), features, representations[0],
                         config, config.evaluation.seed)
    grid = resolve_grid(bundle.parameter_grid, request.overrides)
    if request.overrides:
        config = replace(config, models=replace(config.models, parameter_overrides={request.model: grid}))
    if is_graph or request.model == "torch_mlp":
        import torch

        torch.set_num_threads(config.evaluation.n_jobs)
    if is_graph:
        from .model_graph_input import graph_window_rows

        dataset_key = path.name.split("_", 1)[0]
        cache, _ = graph_window_rows(str(path.resolve()), dataset_key, request.graph_cache_type)
        print(f"Graph cache: {cache.name}", flush=True)
    print(f"CPU threads: {request.threads}", flush=True)
    print(f"Parameter grid: {grid}", flush=True)
    print(f"Representations: {', '.join(representations)} · bootstrap repeats: {repeats}", flush=True)
    print(f"Input feature CSV: {path.name}", flush=True)
    output = run_pipeline(config, root)
    print(f"Results: {output}", flush=True)
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--request", help="JSON model run settings")
    action.add_argument("--resume", help="Unfinished run folder name")
    args = parser.parse_args()
    try:
        if args.resume:
            from .unfinished_runs import saved_request

            folder = PROJECT_ROOT / "model_results" / args.resume
            run_model(saved_request(folder, PROJECT_ROOT), resume_from=folder)
        else:
            run_model(RunRequest(**json.loads(args.request)))
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr, flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
