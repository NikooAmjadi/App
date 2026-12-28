from __future__ import annotations

from functools import lru_cache
from typing import Any

import h5py
import numpy as np
from sklearn.base import BaseEstimator

from thesis_app.model_graph_input import graph_window_rows
from thesis_app.vg_cache import read_binary_layers
from thesis_app.weighted_graph import MODALITIES, below_threshold_edges, build_multilayer_graph
from thesis_app.weighted_vg_cache import read_weighted_graph

from ..errors import ExperimentError


GRAPH_SAMPLE_COLUMN = "__graph_sample_number"


# شناسه داده را برای یافتن داده‌های گرافی آماده می‌کند.
def _dataset_key(input_id: str | None) -> str:
    normalized = (input_id or "").strip().lower()
    for key in ("emognition", "case", "deap"):
        if key in normalized:
            return key
    raise ExperimentError(
        "GCN/GAT raw graph input requires an input filename containing "
        "'emognition', 'case', or 'deap'"
    )


# خانواده ویژگی دیدپذیری را از نمایش انتخاب‌شده مشخص می‌کند.
def _visibility_family(representation: str) -> str:
    families = set(representation.split("+"))
    return "nvg" if "nvg" in families else "hvg"


# آرایه‌های مرجع گراف را برای داده ورودی آماده می‌کند.
@lru_cache(maxsize=2048)
def _reference_graph_arrays(
    dataset_name: str,
    source_path: str,
    sample_number: int,
    family: str,
    visibility_weight_threshold: float,
    cross_weight_threshold: float,
    graph_cache_type: str = "binary",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert the selected cached graph into the estimator's tensor contract."""
    cache, rows = graph_window_rows(source_path, dataset_name, graph_cache_type)
    if not 1 <= sample_number <= len(rows):
        raise ExperimentError(f"Invalid graph sample number {sample_number}")
    row = int(rows[sample_number - 1])
    if graph_cache_type == "weighted":
        graph = read_weighted_graph(cache, row, family)
        graph.remove_edges_from(below_threshold_edges(graph, visibility_weight_threshold, cross_weight_threshold))
    else:
        with h5py.File(cache, "r") as file:
            graph = build_multilayer_graph(read_binary_layers(file, row, family), family, 0.0, weighted=False)

    times = [attributes["time_seconds"] for _, attributes in graph.nodes(data=True)]
    origin = min(times)
    duration = max(max(times) - origin, 1.0)
    ordered_nodes = sorted(graph)
    nodes = [
        [
            graph.nodes[node]["scaled_value"],
            (graph.nodes[node]["time_seconds"] - origin) / duration,
            *(float(graph.nodes[node]["modality"] == name) for name in MODALITIES),
        ]
        for node in ordered_nodes
    ]
    edges = []
    weights = []
    for left, right, attributes in graph.edges(data=True):
        edges.extend(((left, right), (right, left)))
        weights.extend((attributes["weight"], attributes["weight"]))
    return (
        np.asarray(nodes, dtype=np.float32),
        np.asarray(edges, dtype=np.int64).T,
        np.asarray(weights, dtype=np.float32),
    )


class GraphEstimator(BaseEstimator):
    """GCN/GAT over cached binary or weighted visibility graphs."""

    # تنظیمات مدل گرافی را نگه می‌دارد.
    def __init__(
        self,
        model_name: str,
        node_groups: tuple[tuple[int, ...], ...],
        representation: str = "hvg",
        dataset_name: str | None = None,
        source_path: str | None = None,
        task_kind: str = "binary",
        class_count: int = 2,
        hidden_channels: int = 32,
        heads: int = 2,
        dropout: float = 0.2,
        learning_rate: float = 1e-3,
        weight_decay: float = 0.0,
        epochs: int = 100,
        min_epochs: int = 5,
        patience: int = 30,
        min_delta: float = 1e-5,
        batch_size: int = 32,
        eval_batch_size: int = 128,
        device: str = "auto",
        random_state: int = 42,
        visibility_weight_threshold: float = 0.5,
        cross_weight_threshold: float = 0.5,
        graph_cache_type: str = "binary",
    ):
        self.model_name = model_name
        self.node_groups = node_groups
        self.representation = representation
        self.dataset_name = dataset_name
        self.source_path = source_path
        self.task_kind = task_kind
        self.class_count = class_count
        self.hidden_channels = hidden_channels
        self.heads = heads
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.min_epochs = min_epochs
        self.patience = patience
        self.min_delta = min_delta
        self.batch_size = batch_size
        self.eval_batch_size = eval_batch_size
        self.device = device
        self.random_state = random_state
        self.visibility_weight_threshold = visibility_weight_threshold
        self.cross_weight_threshold = cross_weight_threshold
        self.graph_cache_type = graph_cache_type

    # کتابخانه‌های لازم برای مدل گرافی را بارگذاری می‌کند.
    @staticmethod
    def _dependencies() -> tuple[Any, ...]:
        try:
            import torch
            from torch import nn
            from torch.optim import Adam
            from torch_geometric.data import Data
            from torch_geometric.loader import DataLoader
            from torch_geometric.nn import GATConv, GCNConv, global_mean_pool
        except ModuleNotFoundError as exc:
            raise ExperimentError("torch and torch-geometric are required for GCN/GAT") from exc
        return torch, nn, Adam, Data, DataLoader, GATConv, GCNConv, global_mean_pool

    # دستگاه محاسباتی مدل را انتخاب می‌کند.
    def _device(self, torch: Any) -> Any:
        if self.device == "cuda" and not torch.cuda.is_available():
            raise ExperimentError("graph_device='cuda' but CUDA is unavailable")
        use_cuda = self.device == "cuda" or (self.device == "auto" and torch.cuda.is_available())
        return torch.device("cuda" if use_cuda else "cpu")

    # نمونه‌های ورودی را به گراف‌های قابل آموزش تبدیل می‌کند.
    def _graphs(self, X: Any, y: Any | None = None) -> list[Any]:
        torch, _, _, Data, _, _, _, _ = self._dependencies()
        if not hasattr(X, "columns") or GRAPH_SAMPLE_COLUMN not in X.columns:
            raise ExperimentError(
                f"GCN/GAT input must contain the raw-window locator {GRAPH_SAMPLE_COLUMN!r}"
            )
        dataset = _dataset_key(self.dataset_name)
        if not self.source_path:
            raise ExperimentError("GCN/GAT raw graph input requires its source CSV path")
        family = _visibility_family(self.representation)
        sample_numbers = np.asarray(X[GRAPH_SAMPLE_COLUMN], dtype=int)
        labels = None if y is None else np.asarray(y)
        graphs = []
        for row_index, sample_number in enumerate(sample_numbers):
            nodes, edges, weights = _reference_graph_arrays(
                dataset,
                self.source_path,
                int(sample_number),
                family,
                float(self.visibility_weight_threshold),
                float(self.cross_weight_threshold),
                self.graph_cache_type,
            )
            kwargs: dict[str, Any] = {
                "x": torch.tensor(nodes, dtype=torch.float32),
                "edge_index": torch.tensor(edges, dtype=torch.long),
                "edge_weight": torch.tensor(weights, dtype=torch.float32),
                "edge_attr": torch.tensor(weights[:, None], dtype=torch.float32),
            }
            if labels is not None:
                dtype = torch.float32 if self.task_kind == "regression" else torch.long
                kwargs["y"] = torch.tensor([labels[row_index]], dtype=dtype)
            graphs.append(Data(**kwargs))
        return graphs

    # شبکه عصبی گرافی را می‌سازد.
    def _make_model(self, in_channels: int) -> Any:
        torch, nn, _, _, _, GATConv, GCNConv, global_mean_pool = self._dependencies()
        hidden = self.hidden_channels
        output_count = 1 if self.task_kind == "regression" else self.class_count
        dropout = self.dropout
        model_name = self.model_name
        heads = self.heads

        class Network(nn.Module):
            # لایه‌های شبکه گرافی را ایجاد می‌کند.
            def __init__(self) -> None:
                super().__init__()
                if model_name == "gcn":
                    self.conv1 = GCNConv(in_channels, hidden)
                    self.conv2 = GCNConv(hidden, hidden)
                    final_width = hidden
                else:
                    self.conv1 = GATConv(
                        in_channels,
                        hidden,
                        heads=heads,
                        concat=True,
                        dropout=dropout,
                        edge_dim=1,
                    )
                    self.conv2 = GATConv(
                        hidden * heads,
                        hidden,
                        heads=1,
                        concat=False,
                        dropout=dropout,
                        edge_dim=1,
                    )
                    final_width = hidden
                self.norm1 = nn.LayerNorm(hidden * heads if model_name == "gat" else hidden)
                self.norm2 = nn.LayerNorm(final_width)
                self.output = nn.Linear(final_width, output_count)

            # داده گراف را از لایه‌های شبکه عبور می‌دهد.
            def forward(self, batch: Any) -> Any:
                if model_name == "gcn":
                    x = self.conv1(batch.x, batch.edge_index, batch.edge_weight)
                else:
                    x = self.conv1(batch.x, batch.edge_index, batch.edge_attr)
                x = self.norm1(x)
                x = torch.relu(x)
                x = torch.dropout(x, dropout, self.training)
                if model_name == "gcn":
                    x = self.conv2(x, batch.edge_index, batch.edge_weight)
                else:
                    x = self.conv2(x, batch.edge_index, batch.edge_attr)
                x = self.norm2(x)
                x = torch.relu(x)
                pooled = global_mean_pool(x, batch.batch)
                return self.output(pooled)

        return Network()

    # مدل گرافی را آموزش می‌دهد و تعداد دوره‌ها را با اعتبارسنجی انتخاب می‌کند.
    def fit(self, X: Any, y: Any, groups: Any | None = None) -> "GraphEstimator":
        torch, nn, Adam, _, DataLoader, _, _, _ = self._dependencies()
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)
        self.device_ = self._device(torch)
        labels = np.asarray(y)
        graphs = self._graphs(X, labels)
        generator = torch.Generator().manual_seed(self.random_state)

        # تابع خطای مناسب نوع مسئله و برچسب‌ها را می‌سازد.
        def criterion_for(selected_labels: np.ndarray) -> Any:
            if self.task_kind == "regression":
                return nn.MSELoss()
            counts = np.bincount(selected_labels.astype(int), minlength=self.class_count)
            if np.any(counts == 0):
                raise ExperimentError("Graph training data is missing a configured class")
            weights = len(selected_labels) / (self.class_count * counts.astype(float))
            return nn.CrossEntropyLoss(
                weight=torch.tensor(weights, dtype=torch.float32, device=self.device_)
            )

        train_indices = np.arange(len(labels))
        validation_indices = np.array([], dtype=int)
        if groups is not None and len(np.unique(groups)) >= 3:
            unique_groups = np.unique(np.asarray(groups))
            random = np.random.default_rng(self.random_state)
            random.shuffle(unique_groups)
            validation_count = max(1, int(round(0.2 * len(unique_groups))))
            candidate = np.isin(np.asarray(groups), unique_groups[:validation_count])
            proposed_train = np.flatnonzero(~candidate)
            proposed_validation = np.flatnonzero(candidate)
            class_ok = (
                self.task_kind == "regression"
                or (
                    np.unique(labels[proposed_train]).size == self.class_count
                    and np.unique(labels[proposed_validation]).size == self.class_count
                )
            )
            if class_ok:
                train_indices, validation_indices = proposed_train, proposed_validation

        selection_graphs = [graphs[index] for index in train_indices]
        selection_loader = DataLoader(
            selection_graphs,
            batch_size=self.batch_size,
            shuffle=True,
            generator=generator,
            num_workers=0,
        )
        validation_loader = (
            DataLoader(
                [graphs[index] for index in validation_indices],
                batch_size=self.eval_batch_size,
                shuffle=False,
                num_workers=0,
            )
            if len(validation_indices)
            else None
        )
        selection_criterion = criterion_for(labels[train_indices])
        selection_model = self._make_model(int(graphs[0].x.shape[1])).to(self.device_)
        optimizer = Adam(
            selection_model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        best_epoch = self.epochs
        best_loss = float("inf")
        stale = 0
        for epoch in range(1, self.epochs + 1):
            selection_model.train()
            for batch in selection_loader:
                batch = batch.to(self.device_)
                optimizer.zero_grad(set_to_none=True)
                output = selection_model(batch)
                loss = (
                    selection_criterion(output.reshape(-1), batch.y.reshape(-1))
                    if self.task_kind == "regression"
                    else selection_criterion(output, batch.y.reshape(-1))
                )
                loss.backward()
                optimizer.step()
            if validation_loader is None:
                continue
            selection_model.eval()
            total_loss = 0.0
            total_samples = 0
            with torch.no_grad():
                for batch in validation_loader:
                    batch = batch.to(self.device_)
                    output = selection_model(batch)
                    loss = (
                        selection_criterion(output.reshape(-1), batch.y.reshape(-1))
                        if self.task_kind == "regression"
                        else selection_criterion(output, batch.y.reshape(-1))
                    )
                    total_loss += float(loss.item()) * int(batch.num_graphs)
                    total_samples += int(batch.num_graphs)
            validation_loss = total_loss / total_samples
            if epoch >= self.min_epochs and validation_loss < best_loss - self.min_delta:
                best_loss = validation_loss
                best_epoch = epoch
                stale = 0
            elif epoch >= self.min_epochs:
                stale += 1
            if stale >= self.patience:
                break

        # Refit on every training sample for the selected number of epochs.
        torch.manual_seed(self.random_state)
        self.model_ = self._make_model(int(graphs[0].x.shape[1])).to(self.device_)
        full_criterion = criterion_for(labels)
        full_optimizer = Adam(
            self.model_.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        full_loader = DataLoader(
            graphs,
            batch_size=self.batch_size,
            shuffle=True,
            generator=torch.Generator().manual_seed(self.random_state),
            num_workers=0,
        )
        for _ in range(best_epoch):
            self.model_.train()
            for batch in full_loader:
                batch = batch.to(self.device_)
                full_optimizer.zero_grad(set_to_none=True)
                output = self.model_(batch)
                loss = (
                    full_criterion(output.reshape(-1), batch.y.reshape(-1))
                    if self.task_kind == "regression"
                    else full_criterion(output, batch.y.reshape(-1))
                )
                loss.backward()
                full_optimizer.step()
        self.best_epoch_ = best_epoch
        if self.task_kind != "regression":
            self.classes_ = np.arange(self.class_count)
        return self

    # خروجی خام مدل گرافی را محاسبه می‌کند.
    def _raw(self, X: Any) -> np.ndarray:
        torch, _, _, _, DataLoader, _, _, _ = self._dependencies()
        loader = DataLoader(self._graphs(X), batch_size=self.eval_batch_size, shuffle=False, num_workers=0)
        outputs: list[np.ndarray] = []
        self.model_.eval()
        with torch.no_grad():
            for batch in loader:
                outputs.append(self.model_(batch.to(self.device_)).cpu().numpy())
        return np.concatenate(outputs)

    # پیش‌بینی نهایی مدل گرافی را برمی‌گرداند.
    def predict(self, X: Any) -> np.ndarray:
        raw = self._raw(X)
        return raw.reshape(-1) if self.task_kind == "regression" else raw.argmax(axis=1)

    # احتمال کلاس‌ها را از خروجی مدل گرافی می‌سازد.
    def predict_proba(self, X: Any) -> np.ndarray:
        if self.task_kind == "regression":
            raise AttributeError("Regression graph models do not expose probabilities")
        raw = self._raw(X)
        shifted = raw - raw.max(axis=1, keepdims=True)
        exponent = np.exp(shifted)
        return exponent / exponent.sum(axis=1, keepdims=True)


# ویژگی‌های هر حسگر را به جایگاه‌های گره گراف نگاشت می‌کند.
def graph_node_groups(
    features: list[str],
    representation: str,
    node_tokens: tuple[str, ...],
    node_aliases: dict[str, str] | None = None,
) -> tuple[tuple[int, ...], ...]:
    """Align HC/NVG/HVG descriptors into one node per physiological signal.

    Slots are keyed by both feature family and descriptor name, so combined
    feature representations remain unambiguous. Missing slots are represented by -1;
    GraphEstimator supplies zero plus an explicit presence mask for them.
    """
    if not node_tokens:
        raise ExperimentError("At least one graph node token is required")
    aliases = node_aliases or {}
    allowed_families = set(representation.split("+"))
    mappings: dict[str, dict[str, int]] = {token: {} for token in node_tokens}
    assigned: set[int] = set()

    for index, feature in enumerate(features):
        parts = feature.split("_", 2)
        if len(parts) != 3:
            raise ExperimentError(
                f"Graph feature {feature!r} must follow family_signal_descriptor naming"
            )
        family, raw_sensor, descriptor = parts
        sensor = aliases.get(raw_sensor, raw_sensor)
        if family not in allowed_families:
            raise ExperimentError(
                f"Feature {feature!r} is outside representation {representation!r}"
            )
        if sensor not in mappings:
            raise ExperimentError(
                f"Feature {feature!r} maps to unknown graph sensor {sensor!r}"
            )
        slot = f"{family}::{descriptor}"
        if slot in mappings[sensor]:
            raise ExperimentError(
                f"Duplicate graph descriptor slot {slot!r} for sensor {sensor!r}"
            )
        mappings[sensor][slot] = index
        assigned.add(index)

    if assigned != set(range(len(features))):
        raise ExperimentError("Not every selected feature was assigned to a graph node")
    empty = [token for token, mapping in mappings.items() if not mapping]
    if empty:
        raise ExperimentError(f"Graph sensors have no selected features: {empty}")

    slots = sorted(set().union(*(set(mapping) for mapping in mappings.values())))
    return tuple(
        tuple(mappings[token].get(slot, -1) for slot in slots)
        for token in node_tokens
    )
