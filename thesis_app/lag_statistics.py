"""Read and summarize prepared lag observations independently of the GUI."""

import csv
import math
from collections import Counter
from dataclasses import dataclass
from itertools import permutations
from statistics import mean

from .lag import SIGNAL_PAIRS
from .lag_export import HEADERS
from .preparation import DATASETS

STATUS_LABELS = {
    "insignificant": "Insignificant",
    "ambiguous_peak": "Ambiguous",
    "boundary_peak": "Boundary",
    "valid": "Valid",
    "constant_signal": "Constant signal",
    "insufficient_data": "Insufficient data",
    "window_error": "Window error",
}
SIGNALS = tuple(dict.fromkeys(signal for pair in SIGNAL_PAIRS for signal in pair))


@dataclass(frozen=True)
class LagObservation:
    dataset: str
    subject: int
    trial: int
    window: int
    trial_type: str
    neutral: bool
    pair: tuple[str, str]
    status: str
    seconds: float | None

    @property
    def window_key(self):
        return (self.dataset, self.subject, self.trial, self.window)


def load_lag_data(path) -> list[LagObservation]:
    observations = []
    dataset_keys = {dataset.key for dataset in DATASETS}
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not set(HEADERS).issubset(reader.fieldnames or ()):
            raise ValueError(f"{path.name} is missing the required lag columns.")
        for row in reader:
            try:
                pair = (row["signal_X"], row["signal_Y"])
                status = row["status"]
                dataset, trial_type = row["dataset"], row["trial_type"]
                neutral = row["neutral"].strip().lower()
                seconds = float(row["lag_sec"]) if status == "valid" else None
                if (dataset not in dataset_keys or not trial_type or neutral not in {"true", "false"}
                        or pair not in SIGNAL_PAIRS or status not in STATUS_LABELS):
                    raise ValueError("Unknown lag classification")
                if seconds is not None and not math.isfinite(seconds):
                    raise ValueError("Nonfinite accepted lag")
                observations.append(LagObservation(
                    dataset, int(row["subject"]), int(row["trial"]), int(row["window"]),
                    trial_type, neutral == "true", pair, status, seconds,
                ))
            except (TypeError, ValueError, AttributeError) as error:
                raise ValueError(f"Invalid lag observation on CSV line {reader.line_num}.") from error
    if not observations:
        raise ValueError(f"{path.name} contains no lag observations.")
    return observations


@dataclass(frozen=True)
class PairSummary:
    counts: Counter
    average_seconds: float | None

    @property
    def total(self) -> int:
        return sum(self.counts.values())


def summarize(observations: list[LagObservation]) -> dict[tuple[str, str], PairSummary]:
    counts = {pair: Counter() for pair in SIGNAL_PAIRS}
    accepted = {pair: [] for pair in SIGNAL_PAIRS}
    for row in observations:
        counts[row.pair][row.status] += 1
        if row.seconds is not None and row.status == "valid":
            accepted[row.pair].append(row.seconds)
    return {pair: PairSummary(counts[pair], mean(accepted[pair]) if accepted[pair] else None)
            for pair in SIGNAL_PAIRS}


def lead_direction(pair, seconds):
    if seconds is None or math.isclose(seconds, 0, abs_tol=1e-9):
        return None
    return pair if seconds > 0 else pair[::-1]


def overall_order(results) -> str:
    if any(result.average_seconds is None for result in results.values()):
        return "Insufficient valid pairs to determine an order"
    directions = [lead_direction(pair, result.average_seconds) for pair, result in results.items()]
    directions = [direction for direction in directions if direction is not None]
    orders = [order for order in permutations(SIGNALS)
              if all(order.index(first) < order.index(second) for first, second in directions)]
    if len(orders) == 1:
        return " → ".join(orders[0])
    if not orders:
        return "Pair directions form a cycle"
    return "Pair directions do not establish a unique order"
