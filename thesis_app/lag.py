"""On-demand CCF using the numerical routines from Source/lag/calculate_lag.py."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import h5py
import numpy as np
from scipy import stats
from scipy.signal import find_peaks
from scipy.special import betainc

if TYPE_CHECKING:
    from .extractors import extract_emognition_features as common

WINDOW_SEC = 60.0
OVERLAP_SEC = 30.0
SIGNAL_PAIRS = (("IBI", "EDA"), ("IBI", "SKT"), ("EDA", "SKT"))
CASE_LAG_PADTYPE = "line"
CANDIDATE_COUNT = 3


class LagError(RuntimeError):
    """The selected trial/window cannot be analyzed."""


@dataclass(frozen=True)
class Settings:
    sampling_rate_hz: float = 4.0
    max_lag_sec: float = 20.0
    alpha: float = 0.05
    confidence: float = 0.99
    prewhiten: bool = True
    max_ar_order: int = 12


@dataclass
class PeakEstimate:
    candidate_lag_sec: float = math.nan
    peak_corr: float = math.nan
    p_scan_adjusted: float = math.nan
    ci: str = ""
    boundary: bool = False
    ambiguous: bool = False
    error_status: str | None = None
    lags_sec: tuple[float, ...] = ()
    correlations: tuple[float, ...] = ()
    competing_points: tuple[tuple[float, float], ...] = ()


def rank_lag_candidates(peak: PeakEstimate, settings: Settings) -> list[tuple[float, float]]:
    """Rank distinct CCF peaks by signed r, filling short lists with eligible lag points."""
    lags = np.asarray(peak.lags_sec)
    correlations = np.asarray(peak.correlations)
    if not correlations.size:
        return []
    # Padding lets a maximum at either search boundary enter the ranking.
    maxima = find_peaks(np.pad(correlations, 1, constant_values=-np.inf))[0] - 1
    strongest = np.argsort(-correlations, kind="stable")
    ranked_maxima = maxima[np.argsort(-correlations[maxima], kind="stable")]
    chosen = []
    for index in (*ranked_maxima, *strongest):
        if all(abs(lags[index] - lags[other]) * settings.sampling_rate_hz > 1 + 1e-8 for other in chosen):
            chosen.append(index)
            if len(chosen) == CANDIDATE_COUNT:
                break
    return [(float(lags[index]), float(correlations[index]))
            for index in sorted(chosen, key=lambda index: -correlations[index])]


def quadratic_detrend(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float).reshape(-1)
    if len(values) < 8 or not np.isfinite(values).all():
        raise LagError("signal has fewer than 8 finite samples")
    if np.all(values == values[0]):
        raise LagError("signal is constant")
    time = np.linspace(-1.0, 1.0, len(values))
    design = np.column_stack((np.ones(len(values)), time, time * time))
    coefficients, *_ = np.linalg.lstsq(design, values, rcond=None)
    residual = values - design @ coefficients
    scale = float(np.std(residual, ddof=1))
    if not math.isfinite(scale) or scale <= np.finfo(float).eps:
        raise LagError("signal is constant after quadratic detrending")
    return residual / scale


def ar_residuals(values: np.ndarray, order: int) -> tuple[np.ndarray, float, float]:
    """Return time-aligned AR residuals, AIC, and Ljung-Box p-value."""
    values = np.asarray(values, dtype=float)
    n = len(values)
    if order == 0:
        residual = values - np.mean(values)
        sse = float(np.dot(residual, residual))
        full = residual.copy()
    else:
        target = values[order:]
        predictors = np.column_stack(
            [values[order - lag : n - lag] for lag in range(1, order + 1)]
        )
        design = np.column_stack((np.ones(len(target)), predictors))
        coefficients, *_ = np.linalg.lstsq(design, target, rcond=None)
        residual = target - design @ coefficients
        sse = float(np.dot(residual, residual))
        full = np.full(n, np.nan, dtype=float)
        full[order:] = residual
    effective_n = len(residual)
    variance = max(sse / max(effective_n, 1), np.finfo(float).tiny)
    aic = effective_n * math.log(variance) + 2.0 * (order + 1)
    max_test_lag = min(20, max(1, effective_n // 5))
    autocorrelations = []
    denominator = float(np.dot(residual, residual))
    for lag in range(1, max_test_lag + 1):
        numerator = float(np.dot(residual[:-lag], residual[lag:]))
        autocorrelations.append(numerator / denominator if denominator else 0.0)
    q_stat = effective_n * (effective_n + 2.0) * sum(
        rho * rho / (effective_n - lag)
        for lag, rho in enumerate(autocorrelations, start=1)
    )
    degrees = max(1, max_test_lag - order)
    white_p = float(stats.chi2.sf(q_stat, degrees))
    return full, float(aic), white_p


def prewhiten(values: np.ndarray, max_order: int, alpha: float) -> np.ndarray:
    maximum = min(max_order, max(0, len(values) // 10))
    candidates = [ar_residuals(values, order) + (order,) for order in range(maximum + 1)]
    white = [item for item in candidates if item[2] > alpha]
    selected = min(white or candidates, key=lambda item: (item[1], item[3]))
    return selected[0]


def lagged_pair(x: np.ndarray, y: np.ndarray, lag: int) -> tuple[np.ndarray, np.ndarray]:
    # Positive lag: y occurs later than x.
    if lag > 0:
        left, right = x[:-lag], y[lag:]
    elif lag < 0:
        left, right = x[-lag:], y[:lag]
    else:
        left, right = x, y
    finite = np.isfinite(left) & np.isfinite(right)
    return left[finite], right[finite]


def correlation_ci(r: float, n: int, confidence: float) -> str:
    if n <= 3 or not math.isfinite(r):
        return ""
    clipped = float(np.clip(r, -1.0 + 1e-12, 1.0 - 1e-12))
    z_value = float(np.arctanh(clipped))
    critical = float(stats.norm.ppf(0.5 + confidence / 2.0))
    half_width = critical / math.sqrt(n - 3)
    low, high = np.tanh((z_value - half_width, z_value + half_width))
    return f"[{low:.8g},{high:.8g}]"


def prepare_ccf_signal(values: np.ndarray, settings: Settings) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    available = np.flatnonzero(np.isfinite(values))
    if available.size < 8:
        raise LagError("signal has fewer than 8 finite samples")
    # Retain IBI's original time alignment when beat coverage ends inside the window.
    covered = slice(available[0], available[-1] + 1)
    processed = quadratic_detrend(values[covered])
    if settings.prewhiten:
        processed = prewhiten(processed, settings.max_ar_order, settings.alpha)
    aligned = np.full_like(values, np.nan)
    aligned[covered] = processed
    return aligned


def scan_lags(x: np.ndarray, y: np.ndarray, max_lag: int) -> list[tuple[int, float, float, int]]:
    """Scan preprocessed signals and return lag, signed r, two-sided p, and overlap."""
    records = []
    for lag in range(-max_lag, max_lag + 1):
        left, right = lagged_pair(x, y, lag)
        if len(left) < 8 or np.ptp(left) == 0 or np.ptp(right) == 0:
            continue
        left -= left.mean()
        right -= right.mean()
        norm = np.linalg.norm(left) * np.linalg.norm(right)
        if norm > 0:
            correlation = float(np.clip(np.dot(left, right) / norm, -1, 1))
            if math.isfinite(correlation):
                records.append((lag, correlation, len(left)))
    if not records:
        return []
    _, correlations, counts = np.asarray(records).T
    shape = counts / 2 - 1
    # Same two-sided null distribution as scipy.stats.pearsonr.
    p_values = 2 * betainc(shape, shape, (1 - np.abs(correlations)) / 2)
    return [(lag, correlation, float(p_value), n)
            for (lag, correlation, n), p_value in zip(records, p_values, strict=True)]


def estimate_peak(x: np.ndarray, y: np.ndarray, settings: Settings) -> PeakEstimate:
    try:
        x = prepare_ccf_signal(x, settings)
        y = prepare_ccf_signal(y, settings)
    except (LagError, ValueError, np.linalg.LinAlgError) as exc:
        message = str(exc).lower()
        status = "constant_signal" if "constant" in message else "insufficient_data"
        return PeakEstimate(error_status=status)

    max_lag = int(round(settings.max_lag_sec * settings.sampling_rate_hz))
    lag_records = scan_lags(x, y, max_lag)
    if not lag_records:
        return PeakEstimate(error_status="insufficient_data")

    best_index = max(range(len(lag_records)), key=lambda i: abs(lag_records[i][1]))
    best_lag, best_corr, raw_p, sample_count = lag_records[best_index]
    scan_p = min(1.0, raw_p * len(lag_records))

    # A second distant peak within 98% of the selected peak is ambiguous.  The
    # immediate +/- one-sample neighbourhood is treated as the same peak.
    competing_points = tuple(
        (lag / settings.sampling_rate_hz, correlation)
        for lag, correlation, _p, _n in lag_records
        if abs(lag - best_lag) > 1 and abs(correlation) >= 0.98 * abs(best_corr)
    )
    return PeakEstimate(
        candidate_lag_sec=float(best_lag / settings.sampling_rate_hz),
        peak_corr=best_corr,
        p_scan_adjusted=scan_p,
        ci=correlation_ci(best_corr, sample_count, settings.confidence),
        boundary=abs(best_lag) == max_lag,
        ambiguous=bool(competing_points),
        lags_sec=tuple(lag / settings.sampling_rate_hz for lag, *_ in lag_records),
        correlations=tuple(record[1] for record in lag_records),
        competing_points=competing_points,
    )


def benjamini_hochberg(values: Iterable[float]) -> list[float]:
    array = np.asarray(list(values), dtype=float)
    result = np.full(len(array), np.nan, dtype=float)
    finite_indices = np.flatnonzero(np.isfinite(array))
    if not len(finite_indices):
        return result.tolist()
    order = finite_indices[np.argsort(array[finite_indices])]
    m = len(order)
    adjusted_sorted = np.empty(m, dtype=float)
    running = 1.0
    for reverse_rank in range(m - 1, -1, -1):
        rank = reverse_rank + 1
        candidate = array[order[reverse_rank]] * m / rank
        running = min(running, candidate)
        adjusted_sorted[reverse_rank] = min(1.0, running)
    result[order] = adjusted_sorted
    return result.tolist()


def interpolate_ibi(beat_times: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Interpolate intervals in seconds at their beat-pair midpoints."""
    beat_times = np.unique(beat_times[np.isfinite(beat_times)])
    if beat_times.size < 3:
        return np.full_like(grid, np.nan, dtype=float)
    intervals = np.diff(beat_times)
    midpoints = beat_times[:-1] + intervals / 2
    return np.interp(grid, midpoints, intervals, left=np.nan, right=np.nan)


def window_values(
    trial: common.TrialData,
    relative_start: float,
    sampling_rate_hz: float,
) -> dict[str, np.ndarray]:
    from .extractors import extract_emognition_features as common

    relative_end = relative_start + WINDOW_SEC
    start = float(trial.common_start_epoch_s) + relative_start
    end = float(trial.common_start_epoch_s) + relative_end
    if end > float(trial.common_end_epoch_s) + 1e-6:
        raise LagError("window exceeds the common trial duration")
    target_points = int(round(WINDOW_SEC * sampling_rate_hz))
    source_signals = {"EDA": trial.eda, "SKT": trial.temp}
    grid = start + np.arange(target_points) / sampling_rate_hz
    beat_times = trial.bvp.timestamps[trial.ppg_peaks]
    values = {"IBI": interpolate_ibi(beat_times, grid)}
    for name, signal in source_signals.items():
        mask = common.mask_for_window(signal.timestamps, start, end)
        if int(mask.sum()) < 8:
            raise LagError(f"{name} has fewer than 8 samples in the window")
        values[name] = common.resample_for_graph(
            signal.processed[mask],
            signal.sampling_rate_hz,
            sampling_rate_hz,
            target_points,
        )
    return values


@dataclass(frozen=True)
class PairAnalysis:
    peak: PeakEstimate
    adjusted_p: float
    status: str


def analyse_window(trial: common.TrialData, start: float, settings: Settings = Settings()):
    values = window_values(trial, start, settings.sampling_rate_hz)
    estimates = [
        estimate_peak(values[x], values[y], settings)
        for x, y in SIGNAL_PAIRS
    ]
    adjusted = benjamini_hochberg(item.p_scan_adjusted for item in estimates)
    pairs = {}
    for pair, peak, p_value in zip(SIGNAL_PAIRS, estimates, adjusted, strict=True):
        if peak.error_status:
            status = peak.error_status
        elif peak.boundary:
            status = "boundary_peak"
        elif peak.ambiguous:
            status = "ambiguous_peak"
        elif not math.isfinite(p_value) or p_value > settings.alpha:
            status = "insignificant"
        else:
            status = "valid"
        pairs[pair] = PairAnalysis(peak, p_value, status)
    return values, pairs


def load_trial(dataset_key: str, hdf: h5py.File, person: str, trial: str | int) -> common.TrialData:
    from .extractors import extract_case_features as case
    from .extractors import extract_deap_features as deap
    from .extractors import extract_emognition_features as common

    audit = common.Audit()
    if dataset_key == "deap":
        data = np.asarray(hdf[f"participants/{person}/signals"][trial], dtype=float)
        return deap.process_deap_trial(data, audit)
    if dataset_key == "case":
        participant = hdf[f"participants/{person}"]
        physiological, _, indices = case.validate_participant(participant)
        return case.process_case_trial(physiological, hdf[trial], indices, audit, padtype=CASE_LAG_PADTYPE)
    phase = hdf.get(f"{trial}/phases/STIMULUS")
    if phase is None or not phase.attrs.get("available", False) or "signals" not in phase:
        raise LagError("No stimulus signals are available for this trial.")
    return common.process_trial(phase["signals"], audit)


def window_starts(trial: common.TrialData) -> list[float]:
    from .extractors import extract_emognition_features as common

    setting = common.WindowSetting(WINDOW_SEC, OVERLAP_SEC)
    return list(common.window_starts(trial.common_duration_sec, setting))
