"""Read trial signals and annotations from the app's HDF5 formats."""

import json
import math
from dataclasses import dataclass

import h5py
import numpy as np


@dataclass(frozen=True)
class Channel:
    name: str
    units: str
    path: str
    column: int
    rows: slice


@dataclass(frozen=True)
class Signal:
    time: np.ndarray
    values: np.ndarray
    rate: float
    regular: bool
    units: str

    @property
    def duration(self) -> float:
        if not self.time.size:
            return 0.0
        dt = 1 / self.rate if self.regular and self.rate > 0 else 0
        return float(self.time[-1] + dt)


@dataclass(frozen=True)
class Windows:
    length: float
    step: float
    count: int

    @classmethod
    def create(cls, duration: float, length: float, overlap: float):
        if not math.isfinite(length) or not math.isfinite(overlap) or not 0 <= overlap < length:
            raise ValueError("Enter a positive window length and an overlap from zero up to the length.")
        step = length - overlap
        if length > duration + 1e-9:
            raise ValueError(f"Window length exceeds the available {duration:.3f} s.")
        count = (duration - length) / step
        if not math.isfinite(count) or count >= 1_000_000:
            raise ValueError("Increase the step between windows to generate fewer than one million windows.")
        return cls(length, step, max(1, math.floor(count + 1e-9) + 1))

    def bounds(self, index: int) -> tuple[float, float]:
        start = index * self.step
        return start, start + self.length


def text_value(value) -> str:
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def trials(hdf: h5py.File, key: str, person: str) -> dict[str, str | int]:
    if key == "deap":
        return {f"Experiment {number:02d}": row for row, number in enumerate(hdf["experiment_ids"][:])}
    groups = hdf[f"participants/{person}/trials"]
    ordered = sorted(groups.values(), key=lambda group: group.attrs["movie_order_index"])
    if key == "case":
        return {f"Video {group.attrs['video_id']:02d} · {group.attrs['video_label']}":
                group.name for group in ordered}
    return {group.attrs["emotion"].replace("_", " ").title(): group.name for group in ordered}


def phases(hdf: h5py.File, key: str, trial: str | int) -> list[str]:
    if key == "emognition":
        groups = hdf[f"{trial}/phases"]
        return [phase for phase in ("STIMULUS", "QUESTIONNAIRES", "WASHOUT")
                if phase in groups and "signals" in groups[phase] and len(groups[phase]["signals"])]
    if key == "case":
        return ["Stimulus", "Baseline"] if hdf[trial].attrs["baseline_available"] else ["Stimulus"]
    return ["Stimulus", "Baseline", "Full trial"]


def channels(hdf: h5py.File, key: str, person: str, trial: str | int, phase: str) -> list[Channel]:
    if key == "deap":
        baseline = int(hdf.attrs["baseline_samples"])
        rows = {"Stimulus": slice(baseline, None), "Baseline": slice(0, baseline), "Full trial": slice(None)}
        return [Channel(text_value(name), "dataset units", f"/participants/{person}/signals", column, rows[phase])
                for column, name in enumerate(hdf["channel_names"][:])]

    groups = {}
    if key == "emognition":
        for name, group in hdf[f"{trial}/phases/{phase}/signals"].items():
            groups[name] = group, slice(None)
    else:
        attrs = hdf[trial].attrs
        prefix = "baseline_" if phase == "Baseline" else ""
        for name, index in (("physiological", "physio"), ("annotations", "annotation")):
            group = hdf[f"participants/{person}/recordings/{name}"]
            groups[name] = group, slice(int(attrs[f"{prefix}{index}_start"]), int(attrs[f"{prefix}{index}_stop"]))

    result = []
    for name, (group, rows) in groups.items():
        names = json.loads(group.attrs["channel_names_json"])
        units = json.loads(group.attrs["units_json"])
        if rows.start is not None and rows.start >= rows.stop:
            continue
        for index, (channel, unit) in enumerate(zip(names, units)):
            if key == "emognition":
                label = name if len(names) == 1 else f"{name} · {channel}"
            else:
                label = channel if name == "physiological" else f"Joystick · {channel.title()}"
            result.append(Channel(label, unit, group.name, index, rows))
    return result


def read_signal(hdf: h5py.File, key: str, trial: str | int, channel: Channel) -> Signal:
    group = hdf[channel.path]
    if key == "deap":
        rate = float(hdf.attrs["sample_rate_hz"])
        values = group[trial, channel.column, channel.rows]
        return Signal(np.arange(len(values)) / rate, values, rate, True, channel.units)

    time = group["timestamps_relative_s"][channel.rows]
    values = group["values"][channel.rows, channel.column]
    if time.size:
        time -= time[0]
    regular = bool(group.attrs["regular_sampling"])
    rate_key = "nominal_sampling_rate_hz" if regular else "estimated_sampling_rate_hz"
    return Signal(time, values, float(group.attrs[rate_key]), regular, channel.units)


def trial_labels(hdf: h5py.File, key: str, person: str, trial: str | int) -> str:
    if key == "deap":
        group = hdf[f"participants/{person}"]
        ratings = [f"{text_value(name).title()}  {value:.2f}"
                   for name, value in zip(hdf["rating_names"][:], group["ratings"][trial])]
        return (f"Video / experiment {hdf['experiment_ids'][trial]}  ·  "
                f"Presentation order {group['presentation_trials'][trial]}\n"
                "Video emotion category unavailable in DEAP\n"
                "Audited participant ratings (1–9)   " + "   |   ".join(ratings))

    group = hdf[trial]
    attrs = group.attrs
    emotion = attrs["emotion"].replace("_", " ").title()
    if key == "case":
        return (f"Video {attrs['video_id']}  ·  {attrs['video_label']}  ·  "
                f"Target emotion / condition  {emotion}\n"
                f"CASE joystick trial medians (0.5–9.5)   Valence  {attrs['case_valence_median']:.2f}"
                f"   |   Arousal  {attrs['case_arousal_median']:.2f}\n"
                f"Mapped to SAM scale (1–9)   Valence  {attrs['sam_valence']:.2f}"
                f"   |   Arousal  {attrs['sam_arousal']:.2f}")

    emotion_ratings = [f"{name.replace('_', ' ').title()}  {text_value(value[()])}"
                       for name, value in group["emotion_ratings"].items()]
    return (f"Video target emotion / condition  {emotion}\n"
            f"SAM (1–9)   Valence  {attrs['sam_valence']}   |   Arousal  {attrs['sam_arousal']}"
            f"   |   Motivation  {attrs['sam_motivation']}\n"
            "Self-reported emotion ratings   " + "   |   ".join(emotion_ratings))
