"""Build or reuse thesis feature CSVs for one window setting."""

import csv
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from .feature_aggregation import FEATURE_COUNTS, publish_aggregate
from .preparation import DATASETS, Dataset, check_output, publish_output, run_worker

EXTRACTORS = Path(__file__).resolve().parent / "extractors"
WINDOW_SECONDS = (15, 30, 45, 60)
OVERLAP_PERCENT = (12.5, 25, 50)


@dataclass(frozen=True)
class FeatureSetting:
    window: int
    percent: float

    def __post_init__(self) -> None:
        if self.window not in WINDOW_SECONDS or self.percent not in OVERLAP_PERCENT:
            raise ValueError("Choose a supported window length and overlap percentage.")

    @property
    def overlap(self) -> float:
        return self.window * self.percent / 100

    def path(self, folder: Path, dataset: Dataset) -> Path:
        overlap = f"{self.overlap:g}".replace(".", "p")
        return folder / f"{dataset.key}_features_w{self.window}_o{overlap}.csv"

    def aggregate_path(self, folder: Path, dataset: Dataset) -> Path:
        windowed = self.path(folder, dataset)
        return windowed.with_name(f"{windowed.stem}_aggregated.csv")


def validate_csv(path: Path, setting: FeatureSetting) -> None:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.reader(stream, strict=True)
        header = next(reader, [])
        if not {"subject_id", "window_id", "window_size_sec", "overlap_sec"} <= set(header):
            raise ValueError("Feature CSV is missing required columns.")
        if len(set(header)) != len(header) or any(
            sum(name.startswith(prefix) for name in header) != count
            for prefix, count in FEATURE_COUNTS.items()
        ):
            raise ValueError("Feature CSV does not match the thesis feature schema.")
        window_column = header.index("window_size_sec")
        overlap_column = header.index("overlap_sec")
        row_count = 0
        for row_count, row in enumerate(reader, 1):
            if (len(row) != len(header) or float(row[window_column]) != setting.window
                    or float(row[overlap_column]) != setting.overlap):
                raise ValueError(f"Invalid columns or window setting on CSV row {row_count + 1}.")
        if not row_count:
            raise ValueError("Feature CSV has no data rows.")


def extractor_inputs(dataset: Dataset, root: Path) -> list[str]:
    source = dataset.output_path(root)
    if not source.is_file():
        raise FileNotFoundError(f"Prepare {source.name} from the main menu first.")
    check_output(dataset, source)
    return ["--input-hdf5", str(source)]


def build_feature_files(root: Path, setting: FeatureSetting, emit: Callable[[str], None]) -> bool:
    root = root.resolve()
    folder = root / "data"
    complete = True
    for dataset in DATASETS:
        output = setting.path(folder, dataset)
        try:
            if output.exists():
                try:
                    validate_csv(output, setting)
                except (OSError, ValueError, csv.Error) as error:
                    raise ValueError(f"Move the invalid existing file before retrying: {output}. {error}") from error
                emit(f"{dataset.name}: using existing {output.name}.")
            else:
                extract_windows(dataset, root, output, setting, emit)
                emit(f"{dataset.name}: ready at {output}.")
            aggregate = setting.aggregate_path(folder, dataset)
            if publish_aggregate(output, aggregate):
                emit(f"{dataset.name}: ready at {aggregate}.")
            else:
                emit(f"{dataset.name}: using existing {aggregate.name}.")
        except Exception as error:
            complete = False
            emit(f"{dataset.name}: {error}")
    return complete


def extract_windows(
    dataset: Dataset, root: Path, output: Path, setting: FeatureSetting, emit: Callable[[str], None],
) -> None:
    inputs = extractor_inputs(dataset, root)
    output.parent.mkdir(parents=True, exist_ok=True)
    emit(f"{dataset.name}: building {output.name}.")
    with TemporaryDirectory(prefix=f".{dataset.key}-features-", dir=output.parent) as directory:
        work = Path(directory)
        run_worker([
            str(EXTRACTORS / f"extract_{dataset.key}_features.py"), *inputs,
            "--setting", f"{setting.window}:{setting.overlap:g}",
            "--output-dir", str(work),
        ], emit)
        csv_path = work / output.name
        validate_csv(csv_path, setting)
        try:
            publish_output(csv_path, output)
        except FileExistsError:
            validate_csv(output, setting)
