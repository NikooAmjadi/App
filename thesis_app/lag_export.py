"""Prepare trial-labeled lag results from the app's HDF5 datasets."""

import csv
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.sax.saxutils import escape
from zipfile import ZIP_DEFLATED, ZipFile

import h5py
import numpy as np

from . import lag
from .preparation import DATASETS, check_output
from .vg_cache import participant_trials

HEADERS = (
    "dataset", "subject", "trial", "window", "start", "end", "signal_X", "signal_Y", "lag_sec",
    "peak_corr", "p_value", "CI", "status", "neutral", "candidate_lag_sec", "trial_type",
)


def trial_is_neutral(key, participant, trial, emotion):
    if emotion.strip().upper() in {"NEUTRAL", "BASELINE"}:
        return True
    if key == "deap":
        valence, arousal = participant["ratings"][int(trial) - 1, :2]
    elif key == "case":
        from .extractors import extract_case_features as case

        try:
            valence, arousal, *_ = case.trial_labels(participant["recordings/annotations"],
                                                    participant["trials"][trial])
        except case.CaseExtractionError:
            return False
    else:
        attrs = participant["trials"][trial].attrs
        valence, arousal = attrs.get("sam_valence", math.nan), attrs.get("sam_arousal", math.nan)
    return bool(4 <= valence <= 6 and 4 <= arousal <= 6)


def iter_lag_rows(root, settings, progress):
    from .extractors import extract_emognition_features as common

    for dataset in DATASETS:
        path = dataset.output_path(root)
        audit = common.Audit()
        with h5py.File(path, "r") as hdf:
            participants = hdf["participants"]
            for position, subject in enumerate(common.ordered_participants(participants), 1):
                progress(f"{dataset.name} · participant {position}/{len(participants)}")
                participant = participants[subject]
                for (person, trial_id, emotion, order), trial, _ in participant_trials(
                    dataset.key, path, participant, audit, case_padtype=lag.CASE_LAG_PADTYPE,
                ):
                    subject_id = int(person)
                    trial_type = emotion.strip().upper() or "UNLABELED"
                    neutral = trial_is_neutral(dataset.key, participant, trial_id, emotion)
                    trial_number = int(trial_id) if dataset.key == "deap" else order
                    for window, start in enumerate(lag.window_starts(trial)):
                        try:
                            _, results = lag.analyse_window(trial, start, settings)
                        except (lag.LagError, ValueError, np.linalg.LinAlgError):
                            results = dict.fromkeys(lag.SIGNAL_PAIRS)
                        for (x, y), result in results.items():
                            prefix = (dataset.key, subject_id, trial_number, window, start, start + lag.WINDOW_SEC, x, y)
                            if result is None:
                                yield (*prefix, None, None, None, None, "window_error", neutral, None, trial_type)
                                continue
                            peak = result.peak
                            candidate = peak.candidate_lag_sec
                            yield (*prefix, candidate if result.status == "valid" else None,
                                   peak.peak_corr, result.adjusted_p, peak.ci or None,
                                   result.status, neutral, candidate, trial_type)
        progress(f"{dataset.name} · {len(audit.skipped_trials):,} trials skipped during preprocessing")


# The export is a flat, typed worksheet. Package it with the Python standard
# library so the desktop app can save it without Excel or the Codex runtime.
SHEET_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
OFFICE_REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PACKAGE_REL = "http://schemas.openxmlformats.org/package/2006/relationships"
CONTENT_TYPES = """<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
<Default Extension="xml" ContentType="application/xml"/>
<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>
<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
</Types>"""


def cell_xml(address, value):
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return ""
    if isinstance(value, bool):
        return f'<c r="{address}" t="b"><v>{int(value)}</v></c>'
    if isinstance(value, (int, float)):
        return f'<c r="{address}"><v>{value}</v></c>'
    return f'<c r="{address}" t="inlineStr"><is><t>{escape(str(value))}</t></is></c>'


def write_workbook(path: Path, rows) -> int:
    widths = (15, 11, 10, 10, 10, 10, 12, 12, 12, 15, 15, 28, 22, 10, 22, 21)
    columns = "".join(f'<col min="{i}" max="{i}" width="{width}" customWidth="1"/>'
                      for i, width in enumerate(widths, 1))
    with ZipFile(path, "w", ZIP_DEFLATED) as workbook:
        workbook.writestr("[Content_Types].xml", CONTENT_TYPES)
        workbook.writestr("_rels/.rels",
                          f'<Relationships xmlns="{PACKAGE_REL}"><Relationship Id="rId1" '
                          f'Type="{OFFICE_REL}/officeDocument" Target="xl/workbook.xml"/></Relationships>')
        workbook.writestr("xl/_rels/workbook.xml.rels",
                          f'<Relationships xmlns="{PACKAGE_REL}"><Relationship Id="rId1" '
                          f'Type="{OFFICE_REL}/worksheet" Target="worksheets/sheet1.xml"/></Relationships>')
        workbook.writestr("xl/workbook.xml",
                          f'<workbook xmlns="{SHEET_NS}" xmlns:r="{OFFICE_REL}">'
                          '<bookViews><workbookView/></bookViews><sheets>'
                          '<sheet name="Lag results" sheetId="1" r:id="rId1"/></sheets>'
                          '</workbook>')
        with workbook.open("xl/worksheets/sheet1.xml", "w") as stream:
            stream.write((f'<worksheet xmlns="{SHEET_NS}"><sheetViews><sheetView workbookViewId="0">'
                          '<pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/>'
                          f'</sheetView></sheetViews><cols>{columns}</cols><sheetData>').encode())
            stream.write(('<row r="1">' + "".join(cell_xml(f"{chr(65+i)}1", value)
                                                for i, value in enumerate(HEADERS)) + "</row>").encode())
            row_number = 1
            for row_number, values in enumerate(rows, 2):
                cells = "".join(cell_xml(f"{chr(65+i)}{row_number}", value) for i, value in enumerate(values))
                stream.write(f'<row r="{row_number}">{cells}</row>'.encode())
            stream.write(f'</sheetData><autoFilter ref="A1:P{row_number}"/></worksheet>'.encode())
    return row_number - 1


def lag_data_path(root: Path) -> Path:
    return root / "data" / "lag_results.csv"


def prepare_lag_data(root: Path, progress) -> None:
    for dataset in DATASETS:
        check_output(dataset, dataset.output_path(root))
    destination = lag_data_path(root)
    workbook = destination.with_suffix(".xlsx")
    with TemporaryDirectory(prefix=".lag-export-", dir=destination.parent) as directory:
        rows = list(iter_lag_rows(root, lag.Settings(), progress))
        if not rows:
            raise lag.LagError("No complete lag windows were available to export.")
        progress("Saving lag results…")
        staged_csv = Path(directory) / destination.name
        with staged_csv.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(HEADERS)
            writer.writerows(tuple(None if isinstance(value, float) and not math.isfinite(value) else value
                                   for value in row) for row in rows)
        staged_workbook = Path(directory) / workbook.name
        write_workbook(staged_workbook, rows)
        staged_workbook.replace(workbook)
        staged_csv.replace(destination)
