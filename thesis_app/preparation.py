"""Dataset registry and preparation workflow shared by desktop and CLI."""

import os
import signal
import subprocess
import sys
from threading import Event, Thread
from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BUILDERS = Path(__file__).resolve().parent / "builders"


@dataclass(frozen=True)
class Dataset:
    key: str
    name: str
    script: str
    schema: str

    def input_dir(self, root: Path) -> Path:
        return root / "datasets" / self.key

    def output_path(self, root: Path) -> Path:
        return root / "data" / f"{self.key}.h5"


DATASETS = (
    Dataset("emognition", "Emognition", "build_emognition_empatica_hdf5.py", "emognition_empatica_sam"),
    Dataset("deap", "DEAP", "build_deap_hdf5.py", "deap_preprocessed"),
    Dataset("case", "CASE", "build_case_hdf5.py", "case_continuous_affect"),
)


def check_output(dataset: Dataset, path: Path) -> None:
    import h5py

    with h5py.File(path, "r") as hdf:
        participants = hdf.get("participants")
        if (hdf.attrs.get("schema_name") != dataset.schema
                or not isinstance(participants, h5py.Group) or not len(participants)):
            raise ValueError(f"{path.name} does not contain the expected {dataset.name} schema")


def dataset_status(dataset: Dataset, root: Path) -> str:
    output = dataset.output_path(root)
    if output.exists():
        try:
            check_output(dataset, output)
        except (OSError, ValueError):
            return "Existing output invalid"
        except ImportError:
            return "Install h5py to check output"
        return "Ready"
    source = dataset.input_dir(root)
    try:
        if source.is_dir() and any(source.iterdir()):
            return "Input folder found"
    except OSError:
        return "Input folder inaccessible"
    return "Input folder missing or empty"


class WorkerCancelled(Exception):
    """The user stopped a running worker."""


@contextmanager
def _worker_terminator(process):
    if os.name != "nt":
        yield lambda: os.killpg(process.pid, signal.SIGKILL)
        return

    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.argtypes = (wintypes.LPVOID, wintypes.LPCWSTR)
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    kernel.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
    kernel.TerminateJobObject.argtypes = (wintypes.HANDLE, wintypes.UINT)
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    job = kernel.CreateJobObjectW(None, None)
    try:
        if not job or not kernel.AssignProcessToJobObject(job, int(process._handle)):
            if process.poll() is not None:
                yield process.kill
                return
            error = ctypes.WinError(ctypes.get_last_error())
            process.kill()
            raise RuntimeError(f"Could not set up model cancellation. {error}") from error

        def terminate():
            if not kernel.TerminateJobObject(job, 1):
                process.kill()

        yield terminate
    finally:
        if job:
            kernel.CloseHandle(job)


def _stop_on_request(process, terminate, cancel, finished, stopped):
    while not finished.is_set():
        if not cancel.wait(0.1):
            continue
        if process.poll() is not None:
            return
        try:
            terminate()
        except ProcessLookupError:
            return
        stopped.set()
        return


def run_worker(command: list[str], emit: Callable[[str], None], *, cwd: Path | None = None,
               cancel: Event | None = None) -> None:
    if cancel is not None and cancel.is_set():
        raise WorkerCancelled
    with subprocess.Popen(
        [sys.executable, "-u", "-X", "utf8", *command],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        encoding="utf-8", errors="replace",
        cwd=cwd,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        start_new_session=cancel is not None and os.name != "nt",
    ) as process, (_worker_terminator(process) if cancel is not None else nullcontext()) as terminate:
        finished, stopped = Event(), Event()
        watcher = None
        if cancel is not None:
            watcher = Thread(target=_stop_on_request, args=(process, terminate, cancel, finished, stopped), daemon=True)
            watcher.start()
        try:
            for line in process.stdout:
                emit(line.rstrip())
            return_code = process.wait()
        finally:
            finished.set()
            if watcher is not None:
                watcher.join()
        if stopped.is_set() and return_code:
            raise WorkerCancelled
        if return_code:
            raise RuntimeError("The process failed. See the preceding log for details.")


def publish_output(temporary: Path, output: Path) -> None:
    # Atomically publish without replacing an output from another app instance.
    if os.name == "nt":
        temporary.rename(output)
    else:
        os.link(temporary, output)


def build_dataset(dataset: Dataset, root: Path, output: Path, emit: Callable[[str], None]) -> None:
    source = dataset.input_dir(root)
    if not source.is_dir() or not any(source.iterdir()):
        raise FileNotFoundError(f"Place the raw dataset in {source}")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{dataset.key}-", dir=output.parent) as work_dir:
        temporary = Path(work_dir) / output.name
        run_worker([
            str(BUILDERS / dataset.script),
            "--input-dir", str(source), "--output", str(temporary),
        ], emit)
        check_output(dataset, temporary)
        try:
            publish_output(temporary, output)
        except FileExistsError:
            check_output(dataset, output)
            emit(f"{dataset.name}: another run already published {output.name}.")


def prepare_datasets(root: Path, emit: Callable[[str], None]) -> bool:
    root = root.resolve()
    complete = True
    for dataset in DATASETS:
        output = dataset.output_path(root)
        try:
            if output.exists():
                try:
                    check_output(dataset, output)
                except (OSError, ValueError) as error:
                    raise ValueError(f"Move the invalid existing file before retrying: {output}") from error
                emit(f"{dataset.name}: using existing {output.name}.")
                continue
            emit(f"{dataset.name}: preparing {output.name}.")
            build_dataset(dataset, root, output, emit)
            emit(f"{dataset.name}: ready at {output}.")
        except Exception as error:
            complete = False
            emit(f"{dataset.name}: {error}")
    return complete
