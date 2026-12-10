"""Launch the Emotion Detection Thesis desktop app."""

import argparse

from thesis_app.preparation import PROJECT_ROOT, prepare_datasets


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true", help="Prepare datasets from the command line")
    args = parser.parse_args()
    if args.prepare:
        return 0 if prepare_datasets(PROJECT_ROOT, lambda line: print(line, flush=True)) else 1

    from thesis_app.gui import launch

    launch()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
