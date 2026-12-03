"""Train the cut-to-SH CNN using the supplied dataset and JSON configuration."""
import argparse
import json
from pathlib import Path

import numpy as np

import model
from sh_utils import parse_coeffs_txt


RELEASE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = RELEASE_ROOT / "configs" / "config.json"


def build_args(argv=None):
    defaults = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    preliminary = argparse.ArgumentParser(add_help=False)
    preliminary.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    selected, _ = preliminary.parse_known_args(argv)
    overrides = json.loads(selected.config.read_text(encoding="utf-8"))
    unknown = set(overrides) - set(defaults)
    if unknown:
        raise ValueError("Unknown configuration keys: " + ", ".join(sorted(unknown)))
    defaults.update(overrides)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=selected.config)
    parser.add_argument("--check-data", action="store_true",
                        help="Check file selection and sample formats without preprocessing or training.")
    for key, value in defaults.items():
        flags = list(dict.fromkeys(["--" + key.replace("_", "-"), "--" + key]))
        if isinstance(value, list):
            parser.add_argument(*flags, dest=key, type=float if key == "split_ratios" else int,
                                nargs=3, default=value)
        else:
            parser.add_argument(*flags, dest=key, type=type(value), default=value)
    args = parser.parse_args(argv)
    del args.config
    check_only = args.check_data
    del args.check_data
    args = model.normalize_args(args)
    if int(args.epochs) < 1 or int(args.patience) < 1:
        raise ValueError("epochs and patience must be positive.")
    if args.batch_size < 1:
        raise ValueError("batch_size must be positive.")
    if len(args.model_channels) != 3 or any(type(value) is not int or value < 1 for value in args.model_channels):
        raise ValueError("model_channels must contain three positive integer widths.")
    if args.lr <= 0 or args.weight_decay < 0:
        raise ValueError("lr must be positive; weight_decay must be nonnegative.")
    if args.optimizer not in model.OPTIMIZERS:
        raise ValueError("optimizer must be one of: " + ", ".join(model.OPTIMIZERS))
    if args.gamma <= 0 or args.cut_project_ridge <= 0:
        raise ValueError("gamma and cut_project_ridge must be positive.")
    if not 0 <= args.seed < 2**32:
        raise ValueError("seed must be an integer between 0 and 2**32 - 1.")
    return args, check_only


def check_data(args):
    """Check published file selection without constructing SH projection matrices."""
    if not Path(args.data_dir).is_dir():
        raise FileNotFoundError("Missing generated data folder: " + args.data_dir)
    items = model.discover_training_items(args)
    if not items:
        raise ValueError("No complete cut/SH coefficient samples found.")
    labels = [base for base, *_ in items]
    if len(labels) != len(set(labels)):
        raise ValueError("Dataset contains duplicate sample IDs.")
    # Inspect a small spread of sample formats; all selected pairings are
    # discovered above and random split sizes are checked below.
    representatives = [items[i] for i in sorted(set([0, len(items) // 2, len(items) - 1]))]
    for base, _, f0, f90, fc in representatives:
        for cut in (f0, f90):
            values = np.loadtxt(cut)
            if values.ndim != 2 or values.shape[1] != 2 or not np.isfinite(values).all():
                raise ValueError("Expected finite theta/amplitude columns: " + cut)
            if np.any(np.diff(values[:, 0]) <= 0) or np.any(values[:, 1] < 0):
                raise ValueError("Expected increasing angles and nonnegative amplitudes: " + cut)
        degree, ls, ms, cs = parse_coeffs_txt(fc)
        if len(cs) != (degree + 1) ** 2 or not np.isfinite(cs).all() or np.any(np.abs(ms) > ls):
            raise ValueError("Invalid complete SH target: " + fc)
    counts = [len(part) for part in model.split_sample_indices(labels, args)]
    print("Checked {} complete samples in the generated folder; {} sample formats checked.".format(
        len(items), len(representatives)))
    print("Split sizes: train={}, validation={}, test={}".format(*counts))
    return items


def main(argv=None):
    args, check_only = build_args(argv)
    check_data(args)
    if not check_only:
        model.train(args)


if __name__ == "__main__":
    main()
