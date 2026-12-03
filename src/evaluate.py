"""Evaluate the trained SH correction CNN on its saved test split or HFSS data."""

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
import torch

from fixed_utils_cuts import _legendre_all, _norm_real, estimate_L_rule
from model import (
    THETA,
    choose_device,
    CutNullspaceProjector,
    CutSHNullspaceTri2DContextResidualNet,
    coeff_lists_from_grid,
    cut_descriptor_features,
    make_tri_grid,
    make_valid_mask,
    masked_mse,
)
from sh_utils import (
    build_cut_design,
    coeff_list_to_vector,
    parse_coeffs_txt,
    project_cuts_to_coeffs,
    read_cut_txt,
    resample_cut,
    write_coeffs_txt,
)


RELEASE_ROOT = Path(__file__).resolve().parent.parent


def natural_key(value):
    return [int(part) if part.isdigit() else part.lower()
            for part in re.split(r"(\d+)", str(value))]


def configured_path(value):
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (RELEASE_ROOT / path).resolve()


def checkpoint_file(value):
    path = Path(value).expanduser().resolve()
    return path / "model.pt" if path.is_dir() else path


def generated_cases(root, checkpoint):
    split_path = None
    if checkpoint is None:
        # A data-only check covers the complete dataset before any run exists.
        identifiers = [path.name[:-len("_cut_phi0.txt")]
                       for path in sorted(root.glob("sample_*_cut_phi0.txt"))]
    else:
        split_path = checkpoint.parent / "splits.json"
        if not split_path.is_file():
            raise FileNotFoundError(
                "Run split not found: {}. Keep the generated splits.json beside model.pt.".format(split_path))
        with split_path.open(encoding="utf-8") as stream:
            split = json.load(stream)
        identifiers = split.get("test")
        if not isinstance(identifiers, list) or not identifiers:
            raise ValueError("Run splits.json must contain a nonempty 'test' list of sample IDs")
        if len(set(identifiers)) != len(identifiers):
            raise ValueError("Saved test split contains duplicate sample IDs")
        other = set(split.get("train", [])) | set(split.get("validation", []))
        if other.intersection(identifiers):
            raise ValueError("Saved test split overlaps training or validation samples")
    cases = []
    for identifier in identifiers:
        if not re.fullmatch(r"sample_\d{6}", identifier):
            raise ValueError("Unrecognized saved test ID: {!r}".format(identifier))
        cases.append(dict(case_id=identifier,
                          cut0=root / (identifier + "_cut_phi0.txt"),
                          cut90=root / (identifier + "_cut_phi90.txt"),
                          coefficients=root / (identifier + "_coeffs.txt"),
                          truth=root / (identifier + "_3D.npz")))
    return cases, split_path


def hfss_cases(root):
    cases = []
    for truth in sorted(root.glob("*_3D.npz"), key=lambda path: natural_key(path.name)):
        base = truth.name[:-len("_3D.npz")]
        case = dict(case_id=base, truth=truth)
        for phi in (0, 90):
            path = root / (base + "_cut_phi{}.txt".format(phi))
            case["cut{}".format(phi)] = path
        cases.append(case)
    return cases


def check_case_files(cases):
    if not cases:
        raise ValueError("No evaluation cases found for the selected dataset")
    missing = [str(path) for case in cases for key, path in case.items()
               if key != "case_id" and not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing evaluation data ({} files):\n{}".format(
            len(missing), "\n".join(missing[:10])))




class Predictor:
    def __init__(self, checkpoint, device):
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.args, self.meta = payload["args"], payload["meta"]
        self.device, self.degree = device, int(self.meta["L_max"])
        self.model = CutSHNullspaceTri2DContextResidualNet(self.args["model_channels"]).to(device)
        self.model.load_state_dict(payload["model"], strict=True)
        self.model.eval()
        self.projector = CutNullspaceProjector(self.degree, device)
        self.designs = {}

    def prepare(self, case):
        cuts = []
        for name in ("cut0", "cut90"):
            theta, value = read_cut_txt(str(case[name]))
            if not np.isfinite(theta).all() or not np.isfinite(value).all():
                raise ValueError("Nonfinite cut data: {}".format(case[name]))
            cuts.append(resample_cut(theta, value, THETA))
        g0, g90 = cuts
        rule, width0, width90 = estimate_L_rule(THETA, g0, THETA, g90, gamma=self.args["gamma"])
        degree, target = min(rule, self.degree), None
        if "coefficients" in case:
            _, ls, ms, coefficients = parse_coeffs_txt(str(case["coefficients"]))
            degree = min(degree, int(ls.max()))
            keep = ls <= degree
            target = coeff_list_to_vector(degree, ls[keep], ms[keep], coefficients[keep])
            if not np.isfinite(target).all():
                raise ValueError("Nonfinite target coefficients: {}".format(case["coefficients"]))
        if degree not in self.designs:
            self.designs[degree] = build_cut_design(THETA, degree, self.args["cut_project_ridge"])[:2]
        initial = project_cuts_to_coeffs(g0, g90, *self.designs[degree])
        prepared = dict(case=case, degree=degree,
                        base=torch.from_numpy(make_tri_grid(initial, degree, self.degree)),
                        mask=torch.from_numpy(make_valid_mask(degree, self.degree)),
                        features=torch.from_numpy(cut_descriptor_features(width0, width90, g0, g90)))
        if target is not None:
            prepared["target"] = torch.from_numpy(make_tri_grid(target, degree, self.degree))
        return prepared

    def predict(self, samples):
        base = torch.stack([sample["base"] for sample in samples]).to(self.device)
        mask = torch.stack([sample["mask"] for sample in samples]).to(self.device)
        features = torch.stack([sample["features"] for sample in samples]).to(self.device)
        return self.model(base, mask, features, self.projector).cpu()


class SphereSynthesis:
    """Synthesize full-sphere patterns from real SH coefficient grids."""
    def __init__(self, degree):
        self.degree = degree
        legendre = _legendre_all(np.cos(np.deg2rad(np.arange(181.))), degree)
        self.basis = [np.column_stack([
            legendre[order][:, l - order] * _norm_real(l, order) * (np.sqrt(2) if order else 1)
            for l in range(order, degree + 1)]) for order in range(degree + 1)]
        angles = np.outer(np.arange(degree + 1), np.deg2rad(np.arange(360.)))
        self.cosine, self.sine = np.cos(angles), np.sin(angles)

    def __call__(self, grid, degree):
        grid = np.asarray(grid, dtype=np.float64)
        cosine = np.zeros((181, degree + 1))
        sine = np.zeros_like(cosine)
        for order in range(degree + 1):
            basis = self.basis[order][:, :degree - order + 1]
            cosine[:, order] = basis @ grid[order:degree + 1, self.degree + order]
            if order:
                sine[:, order] = basis @ grid[order:degree + 1, self.degree - order]
        result = np.maximum(cosine @ self.cosine[:degree + 1] + sine @ self.sine[:degree + 1], 0)
        return normalize_pattern(result)


def normalize_pattern(pattern):
    pattern = np.maximum(np.asarray(pattern, dtype=np.float64), 0)
    if not np.isfinite(pattern).all() or pattern.max() <= 0:
        raise ValueError("Pattern has nonfinite values or no positive amplitude")
    return pattern / pattern.max()


def load_truth(path):
    # Rows are theta=0..180; columns are phi=0..359, both in degrees.
    with np.load(path, allow_pickle=False) as data:
        pattern = data["amplitude"]
    if pattern.shape != (181, 360) or pattern.dtype != np.float64:
        raise ValueError("Expected a float64 amplitude array of shape (181, 360): {}".format(path))
    return normalize_pattern(pattern)


def pattern_errors(prediction, truth):
    # Equal grid-point weights; dB errors use amplitude and a -40 dB floor.
    predicted_db = np.maximum(20 * np.log10(np.maximum(prediction, 1e-6)), -40)
    truth_db = np.maximum(20 * np.log10(np.maximum(truth, 1e-6)), -40)
    return float(np.mean(np.abs(prediction - truth))), float(np.mean(np.abs(predicted_db - truth_db)))


def save_coefficients(output, sample, grid, global_degree, method):
    ls, ms, coefficients = coeff_lists_from_grid(grid, sample["degree"], global_degree)
    path = output / (sample["case"]["case_id"] + "_pred_coeffs.txt")
    write_coeffs_txt(str(path), sample["case"]["case_id"], sample["degree"], ls, ms, coefficients,
                     extras={"method": method})


def write_summary(output, summary):
    text = "\n".join("{}: {:.12g}".format(name, value) for name, value in summary.items()) + "\n"
    (output / "summary.txt").write_text(text, encoding="utf-8")
    return text


@torch.inference_mode()
def run_evaluation(settings, checkpoint, cases, predictor):
    output = checkpoint.parent / "evaluation" / settings["dataset"]
    for directory in (output / "predictions", output / "baseline"):
        directory.mkdir(parents=True, exist_ok=True)
    batch_size = int(settings["batch_size"])
    rows, batch_totals = [], np.zeros(2, dtype=np.float64)
    synthesize = SphereSynthesis(predictor.degree)
    for start in range(0, len(cases), batch_size):
        samples = [predictor.prepare(case) for case in cases[start:start + batch_size]]
        predictions = predictor.predict(samples)
        if settings["dataset"] == "generated":
            base = torch.stack([sample["base"] for sample in samples])
            target = torch.stack([sample["target"] for sample in samples])
            mask = torch.stack([sample["mask"] for sample in samples])
            # Match training: coefficient-weighted batch MSE, then sample-weighted batches.
            batch_totals += np.asarray([masked_mse(predictions, target, mask).item(),
                                        masked_mse(base, target, mask).item()]) * len(samples)
        for sample, prediction in zip(samples, predictions):
            row = dict(case_id=sample["case"]["case_id"], degree=sample["degree"],
                       coefficient_count=(sample["degree"] + 1) ** 2)
            if settings["dataset"] == "generated":
                row["coefficient_mse"] = masked_mse(prediction, sample["target"], sample["mask"]).item()
                row["baseline_coefficient_mse"] = masked_mse(sample["base"], sample["target"], sample["mask"]).item()
            truth = load_truth(sample["case"]["truth"])
            pattern = synthesize(prediction.numpy(), sample["degree"])
            row["mae_linear"], row["mae_db_clipped"] = pattern_errors(pattern, truth)
            rows.append(row)
            save_coefficients(output / "predictions", sample, prediction, predictor.degree, "cnn")
            save_coefficients(output / "baseline", sample, sample["base"], predictor.degree, "initial_coefficients")
        print("Evaluated {}/{} cases".format(min(start + batch_size, len(cases)), len(cases)), flush=True)
    summary = dict(cases=len(rows))
    if settings["dataset"] == "generated":
        summary.update(
            coefficient_mse=float(batch_totals[0] / len(rows)),
            baseline_coefficient_mse=float(batch_totals[1] / len(rows)))
    # Dataset pattern MAEs are arithmetic means of the individual case MAEs.
    for key in ("mae_linear", "mae_db_clipped"):
        summary[key] = float(np.mean([row[key] for row in rows]))
    with (output / "per_case.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(write_summary(output, summary), end="")
    print("Saved evaluation to {}".format(output))


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=RELEASE_ROOT / "configs" / "evaluation_config.json")
    parser.add_argument("--checkpoint", help="model.pt or its directory; relative to the working directory")
    parser.add_argument("--dataset", choices=("generated", "hfss", "both"),
                        help="evaluate the generated-data test split, HFSS cases, or both")
    parser.add_argument("--max-cases", type=positive_int, help="evaluate only the first N selected cases")
    parser.add_argument("--device", help="auto, cpu, or a CUDA device such as cuda:0")
    parser.add_argument("--check-data", action="store_true", help="check selected file paths without loading a model")
    args = parser.parse_args()
    with args.config.open(encoding="utf-8") as stream:
        settings = json.load(stream)
    expected = {"data_root", "hfss_root", "checkpoint", "dataset", "device", "max_cases", "batch_size"}
    unknown = set(settings) - expected
    if unknown:
        raise ValueError("Unknown evaluation settings: {}".format(", ".join(sorted(unknown))))
    for name in ("dataset", "device", "max_cases"):
        value = getattr(args, name)
        if value is not None:
            settings[name] = value
    if settings["dataset"] not in ("generated", "hfss", "both"):
        raise ValueError("dataset must be generated, hfss, or both")
    if int(settings["batch_size"]) < 1 or int(settings["max_cases"]) < 0:
        raise ValueError("batch_size must be positive and max_cases must be nonnegative")
    value = args.checkpoint or settings.get("checkpoint")
    checkpoint = checkpoint_file(args.checkpoint) if args.checkpoint else (
        checkpoint_file(configured_path(value)) if value else None)
    if checkpoint is None and not args.check_data:
        parser.error("provide --checkpoint pointing to a trained model.pt or set checkpoint in the configuration")
    if checkpoint is not None and not checkpoint.is_file():
        raise FileNotFoundError("Checkpoint not found: {}".format(checkpoint))
    datasets = ("generated", "hfss") if settings["dataset"] == "both" else (settings["dataset"],)
    selected = []
    for dataset in datasets:
        if dataset == "generated":
            cases, _ = generated_cases(configured_path(settings["data_root"]), checkpoint)
        else:
            cases = hfss_cases(configured_path(settings["hfss_root"]))
        if int(settings["max_cases"]):
            cases = cases[:int(settings["max_cases"])]
        check_case_files(cases)
        selected.append((dataset, cases))
    if args.check_data:
        for dataset, cases in selected:
            print("Data check passed: {} {} cases; all required files exist.".format(len(cases), dataset))
        return
    predictor = Predictor(checkpoint, choose_device(settings["device"]))
    for dataset, cases in selected:
        print("Evaluating {} dataset".format(dataset), flush=True)
        run_evaluation(dict(settings, dataset=dataset), checkpoint, cases, predictor)


if __name__ == "__main__":
    main()
