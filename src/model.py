"""Residual CNN with an SH coefficient projection."""
import hashlib
import json
import os
import re
import time
from datetime import datetime
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset

from fixed_utils_cuts import estimate_L_rule, lm_index_map
from sh_utils import (
    build_cut_design, coeff_list_to_vector, parse_coeffs_txt,
    project_cuts_to_coeffs, read_cut_txt, resample_cut, resolve_path, write_coeffs_txt,
)

METHOD_NAME = "cutsh_context_pattern"
THETA = np.arange(-180.0, 181.0, dtype=np.float64)
OPTIMIZERS = {"AdamW": torch.optim.AdamW, "Adam": torch.optim.Adam, "SGD": torch.optim.SGD}

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision("high")

def make_tri_grid(coeffs: np.ndarray, L_used: int, L_max_global: int) -> np.ndarray:
    h = int(L_max_global) + 1
    w = 2 * int(L_max_global) + 1
    grid = np.zeros((h, w), dtype=np.float32)
    Ls, Ms = lm_index_map(int(L_used))
    vals = coeffs[:len(Ls)]
    for c, l, m in zip(vals.tolist(), Ls.tolist(), Ms.tolist()):
        grid[int(l), int(m) + int(L_max_global)] = float(c)
    return grid


def make_valid_mask(L_used: int, L_max_global: int) -> np.ndarray:
    h = int(L_max_global) + 1
    w = 2 * int(L_max_global) + 1
    mask = np.zeros((h, w), dtype=np.float32)
    for l in range(int(L_used) + 1):
        lo = int(L_max_global - l)
        hi = int(L_max_global + l)
        mask[l, lo:hi + 1] = 1.0
    return mask


def coeff_lists_from_grid(grid: torch.Tensor, L_used: int, L_max_global: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    arr = grid.detach().cpu().numpy()
    Ls, Ms = lm_index_map(int(L_used))
    Cs = np.asarray(
        [arr[int(l), int(m) + int(L_max_global)] for l, m in zip(Ls.tolist(), Ms.tolist())],
        dtype=np.float64,
    )
    return Ls.astype(np.int32), Ms.astype(np.int32), Cs


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return (((pred - target) ** 2) * mask).sum() / mask.sum().clamp_min(1.0)


def max_sll_from_cut(theta_deg: np.ndarray, cut: np.ndarray, hpbw_deg: float) -> float:
    theta = np.asarray(theta_deg, dtype=np.float64).reshape(-1)
    y = np.asarray(cut, dtype=np.float64).reshape(-1)
    if theta.size != y.size or theta.size == 0:
        return 0.0
    order = np.argsort(theta)
    theta = theta[order]
    y = np.maximum(np.nan_to_num(y[order], nan=0.0, posinf=0.0, neginf=0.0), 0.0)

    visible = (theta >= -90.0) & (theta <= 90.0)
    if not np.any(visible):
        visible = np.ones_like(theta, dtype=bool)
    visible_idx = np.flatnonzero(visible)

    main_idx = int(visible_idx[int(np.argmax(y[visible_idx]))])
    main_peak = max(float(y[main_idx]), 1e-12)
    main_theta = float(theta[main_idx])
    exclude_half_width = 0.75 * max(float(hpbw_deg), 0.0)

    candidates = []
    first_visible = int(visible_idx[0])
    last_visible = int(visible_idx[-1])
    for i in visible_idx:
        i = int(i)
        if abs(float(theta[i]) - main_theta) <= exclude_half_width:
            continue
        is_visible_edge = i == first_visible or i == last_visible
        is_local_max = 0 < i < y.size - 1 and y[i] >= y[i - 1] and y[i] >= y[i + 1]
        if is_visible_edge or is_local_max:
            candidates.append(i)
    if not candidates:
        return 0.0
    side_peak = float(np.max(y[np.asarray(candidates, dtype=np.int64)]))
    return float(np.clip(side_peak / main_peak, 0.0, 1.0))


def choose_device(spec):
    if spec == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(spec)
    if device.type == "cuda" and (
        not torch.cuda.is_available()
        or (device.index is not None and device.index >= torch.cuda.device_count())
    ):
        raise ValueError("Requested CUDA device is unavailable; select cpu or auto.")
    return device


def normalize_args(args):
    for name in ("data_dir", "out_dir", "dataset_cache_dir", "grid_cache_dir"):
        setattr(args, name, resolve_path(getattr(args, name)))
    return args


def discover_training_items(args):
    items = []
    for cut0 in sorted(Path(args.data_dir).glob("sample_*_cut_phi0.txt")):
        base = cut0.name[:-len("_cut_phi0.txt")]
        if not re.fullmatch(r"sample_\d{6}", base):
            raise ValueError("Invalid sample filename: " + cut0.name)
        cut90 = cut0.with_name(base + "_cut_phi90.txt")
        coefficients = cut0.with_name(base + "_coeffs.txt")
        if not cut90.is_file() or not coefficients.is_file():
            raise FileNotFoundError("Incomplete cut/SH coefficient sample: " + base)
        items.append((base, int(base.split("_")[1]), str(cut0), str(cut90), str(coefficients)))
    return items


def split_sample_indices(sample_ids, args):
    """Create disjoint random subsets using an independent seeded generator."""
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("Dataset contains duplicate sample IDs.")
    ratios = np.asarray(args.split_ratios, dtype=np.float64)
    if (ratios.shape != (3,) or not np.isfinite(ratios).all() or np.any(ratios <= 0)
            or not np.isclose(ratios.sum(), 1.0, rtol=0.0, atol=1e-8)):
        raise ValueError("split_ratios must contain three positive train/validation/test fractions summing to one.")
    expected = len(sample_ids) * (ratios / ratios.sum())
    counts = np.floor(expected).astype(int)
    # Assign rounding leftovers to the largest fractional remainders.
    order = np.argsort(-(expected - counts), kind="stable")
    counts[order[:len(sample_ids) - int(counts.sum())]] += 1
    if np.any(counts == 0):
        raise ValueError("Dataset is too small for nonempty train/validation/test subsets at these ratios.")
    generator = torch.Generator().manual_seed(args.seed)
    indices = torch.randperm(len(sample_ids), generator=generator).tolist()
    boundaries = np.cumsum([0, *counts])
    return tuple(indices[start:end] for start, end in zip(boundaries[:-1], boundaries[1:]))


def cut_descriptor_features(hpbw_x, hpbw_y, g0, g90, theta_deg=THETA):
    """The paper's five inputs: two HPBWs, correlation, and two sidelobe levels."""
    hpbw_x = float(np.nan_to_num(hpbw_x, nan=180.0, posinf=180.0, neginf=180.0))
    hpbw_y = float(np.nan_to_num(hpbw_y, nan=180.0, posinf=180.0, neginf=180.0))
    g0, g90 = np.asarray(g0, dtype=np.float64), np.asarray(g90, dtype=np.float64)
    correlation = 0.0
    if np.std(g0) > 1e-12 and np.std(g90) > 1e-12:
        correlation = float(np.corrcoef(g0, g90)[0, 1])
    return np.asarray([
        np.clip(hpbw_x / 180.0, 0.0, 2.0),
        np.clip(hpbw_y / 180.0, 0.0, 2.0),
        np.clip(correlation, -1.0, 1.0),
        np.clip(max_sll_from_cut(theta_deg, g0, hpbw_x), 0.0, 1.0),
        np.clip(max_sll_from_cut(theta_deg, g90, hpbw_y), 0.0, 1.0),
    ], dtype=np.float32)


def cache_signature(args, items):
    signature = hashlib.sha256()
    signature.update(json.dumps(["paper_v2_sh_norm", args.gamma, args.cut_project_ridge]).encode())
    for base, _, *paths in items:
        signature.update(base.encode())
        for path in paths:
            status = os.stat(path)
            signature.update(json.dumps([path, status.st_size, status.st_mtime_ns]).encode())
    return signature.hexdigest()[:16]


class PatternDataset(Dataset):
    """Initial and target SH coefficients packed on the paper's triangular grid."""
    def __init__(self, args):
        self.items = discover_training_items(args)
        if not self.items:
            raise ValueError("No generated cut/SH coefficient samples found.")
        signature = cache_signature(args, self.items)
        coefficient_path = Path(args.dataset_cache_dir) / ("paper_" + signature + ".pt")
        grid_path = Path(args.grid_cache_dir) / ("paper_" + signature + ".pt")
        coefficient_path.parent.mkdir(parents=True, exist_ok=True)
        grid_path.parent.mkdir(parents=True, exist_ok=True)
        if coefficient_path.is_file():
            values = torch.load(coefficient_path, map_location="cpu", weights_only=False)
            print("Loaded SH coefficient cache.")
        else:
            initial, target, degrees, features = [], [], [], []
            designs = {}
            print("Preparing SH coefficients for {} samples...".format(len(self.items)))
            for index, (_, _, cut0, cut90, coefficient_file) in enumerate(self.items, 1):
                g0, g90 = [resample_cut(*read_cut_txt(path), THETA) for path in (cut0, cut90)]
                rule, width0, width90 = estimate_L_rule(THETA, g0, THETA, g90, gamma=args.gamma)
                _, ls, ms, coefficients = parse_coeffs_txt(coefficient_file)
                degree = min(rule, int(ls.max()))
                keep = ls <= degree
                target.append(coeff_list_to_vector(degree, ls[keep], ms[keep], coefficients[keep]))
                if degree not in designs:
                    designs[degree] = build_cut_design(THETA, degree, args.cut_project_ridge)[:2]
                initial.append(project_cuts_to_coeffs(g0, g90, *designs[degree]))
                degrees.append(degree)
                features.append(cut_descriptor_features(width0, width90, g0, g90))
                if index % 1000 == 0:
                    print("  prepared {}/{}".format(index, len(self.items)))
            values = dict(initial=initial, target=target, degrees=degrees,
                          features=torch.from_numpy(np.stack(features)))
            torch.save(values, coefficient_path)
        self.L_used = values["degrees"]
        self.L_max = max(self.L_used)
        self.aux_features = values["features"]
        if grid_path.is_file():
            grids = torch.load(grid_path, map_location="cpu", weights_only=True)
            print("Loaded triangular-grid cache.")
        else:
            print("Packing triangular SH grids...")
            grids = {
                "base_grid": torch.from_numpy(np.stack([
                    make_tri_grid(c, degree, self.L_max)
                    for c, degree in zip(values["initial"], self.L_used)])),
                "gt_grid": torch.from_numpy(np.stack([
                    make_tri_grid(c, degree, self.L_max)
                    for c, degree in zip(values["target"], self.L_used)])),
                "valid_mask": torch.from_numpy(np.stack([
                    make_valid_mask(degree, self.L_max) for degree in self.L_used])),
            }
            torch.save(grids, grid_path)
        self.base_grid, self.gt_grid, self.valid_mask = [
            grids[name] for name in ("base_grid", "gt_grid", "valid_mask")]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return {
            "base_grid": self.base_grid[index], "gt_grid": self.gt_grid[index],
            "valid_mask": self.valid_mask[index], "aux_features": self.aux_features[index],
        }


class ResidualTriBlock2D(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=True)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=True)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.act1 = nn.ReLU(inplace=True)
        self.act2 = nn.ReLU(inplace=True)
        self.skip = nn.Identity() if in_channels == out_channels else nn.Conv2d(
            in_channels, out_channels, 1, bias=False)

    def forward(self, x):
        y = self.act1(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return self.act2(self.skip(x) + y)


class CutNullspaceProjector:
    def __init__(self, L_max, device):
        self.L_max = int(L_max)
        design, gram, _ = build_cut_design(THETA, self.L_max, 0.0)
        self.A = torch.from_numpy(design.astype(np.float32)).to(device)
        self.AAT_pinv = torch.from_numpy(
            np.linalg.pinv(gram, rcond=1e-8).astype(np.float32)).to(device)
        self.rows, self.cols = build_lm_grid_indices(self.L_max, device)

    def project(self, grid_delta):
        vector = grid_to_coeff_vec(grid_delta, self.rows, self.cols)
        observed = vector @ self.A.t()
        projected = vector - (observed @ self.AAT_pinv.t()) @ self.A
        return coeff_vec_to_grid(projected, self.rows, self.cols, self.L_max)


class CutSHNullspaceTri2DContextResidualNet(nn.Module):
    """Ten input maps, three residual blocks, and a learned correction strength."""
    def __init__(self, model_channels=(12, 18, 24)):
        super().__init__()
        channels = [int(value) for value in model_channels]
        if len(channels) != 3 or min(channels) < 1:
            raise ValueError("model_channels must contain three positive channel widths.")
        self.input_proj = nn.Conv2d(10, channels[0], 1, bias=True)
        blocks, previous = [], channels[0]
        for channel in channels:
            blocks.append(ResidualTriBlock2D(previous, channel))
            previous = channel
        self.blocks = nn.Sequential(*blocks)
        self.delta_head = nn.Conv2d(previous, 1, 1, bias=True)
        self.gate = nn.Parameter(torch.tensor(0.01, dtype=torch.float32))

    def coord_maps(self, base_grid):
        batch, height, width = base_grid.shape
        maximum = max(height - 1, 1)
        l = torch.arange(height, device=base_grid.device, dtype=base_grid.dtype).view(1, height, 1)
        l = l.expand(batch, height, width)
        m = torch.arange(width, device=base_grid.device, dtype=base_grid.dtype).view(1, 1, width)
        m = (m - float(maximum)).expand(batch, height, width)
        return torch.stack([l / maximum, m / maximum, torch.abs(m) / l.clamp_min(1.0)], dim=1)

    def raw_delta(self, base_grid, valid_mask, aux_features):
        batch, height, width = base_grid.shape
        aux_features = aux_features.to(device=base_grid.device, dtype=base_grid.dtype)
        if aux_features.shape != (batch, 5):
            raise ValueError("The paper model requires five cut descriptors per sample.")
        inputs = torch.cat([
            base_grid.unsqueeze(1), valid_mask.unsqueeze(1), self.coord_maps(base_grid),
            aux_features.view(batch, 5, 1, 1).expand(batch, 5, height, width),
        ], dim=1)
        return self.delta_head(self.blocks(self.input_proj(inputs))).squeeze(1) * valid_mask

    def forward(self, base_grid, valid_mask, aux_features, projector):
        residual = projector.project(self.raw_delta(base_grid, valid_mask, aux_features)) * valid_mask
        return (base_grid + self.gate * residual) * valid_mask


@torch.no_grad()
def evaluate_loss(model, loader, device, projector):
    model.eval()
    total, count = 0.0, 0
    for batch in loader:
        base, target, mask, features = [batch[name].to(device, non_blocking=True)
            for name in ("base_grid", "gt_grid", "valid_mask", "aux_features")]
        prediction = model(base, mask, features, projector)
        total += masked_mse(prediction, target, mask).item() * len(base)
        count += len(base)
    return total / count


@torch.no_grad()
def baseline_loss(loader):
    total, count = 0.0, 0
    for batch in loader:
        size = len(batch["base_grid"])
        total += masked_mse(batch["base_grid"], batch["gt_grid"], batch["valid_mask"]).item() * size
        count += size
    return total / count


@torch.no_grad()
def save_test_predictions(model, dataset, subset, device, projector, run_dir):
    model.eval()
    for index in subset.indices:
        sample = dataset[index]
        base = sample["base_grid"].unsqueeze(0).to(device)
        mask = sample["valid_mask"].unsqueeze(0).to(device)
        features = sample["aux_features"].unsqueeze(0).to(device)
        prediction = model(base, mask, features, projector)[0]
        sample_id = dataset.items[index][0]
        for folder, grid, method in (("test_preds", prediction, METHOD_NAME),
                                     ("test_baseline", base[0], "initial_coefficients")):
            ls, ms, coefficients = coeff_lists_from_grid(grid, dataset.L_used[index], dataset.L_max)
            write_coeffs_txt(str(Path(run_dir) / folder / (sample_id + "_pred_coeffs.txt")),
                             sample_id, dataset.L_used[index], ls, ms, coefficients,
                             extras={"method": method})


def make_optimizer(parameters, args):
    if args.optimizer not in OPTIMIZERS:
        raise ValueError("optimizer must be one of: " + ", ".join(OPTIMIZERS))
    return OPTIMIZERS[args.optimizer](parameters, lr=args.lr, weight_decay=args.weight_decay)


def train(args):
    args = normalize_args(args)
    run_dir = Path(args.out_dir) / datetime.now().strftime("run_%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = choose_device(args.device)
    print("Device:", device)
    dataset = PatternDataset(args)
    indices = split_sample_indices([item[0] for item in dataset.items], args)
    train_set, validation_set, test_set = [Subset(dataset, part) for part in indices]
    common = dict(pin_memory=device.type == "cuda")
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, **common)
    validation_loader = DataLoader(validation_set, batch_size=args.batch_size, **common)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, **common)
    projector = CutNullspaceProjector(dataset.L_max, device)
    model = CutSHNullspaceTri2DContextResidualNet(args.model_channels).to(device)
    optimizer = make_optimizer(model.parameters(), args)
    best_loss, best_epoch, best_state = float("inf"), 0, None
    history, started = [], time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, count, epoch_start = 0.0, 0, time.time()
        for batch in train_loader:
            base, target, mask, features = [batch[name].to(device, non_blocking=True)
                for name in ("base_grid", "gt_grid", "valid_mask", "aux_features")]
            optimizer.zero_grad(set_to_none=True)
            loss = masked_mse(model(base, mask, features, projector), target, mask)
            loss.backward()
            # Limit the total gradient L2 norm to 1.0.
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total += loss.item() * len(base)
            count += len(base)
        training_loss = total / count
        validation_loss = evaluate_loss(model, validation_loader, device, projector)
        seconds = time.time() - epoch_start
        history.append((epoch, training_loss, validation_loss, seconds))
        print("epoch {:04d}: train_loss {:.6e} val_loss {:.6e}".format(
            epoch, training_loss, validation_loss), flush=True)
        if validation_loss < best_loss - 1e-12:
            best_loss, best_epoch = validation_loss, epoch
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        if epoch - best_epoch >= args.patience:
            print("Early stopping; best epoch {}.".format(best_epoch))
            break
    training_seconds = time.time() - started
    model.load_state_dict(best_state)
    test_loss = evaluate_loss(model, test_loader, device, projector)
    initial_loss = baseline_loss(test_loader)
    splits = {"seed": args.seed, **{name: [dataset.items[i][0] for i in subset.indices]
        for name, subset in zip(("train", "validation", "test"), (train_set, validation_set, test_set))}}
    for filename, values in (("config.json", vars(args)), ("splits.json", splits)):
        (run_dir / filename).write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")
    torch.save({"model": model.state_dict(), "args": vars(args),
                "meta": {"method": METHOD_NAME, "L_max": dataset.L_max},
                "best_val_loss": best_loss, "best_epoch": best_epoch,
                "test_loss": test_loss, "test_cutsh_baseline_loss": initial_loss}, run_dir / "model.pt")
    summary = dict(best_epoch=best_epoch,
                   best_val_loss=best_loss, test_loss=test_loss, test_cutsh_baseline_loss=initial_loss,
                   train_time_sec=training_seconds,
                   num_train_samples=len(train_set), num_val_samples=len(validation_set),
                   num_test_samples=len(test_set))
    (run_dir / "summary.txt").write_text("".join("{}: {}\n".format(k, v) for k, v in summary.items()), encoding="utf-8")
    np.savetxt(run_dir / "losses.txt", np.asarray(history), fmt="%.12g",
               header="epoch train_loss val_loss epoch_sec")
    save_test_predictions(model, dataset, test_set, device, projector, run_dir)
    print("Test loss: {:.6e}; initial coefficient loss: {:.6e}".format(test_loss, initial_loss))
    print("Saved run to", run_dir)


def build_lm_grid_indices(L_max: int, device):
    Ls, Ms = lm_index_map(int(L_max))
    rows = torch.from_numpy(Ls.astype(np.int64)).to(device=device)
    cols = torch.from_numpy((Ms + int(L_max)).astype(np.int64)).to(device=device)
    return rows, cols


def grid_to_coeff_vec(grid: torch.Tensor, rows: torch.Tensor, cols: torch.Tensor):
    return grid[:, rows, cols]


def coeff_vec_to_grid(vec: torch.Tensor, rows: torch.Tensor, cols: torch.Tensor, L_max: int):
    out = vec.new_zeros((vec.shape[0], int(L_max) + 1, 2 * int(L_max) + 1))
    out[:, rows, cols] = vec
    return out
