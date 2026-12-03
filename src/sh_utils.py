"""Cut-file I/O and regularized spherical-harmonic projection."""
import os
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
from fixed_utils_cuts import build_real_sh_design_numpy, lm_index_map

RELEASE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def resolve_path(path: str) -> str:
    if path is None:
        return path
    path = os.path.expanduser(str(path))
    if os.path.isabs(path):
        return path
    return os.path.abspath(os.path.join(RELEASE_ROOT, path))


def read_cut_txt(path: str) -> Tuple[np.ndarray, np.ndarray]:
    M = np.loadtxt(path, dtype=np.float64)
    return M[:, 0].reshape(-1), M[:, 1].reshape(-1)


def resample_cut(theta_in: np.ndarray, val_in: np.ndarray, theta_target: np.ndarray) -> np.ndarray:
    idx = np.argsort(theta_in)
    return np.interp(theta_target, theta_in[idx], val_in[idx])


def parse_coeffs_txt(path: str) -> Tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    L_used = None
    Ls, Ms, Cs = [], [], []
    with open(path, "r", encoding="utf-8") as f:
        for s in f:
            s = s.strip()
            if not s:
                continue
            if s.startswith("#"):
                m = re.search(r"L_used:\s*(\d+)", s)
                if m:
                    L_used = int(m.group(1))
                continue
            parts = s.split()
            if len(parts) >= 3:
                Ls.append(int(parts[0]))
                Ms.append(int(parts[1]))
                Cs.append(float(parts[2]))
    Ls = np.asarray(Ls, dtype=np.int32)
    Ms = np.asarray(Ms, dtype=np.int32)
    Cs = np.asarray(Cs, dtype=np.float32)
    if Ls.size == 0:
        raise RuntimeError("No coefficients parsed from {}".format(path))
    if L_used is None:
        L_used = int(Ls.max())
    return int(L_used), Ls, Ms, Cs


def coeff_list_to_vector(L_used: int, Ls: np.ndarray, Ms: np.ndarray, Cs: np.ndarray) -> np.ndarray:
    L_full, M_full = lm_index_map(int(L_used))
    idx = {(int(l), int(m)): k for k, (l, m) in enumerate(zip(L_full.tolist(), M_full.tolist()))}
    out = np.zeros(((int(L_used) + 1) ** 2,), dtype=np.float32)
    for l, m, c in zip(Ls.tolist(), Ms.tolist(), Cs.tolist()):
        k = idx.get((int(l), int(m)))
        if k is not None:
            out[k] = float(c)
    return out


def build_cut_design(theta_deg: np.ndarray, L_used: int, ridge: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    th = np.deg2rad(theta_deg.astype(np.float64))
    phi0 = np.zeros_like(th)
    phi9 = np.full_like(th, np.pi / 2.0)
    Y0, L_full, M_full = build_real_sh_design_numpy(th, phi0, int(L_used))
    Y9, _, _ = build_real_sh_design_numpy(th, phi9, int(L_used))

    th_wrap = np.mod(theta_deg.astype(np.float64), 360.0)
    half2 = th_wrap > 180.0
    if np.any(half2):
        sign = np.where((np.abs(M_full) % 2) == 0, 1.0, -1.0).astype(np.float64)
        Y0 = Y0.copy()
        Y9 = Y9.copy()
        Y0[half2, :] *= sign[None, :]
        Y9[half2, :] *= sign[None, :]

    A = np.concatenate([Y0, Y9], axis=0).astype(np.float64)
    # Min-norm regularized cut solution: c = A.T (A A.T + ridge I)^-1 g.
    AAT = A @ A.T
    AAT.flat[::AAT.shape[0] + 1] += float(ridge)
    return A, AAT, np.stack([L_full, M_full], axis=0)


def project_cuts_to_coeffs(g0: np.ndarray, g9: np.ndarray, A: np.ndarray, AAT: np.ndarray) -> np.ndarray:
    g = np.concatenate([g0, g9], axis=0).astype(np.float64)
    y = np.linalg.solve(AAT, g)
    return (A.T @ y).astype(np.float32)


def write_coeffs_txt(path: str, base: str, L_used: int,
                     L_list: np.ndarray, M_list: np.ndarray, coeffs: np.ndarray,
                     extras: Optional[Dict[str, str]] = None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("# file: {}\n# base: {}\n# L_used: {}\n# predicted: yes\n".format(base + ".txt", base, int(L_used)))
        if extras:
            for k, v in extras.items():
                f.write("# {}: {}\n".format(k, v))
        f.write("# columns: l\tm\tc_hat (real SH; m>0=cos, m<0=sin)\n")
        for l, m, c in zip(L_list, M_list, coeffs):
            f.write("{}\t{}\t{:.16g}\n".format(int(l), int(m), float(c)))
