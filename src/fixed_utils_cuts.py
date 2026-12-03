"""Real spherical harmonics and beamwidth-based expansion degree."""
import math
from typing import Dict, Tuple

import numpy as np

def lm_index_map(L_max: int) -> Tuple[np.ndarray, np.ndarray]:
    L_list, M_list = [], []
    for l in range(L_max + 1):
        L_list.append(l); M_list.append(0)
        for m in range(1, l + 1):
            L_list.append(l); M_list.append(+m)
            L_list.append(l); M_list.append(-m)
    return np.asarray(L_list, np.int32), np.asarray(M_list, np.int32)


def _legendre_all(mu: np.ndarray, L: int) -> Dict[int, np.ndarray]:
    T = mu.size
    one_minus_mu2 = np.maximum(1.0 - mu*mu, 0.0)
    out = {}

    # m = 0
    Pm0 = np.zeros((T, L+1), dtype=np.float64)
    Pm0[:, 0] = 1.0
    if L >= 1:
        Pm0[:, 1] = mu
        for l in range(2, L+1):
            Pm0[:, l] = ((2*l-1)*mu*Pm0[:, l-1] - (l-1)*Pm0[:, l-2]) / l
    out[0] = Pm0

    # m >= 1
    for m in range(1, L+1):
        Pm = np.zeros((T, L-m+1), dtype=np.float64)
        # P_m^m
        df = 1.0
        for k in range(1, 2*m, 2):
            df *= k
        Pmm = ((-1.0)**m) * df * (one_minus_mu2**(m/2.0))
        Pm[:, 0] = Pmm
        if m < L:
            Pm[:, 1] = (2*m + 1) * mu * Pmm
        for l in range(m+2, L+1):
            Pm[:, l-m] = ((2*l-1)*mu*Pm[:, l-m-1] - (l+m-1)*Pm[:, l-m-2]) / (l-m)
        out[m] = Pm
    return out


def _norm_real(l: int, m: int) -> float:
    mabs = abs(m)
    # Evaluate N_lm in log space to avoid underflow before the square root.
    log_norm = 0.5 * (
        math.log((2*l + 1) / (4.0*math.pi))
        + math.lgamma(l - mabs + 1)
        - math.lgamma(l + mabs + 1)
    )
    return math.exp(log_norm)


def build_real_sh_design_numpy(theta_rad: np.ndarray, phi_rad: np.ndarray, L: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    assert theta_rad.shape == phi_rad.shape
    T = theta_rad.size
    mu = np.cos(theta_rad)
    Pl = _legendre_all(mu, L)
    L_list, M_list = lm_index_map(L)
    Y = np.zeros((T, (L+1)**2), dtype=np.float64)

    # Precompute cos(m*phi), sin(m*phi)
    mvals = np.arange(0, L+1, dtype=np.int32)
    c = np.cos(np.outer(phi_rad, mvals))  # [T, L+1]
    s = np.sin(np.outer(phi_rad, mvals))

    col = 0
    for l in range(L+1):
        # m = 0
        Nl0 = _norm_real(l, 0)
        Y[:, col] = Nl0 * Pl[0][:, l]; col += 1
        # m >= 1
        for m in range(1, l+1):
            Nlm = _norm_real(l, m) * math.sqrt(2.0)
            Plm = Pl[m][:, l-m]
            Y[:, col] = Nlm * Plm * c[:, m]; col += 1   # (l,+m)
            Y[:, col] = Nlm * Plm * s[:, m]; col += 1   # (l,-m)
    return Y, L_list, M_list


def central_main_lobe_index(theta_deg: np.ndarray, cut_lin: np.ndarray) -> int:
    """Return the strongest peak in the visible cut range."""
    theta = np.asarray(theta_deg, dtype=np.float64)
    y = np.asarray(cut_lin, dtype=np.float64)
    y = np.maximum(np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    mask = (theta >= -90.0) & (theta <= 90.0)
    if not np.any(mask):
        mask = np.ones_like(theta, dtype=bool)
    visible_idx = np.flatnonzero(mask)
    return int(visible_idx[int(np.argmax(y[visible_idx]))])


def measure_hpbw(theta_deg: np.ndarray, cut_lin: np.ndarray, level: float, floor_deg: float = 1.0) -> float:
    mask = (theta_deg >= -90.0) & (theta_deg <= 90.0)
    th = theta_deg[mask]; cl = cut_lin[mask]
    if th.size == 0:
        return float(floor_deg)
    cl = np.maximum(np.nan_to_num(cl, nan=0.0, posinf=0.0, neginf=0.0), 0.0)

    main_idx_global = central_main_lobe_index(theta_deg, cut_lin)
    imax_candidates = np.flatnonzero(mask)
    matches = np.flatnonzero(imax_candidates == int(main_idx_global))
    imax = int(matches[0]) if matches.size else int(np.argmin(np.abs(th)))
    main_peak = max(float(cl[imax]), 1e-12)
    y = cl / main_peak

    il = None
    for i in range(0, imax):
        if y[i] < level <= y[i+1]:
            il = i
    thetaL = th[0] if il is None else (
        th[il] if y[il+1] == y[il]
        else th[il] + (level - y[il]) * (th[il+1] - th[il]) / (y[il+1] - y[il])
    )

    ir = None
    for i in range(imax + 1, len(y)):
        if y[i] < level:
            ir = i
            break
    # Interpolate even when the crossing is immediately next to the peak.
    # Only a missing crossing should fall back to the angular boundary.
    thetaR = th[-1] if ir is None else (
        th[ir] if y[ir] == y[ir - 1]
        else th[ir - 1] + (level - y[ir - 1]) * (th[ir] - th[ir - 1]) / (y[ir] - y[ir - 1])
    )
    return max(float(floor_deg), float(thetaR - thetaL))


def estimate_L_rule(theta0_deg, cut0, theta90_deg, cut90, gamma=15.0):
    level = 1 / math.sqrt(2.0)
    hpbw_x = measure_hpbw(theta0_deg,  cut0,  level)
    hpbw_y = measure_hpbw(theta90_deg, cut90, level)

    def h2d(h_deg):
        return 0.886 / max(np.deg2rad(max(h_deg, 1e-6)), 1e-12)

    Dx = h2d(hpbw_x)
    Dy = h2d(hpbw_y)
    r0 = 0.5 * math.sqrt(Dx * Dx + Dy * Dy)
    L_rule = int(math.ceil(gamma * r0))
    return max(1, L_rule), hpbw_x, hpbw_y
