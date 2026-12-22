from __future__ import annotations

"""
Boundary-aware Variational Gamut Mapping (BVGM).

Manuscript-aligned revision of the supplied BVGM_PD.py, prepared after
the experiments reported in the manuscript. This is not a verified copy
of the original experiment snapshot. Published tables have not been
reproduced with this revision; see README_BVGM.md for the changes and
validation limitations.

Requires Python 3.10+, NumPy, SciPy and Pillow.
Run with --help for input/output options.
"""

import argparse
import csv
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.spatial import ConvexHull

METHOD_NAME = "Boundary-aware Variational Gamut Mapping"
METHOD_SHORT = "BVGM"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# ============================================================
# Input/output paths are supplied on the command line.
# No machine-specific absolute paths or bundled third-party datasets.

# ============================================================
# Color Science: sRGB <-> XYZ(D65/D50) <-> CIELAB <-> OKLab
# ============================================================
class ColorScience:
    M_RGB_TO_XYZ_D65 = np.array([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ], dtype=np.float64)
    M_XYZ_D65_TO_RGB = np.linalg.inv(M_RGB_TO_XYZ_D65)

    M_BRADFORD = np.array([
        [0.8951, 0.2664, -0.1614],
        [-0.7502, 1.7135, 0.0367],
        [0.0389, -0.0685, 1.0296],
    ], dtype=np.float64)
    M_BRADFORD_INV = np.linalg.inv(M_BRADFORD)

    WHITE_D65 = np.array([0.95047, 1.00000, 1.08883], dtype=np.float64)
    WHITE_D50 = np.array([0.96422, 1.00000, 0.82521], dtype=np.float64)

    # Ottosson (2020) OKLab matrices (from linear sRGB)
    M_SRGB_TO_LMS = np.array([
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ], dtype=np.float64)
    M_LMS_CBRT_TO_OKLAB = np.array([
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ], dtype=np.float64)
    M_OKLAB_TO_LMS_CBRT = np.linalg.inv(M_LMS_CBRT_TO_OKLAB)
    M_LMS_TO_SRGB = np.linalg.inv(M_SRGB_TO_LMS)

    @staticmethod
    def _srgb_to_linear(rgb01: np.ndarray) -> np.ndarray:
        rgb01 = np.clip(rgb01, 0.0, 1.0)
        return np.where(rgb01 <= 0.04045, rgb01 / 12.92, ((rgb01 + 0.055) / 1.055) ** 2.4)

    @staticmethod
    def _linear_to_srgb(rgb_lin: np.ndarray) -> np.ndarray:
        rgb_lin = np.clip(rgb_lin, 0.0, 1.0)
        return np.where(rgb_lin <= 0.0031308, 12.92 * rgb_lin, 1.055 * (rgb_lin ** (1.0 / 2.4)) - 0.055)

    @classmethod
    def _adapt_xyz_d65_to_d50(cls, xyz_d65: np.ndarray) -> np.ndarray:
        src = cls.M_BRADFORD @ cls.WHITE_D65
        dst = cls.M_BRADFORD @ cls.WHITE_D50
        D = np.diag(dst / src)
        M = cls.M_BRADFORD_INV @ D @ cls.M_BRADFORD
        return xyz_d65 @ M.T

    @classmethod
    def _adapt_xyz_d50_to_d65(cls, xyz_d50: np.ndarray) -> np.ndarray:
        src = cls.M_BRADFORD @ cls.WHITE_D50
        dst = cls.M_BRADFORD @ cls.WHITE_D65
        D = np.diag(dst / src)
        M = cls.M_BRADFORD_INV @ D @ cls.M_BRADFORD
        return xyz_d50 @ M.T

    @classmethod
    def rgb_to_xyz_d50(cls, rgb_uint8: np.ndarray) -> np.ndarray:
        rgb01 = np.asarray(rgb_uint8, dtype=np.float64) / 255.0
        rgb_lin = cls._srgb_to_linear(rgb01)
        xyz_d65 = rgb_lin @ cls.M_RGB_TO_XYZ_D65.T
        return cls._adapt_xyz_d65_to_d50(xyz_d65)

    @classmethod
    def xyz_d50_to_rgb(cls, xyz_d50: np.ndarray) -> np.ndarray:
        xyz_d65 = cls._adapt_xyz_d50_to_d65(np.asarray(xyz_d50, dtype=np.float64))
        rgb_lin = xyz_d65 @ cls.M_XYZ_D65_TO_RGB.T
        rgb01 = cls._linear_to_srgb(rgb_lin)
        return np.clip(np.round(rgb01 * 255.0), 0, 255).astype(np.uint8)

    @staticmethod
    def _f_lab(t: np.ndarray) -> np.ndarray:
        delta = 6.0 / 29.0
        return np.where(t > delta ** 3, np.cbrt(np.clip(t, 0.0, None)), t / (3.0 * delta * delta) + 4.0 / 29.0)

    @staticmethod
    def _f_lab_inv(ft: np.ndarray) -> np.ndarray:
        delta = 6.0 / 29.0
        return np.where(ft > delta, ft ** 3, 3.0 * delta * delta * (ft - 4.0 / 29.0))

    @classmethod
    def xyz_d50_to_lab(cls, xyz_d50: np.ndarray) -> np.ndarray:
        xyz_n = np.asarray(xyz_d50, dtype=np.float64) / cls.WHITE_D50
        f = cls._f_lab(xyz_n)
        L = 116.0 * f[..., 1] - 16.0
        a = 500.0 * (f[..., 0] - f[..., 1])
        b = 200.0 * (f[..., 1] - f[..., 2])
        return np.stack([L, a, b], axis=-1)

    @classmethod
    def lab_to_xyz_d50(cls, lab: np.ndarray) -> np.ndarray:
        lab = np.asarray(lab, dtype=np.float64)
        fy = (lab[..., 0] + 16.0) / 116.0
        fx = fy + lab[..., 1] / 500.0
        fz = fy - lab[..., 2] / 200.0
        xr = cls._f_lab_inv(fx)
        yr = cls._f_lab_inv(fy)
        zr = cls._f_lab_inv(fz)
        return np.stack([xr, yr, zr], axis=-1) * cls.WHITE_D50

    @classmethod
    def rgb_to_lab(cls, rgb_uint8: np.ndarray) -> np.ndarray:
        return cls.xyz_d50_to_lab(cls.rgb_to_xyz_d50(rgb_uint8))

    @classmethod
    def lab_to_rgb(cls, lab: np.ndarray) -> np.ndarray:
        return cls.xyz_d50_to_rgb(cls.lab_to_xyz_d50(lab))

    @classmethod
    def lab_to_oklab(cls, lab: np.ndarray) -> np.ndarray:
        xyz_d50 = cls.lab_to_xyz_d50(lab)
        xyz_d65 = cls._adapt_xyz_d50_to_d65(xyz_d50)
        rgb_lin = xyz_d65 @ cls.M_XYZ_D65_TO_RGB.T
        lms = rgb_lin @ cls.M_SRGB_TO_LMS.T
        lms_cbrt = np.sign(lms) * (np.abs(lms) ** (1.0 / 3.0))
        return lms_cbrt @ cls.M_LMS_CBRT_TO_OKLAB.T

    @classmethod
    def oklab_to_lab(cls, oklab: np.ndarray) -> np.ndarray:
        lms_cbrt = np.asarray(oklab, dtype=np.float64) @ cls.M_OKLAB_TO_LMS_CBRT.T
        lms = lms_cbrt ** 3
        rgb_lin = lms @ cls.M_LMS_TO_SRGB.T
        xyz_d65 = rgb_lin @ cls.M_RGB_TO_XYZ_D65.T
        xyz_d50 = cls._adapt_xyz_d65_to_d50(xyz_d65)
        return cls.xyz_d50_to_lab(xyz_d50)


def lab_to_lch(lab: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    L = lab[..., 0]
    a = lab[..., 1]
    b = lab[..., 2]
    C = np.sqrt(a * a + b * b)
    h = (np.degrees(np.arctan2(b, a)) + 360.0) % 360.0
    return L, C, h


def lch_to_lab(L: np.ndarray, C: np.ndarray, h: np.ndarray) -> np.ndarray:
    hr = np.radians(h)
    return np.stack([L, C * np.cos(hr), C * np.sin(hr)], axis=-1)


def delta_e_ciede2000(lab1: np.ndarray, lab2: np.ndarray, kL: float = 1.0, kC: float = 1.0, kH: float = 1.0) -> np.ndarray:
    """Exact vectorized CIEDE2000 color difference (Sharma et al., 2005)."""
    L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]

    C1 = np.sqrt(a1 * a1 + b1 * b1)
    C2 = np.sqrt(a2 * a2 + b2 * b2)
    C_bar = 0.5 * (C1 + C2)
    C_bar7 = C_bar ** 7
    G = 0.5 * (1.0 - np.sqrt(C_bar7 / (C_bar7 + 25.0 ** 7 + 1e-30)))

    a1p = (1.0 + G) * a1
    a2p = (1.0 + G) * a2
    C1p = np.sqrt(a1p * a1p + b1 * b1)
    C2p = np.sqrt(a2p * a2p + b2 * b2)

    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0

    dLp = L2 - L1
    dCp = C2p - C1p

    prod_C = C1p * C2p
    dhp = np.zeros_like(dLp)
    mask = prod_C > 1e-12
    diff_h = h2p - h1p
    dhp = np.where(mask & (np.abs(diff_h) <= 180.0), diff_h, dhp)
    dhp = np.where(mask & (diff_h > 180.0), diff_h - 360.0, dhp)
    dhp = np.where(mask & (diff_h < -180.0), diff_h + 360.0, dhp)

    dHp = 2.0 * np.sqrt(np.maximum(prod_C, 0.0)) * np.sin(np.radians(0.5 * dhp))

    L_bar_p = 0.5 * (L1 + L2)
    C_bar_p = 0.5 * (C1p + C2p)

    sum_h = h1p + h2p
    h_bar_p = np.where(~mask, sum_h, 0.5 * sum_h)
    h_bar_p = np.where(mask & (np.abs(diff_h) > 180.0) & (sum_h < 360.0), 0.5 * (sum_h + 360.0), h_bar_p)
    h_bar_p = np.where(mask & (np.abs(diff_h) > 180.0) & (sum_h >= 360.0), 0.5 * (sum_h - 360.0), h_bar_p)

    T = (
        1.0
        - 0.17 * np.cos(np.radians(h_bar_p - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * h_bar_p))
        + 0.32 * np.cos(np.radians(3.0 * h_bar_p + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * h_bar_p - 63.0))
    )

    d_theta = 30.0 * np.exp(-(((h_bar_p - 275.0) / 25.0) ** 2))
    C_bar_p7 = C_bar_p ** 7
    RC = 2.0 * np.sqrt(C_bar_p7 / (C_bar_p7 + 25.0 ** 7 + 1e-30))
    L_term = (L_bar_p - 50.0) ** 2
    SL = 1.0 + (0.015 * L_term) / np.sqrt(20.0 + L_term)
    SC = 1.0 + 0.045 * C_bar_p
    SH = 1.0 + 0.015 * C_bar_p * T
    RT = -np.sin(np.radians(2.0 * d_theta)) * RC

    tL = dLp / (kL * SL)
    tC = dCp / (kC * SC)
    tH = dHp / (kH * SH)
    return np.sqrt(np.maximum(tL * tL + tC * tC + tH * tH + RT * tC * tH, 0.0))


# ============================================================
# Image I/O & Quality Metrics
# ============================================================
def load_image_rgb(path: str) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def save_image_rgb(rgb: np.ndarray, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(rgb, dtype=np.uint8), mode="RGB").save(path)


def _gray01(rgb: np.ndarray) -> np.ndarray:
    x = np.asarray(rgb, dtype=np.float64) / 255.0
    return 0.2126 * x[..., 0] + 0.7152 * x[..., 1] + 0.0722 * x[..., 2]


def compute_ssim(rgb_ref: np.ndarray, rgb_out: np.ndarray) -> float:
    """Inherited Gaussian-window luminance proxy SSIM (gamma-encoded RGB weighting)."""
    g1 = _gray01(rgb_ref)
    g2 = _gray01(rgb_out)
    C1 = (0.01) ** 2
    C2 = (0.03) ** 2
    sigma = 1.5
    mu1 = gaussian_filter(g1, sigma=sigma, mode="reflect")
    mu2 = gaussian_filter(g2, sigma=sigma, mode="reflect")
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = gaussian_filter(g1 * g1, sigma=sigma, mode="reflect") - mu1_sq
    sigma2_sq = gaussian_filter(g2 * g2, sigma=sigma, mode="reflect") - mu2_sq
    sigma12 = gaussian_filter(g1 * g2, sigma=sigma, mode="reflect") - mu1_mu2
    num = (2.0 * mu1_mu2 + C1) * (2.0 * sigma12 + C2)
    den = (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
    return float(np.mean(num / np.maximum(den, 1e-12)))


def compute_color_ssim(lab_ref: np.ndarray, lab_out: np.ndarray) -> float:
    """3-channel perceptual SSIM across L*, a*, b* (captures chromatic edge preservation)."""
    ranges = (100.0, 200.0, 200.0)
    C1_base, C2_base = 0.01, 0.03
    vals = []
    for c, rng in enumerate(ranges):
        g1 = lab_ref[..., c]
        g2 = lab_out[..., c]
        C1 = (C1_base * rng) ** 2
        C2 = (C2_base * rng) ** 2
        mu1 = gaussian_filter(g1, sigma=1.5, mode="reflect")
        mu2 = gaussian_filter(g2, sigma=1.5, mode="reflect")
        s1 = gaussian_filter(g1 * g1, sigma=1.5, mode="reflect") - mu1 * mu1
        s2 = gaussian_filter(g2 * g2, sigma=1.5, mode="reflect") - mu2 * mu2
        s12 = gaussian_filter(g1 * g2, sigma=1.5, mode="reflect") - mu1 * mu2
        num = (2.0 * mu1 * mu2 + C1) * (2.0 * s12 + C2)
        den = (mu1 * mu1 + mu2 * mu2 + C1) * (s1 + s2 + C2)
        vals.append(float(np.mean(num / np.maximum(den, 1e-12))))
    # Weight L* 0.5, a* 0.25, b* 0.25
    return 0.5 * vals[0] + 0.25 * vals[1] + 0.25 * vals[2]


def compute_gmsd(rgb_ref: np.ndarray, rgb_out: np.ndarray) -> float:
    """Inherited gradient-magnitude deviation variant (np.gradient, no prefilter/downsample)."""
    g1 = _gray01(rgb_ref)
    g2 = _gray01(rgb_out)
    gx1, gy1 = np.gradient(g1)
    gx2, gy2 = np.gradient(g2)
    m1 = np.sqrt(gx1 * gx1 + gy1 * gy1)
    m2 = np.sqrt(gx2 * gx2 + gy2 * gy2)
    c = 0.0026
    q = (2.0 * m1 * m2 + c) / (m1 * m1 + m2 * m2 + c)
    return float(np.std(q))


# ============================================================
# Stage 1: Half-Space Polytope & Analytical Ray-Casting
# ============================================================
class HalfSpaceGamutModel:
    """
    Convex half-space polytope G_C = {x in R^3 | A x + b <= 0}
    with analytical radial boundary samples and iterative feasibility restoration.
    """

    def __init__(self, lab_points: np.ndarray):
        self.lab_points = np.asarray(lab_points, dtype=np.float64)
        if len(self.lab_points) < 20:
            raise ValueError("Target gamut requires at least 20 Lab sample points.")
        self.hull = ConvexHull(self.lab_points)
        self.hull_A = self.hull.equations[:, :3].copy()
        self.hull_b = self.hull.equations[:, 3].copy()
        self.hull_vertices = self.lab_points[self.hull.vertices]
        self.interior_center = np.mean(self.hull_vertices, axis=0)
        self.center_slack = -(self.hull_A @ self.interior_center + self.hull_b)
        self.L_min = float(np.min(self.hull_vertices[:, 0]))
        self.L_max = float(np.max(self.hull_vertices[:, 0]))
        # Precompute analytical Lab Cmax(L, h) samples (101 x 360)
        L_ax = np.arange(0.0, 101.0, 1.0)
        h_ax = np.arange(0.0, 360.0, 1.0)
        ll, hh = np.meshgrid(L_ax, h_ax, indexing="ij")
        self._cmax_table = self.exact_cmax(ll, hh)
        # Precompute bisection-based OKLCh C_ok_max(L_ok, h_ok) table (101 x 360)
        Lok_ax = np.linspace(0.0, 1.0, 101)
        hok_ax = np.radians(np.arange(0.0, 360.0, 1.0))
        llo, hho = np.meshgrid(Lok_ax, hok_ax, indexing="ij")
        lo = np.zeros_like(llo)
        hi = np.full_like(llo, 0.45)
        cos_o, sin_o = np.cos(hho), np.sin(hho)
        for _ in range(12):
            mid = 0.5 * (lo + hi)
            ok_pts = np.stack([llo, mid * cos_o, mid * sin_o], axis=-1)
            lab_pts = ColorScience.oklab_to_lab(ok_pts)
            feas = self.contains(lab_pts, tol=-1e-5)
            lo = np.where(feas, mid, lo)
            hi = np.where(feas, hi, mid)
        self._cok_table = lo

    @classmethod
    def from_lut_file(cls, lut_path: str) -> "HalfSpaceGamutModel":
        field_names: List[str] = []
        data_rows: List[List[str]] = []
        in_format = False
        in_data = False
        with open(lut_path, "r", encoding="utf-8", errors="ignore") as f:
            for raw in f:
                s = raw.strip()
                if not s or s.startswith("#"):
                    continue
                up = s.upper()
                if up.startswith("BEGIN_DATA_FORMAT"):
                    in_format = True
                    continue
                if up.startswith("END_DATA_FORMAT"):
                    in_format = False
                    continue
                if in_format:
                    field_names.extend(s.replace("\t", " ").split())
                    continue
                if up.startswith("BEGIN_DATA"):
                    in_data = True
                    continue
                if up.startswith("END_DATA"):
                    in_data = False
                    continue
                if in_data:
                    parts = s.replace("\t", " ").split()
                    if len(parts) >= 8:
                        data_rows.append(parts)
        if not data_rows:
            raise ValueError(f"No valid data rows found in LUT file: {lut_path}")
        if not field_names:
            ncol = len(data_rows[0])
            if ncol >= 11:
                field_names = ["SAMPLE_ID", "CMYK_C", "CMYK_M", "CMYK_Y", "CMYK_K",
                               "XYZ_X", "XYZ_Y", "XYZ_Z", "LAB_L", "LAB_A", "LAB_B"]
            elif ncol >= 8:
                field_names = ["SAMPLE_ID", "CMYK_C", "CMYK_M", "CMYK_Y", "CMYK_K",
                               "LAB_L", "LAB_A", "LAB_B"]
            else:
                raise ValueError(f"Unrecognized LUT column count ({ncol}): {lut_path}")
        field_names = [x.strip().upper() for x in field_names]
        col_idx = {name: i for i, name in enumerate(field_names)}
        if not all(k in col_idx for k in ("LAB_L", "LAB_A", "LAB_B")):
            raise ValueError(f"Missing LAB_L/LAB_A/LAB_B columns in {lut_path}")
        labs = []
        for row in data_rows:
            try:
                labs.append([float(row[col_idx["LAB_L"]]), float(row[col_idx["LAB_A"]]), float(row[col_idx["LAB_B"]])])
            except Exception:
                continue
        return cls(np.asarray(labs, dtype=np.float64))

    def query_cmax_fast(self, L: np.ndarray, h: np.ndarray) -> np.ndarray:
        Li = np.clip(L, 0.0, 100.0)
        L0 = np.floor(Li).astype(np.int32)
        L1 = np.minimum(L0 + 1, 100)
        tL = Li - L0
        hi = np.mod(h, 360.0)
        h0 = np.floor(hi).astype(np.int32) % 360
        h1 = (h0 + 1) % 360
        th = hi - np.floor(hi)
        c0 = self._cmax_table[L0, h0] * (1.0 - th) + self._cmax_table[L0, h1] * th
        c1 = self._cmax_table[L1, h0] * (1.0 - th) + self._cmax_table[L1, h1] * th
        return c0 * (1.0 - tL) + c1 * tL

    def query_cok_fast(self, L_ok: np.ndarray, h_ok_rad: np.ndarray) -> np.ndarray:
        Li = np.clip(L_ok * 100.0, 0.0, 100.0)
        L0 = np.floor(Li).astype(np.int32)
        L1 = np.minimum(L0 + 1, 100)
        tL = Li - L0
        hi = np.mod(np.degrees(h_ok_rad), 360.0)
        h0 = np.floor(hi).astype(np.int32) % 360
        h1 = (h0 + 1) % 360
        th = hi - np.floor(hi)
        c0 = self._cok_table[L0, h0] * (1.0 - th) + self._cok_table[L0, h1] * th
        c1 = self._cok_table[L1, h0] * (1.0 - th) + self._cok_table[L1, h1] * th
        return c0 * (1.0 - tL) + c1 * tL

    def contains(self, lab: np.ndarray, tol: float = 1e-7) -> np.ndarray:
        shape = np.asarray(lab).shape[:-1]
        pts = np.asarray(lab, dtype=np.float64).reshape(-1, 3)
        n = len(pts)
        out = np.empty(n, dtype=bool)
        AT = self.hull_A.T
        b = self.hull_b[None, :]
        chunk = 4096
        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            vals = pts[s:e] @ AT + b
            out[s:e] = np.all(vals <= tol, axis=1)
        return out.reshape(shape)

    def exact_cmax(self, L: np.ndarray, h: np.ndarray) -> np.ndarray:
        """
        Exact closed-form half-space ray-casting:
        C_max(L, h) = min_{k: a_k^T u(h) > 0} -(a_{k,L} * L + b_k) / (a_k^T u(h))
        Valid under the neutral-anchor feasibility assumption in Sec. 3.2.
        """
        L_arr = np.asarray(L, dtype=np.float64)
        h_arr = np.asarray(h, dtype=np.float64)
        orig_shape = L_arr.shape
        Lf = L_arr.reshape(-1)
        hf = np.radians(h_arr.reshape(-1))
        cos_h = np.cos(hf)
        sin_h = np.sin(hf)

        # (M,) facet coefficients: a_L * L + b, and a_a * cos(h) + a_b * sin(h)
        aL = self.hull_A[:, 0]
        aa = self.hull_A[:, 1]
        ab = self.hull_A[:, 2]
        b = self.hull_b

        # Process in chunks to keep memory bounded for large images
        n = len(Lf)
        cmax = np.zeros(n, dtype=np.float64)
        chunk = 8192
        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            # (chunk, M)
            num = -(Lf[s:e, None] * aL[None, :] + b[None, :])
            den = cos_h[s:e, None] * aa[None, :] + sin_h[s:e, None] * ab[None, :]
            valid = den > 1e-12
            ratios = np.where(valid, num / np.where(valid, den, 1.0), np.inf)
            c_chunk = np.min(ratios, axis=1)
            cmax[s:e] = np.maximum(c_chunk, 0.0)
        return cmax.reshape(orig_shape)

    def project_points(self, pts: np.ndarray, margin: float = 2e-6, max_iter: int = 28) -> np.ndarray:
        """
        Iterative half-space feasibility restoration (not Euclidean projection).
        The most violated facet is updated at each step, followed, if needed,
        by contraction toward the hull-vertex centroid.
        """
        pts = np.asarray(pts, dtype=np.float64)
        orig_shape = pts.shape
        flat = pts.reshape(-1, 3).copy()
        outside = ~self.contains(flat, tol=-margin)
        if not np.any(outside):
            return flat.reshape(orig_shape)

        bad_idx = np.where(outside)[0]
        A = self.hull_A
        AT = A.T
        b = self.hull_b[None, :]
        a_norm2 = np.sum(A * A, axis=1) + 1e-12
        iters = min(int(max_iter), 28)

        chunk = 4096
        n_bad = len(bad_idx)
        for s in range(0, n_bad, chunk):
            e = min(n_bad, s + chunk)
            c_idx = bad_idx[s:e]
            x = flat[c_idx].copy()

            for _ in range(iters):
                v = x @ AT + b
                worst = np.argmax(v, axis=1)
                vmax = v[np.arange(len(x)), worst]
                active = vmax > -margin
                if not np.any(active):
                    break
                idx_a = np.where(active)[0]
                k = worst[idx_a]
                step = (vmax[idx_a] + margin) / a_norm2[k]
                x[idx_a] -= step[:, None] * A[k]

            # 1-step exact closed-form ray-from-center safeguard for any remaining point
            v_final = x @ AT + b
            still_bad = np.any(v_final > -1e-7, axis=1)
            if np.any(still_bad):
                xb = x[still_bad]
                d_vec = xb - self.interior_center[None, :]
                denom = d_vec @ AT
                valid = denom > 1e-12
                ratios = np.where(valid, self.center_slack[None, :] / np.where(valid, denom, 1.0), np.inf)
                t_max = np.clip(0.998 * np.min(ratios, axis=1), 0.0, 1.0)
                x[still_bad] = self.interior_center[None, :] + t_max[:, None] * d_vec

            flat[c_idx] = x

        return flat.reshape(orig_shape)


# ============================================================
# Configuration
# ============================================================
@dataclass
class BVGMConfig:
    max_size: int = 768
    # Stage 1: Hue-Linear OKLCh + CIEDE2000 Target Selection
    use_oklch_hue_linear: bool = True
    search_l_down: float = 0.18
    search_l_up: float = 0.08
    search_steps: int = 25
    chroma_safety: float = 0.998
    # Stage 2: Di Zenzo Color Structure-Tensor Conductance
    use_dizenzo_tensor: bool = True
    tensor_gamma_c: float = 0.50
    tensor_sigma_e: float = 8.0
    # Stage 3: Constrained ADMM Primal-Dual Variational Optimization
    coarse_iters: int = 10
    fine_iters: int = 13
    single_scale_iters: int = 20  # inherited single-scale ablation budget; not specified in paper
    admm_rho: float = 2.0
    lambda_eff: float = 0.64       # Eq. (7): one displacement regularization weight
    sor_iters: int = 4             # alternating red-black block-relaxation sweeps
    use_ciede2000_weights: bool = True
    use_multiscale: bool = True
    use_8neighbor: bool = True
    gamut_margin: float = 2e-6


# ============================================================
# Stage 2: Hue-Linear OKLCh + CIEDE2000 Target Selection
# ============================================================
def hue_linear_target_selection(
    src_lab: np.ndarray,
    gamut: HalfSpaceGamutModel,
    cfg: BVGMConfig,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Constructs feasible per-pixel targets t* in G_C.
    When use_oklch_hue_linear=True, candidate lightness/chroma slices are searched
    along constant perceptual OKLCh hue h_ok (preventing CIELAB blue-purple hue shift)
    and scored with exact CIEDE2000 + dark-region guard.
    """
    H, W, _ = src_lab.shape
    inside = gamut.contains(src_lab)
    needs_map = ~inside
    if not np.any(needs_map):
        return src_lab.copy(), needs_map

    targets = src_lab.copy()
    bad_lab = src_lab[needs_map]  # (N_bad, 3)

    # Generate and score candidate sets in bounded batches.
    n_bad = len(bad_lab)
    best_lab = np.empty_like(bad_lab)
    chunk_hl = 16384
    for s in range(0, n_bad, chunk_hl):
        e = min(n_bad, s + chunk_hl)
        b_sub = bad_lab[s:e]
        if not cfg.use_oklch_hue_linear:
            # CIELAB hue-slice fallback for ablation
            L, C, h = lab_to_lch(b_sub)
            offsets = np.linspace(-20.0, 8.0, cfg.search_steps)
            L_cand = np.clip(L[:, None] + offsets[None, :], 0.0, 100.0)
            H_cand = np.broadcast_to(h[:, None], L_cand.shape)
            C_max = cfg.chroma_safety * gamut.query_cmax_fast(L_cand, H_cand)
            C_cand = np.minimum(C[:, None], np.maximum(C_max, 0.0))
            cand_lab = lch_to_lab(L_cand, C_cand, H_cand)
        else:
            # OKLCh hue-linear candidate generation
            bad_ok = ColorScience.lab_to_oklab(b_sub)
            L_ok = bad_ok[:, 0]
            a_ok = bad_ok[:, 1]
            b_ok = bad_ok[:, 2]
            C_ok = np.sqrt(a_ok * a_ok + b_ok * b_ok)
            h_ok = np.arctan2(b_ok, a_ok)

            offsets = np.linspace(-cfg.search_l_down, cfg.search_l_up, cfg.search_steps)
            L_cand_ok = np.clip(L_ok[:, None] + offsets[None, :], 0.02, 0.99)

            cos_h = np.cos(h_ok)[:, None]
            sin_h = np.sin(h_ok)[:, None]
            h_b = np.broadcast_to(h_ok[:, None], L_cand_ok.shape)
            c_ok_max = gamut.query_cok_fast(L_cand_ok, h_b)
            C_cand_ok = np.minimum(C_ok[:, None], cfg.chroma_safety * c_ok_max)
            cand_ok = np.stack([L_cand_ok, C_cand_ok * cos_h, C_cand_ok * sin_h], axis=-1)
            cand_lab = ColorScience.oklab_to_lab(cand_ok)
        # Include feasibility-restored source as the 26th candidate in both hue-space variants.
        proj_cand = gamut.project_points(b_sub, margin=cfg.gamut_margin, max_iter=28)[:, None, :]
        cand_lab = np.concatenate([cand_lab, proj_cand], axis=1)
        src_b = np.broadcast_to(b_sub[:, None, :], cand_lab.shape)
        de00 = delta_e_ciede2000(src_b, cand_lab)
        dark_guard = np.clip((30.0 - cand_lab[..., 0]) / 30.0, 0.0, 1.0) * np.maximum(b_sub[:, None, 0] - cand_lab[..., 0], 0.0) / 36.0
        cost = de00 + 0.03 * dark_guard
        best_k = np.argmin(cost, axis=1)
        best_lab[s:e] = cand_lab[np.arange(e - s), best_k]

    best_lab = gamut.project_points(best_lab, margin=cfg.gamut_margin, max_iter=28)
    targets[needs_map] = best_lab
    return targets, needs_map


# ============================================================
# Stage 3: 8-Neighbor Chromatic Conductance & Gradient Energy
# ============================================================
def compute_dizenzo_conductance_8nbr(src_lab: np.ndarray, cfg: BVGMConfig) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes 8-neighbor edge weights (horizontal, vertical, diag1, diag2)
    using the Di Zenzo multi-channel color gradient norm, plus a local
    texture-adaptivity map derived from the color gradient energy.
    """
    L, a, b = src_lab[..., 0], src_lab[..., 1], src_lab[..., 2]
    gc = cfg.tensor_gamma_c if cfg.use_dizenzo_tensor else 0.0
    denom = 2.0 * (cfg.tensor_sigma_e ** 2) + 1e-12

    def _w(dL: np.ndarray, da: np.ndarray, db: np.ndarray, scale: float = 1.0) -> np.ndarray:
        g2 = (dL * dL + gc * (da * da + db * db)) * scale
        return np.exp(-g2 / denom)

    wx = _w(L[:, 1:] - L[:, :-1], a[:, 1:] - a[:, :-1], b[:, 1:] - b[:, :-1], 1.0)
    wy = _w(L[1:, :] - L[:-1, :], a[1:, :] - a[:-1, :], b[1:, :] - b[:-1, :], 1.0)

    if cfg.use_8neighbor:
        inv_sqrt2 = 1.0 / np.sqrt(2.0)
        wd1 = inv_sqrt2 * _w(L[1:, 1:] - L[:-1, :-1], a[1:, 1:] - a[:-1, :-1], b[1:, 1:] - b[:-1, :-1], 0.5)
        wd2 = inv_sqrt2 * _w(L[1:, :-1] - L[:-1, 1:], a[1:, :-1] - a[:-1, 1:], b[1:, :-1] - b[:-1, 1:], 0.5)
    else:
        wd1 = np.zeros((L.shape[0] - 1, L.shape[1] - 1), dtype=np.float64)
        wd2 = np.zeros_like(wd1)

    gy, gx = np.gradient(L)
    gya, gxa = np.gradient(a)
    gyb, gxb = np.gradient(b)
    grad_e = np.sqrt(gx * gx + gy * gy + gc * (gxa * gxa + gya * gya + gxb * gxb + gyb * gyb))
    tex_gate = np.clip(grad_e / 18.0, 0.0, 1.0)
    return wx, wy, wd1, wd2, tex_gate


# ============================================================
# Stage 4: Multiscale Displacement-Domain ADMM Solver
# ============================================================
def compute_ciede2000_local_weights(src_lab: np.ndarray) -> np.ndarray:
    L, C, _ = lab_to_lch(src_lab)
    L_term = (L - 50.0) ** 2
    SL = 1.0 + (0.015 * L_term) / np.sqrt(20.0 + L_term)
    SC = 1.0 + 0.045 * C
    wL = 1.0 / (SL * SL)
    # Floor chromatic weight at 0.45 * wL so high-chroma OOG pixels are not over-smoothed inward
    wab = np.maximum(1.0 / (SC * SC), 0.45 * wL)
    w = np.stack([wL, wab, wab], axis=-1)
    return w / np.maximum(np.mean(w), 1e-6)


def _solve_admm_single_scale(
    src_lab: np.ndarray,
    targets: np.ndarray,
    gamut: HalfSpaceGamutModel,
    cfg: BVGMConfig,
    n_iters: int,
    d_init: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Dict[str, List[float]]]:
    H, W, _ = src_lab.shape
    if min(H, W) < 2:
        raise ValueError("Both image dimensions must be at least two pixels.")
    wx, wy, wd1, wd2, tex_gate = compute_dizenzo_conductance_8nbr(src_lab, cfg)

    w_sum = np.zeros((H, W), dtype=np.float64)
    w_sum[:, :-1] += wx
    w_sum[:, 1:] += wx
    w_sum[:-1, :] += wy
    w_sum[1:, :] += wy
    if cfg.use_8neighbor and H > 1 and W > 1:
        w_sum[:-1, :-1] += wd1
        w_sum[1:, 1:] += wd1
        w_sum[:-1, 1:] += wd2
        w_sum[1:, :-1] += wd2

    W_data = compute_ciede2000_local_weights(src_lab) if cfg.use_ciede2000_weights else np.ones_like(src_lab)
    in_gamut_mask = gamut.contains(src_lab)
    tex_boost = 0.9 + 1.2 * tex_gate
    W_data = np.where(in_gamut_mask[..., None], 6.0 * W_data, W_data * tex_boost[..., None])

    lam_total = float(cfg.lambda_eff)
    rho = float(cfg.admm_rho)

    d_target = np.where(in_gamut_mask[..., None], 0.0, targets - src_lab)
    diag_denom = W_data + rho + lam_total * w_sum[..., None]
    data_rhs = W_data * d_target

    d = np.asarray(d_init, dtype=np.float64).copy() if d_init is not None else d_target.copy()
    z_lab = gamut.project_points(src_lab + d, margin=cfg.gamut_margin, max_iter=4)
    d_z = z_lab - src_lab
    u = np.zeros_like(d)

    history = {"primal_res": [], "dual_res": []}
    yy, xx = np.indices((H, W))
    red = ((yy + xx) % 2) == 0
    black = ~red

    def _nbr_sum(arr: np.ndarray) -> np.ndarray:
        ns = np.zeros_like(arr)
        ns[:, :-1, :] += wx[..., None] * arr[:, 1:, :]
        ns[:, 1:, :] += wx[..., None] * arr[:, :-1, :]
        ns[:-1, :, :] += wy[..., None] * arr[1:, :, :]
        ns[1:, :, :] += wy[..., None] * arr[:-1, :, :]
        if cfg.use_8neighbor and H > 1 and W > 1:
            ns[:-1, :-1, :] += wd1[..., None] * arr[1:, 1:, :]
            ns[1:, 1:, :] += wd1[..., None] * arr[:-1, :-1, :]
            ns[:-1, 1:, :] += wd2[..., None] * arr[1:, :-1, :]
            ns[1:, :-1, :] += wd2[..., None] * arr[:-1, 1:, :]
        return ns

    for _ in range(n_iters):
        base_rhs = data_rhs + rho * (d_z - u)
        for _ in range(cfg.sor_iters):
            d_new_red = (base_rhs + lam_total * _nbr_sum(d)) / diag_denom
            d[red] = d_new_red[red]
            d_new_black = (base_rhs + lam_total * _nbr_sum(d)) / diag_denom
            d[black] = d_new_black[black]

        d_z_prev = d_z
        z_lab = gamut.project_points(src_lab + d + u, margin=cfg.gamut_margin, max_iter=4)
        d_z = z_lab - src_lab
        u = u + (d - d_z)

        history["primal_res"].append(float(np.sqrt(np.mean((d - d_z) ** 2))))
        history["dual_res"].append(float(rho * np.sqrt(np.mean((d_z - d_z_prev) ** 2))))

    return d_z, history


def solve_admm_variational(
    src_lab: np.ndarray,
    targets: np.ndarray,
    gamut: HalfSpaceGamutModel,
    cfg: BVGMConfig,
) -> Tuple[np.ndarray, Dict[str, List[float]]]:
    H, W, _ = src_lab.shape
    if cfg.use_multiscale and min(H, W) >= 64:
        ch, cw = max(16, H // 2), max(16, W // 2)
        src_c = np.stack([
            np.asarray(Image.fromarray(src_lab[..., c]).resize((cw, ch), Image.Resampling.BILINEAR))
            for c in range(3)
        ], axis=-1)
        tgt_c = np.stack([
            np.asarray(Image.fromarray(targets[..., c]).resize((cw, ch), Image.Resampling.BILINEAR))
            for c in range(3)
        ], axis=-1)
        tgt_c = gamut.project_points(tgt_c, margin=cfg.gamut_margin, max_iter=28)
        d_coarse, _ = _solve_admm_single_scale(src_c, tgt_c, gamut, cfg, n_iters=cfg.coarse_iters)
        d_up = np.stack([
            np.asarray(Image.fromarray(d_coarse[..., c]).resize((W, H), Image.Resampling.BILINEAR))
            for c in range(3)
        ], axis=-1)
        d_init = 0.5 * d_up + 0.5 * (targets - src_lab)
        fine_iters = cfg.fine_iters
    else:
        d_init = None
        fine_iters = cfg.single_scale_iters if not cfg.use_multiscale else cfg.fine_iters

    d_final, history = _solve_admm_single_scale(src_lab, targets, gamut, cfg, n_iters=fine_iters, d_init=d_init)
    return gamut.project_points(src_lab + d_final, margin=cfg.gamut_margin, max_iter=28), history


# ============================================================
# Full Pipeline & CLI
# ============================================================
def resize_if_needed(rgb: np.ndarray, max_size: int) -> np.ndarray:
    if max_size <= 0:
        return rgb
    h, w = rgb.shape[:2]
    longest = max(h, w)
    if longest <= max_size:
        return rgb
    scale = max_size / float(longest)
    new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    return np.asarray(Image.fromarray(rgb, mode="RGB").resize(new_size, Image.Resampling.LANCZOS), dtype=np.uint8)


def map_bvgm_pd(src_lab: np.ndarray, gamut: HalfSpaceGamutModel, cfg: BVGMConfig) -> Dict[str, object]:
    t0 = time.time()
    targets, needs_map = hue_linear_target_selection(src_lab, gamut, cfg)
    final_lab, history = solve_admm_variational(src_lab, targets, gamut, cfg)
    outside_final = int(np.sum(~gamut.contains(final_lab)))
    if outside_final > 0:
        raise RuntimeError(f"Final Lab output violates {outside_final} pixel gamut constraints.")
    return {
        "targets": targets,
        "needs_map": needs_map,
        "final_lab": final_lab,
        "history": history,
        "outside_final": outside_final,
        "runtime": time.time() - t0,
    }


def evaluate_and_save(image_path: Path, gamut: HalfSpaceGamutModel, gamut_name: str, output_path: Path, cfg: BVGMConfig) -> Dict[str, object]:
    rgb_src = resize_if_needed(load_image_rgb(str(image_path)), cfg.max_size)
    src_lab = ColorScience.rgb_to_lab(rgb_src)
    res = map_bvgm_pd(src_lab, gamut, cfg)
    final_lab = res["final_lab"]
    rgb_out = ColorScience.lab_to_rgb(final_lab)
    save_image_rgb(rgb_out, str(output_path))
    # Lab arrays, rather than clipped/quantized display RGB, carry gamut feasibility.
    np.save(output_path.with_suffix(".lab.npy"), final_lab)
    with output_path.with_suffix(".residuals.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["iteration", "primal_rms", "dual_rms"])
        for k, (pr, dr) in enumerate(zip(res["history"]["primal_res"], res["history"]["dual_res"]), 1):
            writer.writerow([k, pr, dr])

    de00_map = delta_e_ciede2000(src_lab, final_lab)
    de00 = float(np.mean(de00_map))
    ssim_val = compute_ssim(rgb_src, rgb_out)
    cssim_val = compute_color_ssim(src_lab, final_lab)
    gmsd_val = compute_gmsd(rgb_src, rgb_out)
    inside_ratio = float(np.mean(gamut.contains(final_lab)))

    return {
        "method": METHOD_SHORT,
        "image": image_path.name,
        "gamut": gamut_name,
        "DE00": de00,
        "SSIM": ssim_val,
        "ColorSSIM": cssim_val,
        "GMSD": gmsd_val,
        "inside_ratio": inside_ratio,
        "outside_pixels": int(res["outside_final"]),
        "runtime_s": float(res["runtime"]),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=f"{METHOD_NAME} ({METHOD_SHORT})")
    p.add_argument("--image", type=Path, default=None, help="Input RGB image path.")
    p.add_argument("--image_dir", type=Path, default=None, help="Input directory for batch evaluation.")
    p.add_argument("--gamut", type=Path, default=None, help="Target print-gamut LUT file.")
    p.add_argument("--output", type=Path, default=None, help="Single-image output path.")
    p.add_argument("--output_dir", type=Path, default=None, help="Batch output directory.")
    p.add_argument("--max_size", type=int, default=768)
    p.add_argument("--coarse_iters", type=int, default=10)
    p.add_argument("--fine_iters", type=int, default=13)
    p.add_argument("--single_scale_iters", type=int, default=20)
    p.add_argument("--admm_rho", type=float, default=2.0)
    p.add_argument("--lambda_eff", type=float, default=0.64)
    p.add_argument("--no_oklch", action="store_true", help="Ablation: disable OKLCh hue-linear target search.")
    p.add_argument("--no_dizenzo", action="store_true", help="Ablation: disable Di Zenzo chromatic tensor.")
    p.add_argument("--no_multiscale", action="store_true", help="Ablation: single-scale optimization.")
    p.add_argument("--no_8neighbor", action="store_true", help="Ablation: use four axial neighbors.")
    p.add_argument("--no_ciede2000_weights", action="store_true", help="Ablation: disable CIEDE2000 data weights.")
    args = p.parse_args()
    if args.image is not None and args.image_dir is not None:
        p.error("Choose exactly one of --image or --image_dir.")
    if min(args.coarse_iters, args.fine_iters, args.single_scale_iters) < 1:
        p.error("Iteration counts must be positive.")
    if args.admm_rho <= 0 or args.lambda_eff < 0:
        p.error("Require rho > 0 and lambda_eff >= 0.")
    if args.gamut is None:
        p.error("Provide --gamut.")
    if args.image_dir is not None:
        if args.output_dir is None:
            p.error("Batch mode requires --output_dir.")
    elif args.image is not None:
        if args.output is None:
            p.error("Single-image mode requires --output.")
    else:
        p.error("Provide --image or --image_dir.")
    return args


def main() -> None:
    args = parse_args()
    cfg = BVGMConfig(
        max_size=args.max_size,
        coarse_iters=args.coarse_iters,
        fine_iters=args.fine_iters,
        single_scale_iters=args.single_scale_iters,
        admm_rho=args.admm_rho,
        lambda_eff=args.lambda_eff,
        use_oklch_hue_linear=not args.no_oklch,
        use_dizenzo_tensor=not args.no_dizenzo,
        use_multiscale=not args.no_multiscale,
        use_8neighbor=not args.no_8neighbor,
        use_ciede2000_weights=not args.no_ciede2000_weights,
    )
    gamut = HalfSpaceGamutModel.from_lut_file(str(args.gamut))
    if args.image_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        for img_path in sorted(args.image_dir.iterdir()):
            if img_path.is_file() and img_path.suffix.lower() in IMAGE_SUFFIXES:
                out_p = args.output_dir / f"{img_path.stem}_{METHOD_SHORT}.png"
                row = evaluate_and_save(img_path, gamut, args.gamut.stem, out_p, cfg)
                rows.append(row)
                print(f"[{METHOD_SHORT}] {img_path.name}: DE00={row['DE00']:.4f}, SSIM={row['SSIM']:.4f}, GMSD={row['GMSD']:.4f}, outside={row['outside_pixels']}, t={row['runtime_s']:.2f}s")
        if rows:
            csv_path = args.output_dir / f"{METHOD_SHORT}_metrics.csv"
            with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
            with (args.output_dir / f"{METHOD_SHORT}_mean.csv").open("w", newline="", encoding="utf-8") as f:
                keys = ["DE00", "SSIM", "ColorSSIM", "GMSD", "inside_ratio", "runtime_s"]
                writer = csv.DictWriter(f, fieldnames=["method", "gamut", "n_images", *keys, "outside_pixels"])
                writer.writeheader()
                writer.writerow({"method": METHOD_SHORT, "gamut": args.gamut.stem, "n_images": len(rows), **{k: float(np.mean([row[k] for row in rows])) for k in keys}, "outside_pixels": sum(row["outside_pixels"] for row in rows)})
    else:
        row = evaluate_and_save(args.image, gamut, args.gamut.stem, args.output, cfg)
        print(f"[{METHOD_SHORT}] {args.image.name}: DE00={row['DE00']:.4f}, SSIM={row['SSIM']:.4f}, GMSD={row['GMSD']:.4f}, outside={row['outside_pixels']}, t={row['runtime_s']:.2f}s")


if __name__ == "__main__":
    main()