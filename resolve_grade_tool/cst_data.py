"""Camera brand/profile table, analytical transfer functions, and CIE gamut matrices.

All equations are implemented as vectorized NumPy operations over arbitrary shapes
(..., 3) or (...) so both single pixels and full 33^3 LUT grids execute in < 5 ms.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float32]


@dataclass(frozen=True)
class GamutPrimaries:
    """CIE 1931 xy chromaticity coordinates for RGB primaries and white point."""

    rx: float
    ry: float
    gx: float
    gy: float
    bx: float
    by: float
    wx: float
    wy: float


def _xy_to_xyz(x: float, y: float) -> NDArray[np.float64]:
    return np.array([x / y, 1.0, (1.0 - x - y) / y], dtype=np.float64)


def compute_rgb_to_xyz_matrix(primaries: GamutPrimaries) -> NDArray[np.float64]:
    """Derive 3x3 linear RGB -> CIE XYZ matrix from CIE xy primaries and white point.

    Follows SMPTE RP 177-1993:
      [X_r X_g X_b] * S = W_xyz, M = [X_r*S_r, X_g*S_g, X_b*S_b]
    """
    r_xyz = _xy_to_xyz(primaries.rx, primaries.ry)
    g_xyz = _xy_to_xyz(primaries.gx, primaries.gy)
    b_xyz = _xy_to_xyz(primaries.bx, primaries.by)
    w_xyz = _xy_to_xyz(primaries.wx, primaries.wy)
    m_prim = np.column_stack((r_xyz, g_xyz, b_xyz))
    scales = np.linalg.solve(m_prim, w_xyz)
    return m_prim * scales[np.newaxis, :]


def _bradford_adapt_matrix(
    src_white_xy: tuple[float, float], dst_white_xy: tuple[float, float]
) -> NDArray[np.float64]:
    """Compute 3x3 Bradford chromatic adaptation matrix in XYZ space."""
    if abs(src_white_xy[0] - dst_white_xy[0]) < 1e-6 and abs(
        src_white_xy[1] - dst_white_xy[1]
    ) < 1e-6:
        return np.eye(3, dtype=np.float64)
    m_bradford = np.array(
        [
            [0.8951000, 0.2664000, -0.1614000],
            [-0.7502000, 1.7135000, 0.0367000],
            [0.0389000, -0.0685000, 1.0296000],
        ],
        dtype=np.float64,
    )
    src_lms = m_bradford @ _xy_to_xyz(*src_white_xy)
    dst_lms = m_bradford @ _xy_to_xyz(*dst_white_xy)
    diag = np.diag(dst_lms / src_lms)
    return np.linalg.inv(m_bradford) @ diag @ m_bradford


# Standard Illuminant D65 (CIE 1931 2-deg)
D65 = (0.3127, 0.3290)

# Standard Rec.709 / sRGB primaries (ITU-R BT.709)
REC709_PRIMARIES = GamutPrimaries(0.6400, 0.3300, 0.3000, 0.6000, 0.1500, 0.0600, *D65)
REC2020_PRIMARIES = GamutPrimaries(0.7080, 0.2920, 0.1700, 0.7970, 0.1310, 0.0460, *D65)

# Published camera RGB primaries
VGAMUT_PRIMARIES = GamutPrimaries(0.7300, 0.2800, 0.1650, 0.8400, 0.1000, -0.0300, *D65)
SGAMUT3_CINE_PRIMARIES = GamutPrimaries(0.7660, 0.2750, 0.2250, 0.8000, 0.0890, -0.0870, *D65)
SGAMUT3_PRIMARIES = GamutPrimaries(0.7300, 0.2800, 0.1400, 0.8550, 0.1000, -0.0500, *D65)
AWG3_PRIMARIES = GamutPrimaries(0.6840, 0.3130, 0.2210, 0.8480, 0.0861, -0.1020, *D65)
AWG4_PRIMARIES = GamutPrimaries(0.7347, 0.2653, 0.1424, 0.8576, 0.0991, -0.0308, *D65)
RED_WIDE_GAMUT_PRIMARIES = GamutPrimaries(
    0.780308, 0.304253, 0.121595, 1.493994, 0.095612, -0.084589, *D65
)
BMD_WIDE_GAMUT_PRIMARIES = GamutPrimaries(
    0.7177215, 0.3171181, 0.2280410, 0.8615690, 0.1005841, -0.0820452, *D65
)
FGAMUT_C_PRIMARIES = GamutPrimaries(0.7347, 0.2653, 0.1150, 0.8264, 0.1566, 0.0177, *D65)
CANON_CINEMA_GAMUT_PRIMARIES = GamutPrimaries(
    0.7400, 0.2700, 0.1700, 1.1400, 0.0800, -0.1000, *D65
)


def compute_gamut_matrix(src: GamutPrimaries, dst: GamutPrimaries) -> FloatArray:
    """Compute 3x3 linear RGB conversion matrix from src gamut to dst gamut."""
    m_src = compute_rgb_to_xyz_matrix(src)
    m_dst = compute_rgb_to_xyz_matrix(dst)
    adapt = _bradford_adapt_matrix((src.wx, src.wy), (dst.wx, dst.wy))
    mat = np.linalg.inv(m_dst) @ adapt @ m_src
    return mat.astype(np.float32)


# ---------------------------------------------------------------------------
# Published Camera Log Transfer Functions (EOTF = log->linear, OETF = linear->log)
# ---------------------------------------------------------------------------

def srgb_to_linear(x: NDArray[np.floating]) -> FloatArray:
    """IEC 61966-2-1 sRGB EOTF (display-referred sRGB -> linear [0, 1])."""
    arr = np.asarray(x, dtype=np.float32)
    return np.where(
        arr <= 0.04045,
        arr / np.float32(12.92),
        np.power(np.maximum((arr + 0.055) / 1.055, 0.0), 2.4),
    ).astype(np.float32)


def linear_to_srgb(x: NDArray[np.floating]) -> FloatArray:
    """IEC 61966-2-1 sRGB OETF (linear -> display-referred sRGB)."""
    arr = np.asarray(x, dtype=np.float32)
    return np.where(
        arr <= 0.0031308,
        arr * np.float32(12.92),
        np.float32(1.055) * np.power(np.maximum(arr, 0.0), 1.0 / 2.4) - np.float32(0.055),
    ).astype(np.float32)


def rec709_gamma24_to_linear(x: NDArray[np.floating]) -> FloatArray:
    """ITU-R BT.1886 / Rec.709 Gamma 2.4 EOTF (preserving sign for negative excursions)."""
    arr = np.asarray(x, dtype=np.float32)
    return (np.sign(arr) * np.power(np.abs(arr), 2.4)).astype(np.float32)


def linear_to_rec709_gamma24(x: NDArray[np.floating]) -> FloatArray:
    """Inverse Rec.709 Gamma 2.4 OETF."""
    arr = np.asarray(x, dtype=np.float32)
    return (np.sign(arr) * np.power(np.abs(arr), 1.0 / 2.4)).astype(np.float32)


def vlog_to_linear(x: NDArray[np.floating]) -> FloatArray:
    """Panasonic V-Log EOTF.

    Reference: Panasonic Varicam V-Log / V-Gamut Spec Rev 1.0:
      cut = 0.181, b = 0.00873, c = 0.241514, d = 0.598206
      V < 0.181 -> (V - 0.125) / 5.6
      V >= 0.181 -> 10^((V - d) / c) - b
    """
    v = np.asarray(x, dtype=np.float32)
    b, c, d = 0.00873, 0.241514, 0.598206
    return np.where(
        v < 0.181,
        (v - 0.125) / 5.6,
        np.power(10.0, (v - d) / c) - b,
    ).astype(np.float32)


def linear_to_vlog(x: NDArray[np.floating]) -> FloatArray:
    """Panasonic V-Log OETF (cut = 0.01)."""
    l_arr = np.asarray(x, dtype=np.float32)
    b, c, d = 0.00873, 0.241514, 0.598206
    return np.where(
        l_arr < 0.01,
        5.6 * l_arr + 0.125,
        c * np.log10(np.maximum(l_arr + b, 1e-7)) + d,
    ).astype(np.float32)


def slog3_to_linear(x: NDArray[np.floating]) -> FloatArray:
    """Sony S-Log3 EOTF.

    Reference: Sony Technical Summary for S-Gamut3.Cine / S-Log3 and S-Gamut3 / S-Log3:
      cut = 171.2102946929 / 1023.0
      V >= cut -> (10^((V*1023 - 420) / 261.5)) * (0.18 + 0.01) - 0.01
      V <  cut -> (V*1023 - 95) * 0.01125 / (171.2102946929 - 95)
    """
    v = np.asarray(x, dtype=np.float32)
    cut = 171.2102946929 / 1023.0
    return np.where(
        v >= cut,
        np.power(10.0, (v * 1023.0 - 420.0) / 261.5) * 0.19 - 0.01,
        (v * 1023.0 - 95.0) * 0.01125 / (171.2102946929 - 95.0),
    ).astype(np.float32)


def linear_to_slog3(x: NDArray[np.floating]) -> FloatArray:
    """Sony S-Log3 OETF (linear cut = 0.01125)."""
    l_arr = np.asarray(x, dtype=np.float32)
    return np.where(
        l_arr >= 0.01125,
        (420.0 + np.log10(np.maximum((l_arr + 0.01) / 0.19, 1e-7)) * 261.5) / 1023.0,
        (l_arr * (171.2102946929 - 95.0) / 0.01125 + 95.0) / 1023.0,
    ).astype(np.float32)


def logc3_to_linear(x: NDArray[np.floating]) -> FloatArray:
    """ARRI ALEXA LogC3 (EI 800) EOTF.

    Reference: ARRI ALEXA LogC Curve - Usage in VFX (v3, EI 800):
      a = 5.555556, b = 0.052272, c = 0.247190, d = 0.385537, e = 5.367655, f = 0.092809
      cut = 0.010591, log_cut = e * cut + f = 0.149658
    """
    v = np.asarray(x, dtype=np.float32)
    a, b, c, d, e, f = 5.555556, 0.052272, 0.247190, 0.385537, 5.367655, 0.092809
    log_cut = e * 0.010591 + f
    return np.where(
        v > log_cut,
        (np.power(10.0, (v - d) / c) - b) / a,
        (v - f) / e,
    ).astype(np.float32)


def linear_to_logc3(x: NDArray[np.floating]) -> FloatArray:
    """ARRI ALEXA LogC3 (EI 800) OETF."""
    l_arr = np.asarray(x, dtype=np.float32)
    a, b, c, d, e, f = 5.555556, 0.052272, 0.247190, 0.385537, 5.367655, 0.092809
    return np.where(
        l_arr > 0.010591,
        c * np.log10(np.maximum(a * l_arr + b, 1e-7)) + d,
        e * l_arr + f,
    ).astype(np.float32)


def logc4_to_linear(x: NDArray[np.floating]) -> FloatArray:
    """ARRI LogC4 EOTF.

    Reference: ARRI LogC4 Specification (May 2022):
      a = (2^18 - 16) / 117.45 = 2231.826309067688
      b = (1023 - 95) / 1023 = 0.9071358748778103
      c = 95 / 1023 = 0.09286412512218964
      s = (7 * ln(2) * 2^(7 - 14*c/b)) / (a * b)
      t = (2^(14*(-c/b) + 6) - 64) / a
    """
    v = np.asarray(x, dtype=np.float32)
    a = (2.0**18 - 16.0) / 117.45
    b = (1023.0 - 95.0) / 1023.0
    c = 95.0 / 1023.0
    s = (7.0 * np.log(2.0) * (2.0 ** (7.0 - 14.0 * c / b))) / (a * b)
    t = (2.0 ** (14.0 * (-c / b) + 6.0) - 64.0) / a
    return np.where(
        v >= 0.0,
        (np.power(2.0, 14.0 * ((v - c) / b) + 6.0) - 64.0) / a,
        v * s + t,
    ).astype(np.float32)


def linear_to_logc4(x: NDArray[np.floating]) -> FloatArray:
    """ARRI LogC4 OETF."""
    l_arr = np.asarray(x, dtype=np.float32)
    a = (2.0**18 - 16.0) / 117.45
    b = (1023.0 - 95.0) / 1023.0
    c = 95.0 / 1023.0
    s = (7.0 * np.log(2.0) * (2.0 ** (7.0 - 14.0 * c / b))) / (a * b)
    t = (2.0 ** (14.0 * (-c / b) + 6.0) - 64.0) / a
    return np.where(
        l_arr >= t,
        ((np.log2(np.maximum(a * l_arr + 64.0, 1e-7)) - 6.0) / 14.0) * b + c,
        (l_arr - t) / s,
    ).astype(np.float32)


def log3g10_to_linear(x: NDArray[np.floating]) -> FloatArray:
    """RED IPP2 Log3G10 EOTF.

    Reference: RED White Paper "Understanding RED's Log3G10":
      a = 0.224282, b = 155.975327, c = 0.01, g = 15.1927
    """
    v = np.asarray(x, dtype=np.float32)
    a, b, c, g = 0.224282, 155.975327, 0.01, 15.1927
    return np.where(
        v < 0.0,
        v / g - c,
        (np.power(10.0, v / a) - 1.0) / b - c,
    ).astype(np.float32)


def linear_to_log3g10(x: NDArray[np.floating]) -> FloatArray:
    """RED IPP2 Log3G10 OETF."""
    l_arr = np.asarray(x, dtype=np.float32)
    a, b, c, g = 0.224282, 155.975327, 0.01, 15.1927
    shifted = l_arr + c
    return np.where(
        shifted < 0.0,
        shifted * g,
        a * np.log10(np.maximum(shifted * b + 1.0, 1e-7)),
    ).astype(np.float32)


def bmd_film_gen5_to_linear(x: NDArray[np.floating]) -> FloatArray:
    """Blackmagic Design Film Gen 5 EOTF.

    Reference: Blackmagic Generation 5 Color Science Technical Note:
      A = 0.08692876065491224, B = 0.005494072432257808,
      C = 0.5300133392291939, D = 8.283605932402494,
      E = 0.09246575342465753, LIN_CUT = 0.005
    """
    v = np.asarray(x, dtype=np.float32)
    a = 0.08692876065491224
    b = 0.005494072432257808
    c = 0.5300133392291939
    d = 8.283605932402494
    e = 0.09246575342465753
    log_cut = d * 0.005 + e
    return np.where(
        v < log_cut,
        (v - e) / d,
        np.exp((v - c) / a) - b,
    ).astype(np.float32)


def linear_to_bmd_film_gen5(x: NDArray[np.floating]) -> FloatArray:
    """Blackmagic Design Film Gen 5 OETF."""
    l_arr = np.asarray(x, dtype=np.float32)
    a = 0.08692876065491224
    b = 0.005494072432257808
    c = 0.5300133392291939
    d = 8.283605932402494
    e = 0.09246575342465753
    return np.where(
        l_arr < 0.005,
        d * l_arr + e,
        a * np.log(np.maximum(l_arr + b, 1e-7)) + c,
    ).astype(np.float32)


def flog_to_linear(x: NDArray[np.floating]) -> FloatArray:
    """Fujifilm F-Log EOTF.

    Reference: FUJIFILM F-Log Data Sheet Ver.1.1:
      a = 0.555556, b = 0.009468, c = 0.344676, d = 0.790453,
      e = 8.735631, f = 0.092864, cut2 = 0.100537775223865
    """
    v = np.asarray(x, dtype=np.float32)
    a, b, c, d, e, f = 0.555556, 0.009468, 0.344676, 0.790453, 8.735631, 0.092864
    cut2 = 0.100537775223865
    return np.where(
        v >= cut2,
        (np.power(10.0, (v - d) / c) - b) / a,
        (v - f) / e,
    ).astype(np.float32)


def linear_to_flog(x: NDArray[np.floating]) -> FloatArray:
    """Fujifilm F-Log OETF (cut1 = 0.00089)."""
    l_arr = np.asarray(x, dtype=np.float32)
    a, b, c, d, e, f = 0.555556, 0.009468, 0.344676, 0.790453, 8.735631, 0.092864
    return np.where(
        l_arr >= 0.00089,
        c * np.log10(np.maximum(a * l_arr + b, 1e-7)) + d,
        e * l_arr + f,
    ).astype(np.float32)


def flog2_to_linear(x: NDArray[np.floating]) -> FloatArray:
    """Fujifilm F-Log2 EOTF.

    Reference: FUJIFILM F-Log2 Data Sheet Ver.1.0:
      a = 5.555556, b = 0.064829, c = 0.245281, d = 0.384316,
      e = 8.799461, f = 0.092864, cut2 = 0.100686685370811
    """
    v = np.asarray(x, dtype=np.float32)
    a, b, c, d, e, f = 5.555556, 0.064829, 0.245281, 0.384316, 8.799461, 0.092864
    cut2 = 0.100686685370811
    return np.where(
        v >= cut2,
        (np.power(10.0, (v - d) / c) - b) / a,
        (v - f) / e,
    ).astype(np.float32)


def linear_to_flog2(x: NDArray[np.floating]) -> FloatArray:
    """Fujifilm F-Log2 OETF (cut1 = 0.000889)."""
    l_arr = np.asarray(x, dtype=np.float32)
    a, b, c, d, e, f = 5.555556, 0.064829, 0.245281, 0.384316, 8.799461, 0.092864
    return np.where(
        l_arr >= 0.000889,
        c * np.log10(np.maximum(a * l_arr + b, 1e-7)) + d,
        e * l_arr + f,
    ).astype(np.float32)


def clog2_to_linear(x: NDArray[np.floating]) -> FloatArray:
    """Canon Log 2 EOTF (normalized 0..1 -> scene linear reflection).

    Reference: Canon Log 2 White Paper (0.9 scene reflection scale):
      c1 = 0.281863093 * 0.8709937546... scaled to scene-linear:
      V >= 0.092864125 -> (10^((V - 0.092864125)/0.281863093) - 1) / 87.09937546
    """
    v = np.asarray(x, dtype=np.float32)
    offset = 0.092864125
    scale = 0.281863093
    gain = 87.09937546
    return np.where(
        v >= offset,
        (np.power(10.0, (v - offset) / scale) - 1.0) / gain,
        -(np.power(10.0, (offset - v) / scale) - 1.0) / gain,
    ).astype(np.float32)


def linear_to_clog2(x: NDArray[np.floating]) -> FloatArray:
    """Canon Log 2 OETF."""
    l_arr = np.asarray(x, dtype=np.float32)
    offset = 0.092864125
    scale = 0.281863093
    gain = 87.09937546
    return np.where(
        l_arr >= 0.0,
        scale * np.log10(np.maximum(l_arr * gain + 1.0, 1e-7)) + offset,
        -scale * np.log10(np.maximum(-l_arr * gain + 1.0, 1e-7)) + offset,
    ).astype(np.float32)


def clog3_to_linear(x: NDArray[np.floating]) -> FloatArray:
    """Canon Log 3 EOTF.

    Reference: Canon Log 3 White Paper:
      a = 0.42889912, b = 14.98325, c = 0.069886632,
      d = 0.092864125, m = 2.3069815 (continuous piecewise around +-0.014 linear)
    """
    v = np.asarray(x, dtype=np.float32)
    a, b, c = 0.42889912, 14.98325, 0.069886632
    d, m = 0.092864125, 2.3069815
    pos_cut = a * np.log10(0.014 * b + 1.0) + c
    neg_cut = -a * np.log10(0.014 * b + 1.0) + (d - (c - d))
    # Linear segment continuity around 0.0:
    lin_low = m * (-0.014) + d
    lin_high = m * 0.014 + d
    return np.where(
        v >= lin_high,
        (np.power(10.0, (v - c) / a) - 1.0) / b,
        np.where(
            v <= lin_low,
            -(np.power(10.0, (2.0 * d - c - v) / a) - 1.0) / b,
            (v - d) / m,
        ),
    ).astype(np.float32)


def linear_to_clog3(x: NDArray[np.floating]) -> FloatArray:
    """Canon Log 3 OETF."""
    l_arr = np.asarray(x, dtype=np.float32)
    a, b, c = 0.42889912, 14.98325, 0.069886632
    d, m = 0.092864125, 2.3069815
    return np.where(
        l_arr > 0.014,
        a * np.log10(np.maximum(l_arr * b + 1.0, 1e-7)) + c,
        np.where(
            l_arr < -0.014,
            -a * np.log10(np.maximum(-l_arr * b + 1.0, 1e-7)) + (2.0 * d - c),
            m * l_arr + d,
        ),
    ).astype(np.float32)


def nlog_to_linear(x: NDArray[np.floating]) -> FloatArray:
    """Nikon N-Log EOTF.

    Reference: Nikon N-Log Specification Document:
      cut_log = 452 / 1023 (~0.328 linear)
      V <  452/1023 -> (V * 1023 / 650)^3 - 0.0075
      V >= 452/1023 -> exp((V * 1023 - 619) / 150)
    """
    v = np.asarray(x, dtype=np.float32)
    cut_log = 650.0 * ((0.328 + 0.0075) ** (1.0 / 3.0)) / 1023.0
    return np.where(
        v < cut_log,
        np.power(np.maximum(v * 1023.0 / 650.0, 0.0), 3.0) - 0.0075,
        np.exp((v * 1023.0 - 619.0) / 150.0),
    ).astype(np.float32)


def linear_to_nlog(x: NDArray[np.floating]) -> FloatArray:
    """Nikon N-Log OETF (linear cut = 0.328)."""
    l_arr = np.asarray(x, dtype=np.float32)
    return np.where(
        l_arr < 0.328,
        650.0 * np.power(np.maximum(l_arr + 0.0075, 0.0), 1.0 / 3.0) / 1023.0,
        (150.0 * np.log(np.maximum(l_arr, 1e-7)) + 619.0) / 1023.0,
    ).astype(np.float32)


def apple_log_to_linear(x: NDArray[np.floating]) -> FloatArray:
    """Apple Log EOTF (iPhone 15 Pro / 16 Pro / 17 Pro, BT.2020 gamut).

    Reference: Apple Log Profile White Paper (Sept 2023):
      R0 = -0.05641088, Rt = 0.01, c = 47.28711236,
      beta = 0.00964052, gamma = 0.08550479, delta = 0.69336945,
      Pt = c * (Rt - R0)^2
    """
    p = np.asarray(x, dtype=np.float32)
    r0 = -0.05641088
    rt = 0.01
    c = 47.28711236
    beta = 0.00964052
    gamma = 0.08550479
    delta = 0.69336945
    pt = c * (rt - r0) ** 2
    return np.where(
        p >= pt,
        np.power(2.0, (p - delta) / gamma) - beta,
        np.where(p >= 0.0, np.sqrt(np.maximum(p / c, 0.0)) + r0, r0),
    ).astype(np.float32)


def linear_to_apple_log(x: NDArray[np.floating]) -> FloatArray:
    """Apple Log OETF (Apple Log Profile White Paper)."""
    r = np.asarray(x, dtype=np.float32)
    r0 = -0.05641088
    rt = 0.01
    c = 47.28711236
    beta = 0.00964052
    gamma = 0.08550479
    delta = 0.69336945
    return np.where(
        r >= rt,
        gamma * np.log2(np.maximum(r + beta, 1e-7)) + delta,
        np.where(r >= r0, c * np.power(r - r0, 2.0), 0.0),
    ).astype(np.float32)


def hlg_to_linear(x: NDArray[np.floating]) -> FloatArray:
    """ITU-R BT.2100 HLG inverse OETF (normalized [0, 1] -> relative scene linear)."""
    e = np.asarray(x, dtype=np.float32)
    a = 0.17883277
    b = 1.0 - 4.0 * a
    c = 0.5 - a * np.log(4.0 * a)
    return np.where(
        e <= 0.5,
        (e * e) / 3.0,
        (np.exp((e - c) / a) + b) / 12.0,
    ).astype(np.float32)


def linear_to_hlg(x: NDArray[np.floating]) -> FloatArray:
    """ITU-R BT.2100 HLG OETF (relative scene linear -> [0, 1])."""
    l_arr = np.maximum(np.asarray(x, dtype=np.float32), 0.0)
    a = 0.17883277
    b = 1.0 - 4.0 * a
    c = 0.5 - a * np.log(4.0 * a)
    return np.where(
        l_arr <= 1.0 / 12.0,
        np.sqrt(3.0 * l_arr),
        a * np.log(np.maximum(12.0 * l_arr - b, 1e-7)) + c,
    ).astype(np.float32)


def samsung_log_to_linear(x: NDArray[np.floating]) -> FloatArray:
    """Samsung Log EOTF (Galaxy S25 series, BT.2020 gamut).

    C1-continuous piecewise fit verified against DaVinci Resolve's shipped
    `Samsung Log to Linear.cube` (10-bit black=128, 18% mid-grey=540):
      a = 0.112478, b = 0.0004, c = 0.720500, x_cut = 0.1875
      x >= x_cut -> exp((x - c) / a) - b
      x <  x_cut -> L_cut + s_cut*(x - x_cut) - k*(x_cut - x)^2
    """
    v = np.asarray(x, dtype=np.float32)
    a = 0.112478
    b = 0.0004
    c = 0.720500
    x_cut = 0.1875
    l_cut = float(np.exp((x_cut - c) / a) - b)
    s_cut = (l_cut + b) / a
    k = (l_cut - s_cut * x_cut - (-0.0500028)) / (x_cut ** 2)
    return np.where(
        v >= x_cut,
        np.exp((v - c) / a) - b,
        l_cut + s_cut * (v - x_cut) - k * np.power(x_cut - v, 2.0),
    ).astype(np.float32)


def linear_to_samsung_log(x: NDArray[np.floating]) -> FloatArray:
    """Samsung Log OETF (exact analytical inverse of samsung_log_to_linear)."""
    l_arr = np.asarray(x, dtype=np.float32)
    a = 0.112478
    b = 0.0004
    c = 0.720500
    x_cut = 0.1875
    l_cut = float(np.exp((x_cut - c) / a) - b)
    s_cut = (l_cut + b) / a
    k = (l_cut - s_cut * x_cut - (-0.0500028)) / (x_cut ** 2)
    return np.where(
        l_arr >= l_cut,
        a * np.log(np.maximum(l_arr + b, 1e-8)) + c,
        x_cut
        + (s_cut - np.sqrt(np.maximum(s_cut ** 2 + 4.0 * k * (l_cut - l_arr), 0.0)))
        / (2.0 * k),
    ).astype(np.float32)


def linear_rec709_to_oklab(lin_rgb: FloatArray) -> FloatArray:
    """Convert linear Rec.709 RGB to perceptual Oklab (L, a, b)."""
    r = lin_rgb[..., 0]
    g = lin_rgb[..., 1]
    b = lin_rgb[..., 2]
    l_cone = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m_cone = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s_cone = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b

    l_p = np.cbrt(l_cone)
    m_p = np.cbrt(m_cone)
    s_p = np.cbrt(s_cone)

    ok_l = 0.2104542553 * l_p + 0.7936177850 * m_p - 0.0040720468 * s_p
    ok_a = 1.9779984951 * l_p - 2.4285922050 * m_p + 0.4505937099 * s_p
    ok_b = 0.0259040371 * l_p + 0.7827717662 * m_p - 0.8086757660 * s_p
    return np.stack((ok_l, ok_a, ok_b), axis=-1).astype(np.float32)


def oklab_to_linear_rec709(oklab: FloatArray) -> FloatArray:
    """Convert Oklab (L, a, b) back to linear Rec.709 RGB."""
    ok_l = oklab[..., 0]
    ok_a = oklab[..., 1]
    ok_b = oklab[..., 2]

    l_p = ok_l + 0.3963377774 * ok_a + 0.2158037573 * ok_b
    m_p = ok_l - 0.1055613458 * ok_a - 0.0638541728 * ok_b
    s_p = ok_l - 0.0894841775 * ok_a - 1.2914855480 * ok_b

    l_cone = l_p * l_p * l_p
    m_cone = m_p * m_p * m_p
    s_cone = s_p * s_p * s_p

    r = +4.0767416621 * l_cone - 3.3077115913 * m_cone + 0.2309699292 * s_cone
    g = -1.2684380046 * l_cone + 2.6097574011 * m_cone - 0.3413193965 * s_cone
    b = -0.0041960863 * l_cone - 0.7034186147 * m_cone + 1.7076147010 * s_cone
    return np.stack((r, g, b), axis=-1).astype(np.float32)


@dataclass(frozen=True)
class CSTProfile:
    """Complete Color Space Transform profile for a camera brand/gamma/gamut."""

    brand: str
    name: str
    primaries: GamutPrimaries
    eotf: Callable[[NDArray[np.floating]], FloatArray]
    oetf: Callable[[NDArray[np.floating]], FloatArray]
    is_display_referred: bool = False

    @property
    def to_rec709_matrix(self) -> FloatArray:
        """3x3 matrix converting linear camera RGB -> linear Rec.709 RGB."""
        return compute_gamut_matrix(self.primaries, REC709_PRIMARIES)

    @property
    def from_rec709_matrix(self) -> FloatArray:
        """3x3 matrix converting linear Rec.709 RGB -> linear camera RGB."""
        return compute_gamut_matrix(REC709_PRIMARIES, self.primaries)


CST_PROFILES: dict[str, list[CSTProfile]] = {
    "Panasonic": [
        CSTProfile("Panasonic", "V-Log / V-Gamut", VGAMUT_PRIMARIES, vlog_to_linear, linear_to_vlog),
    ],
    "Sony": [
        CSTProfile(
            "Sony",
            "S-Log3 / S-Gamut3.Cine",
            SGAMUT3_CINE_PRIMARIES,
            slog3_to_linear,
            linear_to_slog3,
        ),
        CSTProfile(
            "Sony",
            "S-Log3 / S-Gamut3",
            SGAMUT3_PRIMARIES,
            slog3_to_linear,
            linear_to_slog3,
        ),
    ],
    "ARRI": [
        CSTProfile("ARRI", "LogC3 / AWG3", AWG3_PRIMARIES, logc3_to_linear, linear_to_logc3),
        CSTProfile("ARRI", "LogC4 / AWG4", AWG4_PRIMARIES, logc4_to_linear, linear_to_logc4),
    ],
    "RED": [
        CSTProfile(
            "RED",
            "Log3G10 / REDWideGamutRGB",
            RED_WIDE_GAMUT_PRIMARIES,
            log3g10_to_linear,
            linear_to_log3g10,
        ),
    ],
    "Blackmagic": [
        CSTProfile(
            "Blackmagic",
            "BMD Film Gen 5 / BMD Wide Gamut",
            BMD_WIDE_GAMUT_PRIMARIES,
            bmd_film_gen5_to_linear,
            linear_to_bmd_film_gen5,
        ),
    ],
    "Fujifilm": [
        CSTProfile("Fujifilm", "F-Log / F-Gamut", REC2020_PRIMARIES, flog_to_linear, linear_to_flog),
        CSTProfile(
            "Fujifilm",
            "F-Log2 / F-Gamut C",
            FGAMUT_C_PRIMARIES,
            flog2_to_linear,
            linear_to_flog2,
        ),
    ],
    "Canon": [
        CSTProfile(
            "Canon",
            "Canon Log 2 / Cinema Gamut",
            CANON_CINEMA_GAMUT_PRIMARIES,
            clog2_to_linear,
            linear_to_clog2,
        ),
        CSTProfile(
            "Canon",
            "Canon Log 3 / Cinema Gamut",
            CANON_CINEMA_GAMUT_PRIMARIES,
            clog3_to_linear,
            linear_to_clog3,
        ),
    ],
    "Nikon": [
        CSTProfile("Nikon", "N-Log / Rec.2020", REC2020_PRIMARIES, nlog_to_linear, linear_to_nlog),
    ],
    "Apple": [
        CSTProfile(
            "Apple",
            "Apple Log / Rec.2020",
            REC2020_PRIMARIES,
            apple_log_to_linear,
            linear_to_apple_log,
        ),
        CSTProfile(
            "Apple",
            "Apple Rec.2020 / HLG",
            REC2020_PRIMARIES,
            hlg_to_linear,
            linear_to_hlg,
        ),
    ],
    "Samsung": [
        CSTProfile(
            "Samsung",
            "Samsung Log / BT.2020",
            REC2020_PRIMARIES,
            samsung_log_to_linear,
            linear_to_samsung_log,
        ),
    ],
    "Standard / Rec.709": [
        CSTProfile(
            "Standard / Rec.709",
            "Rec.709 / Gamma 2.4",
            REC709_PRIMARIES,
            rec709_gamma24_to_linear,
            linear_to_rec709_gamma24,
            is_display_referred=True,
        ),
        CSTProfile(
            "Standard / Rec.709",
            "sRGB / IEC 61966-2-1",
            REC709_PRIMARIES,
            srgb_to_linear,
            linear_to_srgb,
            is_display_referred=True,
        ),
    ],
}


def get_profiles_for_brand(brand: str) -> list[str]:
    """Return ordered gamma/gamut profile names for a camera brand."""
    profiles = CST_PROFILES.get(brand)
    if not profiles:
        return [p.name for p in CST_PROFILES["Standard / Rec.709"]]
    return [p.name for p in profiles]


def get_cst_profile(brand: str, profile_name: str) -> CSTProfile:
    """Look up a CSTProfile by brand and profile name, falling back cleanly."""
    candidates = CST_PROFILES.get(brand, CST_PROFILES["Standard / Rec.709"])
    for prof in candidates:
        if prof.name == profile_name:
            return prof
    return candidates[0]


def _soft_highlight_rolloff(linear_rgb: FloatArray, knee: float = 0.72, limit: float = 12.0) -> FloatArray:
    """Smooth, invertible filmic shoulder mapping [0, limit] -> [0, 1] for log highlights."""
    arr = np.maximum(linear_rgb, 0.0)
    scale = 1.0 - knee
    # Smooth Michaelis-Menten / rational shoulder above `knee`, preserving mid-grey 0.18 linearly.
    excess = np.maximum(arr - knee, 0.0)
    max_excess = max(limit - knee, 1e-4)
    compressed = knee + scale * (excess / (excess + scale * (1.0 + scale / max_excess)))
    return np.where(arr <= knee, arr, compressed).astype(np.float32)


def _inverse_highlight_rolloff(display_linear: FloatArray, knee: float = 0.72, limit: float = 12.0) -> FloatArray:
    """Analytical inverse of _soft_highlight_rolloff for camera round-trip evaluation."""
    arr = np.clip(display_linear, 0.0, 0.9995)
    scale = 1.0 - knee
    k_factor = scale * (1.0 + scale / max(limit - knee, 1e-4))
    y = np.maximum(arr - knee, 0.0)
    inv = knee + (y * k_factor) / np.maximum(scale - y, 1e-5)
    return np.where(arr <= knee, arr, inv).astype(np.float32)


def camera_to_working_rec709(rgb: FloatArray, brand: str, profile_name: str) -> FloatArray:
    """Transform normalized [0, 1] camera RGB into Rec.709 Gamma 2.4 working space."""
    prof = get_cst_profile(brand, profile_name)
    if prof.name == "Rec.709 / Gamma 2.4":
        return np.clip(rgb, 0.0, 1.0).astype(np.float32)
    linear_cam = prof.eotf(rgb)
    linear_709 = linear_cam @ prof.to_rec709_matrix.T
    if not prof.is_display_referred:
        linear_709 = _soft_highlight_rolloff(linear_709)
    linear_709 = np.clip(linear_709, 0.0, 1.0)
    return np.clip(linear_to_rec709_gamma24(linear_709), 0.0, 1.0).astype(np.float32)


def working_rec709_to_camera(rgb: FloatArray, brand: str, profile_name: str) -> FloatArray:
    """Transform Rec.709 Gamma 2.4 working RGB back to camera log/gamut encoding."""
    prof = get_cst_profile(brand, profile_name)
    if prof.name == "Rec.709 / Gamma 2.4":
        return np.clip(rgb, 0.0, 1.0).astype(np.float32)
    linear_709 = rec709_gamma24_to_linear(np.clip(rgb, 0.0, 1.0))
    if not prof.is_display_referred:
        linear_709 = _inverse_highlight_rolloff(linear_709)
    linear_cam = linear_709 @ prof.from_rec709_matrix.T
    return np.clip(prof.oetf(linear_cam), 0.0, 1.0).astype(np.float32)


def working_to_display_rec709(rgb: FloatArray) -> FloatArray:
    """Final display-output trim for CST_OUT: soft gamut/clip guard in Rec.709 Gamma 2.4."""
    return np.clip(rgb, 0.0, 1.0).astype(np.float32)
