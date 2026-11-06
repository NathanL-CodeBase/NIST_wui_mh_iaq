"""
PurpleAir PA-II channel conversion and wildfire-smoke corrections.

Purpose
-------
Convert the PurpleAir map/portal "Raw PM2.5" export to the Plantower cf_1
channel and apply the two published wildfire-smoke corrections used in the
bracketing analysis (Section 3.2.4):

1. Delp and Singer (2020) adjustment factors (AF = reference / sensor) for the
   PA-II cf_1 data stream during the 2018 Camp Fire. Regional event-specific
   AF 0.485; site medians 0.419 (Davis) to 0.635 (San Rafael), Table 2.
   PA-II data tracked the reference linearly to above 200 ug/m3.
2. Barkjohn et al. (2022) extended U.S.-wide correction for extreme smoke,
   defined on cf_1 with PurpleAir relative humidity (RH, %):
       PAcf_1 < 570            : 0.524 PA - 0.0862 RH + 5.75
       570 <= PAcf_1 < 611     : linear blend, quadratic weight 0.0244 PA - 13.9
       PAcf_1 >= 611           : 4.21e-4 PA^2 + 0.392 PA + 3.44
   Developed on hourly averages. The 2024 correction (Sensors 24, 7871)
   fixed the plotted extended line in Figure 5 and relabeled the Nilson
   comparison; it did not change these coefficients.

Channel handling
----------------
The PurpleAir map "Raw PM2.5" layer reports cf_atm for sensors registered as
outdoor and cf_1 for sensors registered as indoor (PurpleAir community
documentation). The Morning Room PA-II was registered as outdoor, so its
export is cf_atm. Barkjohn et al. (2022; restated in the 2024 correction,
Sensors 24, 7871) describe the Plantower relationship between the channels: cf_atm equals cf_1 up to cf_1 = 30 ug/m3, then the
ratio cf_atm / cf_1 falls to 0.66 at cf_1 = 80 ug/m3. This module inverts
that relationship with a linear ratio ramp between 30 and 80 ug/m3 and a
constant 0.66 above 80 ug/m3. The ramp shape is an approximation; it only
affects readings between 30 and 53 ug/m3 cf_atm, far below the peak values.

Author: Nathan Lima
Created: 2026-11-06
Update log:
    2026-11-06: Created for the v6 bracketing revision. Coefficients
        checked against the 2024 correction notice.
"""

import numpy as np
import pandas as pd

# cf_atm / cf_1 relationship (Barkjohn et al., 2022).
CF1_RATIO_START = 30.0   # cf_1 (ug/m3) below which cf_atm == cf_1
CF1_RATIO_END = 80.0     # cf_1 (ug/m3) at and above which cf_atm / cf_1 = 0.66
ATM_TO_CF1_RATIO = 0.66

# Delp and Singer (2020), PA-II cf_1, Camp Fire (AF = reference / sensor).
DS_AF_REGIONAL = 0.485
DS_AF_SITE_MIN = 0.419   # Davis site median, Table 2
DS_AF_SITE_MAX = 0.635   # San Rafael site median, Table 2

# Barkjohn et al. (2022) extended correction coefficients.
BK_LIN_SLOPE = 0.524
BK_LIN_RH = -0.0862
BK_LIN_INT = 5.75
BK_Q_A = 4.21e-4
BK_Q_B = 0.392
BK_Q_C = 3.44
BK_BLEND_LO = 570.0
BK_BLEND_HI = 611.0
BK_BLEND_SLOPE = 0.0244
BK_BLEND_INT = -13.9


def atm_to_cf1(atm):
    """
    Convert Plantower cf_atm PM2.5 to cf_1 PM2.5.

    Parameters
    ----------
    atm : array-like
        cf_atm PM2.5 (ug/m3).

    Returns
    -------
    numpy.ndarray
        cf_1 PM2.5 (ug/m3), NaN where the input is NaN.

    Notes
    -----
    Forward model: cf_atm = cf_1 * r(cf_1), with r = 1 below 30, r = 0.66 at
    and above 80, and r linear in cf_1 between them. In the ramp,
    cf_atm = c (1 - k (c - 30)) with k = 0.34 / 50, a quadratic in c solved
    for the root that is continuous with both end segments.
    """
    a = np.asarray(atm, dtype=float)
    out = np.full_like(a, np.nan)
    atm_ramp_end = CF1_RATIO_END * ATM_TO_CF1_RATIO

    low = a <= CF1_RATIO_START
    high = a >= atm_ramp_end
    mid = ~low & ~high & ~np.isnan(a)

    out[low] = a[low]
    out[high] = a[high] / ATM_TO_CF1_RATIO
    if mid.any():
        k = (1.0 - ATM_TO_CF1_RATIO) / (CF1_RATIO_END - CF1_RATIO_START)
        # k c^2 - (1 + 30 k) c + atm = 0, smaller root lies in [30, 80].
        b = 1.0 + CF1_RATIO_START * k
        out[mid] = (b - np.sqrt(b * b - 4.0 * k * a[mid])) / (2.0 * k)
    return out


def delp_singer(cf1, af):
    """Apply a Delp and Singer (2020) adjustment factor to cf_1 PM2.5."""
    return np.asarray(cf1, dtype=float) * af


def barkjohn_extended(cf1, rh):
    """
    Barkjohn et al. (2022) extended U.S.-wide correction.

    Parameters
    ----------
    cf1 : array-like
        PurpleAir cf_1 PM2.5 (ug/m3), channel average.
    rh : array-like
        PurpleAir relative humidity (%). Only used below 611 ug/m3 cf_1.

    Returns
    -------
    numpy.ndarray
        Corrected PM2.5 (ug/m3).
    """
    pa = np.asarray(cf1, dtype=float)
    rh = np.broadcast_to(np.asarray(rh, dtype=float), pa.shape)
    lin = BK_LIN_SLOPE * pa + BK_LIN_RH * rh + BK_LIN_INT
    quad = BK_Q_A * pa ** 2 + BK_Q_B * pa + BK_Q_C
    w = np.clip(BK_BLEND_SLOPE * pa + BK_BLEND_INT, 0.0, 1.0)
    out = np.where(pa < BK_BLEND_LO, lin, np.where(pa >= BK_BLEND_HI, quad, w * quad + (1 - w) * lin))
    return np.where(np.isnan(pa), np.nan, out)


def load_purpleair_rh(purpleair_dir, sensor_tag="PA2"):
    """
    Load and concatenate the per-download PurpleAir humidity exports.

    Parameters
    ----------
    purpleair_dir : pathlib.Path
        Folder holding the dated download subfolders.
    sensor_tag : str
        File tag of the sensor ('PA2' is the Morning Room PA-II).

    Returns
    -------
    pandas.DataFrame
        Columns 'DateTime' and 'RH' (%), sorted, duplicates removed. Empty if
        no files are found.
    """
    frames = []
    for f in sorted(purpleair_dir.glob(f"*/*{sensor_tag}_humidity.csv")):
        d = pd.read_csv(f, encoding="utf-8-sig")
        val_cols = [c for c in d.columns if c not in ("DateTime", "Average")]
        if not val_cols:
            continue
        frames.append(pd.DataFrame({"DateTime": pd.to_datetime(d["DateTime"]),
                                    "RH": pd.to_numeric(d[val_cols[0]], errors="coerce")}))
    if not frames:
        return pd.DataFrame(columns=["DateTime", "RH"])
    rh = pd.concat(frames).dropna().drop_duplicates("DateTime").sort_values("DateTime")
    return rh.reset_index(drop=True)


def correct_series(df_pa, rh, tolerance_min=3.0):
    """
    Add cf_1 and corrected PM2.5 columns to a PurpleAir frame.

    Parameters
    ----------
    df_pa : pandas.DataFrame
        Must hold 'DateTime' and 'Average' (cf_atm, ug/m3).
    rh : pandas.DataFrame
        Output of load_purpleair_rh.
    tolerance_min : float
        Nearest-match tolerance for joining RH to PM rows (minutes).

    Returns
    -------
    pandas.DataFrame
        Copy with 'RH', 'cf1', 'ds_low', 'ds_regional', 'ds_high', 'bk_ext'.
    """
    out = df_pa[["DateTime", "Average"]].copy()
    out["Average"] = pd.to_numeric(out["Average"], errors="coerce")
    out = out.dropna(subset=["DateTime"]).sort_values("DateTime")
    if rh is not None and not rh.empty:
        out = pd.merge_asof(out, rh, on="DateTime", direction="nearest",
                            tolerance=pd.Timedelta(minutes=tolerance_min))
    else:
        out["RH"] = np.nan
    out["cf1"] = atm_to_cf1(out["Average"].to_numpy())
    out["ds_low"] = delp_singer(out["cf1"], DS_AF_SITE_MIN)
    out["ds_regional"] = delp_singer(out["cf1"], DS_AF_REGIONAL)
    out["ds_high"] = delp_singer(out["cf1"], DS_AF_SITE_MAX)
    out["bk_ext"] = barkjohn_extended(out["cf1"].to_numpy(), out["RH"].to_numpy())
    return out
