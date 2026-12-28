"""
AeroTrak coincidence: SMPS-based test, 1-3 um channel share, and SMPS checks.

Purpose: Reproduces the review checks behind Section 3.2.2 and SI Section S.4 of
         the WUI fire smoke instrument paper (v6). For each AeroTrak burn-unit
         record it finds the 0.3-0.5 um (Ch1) trough during peak smoke and
         reports the total count and the share of PM3 mass in the 1.0-3.0 um
         channel at the Ch1 rise peak, the trough, the PM3 maximum, and garage
         closure + 2 h. In Bedroom 2 it compares the AeroTrak1 total count with
         an SMPS-based estimate of the true count: the SMPS 300-437 nm band is
         scaled to the AeroTrak total using only times when the AeroTrak total
         is below 100 cm-3 (spec-model loss under 5 %), and the Poisson form
         n_meas = n_true exp(-n_true V) is fitted to all points. The fitted V,
         its sensitivity to the scale factor and to each burn, the SMPS ratio to
         AeroTrak1 Ch1 outside and during overload, and a check of whether the
         SMPS volume distribution can anchor PM2.5 are written out.

Inputs (resolved through data_config.json):
    aerotrak_bedroom / aerotrak_kitchen : all_data.xlsx (via aerotrak_coincidence)
    smps                                : MH_apollo_bed_MMDDYYYY_NumConc.xlsx
    burn_log                            : burn_log.xlsx, Sheet2

Outputs (ISO-dated names):
    coincidence_analysis/<date>_aerotrak_record_metrics.csv
    coincidence_analysis/<date>_smps_vs_aerotrak1_ratios.csv
    coincidence_analysis/<date>_aerotrak1_vs_smps_points.csv
    coincidence_analysis/<date>_smps_fitted_V_sensitivity.csv
    coincidence_analysis/<date>_smps_volume_extrapolation.csv
    coincidence_analysis/<date>_aerotrak_smps_coincidence_summary.md
    coincidence_figures/<date>_aerotrak1_reported_vs_smps_true_spec.{pdf,png}
        (main-text Figure 3b: data and the spec curve only)
    coincidence_figures/<date>_aerotrak1_reported_vs_smps_true_fit.{pdf,png}
        (SI: data, spec curve, and fitted curve)
    coincidence_figures/<date>_reversal_channels_burn3_bedroom2.{pdf,png}
        (main-text Figure 3a)
    coincidence_figures/<date>_reversal_channels_all_records.{pdf,png} (SI)

Author: Nathan Lima
Created: 2026-12-27
Update log:
    2026-12-27  Ported from the review check script
                (manuscript_drafts/WUI_Instruments/review_checks_2026-12-21/
                scripts/coincidence_smps_checks.py) onto the project loaders,
                burn log, and journal figure style.
    2026-12-27  Added --overwrite; without it, same-day outputs are not
                replaced and the run stops with FileExistsError.
    2026-12-27  Garage-closure line named in the legend of both reversal
                figures (it was unlabeled in the Figure 3 Burn 3 panel).
"""

import sys
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))
from src.aerotrak_coincidence import (  # noqa: E402
    BEDROOM_SEALED_BURNS,
    BURN_COVERAGE,
    COINCIDENCE_LOSS_SPEC,
    COINCIDENCE_THRESHOLD_CM3,
    TOTAL_COL,
    V_CENTRAL,
    V_SPEC_REPORTED,
    _load_aerotrak_all,
    _load_burn_log,
    _load_smps_numconc,
    _smps_300_437,
)
from src.data_paths import get_common_file  # noqa: E402
from src.plot_style import OKABE_ITO  # noqa: E402
from src.plot_style import figsize as journal_figsize  # noqa: E402
from src.project_style import dated_stem, journal_style, save_pdf_png  # noqa: E402
from src.smps_units import channels_per_decade  # noqa: E402

# ==============================================================================
# CONSTANTS
# ==============================================================================

CH1_COL = "Ʃ0.3-0.5µm (#/cm³)"
CH3_COL = "Ʃ1.0-3.0µm (#/cm³)"
CH3_MASS_COL = "PM1.0-3.0 Diff (µg/m³)"
PM3_COL = "PM3 (µg/m³)"

# Trough search: lowest Ch1 while the total count stays at or above this share
# of its maximum, from ignition to garage closure + TROUGH_SEARCH_AFTER_GC. This
# excludes the post-air-cleaner decay, where Ch1 is low because smoke is gone.
TROUGH_TOTAL_FRAC = 0.2
TROUGH_SEARCH_AFTER_GC = pd.Timedelta("60min")

# Mean window for point values (AeroTrak 1-min record)
POINT_HALF_WINDOW = pd.Timedelta("1min")
DECAY_HALF_WINDOW = pd.Timedelta("5min")
GC_PLUS = pd.Timedelta("2h")

# SMPS-based true count: scale factor set where the AeroTrak total is low
K_CAL_TOTAL_MIN = 5.0  # cm-3, avoids near-zero ratios
K_CAL_TOTAL_MAX = 100.0  # cm-3, spec-model loss < 5 %
K_CAL_SMPS_MIN = 3.0  # cm-3
FIT_MIN = 5.0  # cm-3, both axes
SMPS_SCAN_MID = pd.Timedelta(seconds=67)  # half of the ~135 s scan
V_GRID = np.linspace(1.0e-4, 8.0e-4, 2801)  # cm3, step 2.5e-7

SMPS_BAND = (300.0, 437.0)  # nm
OPEN_BEDROOM_BURNS = [b for b in BURN_COVERAGE["AeroTrak1"] if b not in BEDROOM_SEALED_BURNS]

# Lognormal bounds for the volume check (keep modes physical)
GMD_BOUNDS_NM = (20.0, 600.0)
GSD_BOUNDS = (1.2, 2.6)

COLORS = {
    "total": OKABE_ITO["black"],
    "ch1": OKABE_ITO["blue"],
    "ch3": OKABE_ITO["vermillion"],
    "smps": OKABE_ITO["orange"],
    "spec": OKABE_ITO["blue"],
    "fit": OKABE_ITO["vermillion"],
}
BURN_MARKERS = ["o", "s", "^", "D", "v", "P"]
BURN_COLORS = [OKABE_ITO[k] for k in ("skyblue", "green", "orange", "purple", "blue", "black")]


# ==============================================================================
# HELPERS
# ==============================================================================


def _burn_times(bl_row: pd.Series) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Return (ignition, garage closed) for a burn-log row."""
    return pd.Timestamp(bl_row["Ignition"]), pd.Timestamp(bl_row["garage closed"])


def _window_mean(s: pd.Series, t: pd.Timestamp, half: pd.Timedelta) -> float:
    """Mean of a time-indexed series within +/- half of t."""
    w = s.loc[t - half : t + half].dropna()
    return float(w.mean()) if len(w) else np.nan


def _upper_root(n_meas: float, v_cm3: float) -> float:
    """Upper (overloaded-branch) root of n exp(-nV) = n_meas, by bisection."""
    if not np.isfinite(n_meas) or n_meas <= 0 or n_meas >= np.exp(-1.0) / v_cm3:
        return np.nan
    lo, hi = 1.0 / v_cm3, 1.0e7
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if mid * np.exp(-mid * v_cm3) > n_meas:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _indexed(df_at: pd.DataFrame) -> pd.DataFrame:
    """AeroTrak frame indexed by its (shifted) timestamp."""
    return df_at.set_index("Date and Time").sort_index()


def _smps_indexed(df_smps: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """SMPS scans as a time-indexed frame of per-channel dN, and the midpoints."""
    # Some exports carry an unlabeled trailing column read as a NaN label; keep
    # only finite diameter midpoints.
    size_cols = [
        c for c in df_smps.columns
        if isinstance(c, float) and not isinstance(c, bool) and np.isfinite(c)
    ]
    X = df_smps.set_index("datetime")[size_cols].sort_index()
    return X, np.asarray(size_cols, dtype=float)


# ==============================================================================
# PER-RECORD METRICS
# ==============================================================================


def record_metrics(at: pd.DataFrame, unit: str, burn_log: pd.DataFrame) -> pd.DataFrame:
    """
    Peak, trough, and 1-3 um channel share of PM3 for one AeroTrak unit.

    Parameters
    ----------
    at : pd.DataFrame
        Time-indexed AeroTrak record with count and mass columns.
    unit : str
        "AeroTrak1" or "AeroTrak2".
    burn_log : pd.DataFrame
        Burn log with 'Burn ID', 'Ignition', 'garage closed'.

    Returns
    -------
    pd.DataFrame
        One row per burn-unit record.
    """
    rows = []
    for burn_id in BURN_COVERAGE[unit]:
        bl = burn_log[burn_log["Burn ID"] == burn_id]
        if bl.empty:
            continue
        ign, gc = _burn_times(bl.iloc[0])
        d = at.loc[ign - pd.Timedelta("30min") : ign + pd.Timedelta("4h")]
        if d.empty or TOTAL_COL not in d.columns:
            continue
        srch = d.loc[ign : gc + TROUGH_SEARCH_AFTER_GC]
        hi = srch[srch[TOTAL_COL] >= TROUGH_TOTAL_FRAC * srch[TOTAL_COL].max()]
        t_tr = hi[CH1_COL].idxmin()
        t_rise = d.loc[ign:t_tr, CH1_COL].idxmax()
        t_pm3 = srch[PM3_COL].idxmax()
        t2h = gc + GC_PLUS

        def share(t: pd.Timestamp) -> float:
            pm3 = _window_mean(d[PM3_COL], t, POINT_HALF_WINDOW)
            m3 = _window_mean(d[CH3_MASS_COL], t, POINT_HALF_WINDOW)
            return m3 / pm3 if pm3 > 0 else np.nan

        sealed = unit == "AeroTrak1" and burn_id in BEDROOM_SEALED_BURNS
        n_tot_peak = float(d[TOTAL_COL].max())
        rows.append(
            {
                "burn": burn_id,
                "instrument": unit,
                "location": "bedroom2" if unit == "AeroTrak1" else "morning_room",
                "bedroom_sealed": sealed,
                "ch1_peak_cm3": float(d[CH1_COL].max()),
                "total_peak_cm3": n_tot_peak,
                "V_max_from_total_peak_cm3": float(np.exp(-1.0) / n_tot_peak),
                "t_ch1_rise_peak": t_rise,
                "ch1_rise_peak_cm3": float(d.at[t_rise, CH1_COL]),
                "ch3_rise_peak_cm3": float(d.at[t_rise, CH3_COL]),
                "t_ch1_trough": t_tr,
                "ch1_trough_cm3": float(d.at[t_tr, CH1_COL]),
                "total_at_trough_cm3": float(d.at[t_tr, TOTAL_COL]),
                "ch3_at_trough_cm3": float(d.at[t_tr, CH3_COL]),
                "t_pm3_max": t_pm3,
                "pm3_max_ug_m3": float(d.at[t_pm3, PM3_COL]),
                "ch3_share_pm3_rise_peak": share(t_rise),
                "ch3_share_pm3_trough": share(t_tr),
                "ch3_share_pm3_at_pm3_max": share(t_pm3),
                "ch3_share_pm3_gc_plus_2h": share(t2h),
                "true_total_upper_root_specV_cm3": _upper_root(
                    float(d.at[t_tr, TOTAL_COL]), V_CENTRAL
                ),
            }
        )
    return pd.DataFrame(rows)


# ==============================================================================
# SMPS COMPARISONS (BEDROOM 2)
# ==============================================================================


def smps_ratios(
    at1: pd.DataFrame, met1: pd.DataFrame, burn_log: pd.DataFrame, smps: dict
) -> pd.DataFrame:
    """SMPS 300-437 nm against AeroTrak1 Ch1 at the trough and at gc + 2 h."""
    rows = []
    for _, r in met1.iterrows():
        bl = burn_log[burn_log["Burn ID"] == r["burn"]].iloc[0]
        ign, gc = _burn_times(bl)
        df_smps = smps.get(r["burn"])
        if df_smps is None:
            continue
        band = _smps_300_437(df_smps)
        band.index = df_smps["datetime"]
        band = band.sort_index()
        sm_tr = _window_mean(band, r["t_ch1_trough"], pd.Timedelta("3min"))
        sm_2h = _window_mean(band, gc + GC_PLUS, DECAY_HALF_WINDOW)
        at_2h = _window_mean(at1[CH1_COL], gc + GC_PLUS, DECAY_HALF_WINDOW)
        rows.append(
            {
                "burn": r["burn"],
                "bedroom_sealed": r["bedroom_sealed"],
                "smps_300_437_at_trough_cm3": sm_tr,
                "aerotrak1_ch1_at_trough_cm3": r["ch1_trough_cm3"],
                "ratio_at_trough": sm_tr / r["ch1_trough_cm3"] if r["ch1_trough_cm3"] > 0 else np.nan,
                "smps_300_437_gc_plus_2h_cm3": sm_2h,
                "aerotrak1_ch1_gc_plus_2h_cm3": at_2h,
                "ratio_gc_plus_2h": sm_2h / at_2h if at_2h > 0 else np.nan,
                "aerotrak1_total_at_trough_cm3": r["total_at_trough_cm3"],
                "true_total_upper_root_specV_cm3": r["true_total_upper_root_specV_cm3"],
            }
        )
    return pd.DataFrame(rows)


def true_vs_reported_points(
    at1: pd.DataFrame, burn_log: pd.DataFrame, smps: dict
) -> pd.DataFrame:
    """AeroTrak1 total interpolated to each SMPS scan midpoint, open-room burns."""
    rows = []
    a_all = at1[TOTAL_COL].dropna()
    for burn_id in OPEN_BEDROOM_BURNS:
        df_smps = smps.get(burn_id)
        bl = burn_log[burn_log["Burn ID"] == burn_id]
        if df_smps is None or bl.empty:
            continue
        ign, _gc = _burn_times(bl.iloc[0])
        band = _smps_300_437(df_smps)
        band.index = df_smps["datetime"]
        band = band.sort_index().loc[ign - pd.Timedelta("30min") : ign + pd.Timedelta("6h")]
        tmid = band.index + SMPS_SCAN_MID
        a = a_all.loc[ign - pd.Timedelta("40min") : ign + pd.Timedelta("6.2h")]
        at_i = np.interp(
            tmid.values.astype("int64"), a.index.values.astype("int64"), a.values
        )
        for t, sm, ar in zip(tmid, band.values, at_i):
            rows.append(
                {
                    "burn": burn_id,
                    "t_scan_mid": t,
                    "min_from_ignition": (t - ign).total_seconds() / 60.0,
                    "smps_300_437_cm3": float(sm),
                    "aerotrak1_total_cm3": float(ar),
                }
            )
    return pd.DataFrame(rows)


def scale_factor(points: pd.DataFrame) -> tuple[float, np.ndarray]:
    """Median AeroTrak1 total / SMPS band at low concentration, and all ratios."""
    low = points[
        (points["aerotrak1_total_cm3"] > K_CAL_TOTAL_MIN)
        & (points["aerotrak1_total_cm3"] < K_CAL_TOTAL_MAX)
        & (points["smps_300_437_cm3"] > K_CAL_SMPS_MIN)
    ]
    ratio = (low["aerotrak1_total_cm3"] / low["smps_300_437_cm3"]).to_numpy()
    return float(np.median(ratio)), ratio


def fit_v(points: pd.DataFrame, k: float) -> tuple[float, int]:
    """Grid-search V minimizing log residuals of y = x exp(-x V), x = k * SMPS."""
    x = k * points["smps_300_437_cm3"].to_numpy()
    y = points["aerotrak1_total_cm3"].to_numpy()
    m = (x > FIT_MIN) & (y > FIT_MIN)
    x, y = x[m], y[m]
    ly = np.log(y)
    sse = [np.sum((ly - np.log(x) + x * v) ** 2) for v in V_GRID]
    return float(V_GRID[int(np.argmin(sse))]), int(m.sum())


def fit_sensitivity(points: pd.DataFrame) -> pd.DataFrame:
    """Fitted V at the scale-factor quartiles and with each burn left out."""
    k50, ratio = scale_factor(points)
    k25, k75 = np.percentile(ratio, [25, 75])
    rows = []
    for label, k in (("k 25th percentile", k25), ("k median", k50), ("k 75th percentile", k75)):
        v, n = fit_v(points, k)
        rows.append({"test": label, "k_scale": k, "burns_used": "all open-room", "n_points": n, "V_fit_cm3": v})
    for b in sorted(points["burn"].unique(), key=lambda s: int(s.replace("burn", ""))):
        v, n = fit_v(points[points["burn"] != b], k50)
        rows.append({"test": f"leave out {b}", "k_scale": k50, "burns_used": f"all but {b}", "n_points": n, "V_fit_cm3": v})
    out = pd.DataFrame(rows)
    out["loss_10pct_at_cm3"] = -np.log(1.0 - COINCIDENCE_LOSS_SPEC) / out["V_fit_cm3"]
    out["max_reported_cm3"] = np.exp(-1.0) / out["V_fit_cm3"]
    out["V_vs_spec_pct"] = 100.0 * (out["V_fit_cm3"] / V_CENTRAL - 1.0)
    out["n_scale_points"] = len(ratio)
    return out


# ==============================================================================
# SMPS VOLUME CHECK
# ==============================================================================


def _lognormal(d: np.ndarray, n: float, gmd: float, gsd: float) -> np.ndarray:
    """dN/dlog10Dp of one lognormal mode."""
    ls = np.log10(gsd)
    return n / (np.sqrt(2.0 * np.pi) * ls) * np.exp(-(np.log10(d / gmd)) ** 2 / (2.0 * ls**2))


def _nelder_mead(f, x0, step, iters=4000):
    """Minimal Nelder-Mead minimizer (keeps scipy optional for this module)."""
    n = len(x0)
    pts = [np.asarray(x0, float)] + [np.asarray(x0, float) + np.eye(n)[i] * step[i] for i in range(n)]
    vals = [f(p) for p in pts]
    for _ in range(iters):
        order = np.argsort(vals)
        pts, vals = [pts[i] for i in order], [vals[i] for i in order]
        c = np.mean(pts[:-1], axis=0)
        xr = c + (c - pts[-1])
        fr = f(xr)
        if fr < vals[0]:
            xe = c + 2.0 * (c - pts[-1])
            fe = f(xe)
            pts[-1], vals[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < vals[-2]:
            pts[-1], vals[-1] = xr, fr
        else:
            xc = c + 0.5 * (pts[-1] - c)
            fc = f(xc)
            if fc < vals[-1]:
                pts[-1], vals[-1] = xc, fc
            else:
                pts = [pts[0] + 0.5 * (p - pts[0]) for p in pts]
                vals = [f(p) for p in pts]
    i = int(np.argmin(vals))
    return pts[i]


def _fit_modes(d: np.ndarray, y: np.ndarray, nmodes: int) -> list[tuple[float, float, float]]:
    """Fit 1 or 2 bounded lognormal modes to dN/dlogDp in log space."""
    mask = y > 0.01 * y.max()
    ly = np.log(y[mask])
    scale = y.sum() / channels_per_decade(d)
    if nmodes == 1:
        x0, st = [np.log(scale), np.log(120.0), np.log(1.9)], [0.5, 0.3, 0.2]
    else:
        x0 = [np.log(0.6 * scale), np.log(90.0), np.log(1.8), np.log(0.4 * scale), np.log(250.0), np.log(1.6)]
        st = [0.5, 0.3, 0.2, 0.5, 0.3, 0.2]

    def unpack(p):
        return [(np.exp(min(p[3 * k], 30.0)), np.exp(p[3 * k + 1]), np.exp(p[3 * k + 2])) for k in range(nmodes)]

    def cost(p):
        modes = unpack(p)
        for _n, g, s in modes:
            if not (GMD_BOUNDS_NM[0] <= g <= GMD_BOUNDS_NM[1] and GSD_BOUNDS[0] <= s <= GSD_BOUNDS[1]):
                return np.inf
        m = sum(_lognormal(d, *md) for md in modes)[mask]
        return np.inf if np.any(m <= 0) else float(np.sum((np.log(m) - ly) ** 2))

    return unpack(_nelder_mead(cost, x0, st))


def _mode_mass(modes, d_hi_nm: float, d_lo_nm: float = 9.47) -> float:
    """Unit-density mass (ug/m3) of fitted modes between d_lo and d_hi."""
    dd = np.logspace(np.log10(d_lo_nm), np.log10(d_hi_nm), 4000)
    dlog = np.diff(np.log10(dd)).mean()
    y = sum(_lognormal(dd, *m) for m in modes)
    # (#/cm3)(cm3/particle)(1 g/cm3)(1e6 ug/g)(1e6 cm3/m3)
    return float(np.sum(y * dlog * (np.pi / 6.0) * (dd * 1e-7) ** 3 * 1e12))


def smps_volume_check(burn_log: pd.DataFrame, smps: dict) -> pd.DataFrame:
    """Volume-distribution slope at the top channel and lognormal extrapolation."""
    rows = []
    for _, bl in burn_log.iterrows():
        df_smps = smps.get(bl["Burn ID"])
        if df_smps is None:
            continue
        ign, _gc = _burn_times(bl)
        X, d = _smps_indexed(df_smps)
        X = X.loc[ign - pd.Timedelta("30min") : ign + pd.Timedelta("4h")]
        if X.empty:
            continue
        mass = (X * (np.pi / 6.0) * (d * 1e-7) ** 3 * 1e12).sum(axis=1)
        i = int(np.argmax(mass.to_numpy()))
        sel = X.iloc[max(i - 2, 0) : i + 3]
        y = sel.mean().to_numpy() * channels_per_decade(d)  # dN/dlogDp
        ok = np.isfinite(y) & (y > 0)
        dv = y * d**3
        i300 = int(np.argmin(np.abs(d - 300.0)))
        i_top = int(np.where(ok)[0].max())
        row = {
            "burn": bl["Burn ID"],
            "t_smps_mass_peak": mass.index[i],
            "smps_mass_le_437_ug_m3": float(mass.iloc[max(i - 2, 0) : i + 3].mean()),
            "top_channel_nm": float(d[i_top]),
            "dV_top_over_dV_300": float(dv[i_top] / dv[i300]),
        }
        for nm in (1, 2):
            modes = _fit_modes(d[ok], y[ok], nm)
            m437, m2500 = _mode_mass(modes, 437.0), _mode_mass(modes, 2500.0)
            row[f"fit{nm}_modes_N_GMDnm_GSD"] = "; ".join(f"{n:.0f},{g:.0f},{s:.2f}" for n, g, s in modes)
            row[f"fit{nm}_fraction_mass_above_437"] = 1.0 - m437 / m2500
        rows.append(row)
    return pd.DataFrame(rows)


# ==============================================================================
# FIGURES
# ==============================================================================


def plot_true_vs_reported(points: pd.DataFrame, k: float, v_fit: float, show_fit: bool, stem,
                          overwrite: bool = False) -> None:
    """AeroTrak1 reported total against the SMPS-based true count."""
    # Methods:
    # 1. AeroTrak1 total count (all channels, >= 0.3 um) interpolated to each SMPS scan midpoint.
    # 2. SMPS 300-437 nm band scaled by k, the median AeroTrak1/SMPS ratio where AeroTrak1 < 100 cm-3.
    # 3. Spec curve: Poisson n exp(-nV) with V from 10 % loss at 210 cm-3.
    # 4. Fitted curve (SI version only): V minimizing log residuals over all points.
    n = np.linspace(0.0, 25000.0, 4000)
    with journal_style():
        fig, ax = plt.subplots(figsize=journal_figsize("onehalf", aspect=0.72))
        ax.plot(n, n, color=OKABE_ITO["black"], lw=0.8, ls=":", label="1:1")
        ax.plot(n, n * np.exp(-n * V_CENTRAL), color=COLORS["spec"], lw=1.6, ls="-",
                label=f"Spec model, V = {V_CENTRAL * 1e4:.2f} × 10$^{{-4}}$ cm$^3$")
        if show_fit:
            ax.plot(n, n * np.exp(-n * v_fit), color=COLORS["fit"], lw=1.6, ls="-.",
                    label=f"Fitted, V = {v_fit * 1e4:.2f} × 10$^{{-4}}$ cm$^3$")
        for (b, g), mk, c in zip(
            sorted(points.groupby("burn"), key=lambda kv: int(kv[0].replace("burn", ""))),
            BURN_MARKERS,
            BURN_COLORS,
        ):
            ax.scatter(k * g["smps_300_437_cm3"], g["aerotrak1_total_cm3"], s=10, marker=mk,
                       facecolors="none", edgecolors=c, lw=0.7, label=f"Burn {b.replace('burn', '')}")
        ax.set_xlim(0, 25000)
        ax.set_ylim(0, 1400)
        ax.set_xlabel(f"SMPS-based true count, {k:.2f} × SMPS 300 nm to 437 nm (cm$^{{-3}}$)")
        ax.set_ylabel("AeroTrak1 reported total, ≥ 0.3 µm (cm$^{-3}$)")
        ax.legend(fontsize=7, frameon=False, ncol=2, loc="upper right")
        save_pdf_png(fig, stem, overwrite=overwrite)


def _reversal_panel(ax, d: pd.DataFrame, ign, gc, band: pd.Series | None, legend: bool) -> None:
    """Total, Ch1, and Ch3 counts (and optional SMPS band) against minutes from ignition."""
    x = (d.index - ign).total_seconds() / 60.0
    ax.plot(x, d[TOTAL_COL], color=COLORS["total"], lw=1.2, ls="-", label="AeroTrak total, ≥ 0.3 µm")
    ax.plot(x, d[CH1_COL], color=COLORS["ch1"], lw=1.2, ls="--", label="AeroTrak 0.3 µm to 0.5 µm")
    ax.plot(x, d[CH3_COL], color=COLORS["ch3"], lw=1.2, ls="-.", label="AeroTrak 1.0 µm to 3.0 µm")
    if band is not None and len(band):
        ax.plot((band.index - ign).total_seconds() / 60.0, band.values, "o", ms=2.5,
                color=COLORS["smps"], label="SMPS 300 nm to 437 nm (mobility)")
    ax.axvline((gc - ign).total_seconds() / 60.0, color="0.4", lw=0.8, label="Garage closed")
    ax.set_yscale("log")
    ax.set_ylim(1, 3e4)
    if legend:
        ax.legend(fontsize=7, frameon=False, loc="upper right")


def plot_reversal_figures(at1, at2, burn_log, smps, stem_main, stem_si, overwrite: bool = False) -> None:
    """Main-text Burn 3 Bedroom 2 panel and the SI per-record grid."""
    # Methods:
    # 1. AeroTrak 1-min counts per channel and total, clock-shifted as in aerotrak_coincidence.py.
    # 2. SMPS 300-437 nm band = sum of per-channel concentrations (AIM export, dW), Bedroom 2 only.
    # 3. Time from the burn-log ignition; vertical line at garage closure.
    def burn_slice(at, burn_id):
        bl = burn_log[burn_log["Burn ID"] == burn_id].iloc[0]
        ign, gc = _burn_times(bl)
        return at.loc[ign - pd.Timedelta("10min") : gc + pd.Timedelta("2.5h")], ign, gc

    def band_slice(burn_id, ign, gc):
        df_smps = smps.get(burn_id)
        if df_smps is None:
            return None
        b = _smps_300_437(df_smps)
        b.index = df_smps["datetime"]
        return b.sort_index().loc[ign - pd.Timedelta("10min") : gc + pd.Timedelta("2.5h")]

    with journal_style():
        fig, ax = plt.subplots(figsize=journal_figsize("onehalf", aspect=0.6))
        d, ign, gc = burn_slice(at1, "burn3")
        _reversal_panel(ax, d, ign, gc, band_slice("burn3", ign, gc), legend=True)
        ax.set_xlabel("Minutes from ignition")
        ax.set_ylabel("Number concentration (cm$^{-3}$)")
        save_pdf_png(fig, stem_main, overwrite=overwrite)

    records = [("AeroTrak1", b) for b in OPEN_BEDROOM_BURNS] + [("AeroTrak2", b) for b in BURN_COVERAGE["AeroTrak2"]]
    ncol = 3
    nrow = int(np.ceil(len(records) / ncol))
    with journal_style():
        fig, axes = plt.subplots(
            nrow, ncol, figsize=(7.0, 1.6 * nrow + 0.9), squeeze=False, sharey=True, layout="constrained"
        )
        for k, (unit, b) in enumerate(records):
            ax = axes[k // ncol][k % ncol]
            at = at1 if unit == "AeroTrak1" else at2
            d, ign, gc = burn_slice(at, b)
            band = band_slice(b, ign, gc) if unit == "AeroTrak1" else None
            _reversal_panel(ax, d, ign, gc, band, legend=False)
            room = "Bedroom 2" if unit == "AeroTrak1" else "Morning Room"
            ax.set_title(f"Burn {b.replace('burn', '')}, {room}", fontsize=8)
        for k in range(len(records), nrow * ncol):
            axes[k // ncol][k % ncol].axis("off")
        handles, labels = axes[0][0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside upper center", ncol=2, fontsize=7, frameon=False)
        fig.supxlabel("Minutes from ignition", fontsize=8)
        fig.supylabel("Number concentration (cm$^{-3}$)", fontsize=8)
        save_pdf_png(fig, stem_si, overwrite=overwrite)


# ==============================================================================
# SUMMARY
# ==============================================================================


def _rng(s: pd.Series, fmt: str) -> str:
    s = s.dropna()
    return f"{s.min():{fmt}} to {s.max():{fmt}}" if len(s) else "[no data]"


def write_summary(path, met, ratios, sens, vol, k, n_k) -> None:
    """Plain-language summary of every number this module produces."""
    open_ = met[~met["bedroom_sealed"]]
    med = sens[sens["test"] == "k median"].iloc[0]
    quart = sens[sens["test"].str.startswith("k ")]
    loo = sens[sens["test"].str.startswith("leave out")]
    r_open = ratios[~ratios["bedroom_sealed"]]
    lines = [
        "# AeroTrak coincidence: SMPS-based test and channel shares - summary",
        "",
        f"Spec sensing volume (10 % loss at {COINCIDENCE_THRESHOLD_CM3:.0f} cm-3): "
        f"{V_CENTRAL:.3e} cm3 with 210 cm-3 read as the true concentration, "
        f"{V_SPEC_REPORTED:.3e} cm3 read as the reported concentration; maximum "
        f"reportable counts {np.exp(-1) / V_CENTRAL:.0f} and {np.exp(-1) / V_SPEC_REPORTED:.0f} cm-3.",
        "",
        f"Peak total counts, open-room records: AeroTrak1 "
        f"{_rng(open_[open_['instrument'] == 'AeroTrak1']['total_peak_cm3'], '.0f')} cm-3, "
        f"AeroTrak2 {_rng(open_[open_['instrument'] == 'AeroTrak2']['total_peak_cm3'], '.0f')} cm-3 "
        f"({len(open_)} records).",
        "",
        "Share of PM3 mass in the 1.0-3.0 um channel, open-room records: "
        f"Ch1 rise peak {_rng(open_['ch3_share_pm3_rise_peak'], '.2f')}; "
        f"Ch1 trough {_rng(open_['ch3_share_pm3_trough'], '.2f')}; "
        f"PM3 maximum {_rng(open_['ch3_share_pm3_at_pm3_max'], '.2f')}; "
        f"garage closure + 2 h {_rng(open_['ch3_share_pm3_gc_plus_2h'], '.2f')}. "
        f"1.0-3.0 um count: {_rng(open_['ch3_rise_peak_cm3'], '.1f')} cm-3 at the rise peak, "
        f"{_rng(open_['ch3_at_trough_cm3'], '.0f')} cm-3 at the trough.",
        "",
        "SMPS 300-437 nm / AeroTrak1 Ch1, open-room Bedroom 2: "
        f"{_rng(r_open['ratio_at_trough'], '.0f')} at the Ch1 trough; "
        f"{_rng(ratios['ratio_gc_plus_2h'], '.2f')} at garage closure + 2 h (all records). "
        f"SMPS band at the trough {_rng(r_open['smps_300_437_at_trough_cm3'], '.0f')} cm-3; "
        f"spec-V upper root of the AeroTrak1 total at the trough "
        f"{_rng(r_open['true_total_upper_root_specV_cm3'], '.0f')} cm-3.",
        "",
        f"SMPS-based fit: scale factor k = {k:.3f} (median of {n_k} points with the "
        f"AeroTrak1 total between {K_CAL_TOTAL_MIN:.0f} and {K_CAL_TOTAL_MAX:.0f} cm-3); "
        f"fitted V = {med['V_fit_cm3']:.3e} cm3 over {int(med['n_points'])} points, "
        f"10 % loss at {med['loss_10pct_at_cm3']:.0f} cm-3, maximum report "
        f"{med['max_reported_cm3']:.0f} cm-3, {med['V_vs_spec_pct']:.0f} % against the spec V. "
        f"Across the k quartiles V = {_rng(quart['V_fit_cm3'] * 1e4, '.2f')} x 1e-4 cm3; "
        f"leaving out one burn, {_rng(loo['V_fit_cm3'] * 1e4, '.2f')} x 1e-4 cm3.",
        "",
        "SMPS volume check at each burn's SMPS mass peak: dV at the top channel / dV at "
        f"300 nm = {_rng(vol['dV_top_over_dV_300'], '.2f')}; fraction of PM2.5 mass above "
        f"437 nm from one-mode fits {_rng(vol['fit1_fraction_mass_above_437'], '.2f')}, "
        f"two-mode fits {_rng(vol['fit2_fraction_mass_above_437'], '.2f')}. The SMPS range "
        "does not constrain mass above 437 nm.",
        "",
    ]
    Path(path).write_text("\n".join(lines), encoding="utf-8")
    print(f"    [MD] {Path(path).name}")


# ==============================================================================
# MAIN
# ==============================================================================


def main() -> None:
    """Run every check and write tables, figures, and the summary."""
    warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    overwrite = "--overwrite" in sys.argv

    def _guard(path):
        if path.exists() and not overwrite:
            raise FileExistsError(f"{path} exists. Rerun with --overwrite to replace it.")
        return path

    out_dir = get_common_file("coincidence_analysis")
    fig_dir = get_common_file("coincidence_figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    print("Loading burn log, AeroTrak, and SMPS records...")
    burn_log = _load_burn_log()
    at1 = _indexed(_load_aerotrak_all("AeroTrak1"))
    at2 = _indexed(_load_aerotrak_all("AeroTrak2"))
    smps = {}
    for _, bl in burn_log.iterrows():
        df_smps = _load_smps_numconc(bl["Date"])
        if df_smps is not None:
            smps[bl["Burn ID"]] = df_smps

    # Unit-conversion check (counts per sample volume -> cm-3; channel mass, ug/m3)
    for name, at in (("AeroTrak1", at1), ("AeroTrak2", at2)):
        print(
            f"  [{name}] total min {at[TOTAL_COL].min():.2f} max {at[TOTAL_COL].max():.1f} cm-3; "
            f"PM3 min {at[PM3_COL].min():.2f} max {at[PM3_COL].max():.1f} ug/m3"
        )

    met = pd.concat([record_metrics(at1, "AeroTrak1", burn_log), record_metrics(at2, "AeroTrak2", burn_log)])
    ratios = smps_ratios(at1, met[met["instrument"] == "AeroTrak1"], burn_log, smps)
    points = true_vs_reported_points(at1, burn_log, smps)
    k, ratio = scale_factor(points)
    sens = fit_sensitivity(points)
    v_fit = float(sens.loc[sens["test"] == "k median", "V_fit_cm3"].iloc[0])
    vol = smps_volume_check(burn_log, smps)
    points["true_estimate_cm3"] = k * points["smps_300_437_cm3"]
    print(f"  k = {k:.3f} from {len(ratio)} points; fitted V = {v_fit:.3e} cm3")

    for name, df in (
        ("aerotrak_record_metrics", met),
        ("smps_vs_aerotrak1_ratios", ratios),
        ("aerotrak1_vs_smps_points", points),
        ("smps_fitted_V_sensitivity", sens),
        ("smps_volume_extrapolation", vol),
    ):
        p = _guard(dated_stem(out_dir, name).with_suffix(".csv"))
        df.to_csv(p, index=False, float_format="%.6g")
        print(f"    [CSV] {p.name}")

    plot_true_vs_reported(points, k, v_fit, False, dated_stem(fig_dir, "aerotrak1_reported_vs_smps_true_spec"),
                          overwrite=overwrite)
    plot_true_vs_reported(points, k, v_fit, True, dated_stem(fig_dir, "aerotrak1_reported_vs_smps_true_fit"),
                          overwrite=overwrite)
    plot_reversal_figures(
        at1, at2, burn_log, smps,
        dated_stem(fig_dir, "reversal_channels_burn3_bedroom2"),
        dated_stem(fig_dir, "reversal_channels_all_records"),
        overwrite=overwrite,
    )
    write_summary(
        _guard(dated_stem(out_dir, "aerotrak_smps_coincidence_summary").with_suffix(".md")),
        met, ratios, sens, vol, k, len(ratio),
    )
    print("Done.")


if __name__ == "__main__":
    main()
