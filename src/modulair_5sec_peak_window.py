"""
MODULAIR-PM 5 s peak-window behavior analysis (Section 3.2.3).

Characterizes the raw on-instrument (no QA/QC) 5 s record of the two indoor
QuantAQ MODULAIR-PM units during the smoke-peak window of burns 4-10:
    - PMS5003 nephelometer saturation at a fixed plateau value,
    - OPC-N3 small-bin suppression in the opposite direction,
    - alignment of both with the portal QA/QC removal window,
    - dependence on co-located AeroTrak peak PM3 mass.

Scope is the peak window only; decay-phase / post-peak behavior is a separate
analysis. The script describes the phenomena and does not propose a mechanism.

All paths resolve through data_config.json via src/modulair_5sec_io.py. No raw
5 s data are written or committed. Missing burn-unit data are flagged, not
imputed.

Outputs (under common_folders quantaq_analysis / quantaq_figures):
    modulair_5sec_peak_per_burn.csv
    modulair_5sec_peak_cross_burn_summary.csv
    modulair_5sec_neph_plateau_values.csv
    modulair_5sec_peak_<burn>_<unit>.html         (Bokeh, one per pair)
    modulair_5sec_bin_response_grid.png           (matplotlib, SI)
    modulair_5sec_qaqc_overlap.png                (matplotlib)
    YYYY-MM-DD_modulair_5sec_qaqc_timeseries_burn6.pdf/.png   (main text)
    YYYY-MM-DD_modulair_5sec_opc_timeseries_main.pdf/.png     (main text)
    YYYY-MM-DD_modulair_5sec_saturation_qaqc_table.csv/.md    (SI table)
    modulair_5sec_peak_summary.md

The peak window is still detected internally: for saturated records it is the
span at the nephelometer 16-bit ceiling, which locates the portal QA/QC removal
and the OPC-N3 suppression. It is no longer drawn on any figure.

Usage (from the repository root):
    python src/modulair_5sec_peak_window.py
    python src/modulair_5sec_peak_window.py --overwrite

Author: Nathan Lima
Created: 2026-06-25
Update log:
    2026-10-16: Figure 2 QA/QC time series moved to the shared journal style
        with a new top panel of 1-min portal PM1 and units on every axis.
        OPC-N3 bin labels corrected to #/cm3 (the SD-card bins are counts
        divided by sample_flow x sample_period, per the QuantAQ manual and
        the data); nephelometer bins labeled as particles.
    2026-10-28: Reviewer feedback on the v4 manuscript (peak window unclear).
        QA/QC time series: top panel shows portal PM1 and PM2.5, the strip bar
        is the nephelometer-saturated span (not the "peak window"), and
        garage-closure (solid) and PAC-on (dashed) lines replace the window
        guides. The OPC-N3 bin 0/1 grid moves to the main text in the journal style with no
        peak-window shading and with garage-closure and PAC-on lines. The
        peak-window/QA/QC duration bar chart is replaced by a per-record
        saturation and QA/QC table. Added --overwrite.
    2026-12-27: axis labels in cm⁻³; 'PAC on' relabelled 'Air cleaner on'; burn numbers without a leading zero.
"""

import argparse
import sys
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from bokeh.io import output_file, reset_output, save  # noqa: E402
from bokeh.layouts import column as bokeh_column  # noqa: E402
from bokeh.models import Label, Legend, LegendItem, Span  # noqa: E402
from bokeh.plotting import figure  # noqa: E402

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))
from src.data_paths import get_common_file  # noqa: E402
from src.fig_style import (  # noqa: E402
    REF_LINE,
    ROLE_COLORS,
    SHADE,
    UNIT_COLORS,
    apply_est_style,
    figsize,
    save_fig,
)
from src.modulair_5sec_io import (  # noqa: E402
    BEDROOM_SEALED_BURNS,
    BURN_DATES,
    NEPH_BINS,
    OPC_BIN_EDGES_UM,
    OPC_BINS,
    UNIT_CONFIG,
    load_5sec_burn,
    load_event_times,
    load_portal_burn,
)
from src.plot_style import OKABE_ITO as JOURNAL_COLORS  # noqa: E402
from src.plot_style import figsize as journal_figsize  # noqa: E402
from src.project_style import (  # noqa: E402
    AXIS_LABELS,
    NEUTRAL,
    dated_stem,
    journal_style,
    save_pdf_png,
)

# ==============================================================================
# CONSTANTS
# ==============================================================================

# All burns with 5 s QuantAQ deployment (per-burn instrument behavior uses all).
BURNS = list(BURN_DATES.keys())  # burn4..burn10

# The two indoor analysis units.
UNITS = list(UNIT_CONFIG.keys())  # MODULAIR-PM1, MODULAIR-PM2

# Map MODULAIR-PM unit -> location label used in outputs.
UNIT_LOCATION = {u: UNIT_CONFIG[u]["location"] for u in UNITS}

# Nephelometer saturation detection. The PMS5003 neph_bin* fields are 16-bit;
# the observed hardware ceiling is exactly 65535. A burn-unit pair is treated
# as "saturated" only if neph_bin0 reaches that ceiling for at least
# MIN_SAT_SAMPLES samples. The peak window then runs from the first ceiling
# sample to the recovery point. The plateau-membership test uses the exact
# ceiling (SAT_FRAC = 1.0): a slightly lower threshold admits rising/falling
# edge samples where the OPC small bins are still elevated, which would mask
# the suppression they undergo once the nephelometer is truly pinned.
NEPH_CEILING = 65535.0
SAT_FRAC = 1.0  # plateau = neph_bin0 at the exact 16-bit ceiling
RECOVERY_FRAC = 0.95  # peak window ends when neph_bin0 first drops below
# 95 % of the plateau on the recovery side
MIN_SAT_SAMPLES = 6  # >= 6 samples (30 s) to call it a real plateau

# Fallback peak-window definition for records that carry smoke but never pin
# neph_bin0 at the 16-bit ceiling (all MODULAIR-PM1 records and burn8
# MODULAIR-PM2). Without a window these records yield no t_peak_end, so the
# OPC ratios and the Prompt-4 cross-reference cannot be computed. The fallback
# window is defined independently of the nephelometer, in priority order:
#   (a) the burn-log peak interval: from max(garage closure, ignition) to PAC
#       activation (the physical dense-smoke period before air cleaning);
#   (b) the co-located AeroTrak PM3 peak time +/- the median saturated-window
#       half-width;
#   (c) the OPC-N3 total-count peak +/- the same half-width.
# Saturated records always use the ceiling-based window above; the fallback
# only fires when SAT detection fails. peak_window_method records which path
# produced the window: "neph_saturation" | "fallback_burnlog" |
# "fallback_aerotrak" | "fallback_opc".
FALLBACK_HALF_WIDTH_FLOOR_MIN = 2.5  # min half-width if no saturated median yet

# burn8 MODULAIR-PM2 near-saturation diagnostic / relaxed-saturation test. The
# detector's exact-ceiling test (SAT_FRAC = 1.0) is the primary saturation
# rule. If a record approaches but never reaches the exact ceiling, a relaxed
# test (neph_bin0 >= NEAR_SAT_FRAC * NEPH_CEILING for >= MIN_SAT_SAMPLES) is
# evaluated for the diagnostic print only; it does not reclassify the record.
NEAR_SAT_FRAC = 0.98

# OPC-N3 three smallest bins used for the suppression classification.
OPC_SMALL_BINS = ["bin0", "bin1", "bin2"]

# Pre-burn baseline window (minutes before ignition) for the peak/pre ratio.
BASELINE_MIN = 30

# Minimum pre-burn baseline count for a bin ratio to be reported. The OPC-N3
# bin1/bin2 pre-fire baselines sit near zero (~0.01-0.08 counts), so a peak/pre
# ratio divides by a tiny denominator and explodes to implausible values
# (hundreds to thousands). Ratios built on a baseline below this floor are not
# meaningful and are returned as NaN; the classification then falls back to the
# absolute peak count (see MIN_PEAK_COUNT_ELEVATED).
MIN_BASELINE_FOR_RATIO = 0.5

# Absolute peak count (median over the peak window) above which a bin whose
# pre-fire baseline was below MIN_BASELINE_FOR_RATIO is classified as
# "elevated_from_zero": it rose from a near-zero baseline to a real count, a
# genuine increase that the ratio cannot quantify without a div-by-zero
# artifact. Set from the data: bin1/bin2 peak medians in the dense-smoke
# records reach tens to hundreds of counts, well above this floor.
MIN_PEAK_COUNT_ELEVATED = 1.0

# Bin-response classification thresholds (peak/pre ratio).
SUPPRESSED_MAX = 0.5  # ratio < 0.5  -> suppressed
ELEVATED_MIN = 2.0  # ratio > 2.0  -> elevated; in between -> unchanged

# Portal QA/QC removal window detection. The portal sets pm25 to NaN for
# removed minutes; such NaN rows also appear sporadically through the day, so
# the removal window is the contiguous block of removed minutes near the peak.
QAQC_SEARCH_MIN = 30  # search NaN rows within +/- this of the peak/ignition
QAQC_GAP_MIN = 3  # grow the block across gaps up to this many minutes

# Co-located AeroTrak coincidence CSV (peak PM3 mass + Ch1 reversal interval).
AEROTRAK_CSV = "aerotrak_coincidence_per_burn.csv"

# Main-text Figure 2 worked example. Burn 06 MODULAIR-PM2 is the clean overlap
# case: the portal QA/QC removal falls fully inside the saturated, bin-0
# suppressed window. Burn 09 was the original choice but its removal sits on the
# rising edge (~2 min before the exact-ceiling plateau), so it is not the
# example that supports the "coincides" sentence.
FIG2_BURN = "burn6"
FIG2_UNIT = "MODULAIR-PM2"

# Numeric point size for matplotlib calls (matches src.fig_style BASE_FONT_PT).
_FS = 12

# Axis labels in the manuscript unit style. The shared AXIS_LABELS entries for
# number concentration use "#/cm³"; the manuscript text uses particles·cm⁻³.
# Exponents use mathtext because the journal font (Arial) has no superscript
# minus glyph, which otherwise renders as an empty box.
PORTAL_PM_LABEL = r"Portal PM (µg·m$^{-3}$)"
OPC_BIN0_LABEL = r"OPC-N3 bin 0 (particles·cm$^{-3}$)"
OPC_NUMCONC_LABEL = r"OPC-N3 number concentration (particles·cm$^{-3}$)"

# Event-line styles shared with the Burn 09 comparison figure (Figure 2):
# garage closure solid, portable air cleaner activation dashed.
GARAGE_LS = "-"
PAC_LS = "--"

# Sample period of the raw on-instrument record (s), for minutes at the ceiling.
SAMPLE_PERIOD_S = 5.0

# Portal peak search window after ignition (h), for the saturation/QA/QC table.
PORTAL_PEAK_WIN_H = 4.0

# Per-unit plot colors from the shared colorblind-safe palette (bedroom blue,
# morning room vermillion).
UNIT_COLOR = dict(UNIT_COLORS)


# ==============================================================================
# PEAK-WINDOW DETECTION
# ==============================================================================


def _detect_peak_window(
    df: pd.DataFrame,
    ignition: pd.Timestamp = pd.NaT,
    garage: pd.Timestamp = pd.NaT,
    pac_on: pd.Timestamp = pd.NaT,
    aerotrak_t_peak: pd.Timestamp = pd.NaT,
    sat_half_width_min: float = np.nan,
) -> dict:
    """
    Define the peak window for one burn-unit record.

    Two paths:

    1. Saturation (primary). If neph_bin0 reaches the 16-bit ceiling
       (>= SAT_FRAC * NEPH_CEILING) for at least MIN_SAT_SAMPLES samples, the
       window runs from the first ceiling sample to the first sample on the
       recovery side that drops below RECOVERY_FRAC of the plateau value.
       'saturated' is True and 'peak_window_method' is "neph_saturation".

    2. Fallback (non-saturating). Records that carry smoke but never pin
       neph_bin0 at the ceiling still need a window so the OPC ratios and the
       Prompt-4 cross-reference can be computed. The fallback window is defined
       independently of the nephelometer, in priority order:
         (a) burn-log peak interval: max(garage, ignition) -> pac_on
             ('peak_window_method' = "fallback_burnlog");
         (b) AeroTrak PM3 peak +/- sat_half_width_min
             ('peak_window_method' = "fallback_aerotrak");
         (c) OPC-N3 total-count peak +/- sat_half_width_min
             ('peak_window_method' = "fallback_opc").
       'saturated' stays False. The window is clipped to the record's own time
       span. 'plateau_value' carries the in-window neph_bin0 maximum for these
       records (not a fixed ceiling).

    Parameters
    ----------
    df : pd.DataFrame
        5 s record for one burn-unit pair (local time), with 'neph_bin0'.
    ignition, garage, pac_on : pd.Timestamp
        Burn-log event times for the fallback burn-log interval (a).
    aerotrak_t_peak : pd.Timestamp
        Co-located AeroTrak PM3 peak time for fallback (b).
    sat_half_width_min : float
        Median saturated-window half-width (minutes) for fallbacks (b)/(c).

    Returns
    -------
    dict
        Keys: saturated (bool), peak_window_method (str), t_peak_start,
        t_peak_end (pd.Timestamp/NaT), plateau_value (float),
        peak_window_duration_seconds/_minutes (float), n_sat_samples (int).
    """
    blank = dict(
        saturated=False,
        peak_window_method="none",
        t_peak_start=pd.NaT,
        t_peak_end=pd.NaT,
        plateau_value=np.nan,
        peak_window_duration_seconds=np.nan,
        peak_window_duration_minutes=np.nan,
        n_sat_samples=0,
    )
    if df is None or df.empty or "neph_bin0" not in df.columns:
        return blank

    nb0 = pd.to_numeric(df["neph_bin0"], errors="coerce")
    ts = df["timestamp"]
    sat_mask = (nb0 >= SAT_FRAC * NEPH_CEILING).to_numpy()
    if sat_mask.sum() >= MIN_SAT_SAMPLES:
        # First saturated sample = window start. Plateau value = median
        # neph_bin0 over the saturated samples (a fixed ceiling, not a signal).
        sat_idx = np.where(sat_mask)[0]
        start_i = int(sat_idx[0])
        plateau = float(np.nanmedian(nb0.to_numpy()[sat_mask]))

        # Recovery: first sample AFTER the last saturated sample where neph_bin0
        # falls below RECOVERY_FRAC * plateau. Search from the last plateau
        # sample forward so a transient mid-plateau dip does not close it early.
        last_sat_i = int(sat_idx[-1])
        recovery_thresh = RECOVERY_FRAC * plateau
        end_i = last_sat_i
        after = nb0.to_numpy()[last_sat_i:]
        below = np.where(after < recovery_thresh)[0]
        if below.size:
            end_i = last_sat_i + int(below[0])

        t_start = pd.Timestamp(ts.iloc[start_i])
        t_end = pd.Timestamp(ts.iloc[end_i])
        dur_s = (t_end - t_start).total_seconds()

        return dict(
            saturated=True,
            peak_window_method="neph_saturation",
            t_peak_start=t_start,
            t_peak_end=t_end,
            plateau_value=plateau,
            peak_window_duration_seconds=float(dur_s),
            peak_window_duration_minutes=float(dur_s / 60.0),
            n_sat_samples=int(sat_mask.sum()),
        )

    # --- Fallback window for a non-saturating record --------------------------
    rec_lo = pd.Timestamp(ts.iloc[0])
    rec_hi = pd.Timestamp(ts.iloc[-1])
    half = (
        pd.Timedelta(minutes=sat_half_width_min)
        if np.isfinite(sat_half_width_min) and sat_half_width_min > 0
        else pd.Timedelta(minutes=FALLBACK_HALF_WIDTH_FLOOR_MIN)
    )

    method = None
    t_start = t_end = pd.NaT

    # (a) burn-log peak interval: max(garage, ignition) -> pac_on.
    peak_lo = pd.NaT
    if pd.notna(garage) and pd.notna(ignition):
        peak_lo = max(garage, ignition)
    elif pd.notna(ignition):
        peak_lo = ignition
    elif pd.notna(garage):
        peak_lo = garage
    if pd.notna(peak_lo) and pd.notna(pac_on) and pac_on > peak_lo:
        t_start, t_end, method = peak_lo, pac_on, "fallback_burnlog"
    # (b) AeroTrak PM3 peak +/- half-width.
    elif pd.notna(aerotrak_t_peak):
        t_start = aerotrak_t_peak - half
        t_end = aerotrak_t_peak + half
        method = "fallback_aerotrak"
    # (c) OPC-N3 total-count peak +/- half-width.
    else:
        opc_cols = [c for c in OPC_BINS if c in df.columns]
        if opc_cols:
            total = df[opc_cols].apply(pd.to_numeric, errors="coerce").sum(axis=1)
            if total.notna().any():
                t_opc = pd.Timestamp(ts.iloc[int(total.values.argmax())])
                t_start = t_opc - half
                t_end = t_opc + half
                method = "fallback_opc"

    if method is None or pd.isna(t_start) or pd.isna(t_end):
        return blank

    # Clip the window to the record's own time span.
    t_start = max(t_start, rec_lo)
    t_end = min(t_end, rec_hi)
    if t_end <= t_start:
        return blank

    in_win = (ts >= t_start) & (ts <= t_end)
    nb0_in = nb0[in_win]
    plateau_val = float(np.nanmax(nb0_in.to_numpy())) if nb0_in.notna().any() else np.nan
    dur_s = (t_end - t_start).total_seconds()

    return dict(
        saturated=False,
        peak_window_method=method,
        t_peak_start=t_start,
        t_peak_end=t_end,
        plateau_value=plateau_val,
        peak_window_duration_seconds=float(dur_s),
        peak_window_duration_minutes=float(dur_s / 60.0),
        n_sat_samples=int(in_win.sum()),
    )


# ==============================================================================
# PORTAL QA/QC REMOVAL WINDOW
# ==============================================================================


def _portal_qaqc_window(
    portal: pd.DataFrame | None,
    t_peak_start: pd.Timestamp,
    t_peak_end: pd.Timestamp,
    ignition: pd.Timestamp,
) -> dict:
    """
    Characterize the portal QA/QC removal window and its overlap with the peak.

    The 1-minute portal product flags peak-window rows by setting the
    delivered PM mass (pm25) to NaN. Such NaN rows occur sporadically through
    the day for unrelated reasons, so the removal window is restricted to the
    contiguous block of removed minutes spanning the smoke peak: NaN rows are
    searched within QAQC_SEARCH_MIN of the peak window (or of ignition when no
    saturation was detected), and the block is grown only across gaps of at
    most QAQC_GAP_MIN minutes. Overlap and tail-extension are then computed
    against the 5 s peak window.

    Parameters
    ----------
    portal : pd.DataFrame or None
        Portal burn-day product with 'timestamp', 'pm25' (and 'flag').
    t_peak_start, t_peak_end : pd.Timestamp
        Peak-window bounds from the 5 s nephelometer saturation (may be NaT).
    ignition : pd.Timestamp
        Fallback anchor when no peak window was detected.

    Returns
    -------
    dict
        portal_qaqc_removal_start/_end (pd.Timestamp/NaT),
        portal_qaqc_removal_duration_minutes (float),
        overlap_with_peak_window (fraction 0-1 of the peak window also flagged),
        tail_extension_minutes (minutes the flag persists past peak end).
    """
    blank = dict(
        portal_qaqc_removal_start=pd.NaT,
        portal_qaqc_removal_end=pd.NaT,
        portal_qaqc_removal_duration_minutes=np.nan,
        overlap_with_peak_window=np.nan,
        tail_extension_minutes=np.nan,
    )
    if portal is None or portal.empty or "pm25" not in portal.columns:
        return blank

    # Anchor the search at the peak window if present, else at ignition.
    if pd.notna(t_peak_start) and pd.notna(t_peak_end):
        anchor_lo = t_peak_start - pd.Timedelta(minutes=QAQC_SEARCH_MIN)
        anchor_hi = t_peak_end + pd.Timedelta(minutes=QAQC_SEARCH_MIN)
    elif pd.notna(ignition):
        anchor_lo = ignition - pd.Timedelta(minutes=QAQC_SEARCH_MIN)
        anchor_hi = ignition + pd.Timedelta(minutes=QAQC_SEARCH_MIN)
    else:
        return blank

    near = portal[
        (portal["timestamp"] >= anchor_lo)
        & (portal["timestamp"] <= anchor_hi)
        & portal["pm25"].isna()
    ].sort_values("timestamp")

    if near.empty:
        # No QA/QC removal near the peak: zero-length window so overlap/tail
        # still compute meaningfully against the peak window.
        out = blank.copy()
        out["portal_qaqc_removal_duration_minutes"] = 0.0
        if pd.notna(t_peak_start) and pd.notna(t_peak_end):
            out["overlap_with_peak_window"] = 0.0
            out["tail_extension_minutes"] = 0.0
        return out

    # Grow the contiguous removed block across gaps <= QAQC_GAP_MIN. The anchor
    # row is the removed minute nearest the peak-window center (or ignition).
    center = (
        t_peak_start + (t_peak_end - t_peak_start) / 2
        if pd.notna(t_peak_start) and pd.notna(t_peak_end)
        else ignition
    )
    times = near["timestamp"].tolist()
    anchor_t = min(times, key=lambda t: abs((t - center).total_seconds()))
    lo = hi = times.index(anchor_t)
    gap = pd.Timedelta(minutes=QAQC_GAP_MIN)
    while lo > 0 and (times[lo] - times[lo - 1]) <= gap:
        lo -= 1
    while hi < len(times) - 1 and (times[hi + 1] - times[hi]) <= gap:
        hi += 1

    # Removal window = the true coverage of the contiguous removed block. Each
    # portal label is interval-centered (see load_portal_burn), so a removed
    # minute stamped at t filtered the 30 s on either side of t; the block runs
    # from the first center minus 30 s to the last center plus 30 s.
    q_start = pd.Timestamp(times[lo]) - pd.Timedelta(seconds=30)
    q_end = pd.Timestamp(times[hi]) + pd.Timedelta(seconds=30)
    q_dur_min = (q_end - q_start).total_seconds() / 60.0

    out = dict(
        portal_qaqc_removal_start=q_start,
        portal_qaqc_removal_end=q_end,
        portal_qaqc_removal_duration_minutes=float(q_dur_min),
        overlap_with_peak_window=np.nan,
        tail_extension_minutes=np.nan,
    )

    if pd.notna(t_peak_start) and pd.notna(t_peak_end):
        peak_dur_s = (t_peak_end - t_peak_start).total_seconds()
        if peak_dur_s > 0:
            ov_start = max(q_start, t_peak_start)
            ov_end = min(q_end, t_peak_end)
            ov_s = max(0.0, (ov_end - ov_start).total_seconds())
            out["overlap_with_peak_window"] = float(ov_s / peak_dur_s)
        else:
            out["overlap_with_peak_window"] = 0.0
        out["tail_extension_minutes"] = float(max(0.0, (q_end - t_peak_end).total_seconds()) / 60.0)
    return out


# ==============================================================================
# OPC-N3 AND NEPHELOMETER RESPONSE DURING THE PEAK WINDOW
# ==============================================================================


def _classify_bin(ratio: float, pre_count: float, peak_count: float) -> str:
    """
    Classify a bin's peak-window response robustly against a near-zero baseline.

    When the pre-fire baseline is at or above MIN_BASELINE_FOR_RATIO the ratio
    is meaningful and drives the class (suppressed / unchanged / elevated). When
    the baseline is below that floor the ratio is a division-by-zero artifact;
    the class then comes from the absolute peak count: a peak median above
    MIN_PEAK_COUNT_ELEVATED is "elevated_from_zero" (rose from a near-zero
    baseline), otherwise "unchanged".
    """
    if np.isfinite(pre_count) and pre_count >= MIN_BASELINE_FOR_RATIO:
        if np.isnan(ratio):
            return "no_data"
        if ratio < SUPPRESSED_MAX:
            return "suppressed"
        if ratio > ELEVATED_MIN:
            return "elevated"
        return "unchanged"
    # Near-zero baseline: classify on the absolute peak count instead.
    if not np.isfinite(peak_count):
        return "no_data"
    if peak_count > MIN_PEAK_COUNT_ELEVATED:
        return "elevated_from_zero"
    return "unchanged"


def _opc_response(
    df: pd.DataFrame,
    ignition: pd.Timestamp,
    t_peak_start: pd.Timestamp,
    t_peak_end: pd.Timestamp,
    saturated: bool,
) -> dict:
    """
    Compute peak/pre-baseline ratios, absolute counts, and classifications for
    all OPC-N3 bins.

    The pre-burn baseline is the BASELINE_MIN minutes immediately before
    ignition (mean bin count). The peak level is the MEDIAN bin count over the
    peak samples. For a saturated record the peak samples are the
    saturated-plateau samples only (neph_bin0 >= SAT_FRAC * NEPH_CEILING): the
    rising edge inflates a window mean and would mask the small-bin collapse
    that occurs once the nephelometer is pinned. For a fallback window there is
    no plateau, so the peak samples are all samples in [t_peak_start,
    t_peak_end].

    Bin ratios are only reported when the pre-burn baseline exceeds
    MIN_BASELINE_FOR_RATIO; the OPC-N3 bin1/bin2 baselines sit near zero, so a
    ratio against them divides by a tiny denominator and explodes. Such ratios
    are returned as NaN, and the classification falls back to the absolute peak
    count (see _classify_bin), so a bin that rose from a near-zero baseline is
    reported as "elevated_from_zero" rather than as a spurious thousands-fold
    ratio. The absolute pre/peak counts are returned for the three smallest
    bins so the manuscript can cite the count change directly.

    Returns
    -------
    dict
        ratio_bin{i}, class_bin{i}, pre_count_bin{i}, peak_count_bin{i} for the
        three smallest bins, plus 'all_ratios' (list aligned with OPC_BINS) and
        'pre_profile'/'peak_profile' (lists of mean pre-peak and median
        peak-window counts across all OPC_BINS, for the absolute-count grid).
    """
    out: dict = {
        "all_ratios": [np.nan] * len(OPC_BINS),
        "pre_profile": [np.nan] * len(OPC_BINS),
        "peak_profile": [np.nan] * len(OPC_BINS),
    }
    for b in OPC_SMALL_BINS:
        out[f"ratio_{b}"] = np.nan
        out[f"class_{b}"] = "no_data"
        out[f"pre_count_{b}"] = np.nan
        out[f"peak_count_{b}"] = np.nan
    if df is None or df.empty or pd.isna(ignition):
        return out
    if pd.isna(t_peak_start) or pd.isna(t_peak_end):
        return out

    ts = df["timestamp"]
    pre_mask = (ts >= ignition - pd.Timedelta(minutes=BASELINE_MIN)) & (ts < ignition)
    in_window = (ts >= t_peak_start) & (ts <= t_peak_end)
    if saturated:
        # Peak level: saturated-plateau samples within the peak window only.
        nb0 = pd.to_numeric(df["neph_bin0"], errors="coerce")
        peak_mask = in_window & (nb0 >= SAT_FRAC * NEPH_CEILING)
    else:
        # Fallback window: no plateau, use all in-window samples.
        peak_mask = in_window
    if pre_mask.sum() == 0 or peak_mask.sum() == 0:
        return out

    for i, b in enumerate(OPC_BINS):
        if b not in df.columns:
            continue
        col = pd.to_numeric(df[b], errors="coerce")
        pre_mean = float(col[pre_mask].mean())
        peak_med = float(col[peak_mask].median())
        # Absolute count profiles for the bin-response grid (Figure S3): the
        # pre-peak baseline mean and the peak-window median per bin, plotted
        # directly so bin 0 suppression and the larger-bin rise are both
        # visible without dividing by a near-zero pre-fire denominator.
        out["pre_profile"][i] = pre_mean
        out["peak_profile"][i] = peak_med
        # Guard against a near-zero baseline (bin1/bin2 pre-fire counts ~0):
        # a ratio there is not meaningful, so leave it NaN.
        ratio = (
            peak_med / pre_mean
            if np.isfinite(pre_mean) and pre_mean >= MIN_BASELINE_FOR_RATIO
            else np.nan
        )
        out["all_ratios"][i] = ratio
        if b in OPC_SMALL_BINS:
            out[f"ratio_{b}"] = ratio
            out[f"pre_count_{b}"] = pre_mean
            out[f"peak_count_{b}"] = peak_med
            out[f"class_{b}"] = _classify_bin(ratio, pre_mean, peak_med)
    return out


def _neph_plateau(
    df: pd.DataFrame,
    t_peak_start: pd.Timestamp,
    t_peak_end: pd.Timestamp,
) -> dict:
    """
    Median nephelometer signal over the saturated window for the two smallest
    neph bins (plateau_bin0, plateau_bin1).
    """
    out = dict(plateau_bin0=np.nan, plateau_bin1=np.nan)
    if df is None or df.empty or pd.isna(t_peak_start) or pd.isna(t_peak_end):
        return out
    ts = df["timestamp"]
    mask = (ts >= t_peak_start) & (ts <= t_peak_end)
    if mask.sum() == 0:
        return out
    for j, b in enumerate(["neph_bin0", "neph_bin1"]):
        if b in df.columns:
            out[f"plateau_bin{j}"] = float(pd.to_numeric(df[b], errors="coerce")[mask].median())
    return out


# ==============================================================================
# AEROTRAK CROSS-REFERENCE
# ==============================================================================


def _load_aerotrak() -> pd.DataFrame | None:
    """
    Load the co-located AeroTrak coincidence per-burn CSV, if present.

    Returns a DataFrame indexed by (burn, location) with the columns needed for
    the mass cross-reference, or None if the file is absent.
    """
    path = get_common_file("coincidence_analysis") / AEROTRAK_CSV
    if not path.exists():
        print(f"  [AeroTrak] {path.name} not found; mass cross-reference skipped.")
        return None
    at = pd.read_csv(path)
    keep = [
        c
        for c in (
            "burn",
            "location",
            "peak_total_PM3_mass_ug_m3",
            "reversal_present",
            "reversal_onset",
            "t_min",
            "reversal_end",
            "t_peak",
        )
        if c in at.columns
    ]
    return at[keep].copy()


def _aerotrak_for_pair(at: pd.DataFrame | None, burn_id: str, unit: str) -> dict:
    """
    Look up the co-located AeroTrak peak PM3 mass, Ch1 reversal flag, and the
    full Ch1 reversal interval (onset, trough, recovery) for a MODULAIR-PM
    burn-unit pair (matched on burn and location).
    """
    out = dict(
        aerotrak_peak_PM3_mass_ug_m3=np.nan,
        aerotrak_reversal_present=np.nan,
        aerotrak_reversal_onset=pd.NaT,
        aerotrak_t_min=pd.NaT,
        aerotrak_reversal_end=pd.NaT,
        aerotrak_t_peak=pd.NaT,
    )
    if at is None:
        return out
    loc = UNIT_LOCATION[unit]
    row = at[(at["burn"] == burn_id) & (at["location"] == loc)]
    if row.empty:
        return out
    r = row.iloc[0]
    out["aerotrak_peak_PM3_mass_ug_m3"] = float(r.get("peak_total_PM3_mass_ug_m3", np.nan))
    rev = r.get("reversal_present", np.nan)
    out["aerotrak_reversal_present"] = bool(rev) if pd.notna(rev) else np.nan
    for src, dst in (
        ("reversal_onset", "aerotrak_reversal_onset"),
        ("t_min", "aerotrak_t_min"),
        ("reversal_end", "aerotrak_reversal_end"),
        ("t_peak", "aerotrak_t_peak"),
    ):
        if src in row.columns and pd.notna(r.get(src)):
            out[dst] = pd.to_datetime(r[src], errors="coerce")
    return out


# ==============================================================================
# PER-PAIR ANALYSIS DRIVER
# ==============================================================================


def _saturation_diagnostic(
    df: pd.DataFrame, burn_id: str, unit: str, peak_lo: pd.Timestamp, peak_hi: pd.Timestamp
) -> None:
    """
    Print the per-record near-saturation diagnostic (FIX B2).

    Reports the neph_bin0 maximum and its timestamp, the count of samples at or
    above the exact ceiling and within NEAR_SAT_FRAC of it, the 5 s record time
    range, and whether the record covers the burn-log peak interval (to detect a
    data gap over the peak). Diagnostic only; it does not reclassify the record.
    """
    if df is None or df.empty or "neph_bin0" not in df.columns:
        return
    nb0 = pd.to_numeric(df["neph_bin0"], errors="coerce")
    ts = df["timestamp"]
    mx = float(np.nanmax(nb0.to_numpy()))
    t_mx = pd.Timestamp(ts.iloc[int(nb0.values.argmax())])
    n_ceiling = int((nb0 >= NEPH_CEILING).sum())
    n_near = int((nb0 >= NEAR_SAT_FRAC * NEPH_CEILING).sum())
    covers = "n/a"
    if pd.notna(peak_lo) and pd.notna(peak_hi):
        in_peak = (ts >= peak_lo) & (ts <= peak_hi)
        if in_peak.any():
            gaps = ts[in_peak].diff().dt.total_seconds()
            max_gap = float(gaps.max()) if gaps.notna().any() else 0.0
            covers = f"yes (n={int(in_peak.sum())}, max gap {max_gap:.0f}s)"
        else:
            covers = "NO - data gap over peak interval"
    print(
        f"    [sat-diag] {burn_id} {unit}: neph_bin0 max {mx:.0f} at {t_mx}; "
        f"n>=ceiling {n_ceiling}, n>=0.98*ceiling {n_near}; "
        f"record {ts.iloc[0]}..{ts.iloc[-1]}; covers peak interval: {covers}"
    )


def analyze_pair(
    burn_id: str,
    unit: str,
    events: pd.DataFrame,
    at: pd.DataFrame | None,
    sat_half_width_min: float = np.nan,
) -> dict:
    """
    Run the full peak-window analysis for one burn-unit pair.

    Returns a dict with all per-burn CSV fields plus private keys (prefixed
    '_') carrying the loaded frames and event times for the figure functions.
    A pair with no 5 s data is flagged via 'data_present' = False and skipped
    by the figure functions; it is never imputed.

    sat_half_width_min is the median saturated-window half-width (minutes) used
    by the AeroTrak/OPC fallback windows; pass NaN on the first pass (before any
    saturated window is known) and the real value on the second pass.
    """
    burn_key = burn_id  # events index uses 'burn4' etc.
    ev = events.loc[burn_key] if burn_key in events.index else None
    ignition = ev["ignition"] if ev is not None else pd.NaT
    garage = ev["garage_closed"] if ev is not None else pd.NaT
    pac_on = ev["pac_on"] if ev is not None else pd.NaT

    df = load_5sec_burn(unit, burn_id)
    if df is None or df.empty:
        print(f"    [{burn_id}|{unit}] no 5 s data - flagged, not imputed.")
        return dict(
            burn=burn_id,
            unit=unit,
            location=UNIT_LOCATION[unit],
            data_present=False,
            saturated=False,
            peak_window_method="none",
            notes="5 s data missing",
            _df=None,
            _portal=None,
            _ignition=ignition,
            _garage=garage,
            _pac_on=pac_on,
        )

    portal = load_portal_burn(unit, burn_id)
    atx = _aerotrak_for_pair(at, burn_id, unit)

    # AeroTrak PM3 peak time for the fallback (b) anchor.
    at_t_peak = atx.get("aerotrak_t_peak", pd.NaT)

    pw = _detect_peak_window(df, ignition, garage, pac_on, at_t_peak, sat_half_width_min)

    # Near-saturation diagnostic for every non-saturating record (FIX B2).
    if not pw["saturated"]:
        peak_lo = (
            max(garage, ignition)
            if pd.notna(garage) and pd.notna(ignition)
            else (ignition if pd.notna(ignition) else garage)
        )
        _saturation_diagnostic(df, burn_id, unit, peak_lo, pac_on)

    qa = _portal_qaqc_window(portal, pw["t_peak_start"], pw["t_peak_end"], ignition)
    opc = _opc_response(df, ignition, pw["t_peak_start"], pw["t_peak_end"], pw["saturated"])
    neph = _neph_plateau(df, pw["t_peak_start"], pw["t_peak_end"])

    # Cross-reference the MODULAIR-PM peak window against the full AeroTrak Ch1
    # reversal interval (onset -> recovery), not a single instant. Both
    # quantities are real time intervals, so we report the fraction of the
    # MODULAIR-PM peak window that falls inside the AeroTrak reversal interval,
    # and the signed gap between the two intervals (0 when they overlap;
    # otherwise minutes of separation). This is robust to the independent
    # instrument clocks and to the AeroTrak recovery plateau arriving later.
    # Any detected peak window (saturation or near-ceiling fallback) is used,
    # so the records that never saturated still get a Prompt-4 cross-reference.
    rev_overlap_frac = np.nan
    rev_gap_min = np.nan
    has_window = pd.notna(pw["t_peak_start"]) and pd.notna(pw["t_peak_end"])
    if (
        atx["aerotrak_reversal_present"] is True
        and has_window
        and pd.notna(atx["aerotrak_reversal_onset"])
        and pd.notna(atx["aerotrak_reversal_end"])
    ):
        a0, a1 = atx["aerotrak_reversal_onset"], atx["aerotrak_reversal_end"]
        p0, p1 = pw["t_peak_start"], pw["t_peak_end"]
        peak_dur_s = (p1 - p0).total_seconds()
        ov_s = max(0.0, (min(a1, p1) - max(a0, p0)).total_seconds())
        rev_overlap_frac = float(ov_s / peak_dur_s) if peak_dur_s > 0 else 0.0
        if ov_s > 0:
            rev_gap_min = 0.0
        elif p1 < a0:
            rev_gap_min = float((a0 - p1).total_seconds() / 60.0)
        else:
            rev_gap_min = float((p0 - a1).total_seconds() / 60.0)

    method = pw["peak_window_method"]
    if pw["saturated"]:
        notes = []
    elif method == "fallback_burnlog":
        notes = ["neph_bin0 did not saturate; burn-log peak-interval fallback window used"]
    elif method == "fallback_aerotrak":
        notes = ["neph_bin0 did not saturate; AeroTrak-peak fallback window used"]
    elif method == "fallback_opc":
        notes = ["neph_bin0 did not saturate; OPC-peak fallback window used"]
    else:
        notes = ["neph_bin0 did not saturate; no peak window could be defined"]
    # Flag the sealed low-concentration Bedroom 2 records: they get a window so
    # Prompt 4 can run, but the co-located AeroTrak PM3 shows no real smoke.
    if unit == "MODULAIR-PM1" and burn_id in BEDROOM_SEALED_BURNS:
        notes.append("sealed bedroom, low concentration (not a dense-smoke case)")
    if portal is None:
        notes.append("portal product missing")

    rec = dict(
        burn=burn_id,
        unit=unit,
        location=UNIT_LOCATION[unit],
        data_present=True,
        portal_present=portal is not None,
        bedroom_sealed=(unit == "MODULAIR-PM1" and burn_id in BEDROOM_SEALED_BURNS),
        **{
            k: pw[k]
            for k in (
                "saturated",
                "peak_window_method",
                "t_peak_start",
                "t_peak_end",
                "plateau_value",
                "peak_window_duration_seconds",
                "peak_window_duration_minutes",
                "n_sat_samples",
            )
        },
        **qa,
        **{k: opc[k] for k in opc if k != "all_ratios"},
        **neph,
        **{k: v for k, v in atx.items() if k != "aerotrak_t_peak"},
        aerotrak_reversal_overlap_fraction=rev_overlap_frac,
        aerotrak_reversal_gap_minutes=rev_gap_min,
        notes="; ".join(notes),
        # private
        _df=df,
        _portal=portal,
        _ignition=ignition,
        _garage=garage,
        _pac_on=pac_on,
        _opc_all_ratios=opc["all_ratios"],
        _opc_pre_profile=opc["pre_profile"],
        _opc_peak_profile=opc["peak_profile"],
    )
    return rec


# ==============================================================================
# BOKEH PER-PAIR FIGURE
# ==============================================================================

# OPC bins 0-6 plotted in the bottom panel: dark (small) -> light (large).
_OPC_FIG_BINS = [f"bin{i}" for i in range(7)]
_OPC_FIG_COLORS = [
    "#004D00",
    "#1A6B1A",
    "#2D8B2D",
    "#43A843",
    "#66BB66",
    "#95D595",
    "#C8EEC8",
]
_NEPH_FIG_BINS = NEPH_BINS  # all six
_NEPH_FIG_COLORS = [
    "#67000D",
    "#A50026",
    "#D73027",
    "#F46D43",
    "#FDAE61",
    "#FEE8C8",
]
_BOKEH_TOOLS = "pan,box_zoom,wheel_zoom,crosshair,reset,save"


def _event_spans(p, rec: dict) -> None:
    """Add vertical event lines: ignition, garage closure, PAC on, peak start/end."""
    events = [
        (rec["_ignition"], "#444444", "solid", "Ignition"),
        (rec["_garage"], "#444444", "dashed", "Garage closed"),
        (rec["_pac_on"], "#444444", "dotted", "Air cleaner on"),
        (rec.get("t_peak_start"), "#1f77b4", "solid", "Peak start"),
        (rec.get("t_peak_end"), "#1f77b4", "dashed", "Peak end"),
    ]
    for t_ev, color, dash, _lbl in events:
        if pd.notna(t_ev):
            p.add_layout(
                Span(
                    location=int(pd.Timestamp(t_ev).timestamp() * 1000),
                    dimension="height",
                    line_color=color,
                    line_dash=dash,
                    line_width=1.4,
                )
            )


def _bokeh_pair(rec: dict, t_pad_min: float = 30.0) -> None:
    """
    Two-panel Bokeh figure for one burn-unit pair.

    Top: PMS5003 nephelometer raw signal (all six bins) with a horizontal
    plateau marker at the detected saturation value. Bottom: OPC-N3 bins 0-6
    number concentration (#/cm3). Both panels share the x-axis and carry event lines for
    ignition, garage closure, PAC activation, and peak-window start/end.

    Output: quantaq_figures/modulair_5sec_peak_<burn>_<unit>.html
    """
    if not rec.get("data_present"):
        return
    df = rec["_df"]
    # Display window: 30 min before ignition (or peak start) through peak end
    # + 30 min, so the saturation plateau and onset are both visible.
    anchor_lo = rec["_ignition"] if pd.notna(rec["_ignition"]) else rec.get("t_peak_start")
    anchor_hi = rec.get("t_peak_end") if pd.notna(rec.get("t_peak_end")) else rec["_ignition"]
    if pd.isna(anchor_lo) or pd.isna(anchor_hi):
        return
    t_lo = anchor_lo - pd.Timedelta(minutes=t_pad_min)
    t_hi = anchor_hi + pd.Timedelta(minutes=t_pad_min)
    sub = df[(df["timestamp"] >= t_lo) & (df["timestamp"] <= t_hi)]
    if sub.empty:
        return

    unit_tag = "pm1" if rec["unit"] == "MODULAIR-PM1" else "pm2"
    title = f"{rec['burn']}  |  {rec['unit']} ({UNIT_CONFIG[rec['unit']]['location_label']})"

    # --- top: nephelometer ---
    p_top = figure(
        x_axis_type="datetime",
        width=1400,
        height=420,
        title=f"{title}  -  PMS5003 nephelometer raw signal",
        tools=_BOKEH_TOOLS,
    )
    items_top = []
    for b, color in zip(_NEPH_FIG_BINS, _NEPH_FIG_COLORS):
        if b not in sub.columns:
            continue
        r = p_top.line(
            sub["timestamp"], pd.to_numeric(sub[b], errors="coerce"), color=color, line_width=1.4
        )
        items_top.append(LegendItem(label=b, renderers=[r]))
    if rec.get("saturated") and pd.notna(rec.get("plateau_value")):
        p_top.add_layout(
            Span(
                location=rec["plateau_value"],
                dimension="width",
                line_color="black",
                line_dash="dotted",
                line_width=1.2,
            )
        )
        p_top.add_layout(
            Label(
                x=int(t_lo.timestamp() * 1000),
                y=rec["plateau_value"],
                text=f"plateau ~ {rec['plateau_value']:.0f}",
                text_font_size="9px",
                text_color="black",
                y_offset=3,
            )
        )
    p_top.yaxis.axis_label = "PMS5003 (particles)"
    _event_spans(p_top, rec)
    p_top.add_layout(
        Legend(items=items_top, click_policy="hide", label_text_font_size="8pt"), "right"
    )

    # --- bottom: OPC-N3 bins 0-6 ---
    p_bot = figure(
        x_axis_type="datetime",
        width=1400,
        height=420,
        x_range=p_top.x_range,
        title="OPC-N3 bins 0-6 number concentration",
        tools=_BOKEH_TOOLS,
    )
    items_bot = []
    for b, color in zip(_OPC_FIG_BINS, _OPC_FIG_COLORS):
        if b not in sub.columns:
            continue
        r = p_bot.line(
            sub["timestamp"], pd.to_numeric(sub[b], errors="coerce"), color=color, line_width=1.4
        )
        items_bot.append(LegendItem(label=b, renderers=[r]))
    p_bot.yaxis.axis_label = "OPC-N3 (cm⁻³)"
    p_bot.xaxis.axis_label = "Local time (EDT)"
    _event_spans(p_bot, rec)
    p_bot.add_layout(
        Legend(items=items_bot, click_policy="hide", label_text_font_size="8pt"), "right"
    )

    fig_dir = get_common_file("quantaq_figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    out_path = fig_dir / f"modulair_5sec_peak_{rec['burn']}_{unit_tag}.html"
    reset_output()
    output_file(str(out_path), title=f"5 s peak {rec['burn']} {rec['unit']}")
    save(bokeh_column(p_top, p_bot))
    print(f"    [Bokeh] {out_path.name}")


# ==============================================================================
# MATPLOTLIB - BIN RESPONSE GRID (SI)
# ==============================================================================


def _mpl_bin_response_grid(results: list[dict]) -> None:
    """
    Figure S3 (SI): per burn-unit panel, absolute OPC-N3 count concentration
    per bin for the pre-peak baseline and for the peak window, versus bin lower
    edge (log-log). Plotting absolute counts (not a peak/pre ratio) makes the
    bin 0 suppression and the rise of the larger bins both visible without
    dividing by a near-zero pre-fire denominator.

    One panel per burn-unit pair that produced a peak window; panels without a
    window are dropped (not left empty) and reported in the run log. Bin 0
    (0.35-0.46 um) is marked with a vertical guide. Shared bottom x-label and
    left y-label; constrained layout prevents clipped axis labels.
    """
    bin_lower = np.array([lo for (lo, _hi) in OPC_BIN_EDGES_UM], dtype=float)

    # Panels = burn-unit pairs with a peak window and a usable count profile.
    panels = []
    dropped = []
    for r in results:
        if not r.get("data_present") or pd.isna(r.get("t_peak_end")):
            dropped.append((r["burn"], r["unit"], "no peak window"))
            continue
        pre = np.array(r.get("_opc_pre_profile") or [], dtype=float)
        peak = np.array(r.get("_opc_peak_profile") or [], dtype=float)
        if (
            pre.size == 0
            or peak.size == 0
            or not (np.isfinite(pre).any() and np.isfinite(peak).any())
        ):
            dropped.append((r["burn"], r["unit"], "no count profile"))
            continue
        panels.append(r)

    if not panels:
        print("    [mpl] no panels with count profiles for bin-response grid.")
        return

    panels = sorted(panels, key=lambda r: (int(r["burn"].replace("burn", "")), r["unit"]))

    ncols = 3
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(figsize("double")[0], 2.3 * nrows), sharex=True, sharey=True
    )
    axes = np.array(axes).flatten()

    bin0_lo, bin0_hi = OPC_BIN_EDGES_UM[0]

    for ax_idx, rec in enumerate(panels):
        ax = axes[ax_idx]
        color = UNIT_COLOR[rec["unit"]]
        pre = np.array(rec["_opc_pre_profile"], dtype=float)
        peak = np.array(rec["_opc_peak_profile"], dtype=float)
        # Mask non-positive for the log axis.
        pre_v = np.where(pre > 0, pre, np.nan)
        peak_v = np.where(peak > 0, peak, np.nan)
        ax.loglog(
            bin_lower,
            pre_v,
            marker="o",
            ms=3,
            lw=1.0,
            ls="--",
            color=color,
            alpha=0.8,
            label="pre-peak",
        )
        ax.loglog(
            bin_lower,
            peak_v,
            marker="s",
            ms=3,
            lw=1.3,
            ls="-",
            color=color,
            alpha=0.95,
            label="peak window",
        )
        # Mark bin 0.
        ax.axvspan(bin0_lo, bin0_hi, color=SHADE, alpha=0.18, lw=0)
        tag = "Bdrm" if rec["unit"] == "MODULAIR-PM1" else "MR"
        sat = "sat" if rec.get("saturated") else "no-sat"
        ax.set_title(f"{rec['burn']} {tag} ({sat})", fontsize=_FS - 1)
        ax.tick_params(labelsize=_FS - 2)

    for ax in axes[len(panels) :]:
        ax.set_visible(False)

    # Shared axis labels and one legend.
    fig.supxlabel("OPC-N3 bin lower edge (µm)", fontsize=_FS)
    fig.supylabel("OPC-N3 number concentration (cm⁻³)", fontsize=_FS)

    from matplotlib.lines import Line2D

    handles = [
        Line2D([0], [0], color="#555555", marker="o", ls="--", label="pre-peak baseline"),
        Line2D([0], [0], color="#555555", marker="s", ls="-", label="peak window"),
        Line2D(
            [0],
            [0],
            color=UNIT_COLOR["MODULAIR-PM1"],
            lw=4,
            label=UNIT_CONFIG["MODULAIR-PM1"]["location_label"],
        ),
        Line2D(
            [0],
            [0],
            color=UNIT_COLOR["MODULAIR-PM2"],
            lw=4,
            label=UNIT_CONFIG["MODULAIR-PM2"]["location_label"],
        ),
    ]
    fig.legend(
        handles=handles,
        loc="lower right",
        ncol=1,
        fontsize=_FS - 2,
        frameon=True,
        bbox_to_anchor=(0.98, 0.04),
    )

    fig_dir = get_common_file("quantaq_figures")
    save_fig(fig, fig_dir / "modulair_5sec_bin_response_grid.png")
    if dropped:
        drop_str = ", ".join(f"{b} {u} ({why})" for b, u, why in dropped)
        print(f"    [mpl] bin-response grid dropped panels: {drop_str}")


# ==============================================================================
# MATPLOTLIB - QA/QC OVERLAP (main text / SI)
# ==============================================================================


def _mpl_qaqc_timeseries_fig2(results: list[dict], out_dir=None, overwrite: bool = False) -> list:
    """
    Main-text QA/QC time series (double column): FIG2_BURN MODULAIR-PM2
    (Morning Room) record around the smoke peak, aligned-time panels showing
    that the portal data gap, the saturated nephelometer, the suppressed OPC-N3
    bin 0, and the portal QA/QC removal interval coincide:
        (a) 1-min QA/QC-processed portal PM1 and PM2.5 (ug/m3), with the
            removed minutes left as a gap;
        (b) 5 s PMS5003 neph_bin0 (particles) with the 65535 ceiling marked;
        (c) 5 s OPC-N3 bin0 number concentration (particles/cm3);
        strip: the span with the nephelometer at the 16-bit ceiling and the
            portal QA/QC removal interval.
    Vertical lines mark garage-door closure (solid) and portable air cleaner
    activation (dashed), the same convention as the Burn 09 comparison figure.

    PM1 and PM2.5 are both shown because the two bin 0 channels count
    sub-micron particles (PM1 is the closer size match) while the manuscript
    discusses PM2.5.

    Parameters
    ----------
    results : list of dict
        Output of analyze_pair for every burn-unit pair.
    out_dir : str or Path, optional
        Output folder; defaults to the quantaq_figures folder.
    overwrite : bool
        Replace same-day files instead of raising.

    Returns
    -------
    list of Path
        Files written (empty if the example record is unavailable).
    """
    import matplotlib.dates as mdates
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    rec = next(
        (
            r
            for r in results
            if r["burn"] == FIG2_BURN and r["unit"] == FIG2_UNIT and r.get("data_present")
        ),
        None,
    )
    if rec is None or pd.isna(rec.get("t_peak_start")):
        print(f"    [mpl] {FIG2_BURN} {FIG2_UNIT} not available for QA/QC time series.")
        return []
    if not rec.get("saturated"):
        # The strip bar is labeled as the saturated span, which only holds for a
        # record whose window came from the nephelometer ceiling.
        print(f"    [mpl] {FIG2_BURN} {FIG2_UNIT} did not saturate; QA/QC time series skipped.")
        return []

    df = rec["_df"]
    t0 = rec["t_peak_start"]
    t1 = rec["t_peak_end"]
    garage = rec.get("_garage", pd.NaT)
    pac_on = rec.get("_pac_on", pd.NaT)
    # Pad the display window so the rising edge, the removal interval, and both
    # burn-log events are visible.
    q0 = rec.get("portal_qaqc_removal_start")
    q1 = rec.get("portal_qaqc_removal_end")
    pad = pd.Timedelta(minutes=8)
    span_lo = min([t for t in (t0, q0, garage) if pd.notna(t)])
    span_hi = max([t for t in (t1, q1, pac_on) if pd.notna(t)])
    t_lo, t_hi = span_lo - pad, span_hi + pad
    sub = df[(df["timestamp"] >= t_lo) & (df["timestamp"] <= t_hi)].copy()
    if sub.empty:
        print(f"    [mpl] {FIG2_BURN} {FIG2_UNIT} window empty for QA/QC time series.")
        return []

    ts = sub["timestamp"]
    portal = rec.get("_portal")
    if portal is not None:
        p_sub = portal[(portal["timestamp"] >= t_lo) & (portal["timestamp"] <= t_hi)]
    else:
        p_sub = None
        print(f"    [mpl] {FIG2_BURN} {FIG2_UNIT}: no portal data; top panel left empty.")

    with journal_style():
        fig, axes = plt.subplots(
            4,
            1,
            figsize=journal_figsize("double", aspect=0.85),
            sharex=True,
            gridspec_kw={"height_ratios": [2.2, 2.2, 2.2, 0.8]},
        )
        ax_pm, ax_neph, ax_opc, ax_strip = axes

        # (a) Portal 1-min PM1 and PM2.5. Markers show each delivered minute, so
        # the QA/QC-removed minutes read as a gap rather than an interpolated
        # line. Line style and marker shape separate the two in greyscale.
        pm_handles = []
        if p_sub is not None and not p_sub.empty:
            for col, label, color, ls, mk in (
                ("pm1", "PM1", REF_LINE, "-", "o"),
                ("pm25", "PM2.5", JOURNAL_COLORS["vermillion"], "--", "s"),
            ):
                if col not in p_sub.columns:
                    print(f"    [mpl] portal column {col} missing; trace skipped.")
                    continue
                ax_pm.plot(
                    p_sub["timestamp"],
                    pd.to_numeric(p_sub[col], errors="coerce"),
                    color=color, lw=1.0, ls=ls, marker=mk, markersize=3,
                )
                pm_handles.append(
                    Line2D([0], [0], color=color, lw=1.0, ls=ls, marker=mk,
                           markersize=3, label=label)
                )
        if pm_handles:
            ax_pm.legend(handles=pm_handles, loc="lower right", frameon=False)
        ax_pm.set_ylabel(PORTAL_PM_LABEL)

        # (b) Nephelometer bin0 with the 16-bit ceiling.
        ax_neph.plot(
            ts,
            pd.to_numeric(sub["neph_bin0"], errors="coerce"),
            color=JOURNAL_COLORS["vermillion"],
            lw=1.0,
        )
        ax_neph.axhline(NEPH_CEILING, color=REF_LINE, ls=":", lw=0.5)
        # Headroom above the ceiling holds its label at the right edge, clear
        # of the panel letter and of the saturated trace.
        ax_neph.set_ylim(0, NEPH_CEILING * 1.15)
        ax_neph.annotate(
            "16-bit ceiling (65,535)",
            xy=(t_hi, NEPH_CEILING),
            xytext=(-2, 2),
            textcoords="offset points",
            ha="right",
            va="bottom",
        )
        ax_neph.set_ylabel(AXIS_LABELS["neph_bin0"])

        # (c) OPC-N3 bin0 suppression.
        ax_opc.plot(
            ts, pd.to_numeric(sub["bin0"], errors="coerce"), color=JOURNAL_COLORS["blue"], lw=1.0
        )
        ax_opc.set_ylabel(OPC_BIN0_LABEL)

        # Strip: nephelometer-saturated span and portal QA/QC removal interval.
        # The removal bar is hatched so the two bars differ in greyscale too.
        sat_color = JOURNAL_COLORS["vermillion"]
        ax_strip.axvspan(t0, t1, ymin=0.55, ymax=0.95, color=sat_color, alpha=0.35, lw=0)
        handles = [Patch(color=sat_color, alpha=0.35, lw=0, label="Nephelometer saturated")]
        if pd.notna(q0) and pd.notna(q1):
            ax_strip.axvspan(
                q0, q1, ymin=0.10, ymax=0.50,
                facecolor="white", edgecolor=REF_LINE, hatch="////", lw=0.5,
            )
            handles.append(
                Patch(facecolor="white", edgecolor=REF_LINE, hatch="////", lw=0.5,
                      label="Portal QA/QC removal")
            )

        # Burn-log events on every panel, including the strip.
        for t_ev, ls, label in ((garage, GARAGE_LS, "Garage closed"), (pac_on, PAC_LS, "Air cleaner on")):
            if pd.isna(t_ev) or not (t_lo <= t_ev <= t_hi):
                continue
            for ax in axes:
                ax.axvline(t_ev, color=REF_LINE, ls=ls, lw=0.6)
            handles.append(Line2D([0], [0], color=REF_LINE, ls=ls, lw=0.6, label=label))

        ax_strip.set_yticks([])
        ax_strip.spines["left"].set_visible(False)
        ax_strip.legend(
            handles=handles, loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False
        )
        ax_strip.set_xlabel(AXIS_LABELS["local_time"])

        for letter, ax in zip("abc", (ax_pm, ax_neph, ax_opc)):
            ax.text(
                0.005, 0.97, letter, transform=ax.transAxes, fontweight="bold",
                ha="left", va="top",
            )

        # Thin the shared x-axis time ticks so the EDT labels do not collide.
        locator = mdates.AutoDateLocator(minticks=3, maxticks=6)
        ax_strip.xaxis.set_major_locator(locator)
        ax_strip.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
        ax_strip.set_xlim(t_lo, t_hi)

        out_dir = out_dir or get_common_file("quantaq_figures")
        return save_pdf_png(
            fig, dated_stem(out_dir, f"modulair_5sec_qaqc_timeseries_{FIG2_BURN}"),
            overwrite=overwrite,
        )


def _mpl_qaqc_overlap(results: list[dict]) -> None:
    """
    Figure S6 (SI, demoted from main text): grouped bar chart per burn-unit
    pair, peak_window_duration vs portal_qaqc_removal_duration (both minutes).
    Every pair with a peak window (saturation or fallback) and a portal product
    is shown; fallback-windowed pairs are hatched to distinguish them from
    saturated pairs. Unit and location are explicit in the x labels.
    """
    rows = [
        r
        for r in results
        if r.get("data_present")
        and pd.notna(r.get("t_peak_end"))
        and not np.isnan(r.get("peak_window_duration_minutes", np.nan))
    ]
    if not rows:
        print("    [mpl] no saturated pairs for QA/QC overlap chart.")
        return

    rows = sorted(rows, key=lambda r: (int(r["burn"].replace("burn", "")), r["unit"]))
    labels = [f"{r['burn']}\n{'Bdrm' if r['unit'] == 'MODULAIR-PM1' else 'MR'}" for r in rows]
    peak_dur = [r["peak_window_duration_minutes"] for r in rows]
    qaqc_dur = [r.get("portal_qaqc_removal_duration_minutes", np.nan) for r in rows]
    # Hatch the near-ceiling fallback windows so they read distinctly from the
    # true saturated plateaus.
    hatches = ["" if r.get("saturated") else "///" for r in rows]

    x = np.arange(len(rows))
    w = 0.38
    fig, ax = plt.subplots(figsize=(figsize("double")[0], 3.4))
    sat_color = UNIT_COLOR["MODULAIR-PM2"]
    bars = ax.bar(x - w / 2, peak_dur, w, color=sat_color, alpha=0.85)
    for bar, hatch in zip(bars, hatches):
        if hatch:
            bar.set_hatch(hatch)
    ax.bar(x + w / 2, qaqc_dur, w, color=ROLE_COLORS["SMPS"], alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=_FS - 3, rotation=90, ha="center")
    ax.set_ylabel("Duration (minutes)", fontsize=_FS)
    ax.tick_params(labelsize=_FS - 1)

    from matplotlib.patches import Patch

    handles = [
        Patch(color=sat_color, alpha=0.85, label="5 s peak window (saturated)"),
        Patch(facecolor=sat_color, alpha=0.85, hatch="///", label="5 s peak window (fallback)"),
        Patch(color=ROLE_COLORS["SMPS"], alpha=0.85, label="Portal QA/QC removal"),
    ]
    ax.legend(handles=handles, fontsize=_FS - 2)

    fig_dir = get_common_file("quantaq_figures")
    save_fig(fig, fig_dir / "modulair_5sec_qaqc_overlap.png")


def _smooth_1min(vals: pd.Series) -> pd.Series:
    """Centered 12-sample (1 min) rolling mean of a 5 s series, for display only."""
    return pd.to_numeric(vals, errors="coerce").rolling(12, center=True, min_periods=6).mean()


def _mpl_opc_timeseries_main(results: list[dict], out_dir=None, overwrite: bool = False) -> list:
    """
    Main-text figure (double column, moved from the SI): OPC-N3 bin 0
    (0.35-0.46 um) and bin 1 (0.46-0.66 um) number concentration versus
    minutes from ignition, one row per burn and one column per location
    (Bedroom 2 left, Morning Room right), log y on a shared scale.

    The dotted horizontal line is the bin 0 pre-fire background (mean over the
    BASELINE_MIN minutes before ignition). Vertical lines mark garage-door
    closure (solid) and portable air cleaner activation (dashed). Traces are
    1-min centered means of the 5 s record. The panel tag reports whether the
    nephelometer reached the 16-bit ceiling in that record.

    The SD-card OPC-N3 bins are per-volume number concentrations: bin masses
    computed from them reproduce the on-board opc_pm25 to within a near-constant
    factor, which would not hold for raw counts per 5 s sample.

    Parameters
    ----------
    results : list of dict
        Output of analyze_pair for every burn-unit pair.
    out_dir : str or Path, optional
        Output folder; defaults to the quantaq_figures folder.
    overwrite : bool
        Replace same-day files instead of raising.

    Returns
    -------
    list of Path
        Files written.
    """
    from matplotlib.lines import Line2D

    t_lo_min, t_hi_min = -30.0, 120.0
    units = ["MODULAIR-PM1", "MODULAIR-PM2"]
    burns = sorted({r["burn"] for r in results}, key=lambda b: int(b.replace("burn", "")))
    by_key = {(r["burn"], r["unit"]): r for r in results}

    def _min_from(t_ev, ign):
        return (t_ev - ign).total_seconds() / 60.0 if pd.notna(t_ev) else np.nan

    nrows = len(burns)
    # 1.1 in per row keeps seven rows near 9 in tall, inside an ACS page.
    # The legend and column titles take about 0.8 in above the grid.
    row_h = 1.1
    fig_h = row_h * nrows + 1.25
    with journal_style():
        fig, axes = plt.subplots(
            nrows, 2, figsize=(journal_figsize("double")[0], fig_h),
            sharex=True, sharey=True, squeeze=False,
        )
        for i, burn in enumerate(burns):
            for j, unit in enumerate(units):
                ax = axes[i, j]
                rec = by_key.get((burn, unit))
                if i == 0:
                    ax.set_title(UNIT_CONFIG[unit]["location_label"], fontweight="bold")
                if j == 0:
                    ax.set_ylabel(f"Burn {int(burn.replace('burn', ''))}")
                if rec is None or not rec.get("data_present") or pd.isna(rec.get("_ignition")):
                    ax.text(0.5, 0.5, "no 5 s data", transform=ax.transAxes,
                            ha="center", va="center", color=NEUTRAL)
                    continue
                df = rec["_df"]
                ign = rec["_ignition"]
                tmin = (df["timestamp"] - ign).dt.total_seconds() / 60.0
                m = (tmin >= t_lo_min) & (tmin <= t_hi_min)
                color = UNIT_COLOR[unit]
                for b, ls, lw in (("bin0", "-", 1.1), ("bin1", "--", 0.8)):
                    y = _smooth_1min(df[b])[m]
                    ax.semilogy(tmin[m], y.where(y > 0), color=color, ls=ls, lw=lw)
                pre = rec.get("pre_count_bin0", np.nan)
                if np.isfinite(pre) and pre > 0:
                    ax.axhline(pre, color=REF_LINE, ls=":", lw=0.8)
                for t_ev, ls in ((rec.get("_garage"), GARAGE_LS), (rec.get("_pac_on"), PAC_LS)):
                    x_ev = _min_from(t_ev, ign)
                    if np.isfinite(x_ev) and t_lo_min <= x_ev <= t_hi_min:
                        ax.axvline(x_ev, color=REF_LINE, ls=ls, lw=0.6)
                tags = []
                if rec.get("bedroom_sealed"):
                    tags.append("sealed")
                tags.append("saturated" if rec.get("saturated") else "not saturated")
                # Lower right is the emptiest corner once bin 1 has decayed.
                ax.text(0.98, 0.06, ", ".join(tags), transform=ax.transAxes,
                        ha="right", va="bottom", fontsize="small")
        for ax in axes[-1, :]:
            ax.set_xlim(t_lo_min, t_hi_min)

        fig.supxlabel("Minutes from ignition")
        fig.supylabel(OPC_NUMCONC_LABEL)
        handles = [
            Line2D([0], [0], color=NEUTRAL, lw=1.1, ls="-", label="bin 0 (0.35 µm to 0.46 µm)"),
            Line2D([0], [0], color=NEUTRAL, lw=0.8, ls="--", label="bin 1 (0.46 µm to 0.66 µm)"),
            Line2D([0], [0], color=REF_LINE, lw=0.8, ls=":", label="bin 0 pre-fire background"),
            Line2D([0], [0], color=REF_LINE, lw=0.6, ls=GARAGE_LS, label="Garage closed"),
            Line2D([0], [0], color=REF_LINE, lw=0.6, ls=PAC_LS, label="Air cleaner on"),
        ]
        # journal.mplstyle turns on constrained layout, so an "outside" legend
        # gets its own band above the column titles at the fixed figure size.
        fig.legend(handles=handles, loc="outside upper center", ncol=3, frameon=False)

        out_dir = out_dir or get_common_file("quantaq_figures")
        return save_pdf_png(
            fig, dated_stem(out_dir, "modulair_5sec_opc_timeseries_main"),
            overwrite=overwrite,
        )


def _write_saturation_qaqc_table(results: list[dict], out_dir=None, overwrite: bool = False) -> list:
    """
    SI table that replaces the peak-window / QA/QC duration bar chart: one row
    per burn-unit record with nephelometer saturation, portal QA/QC removal,
    and the portal peak PM1 and PM2.5.

    Columns: Burn, Unit, Location, Bedroom sealed, Nephelometer saturated,
    Minutes at 16-bit ceiling, Portal QA/QC minutes removed, Portal peak PM1
    (ug/m3), Portal peak PM2.5 (ug/m3). The portal peak is the maximum 1-min
    value from ignition to ignition + PORTAL_PEAK_WIN_H. A record with portal
    data but no removed minutes reports 0; a record without portal data
    reports blank (not imputed).

    Parameters
    ----------
    results : list of dict
        Output of analyze_pair for every burn-unit pair.
    out_dir : str or Path, optional
        Output folder; defaults to the quantaq_analysis folder.
    overwrite : bool
        Replace same-day files instead of raising.

    Returns
    -------
    list of Path
        The CSV and Markdown files written.
    """
    rows = []
    for r in sorted(results, key=lambda r: (int(r["burn"].replace("burn", "")), r["unit"])):
        if not r.get("data_present"):
            continue
        portal = r.get("_portal")
        ign = r.get("_ignition", pd.NaT)
        peak = {"pm1": np.nan, "pm25": np.nan}
        if portal is not None and pd.notna(ign):
            win = portal[
                (portal["timestamp"] >= ign)
                & (portal["timestamp"] <= ign + pd.Timedelta(hours=PORTAL_PEAK_WIN_H))
            ]
            for col in peak:
                if col in win.columns:
                    v = pd.to_numeric(win[col], errors="coerce")
                    peak[col] = float(v.max()) if v.notna().any() else np.nan
        removed = r.get("portal_qaqc_removal_duration_minutes", np.nan)
        if portal is not None and not np.isfinite(removed):
            removed = 0.0
        # For fallback-windowed records n_sat_samples counts every sample in the
        # window, not samples at the ceiling, so it is used only when saturated.
        n_sat = r.get("n_sat_samples", 0) if r.get("saturated") else 0
        n_sat = 0 if n_sat is None or not np.isfinite(n_sat) else n_sat
        rows.append({
            "Burn": f"{int(r['burn'].replace('burn', ''))}",
            "Unit": r["unit"],
            "Location": UNIT_CONFIG[r["unit"]]["location_label"],
            "Bedroom sealed": "Yes" if r.get("bedroom_sealed") else "No",
            "Nephelometer saturated": "Yes" if r.get("saturated") else "No",
            "Minutes at 16-bit ceiling": round(n_sat * SAMPLE_PERIOD_S / 60.0, 1),
            "Portal QA/QC minutes removed": removed,
            "Portal peak PM1 (µg·m⁻³)": peak["pm1"],
            "Portal peak PM2.5 (µg·m⁻³)": peak["pm25"],
        })
    table = pd.DataFrame(rows)
    out_dir = Path(out_dir or get_common_file("quantaq_analysis"))
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = dated_stem(out_dir, "modulair_5sec_saturation_qaqc_table")
    csv_path, md_path = stem.with_suffix(".csv"), stem.with_suffix(".md")
    for p in (csv_path, md_path):
        if p.exists() and not overwrite:
            raise FileExistsError(f"{p} exists. Rerun with --overwrite or rename it.")
    # Two significant figures for the peak PM values matches Table 3.
    fmt = table.copy()
    for col in ("Portal peak PM1 (µg·m⁻³)", "Portal peak PM2.5 (µg·m⁻³)"):
        fmt[col] = fmt[col].map(lambda v: "" if not np.isfinite(v) else f"{float(f'{v:.2g}'):g}")
    fmt["Portal QA/QC minutes removed"] = fmt["Portal QA/QC minutes removed"].map(
        lambda v: "" if not np.isfinite(v) else f"{v:.0f}"
    )
    fmt.to_csv(csv_path, index=False, encoding="utf-8")
    header = "| " + " | ".join(fmt.columns) + " |"
    sep = "|" + "|".join("---" for _ in fmt.columns) + "|"
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in fmt.itertuples(index=False)]
    md_path.write_text(
        "# MODULAIR-PM nephelometer saturation and portal QA/QC removal\n\n"
        + "\n".join([header, sep, *body]) + "\n",
        encoding="utf-8",
    )
    print(f"    [CSV] {csv_path.name}")
    print(f"    [MD] {md_path.name}")
    return [csv_path, md_path]


# ==============================================================================
# CSV OUTPUTS
# ==============================================================================

# Per-burn CSV column order (one row per burn-unit pair).
_PER_BURN_COLS = [
    "burn",
    "unit",
    "location",
    "bedroom_sealed",
    "data_present",
    "portal_present",
    "saturated",
    "peak_window_method",
    "t_peak_start",
    "t_peak_end",
    "plateau_value",
    "peak_window_duration_seconds",
    "peak_window_duration_minutes",
    "n_sat_samples",
    "portal_qaqc_removal_start",
    "portal_qaqc_removal_end",
    "portal_qaqc_removal_duration_minutes",
    "overlap_with_peak_window",
    "tail_extension_minutes",
    "ratio_bin0",
    "class_bin0",
    "pre_count_bin0",
    "peak_count_bin0",
    "ratio_bin1",
    "class_bin1",
    "pre_count_bin1",
    "peak_count_bin1",
    "ratio_bin2",
    "class_bin2",
    "pre_count_bin2",
    "peak_count_bin2",
    "plateau_bin0",
    "plateau_bin1",
    "aerotrak_peak_PM3_mass_ug_m3",
    "aerotrak_reversal_present",
    "aerotrak_reversal_onset",
    "aerotrak_t_min",
    "aerotrak_reversal_end",
    "aerotrak_reversal_overlap_fraction",
    "aerotrak_reversal_gap_minutes",
    "notes",
]


def _write_per_burn_csv(results: list[dict]) -> pd.DataFrame:
    """Write modulair_5sec_peak_per_burn.csv; return the DataFrame for reuse."""
    out_dir = get_common_file("quantaq_analysis")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [{k: r.get(k, np.nan) for k in _PER_BURN_COLS} for r in results]
    df = pd.DataFrame(rows, columns=_PER_BURN_COLS)
    path = out_dir / "modulair_5sec_peak_per_burn.csv"
    df.to_csv(str(path), index=False, float_format="%.4g")
    print(f"    [CSV] {path.name}")
    return df


def _write_plateau_csv(results: list[dict]) -> pd.DataFrame:
    """
    Write modulair_5sec_neph_plateau_values.csv: one row per unit-bin pair,
    summarizing the plateau value across saturating burns to test whether the
    ceiling is fixed (hardware) rather than concentration-proportional.
    """
    out_dir = get_common_file("quantaq_analysis")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for unit in UNITS:
        sat = [r for r in results if r["unit"] == unit and r.get("saturated")]
        for j, key in enumerate(("plateau_bin0", "plateau_bin1")):
            vals = np.array([r.get(key, np.nan) for r in sat], dtype=float)
            vals = vals[~np.isnan(vals)]
            rows.append(
                dict(
                    unit=unit,
                    location=UNIT_LOCATION[unit],
                    neph_bin=f"neph_bin{j}",
                    n_saturating_burns=int(len(vals)),
                    plateau_median=float(np.median(vals)) if vals.size else np.nan,
                    plateau_min=float(np.min(vals)) if vals.size else np.nan,
                    plateau_max=float(np.max(vals)) if vals.size else np.nan,
                    plateau_std=float(np.std(vals)) if vals.size else np.nan,
                )
            )
    df = pd.DataFrame(rows)
    path = out_dir / "modulair_5sec_neph_plateau_values.csv"
    df.to_csv(str(path), index=False, float_format="%.6g")
    print(f"    [CSV] {path.name}")
    return df


def _write_cross_burn_csv(results: list[dict]) -> dict:
    """
    Write modulair_5sec_peak_cross_burn_summary.csv with the cross-burn tally,
    and return the summary dict for reuse in the markdown synthesis.
    """
    out_dir = get_common_file("quantaq_analysis")
    out_dir.mkdir(parents=True, exist_ok=True)

    present = [r for r in results if r.get("data_present")]
    n_pairs = len(present)
    sat = [r for r in present if r.get("saturated")]
    n_sat = len(sat)
    fallback = [r for r in present if str(r.get("peak_window_method", "")).startswith("fallback")]
    n_fallback = len(fallback)
    # Tally fallback windows by method so the summary can state how each
    # non-saturating record got its window.
    method_counts = {}
    for r in present:
        m = r.get("peak_window_method", "none")
        method_counts[m] = method_counts.get(m, 0) + 1

    # Near-saturation diagnostic. burn8 MODULAIR-PM2 carries dense smoke yet
    # neph_bin0 peaks at ~63 828, ~1700 counts short of the 65 535 ceiling, so
    # it is the one Morning Room burn that does not saturate. Report how close
    # each non-saturating record came so the burn8 PM2 near-miss is visible.
    near_misses = []
    for r in present:
        if r.get("saturated"):
            continue
        peak = r.get("plateau_value", np.nan)  # in-window neph_bin0 max
        if np.isfinite(peak):
            near_misses.append((r["burn"], r["unit"], float(peak)))

    # Plateau values across saturating burns, per unit.
    plateau_by_unit = {}
    for unit in UNITS:
        vals = np.array(
            [r.get("plateau_value", np.nan) for r in sat if r["unit"] == unit],
            dtype=float,
        )
        vals = vals[~np.isnan(vals)]
        plateau_by_unit[unit] = float(np.median(vals)) if vals.size else np.nan

    # OPC bin0 suppression tally over every record with a peak window (not just
    # the saturated ones): burn8 MODULAIR-PM2 never pinned at the ceiling yet
    # shows the same bin-0 collapse via its fallback window.
    windowed = [r for r in present if pd.notna(r.get("t_peak_end"))]
    supp = [r for r in windowed if r.get("class_bin0") == "suppressed"]
    supp_ratios = np.array([r.get("ratio_bin0", np.nan) for r in supp], dtype=float)
    supp_ratios = supp_ratios[~np.isnan(supp_ratios)]

    # QA/QC removal durations across saturating pairs.
    qa_dur = np.array(
        [r.get("portal_qaqc_removal_duration_minutes", np.nan) for r in sat],
        dtype=float,
    )
    qa_dur = qa_dur[~np.isnan(qa_dur)]
    # Most saturated burns had no portal removal at all, so the median over all
    # saturated records is ~0 and reads as "nothing removed". Report the count
    # of records that actually had a removal and the non-zero distribution
    # alongside it so the QA/QC sentence is not undercut by the zeros.
    qa_nonzero = qa_dur[qa_dur > 0]
    peak_dur = np.array([r.get("peak_window_duration_minutes", np.nan) for r in sat], dtype=float)
    peak_dur = peak_dur[~np.isnan(peak_dur)]

    # burn8 MODULAIR-PM2 closest-approach to the ceiling (the near-saturation
    # diagnostic): the highest neph_bin0 among MODULAIR-PM2 records that did
    # not saturate.
    pm2_unsat_peaks = [p for (b, u, p) in near_misses if u == "MODULAIR-PM2"]
    pm2_max_unsat_neph_bin0 = float(np.max(pm2_unsat_peaks)) if pm2_unsat_peaks else np.nan

    summary = dict(
        n_burn_unit_pairs=n_pairs,
        neph_ceiling=NEPH_CEILING,
        n_neph_bin0_saturated=n_sat,
        n_fallback_window=n_fallback,
        n_fallback_burnlog=method_counts.get("fallback_burnlog", 0),
        n_fallback_aerotrak=method_counts.get("fallback_aerotrak", 0),
        n_fallback_opc=method_counts.get("fallback_opc", 0),
        plateau_median_MODULAIR_PM1=plateau_by_unit.get("MODULAIR-PM1", np.nan),
        plateau_median_MODULAIR_PM2=plateau_by_unit.get("MODULAIR-PM2", np.nan),
        pm2_max_unsaturated_neph_bin0=pm2_max_unsat_neph_bin0,
        n_opc_bin0_suppressed=int(len(supp)),
        n_windowed=int(len(windowed)),
        opc_bin0_suppressed_median_ratio=(
            float(np.median(supp_ratios)) if supp_ratios.size else np.nan
        ),
        peak_window_duration_median_min=(float(np.median(peak_dur)) if peak_dur.size else np.nan),
        peak_window_duration_min_min=(float(np.min(peak_dur)) if peak_dur.size else np.nan),
        peak_window_duration_max_min=(float(np.max(peak_dur)) if peak_dur.size else np.nan),
        qaqc_removal_duration_median_min=(float(np.median(qa_dur)) if qa_dur.size else np.nan),
        qaqc_removal_duration_min_min=(float(np.min(qa_dur)) if qa_dur.size else np.nan),
        qaqc_removal_duration_max_min=(float(np.max(qa_dur)) if qa_dur.size else np.nan),
        n_saturated_with_qaqc_removal=int(qa_nonzero.size),
        n_saturated_qaqc=int(qa_dur.size),
        qaqc_removal_nonzero_median_min=(
            float(np.median(qa_nonzero)) if qa_nonzero.size else np.nan
        ),
        qaqc_removal_nonzero_min_min=(float(np.min(qa_nonzero)) if qa_nonzero.size else np.nan),
        qaqc_removal_nonzero_max_min=(float(np.max(qa_nonzero)) if qa_nonzero.size else np.nan),
    )
    path = out_dir / "modulair_5sec_peak_cross_burn_summary.csv"
    pd.DataFrame([summary]).to_csv(str(path), index=False, float_format="%.4g")
    print(f"    [CSV] {path.name}")
    return summary


# ==============================================================================
# MARKDOWN OUTPUTS
# ==============================================================================


def _fmt(val: float, fmt: str = ".1f") -> str:
    """Format a number, or '[no data]' for NaN."""
    try:
        return f"{val:{fmt}}" if val is not None and not np.isnan(val) else "[no data]"
    except (TypeError, ValueError):
        return "[no data]"


def _write_summary_md(results: list[dict], summary: dict) -> None:
    """
    Plain-language synthesis with a per-pair table and flagged anomalies.
    """
    out_dir = get_common_file("quantaq_analysis")
    out_dir.mkdir(parents=True, exist_ok=True)
    present = [r for r in results if r.get("data_present")]
    missing = [r for r in results if not r.get("data_present")]

    lines = ["# MODULAIR-PM 5 s peak-window analysis - summary", ""]
    lines.append("## Plain-language synthesis\n")
    lines.append(
        f"Across {summary['n_burn_unit_pairs']} burn-unit pairs with 5 s data, "
        f"the PMS5003 nephelometer bin 0 reached its fixed 16-bit saturation "
        f"ceiling of {_fmt(summary['neph_ceiling'], '.0f')} in "
        f"{summary['n_neph_bin0_saturated']} pairs. The plateau value sat at "
        f"that ceiling for the saturated MODULAIR-PM2 records (median "
        f"{_fmt(summary['plateau_median_MODULAIR_PM2'], '.0f')}); no "
        f"MODULAIR-PM1 record saturated (median "
        f"{_fmt(summary['plateau_median_MODULAIR_PM1'], '.0f')}). The fixed "
        f"ceiling, rather than a concentration-proportional response, is what a "
        f"16-bit field clipped at {_fmt(summary['neph_ceiling'], '.0f')} would "
        f"show."
    )
    lines.append(
        f"\nThe one Morning Room near-miss is burn8 MODULAIR-PM2: its "
        f"neph_bin0 peaked at "
        f"{_fmt(summary.get('pm2_max_unsaturated_neph_bin0'), '.0f')}, about "
        f"{_fmt(summary['neph_ceiling'] - summary.get('pm2_max_unsaturated_neph_bin0', np.nan), '.0f')} "
        f"counts short of the {_fmt(summary['neph_ceiling'], '.0f')} ceiling, so "
        f"it never produced a true saturated plateau despite carrying dense "
        f"smoke (co-located AeroTrak peak PM3 over 1200 ug/m3); the 5 s record "
        f"covers the peak with no data gap, so this is a genuine sub-ceiling "
        f"maximum rather than a missing-sample artifact. For records that did "
        f"not pin at the ceiling ({summary['n_fallback_window']} pairs, all "
        f"MODULAIR-PM1 plus burn8 MODULAIR-PM2), the peak window is defined "
        f"independently of the nephelometer: "
        f"{summary['n_fallback_burnlog']} from the burn-log peak interval "
        f"(garage closure or ignition to PAC activation), "
        f"{summary['n_fallback_aerotrak']} from the co-located AeroTrak PM3 "
        f"peak, and {summary['n_fallback_opc']} from the OPC-N3 total-count "
        f"peak, so the OPC ratios and the AeroTrak cross-reference compute for "
        f"every record with data."
    )
    lines.append(
        f"\nDuring the same peak window the OPC-N3 response was bin-dependent. "
        f"The smallest bin (bin 0, 0.35-0.46 um) was suppressed (peak/pre < 0.5) "
        f"in {summary['n_opc_bin0_suppressed']} of the {summary['n_windowed']} "
        f"records with a peak window, with a median peak/pre ratio of "
        f"{_fmt(summary['opc_bin0_suppressed_median_ratio'], '.2f')} among the "
        f"suppressed records (it collapsed toward zero while the nephelometer "
        f"was pinned). The next-larger bins (bins 1-2) did not follow bin 0 "
        f"down; they rose from a near-zero pre-fire baseline. Because those "
        f"bin-1/bin-2 baselines sit below "
        f"{_fmt(MIN_BASELINE_FOR_RATIO, '.1f')} counts, their peak/pre ratios "
        f"are not reported (the tiny denominator makes the ratio meaningless); "
        f"the classification instead uses the absolute peak count, and a bin "
        f"that rose from a near-zero baseline is marked 'elevated_from_zero'. "
        f"See the per-pair table for the bin classifications and absolute "
        f"counts."
    )
    lines.append(
        f"\nThe 5 s peak window lasted a median of "
        f"{_fmt(summary['peak_window_duration_median_min'])} min "
        f"(range {_fmt(summary['peak_window_duration_min_min'])} to "
        f"{_fmt(summary['peak_window_duration_max_min'])} min). The portal QA/QC "
        f"product removed peak-window data in "
        f"{summary['n_saturated_with_qaqc_removal']} of the "
        f"{summary['n_saturated_qaqc']} saturated records; among those, the "
        f"removal lasted a median of "
        f"{_fmt(summary['qaqc_removal_nonzero_median_min'], '.0f')} min "
        f"(range {_fmt(summary['qaqc_removal_nonzero_min_min'], '.0f')} to "
        f"{_fmt(summary['qaqc_removal_nonzero_max_min'], '.0f')} min). The "
        f"remaining saturated records had no portal removal over the peak."
    )

    # Per-pair table.
    lines.append("\n## Per-pair results\n")
    lines.append(
        "| burn | unit | saturated | window method | plateau/neph max | "
        "peak win (min) | QA/QC (min) | overlap | tail (min) | "
        "bin0 ratio (class) | bin0 pre/peak ct | bin1 (class) | bin1 pre/peak ct | "
        "bin2 (class) | bin2 pre/peak ct | AeroTrak PM3 (ug/m3) | "
        "AT reversal overlap | AT gap (min) |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in present:
        lines.append(
            f"| {r['burn']} | {r['unit']} | {r.get('saturated')} | "
            f"{r.get('peak_window_method', 'none')} | "
            f"{_fmt(r.get('plateau_value'), '.0f')} | "
            f"{_fmt(r.get('peak_window_duration_minutes'))} | "
            f"{_fmt(r.get('portal_qaqc_removal_duration_minutes'))} | "
            f"{_fmt(r.get('overlap_with_peak_window'), '.2f')} | "
            f"{_fmt(r.get('tail_extension_minutes'))} | "
            f"{_fmt(r.get('ratio_bin0'), '.2f')} ({r.get('class_bin0')}) | "
            f"{_fmt(r.get('pre_count_bin0'), '.2f')}/{_fmt(r.get('peak_count_bin0'), '.0f')} | "
            f"{_fmt(r.get('ratio_bin1'), '.2f')} ({r.get('class_bin1')}) | "
            f"{_fmt(r.get('pre_count_bin1'), '.2f')}/{_fmt(r.get('peak_count_bin1'), '.0f')} | "
            f"{_fmt(r.get('ratio_bin2'), '.2f')} ({r.get('class_bin2')}) | "
            f"{_fmt(r.get('pre_count_bin2'), '.2f')}/{_fmt(r.get('peak_count_bin2'), '.0f')} | "
            f"{_fmt(r.get('aerotrak_peak_PM3_mass_ug_m3'), '.0f')} | "
            f"{_fmt(r.get('aerotrak_reversal_overlap_fraction'), '.2f')} | "
            f"{_fmt(r.get('aerotrak_reversal_gap_minutes'), '.1f')} |"
        )

    # Flagged anomalies.
    lines.append("\n## Flagged anomalies\n")
    flagged = False
    for r in missing:
        lines.append(f"- {r['burn']} {r['unit']}: 5 s data missing (not imputed).")
        flagged = True
    for r in present:
        method = r.get("peak_window_method", "none")
        if not r.get("saturated"):
            peak = r.get("plateau_value", np.nan)
            short = summary["neph_ceiling"] - peak if np.isfinite(peak) else np.nan
            method_label = {
                "fallback_burnlog": "burn-log peak-interval",
                "fallback_aerotrak": "AeroTrak-peak",
                "fallback_opc": "OPC-peak",
            }.get(method, "no")
            if method != "none":
                lines.append(
                    f"- {r['burn']} {r['unit']}: nephelometer bin 0 did not reach "
                    f"the {_fmt(summary['neph_ceiling'], '.0f')} ceiling "
                    f"(in-window max {_fmt(peak, '.0f')}, {_fmt(short, '.0f')} "
                    f"short); {method_label} fallback peak window used."
                )
            else:
                lines.append(
                    f"- {r['burn']} {r['unit']}: no peak window could be defined "
                    f"(no saturation, no burn-log interval, no AeroTrak/OPC peak)."
                )
            flagged = True
        if r.get("bedroom_sealed"):
            lines.append(
                f"- {r['burn']} {r['unit']}: Bedroom 2 sealed; co-located "
                f"AeroTrak PM3 only "
                f"{_fmt(r.get('aerotrak_peak_PM3_mass_ug_m3'), '.0f')} ug/m3. "
                f"Windowed for completeness but not a dense-smoke case."
            )
            flagged = True
        tail = r.get("tail_extension_minutes", np.nan)
        if not np.isnan(tail) and tail > 5.0:
            lines.append(
                f"- {r['burn']} {r['unit']}: portal QA/QC flag persists "
                f"{tail:.1f} min past the 5 s peak-window end."
            )
            flagged = True
        # Flag only when the AeroTrak reversed but its interval does not overlap
        # the MODULAIR-PM peak window at all (gap > 0 and overlap fraction 0).
        ov = r.get("aerotrak_reversal_overlap_fraction", np.nan)
        if r.get("aerotrak_reversal_present") is True and not np.isnan(ov) and ov == 0.0:
            gap = r.get("aerotrak_reversal_gap_minutes", np.nan)
            lines.append(
                f"- {r['burn']} {r['unit']}: AeroTrak Ch1 reversal interval did "
                f"not overlap the MODULAIR-PM peak window "
                f"(gap {_fmt(gap, '.1f')} min)."
            )
            flagged = True
    if not flagged:
        lines.append("- None.")

    path = out_dir / "modulair_5sec_peak_summary.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"    [MD] {path.name}")


# ==============================================================================
# MAIN
# ==============================================================================


def main() -> None:
    """Run the full peak-window analysis: load, analyze, write CSV/MD/figures."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument(
        "--overwrite", action="store_true",
        help="replace same-day ISO-dated figures and tables instead of raising",
    )
    args = parser.parse_args()
    warnings.filterwarnings("ignore")
    apply_est_style()
    print("\n" + "=" * 70)
    print("MODULAIR-PM 5 s peak-window analysis  -  Burns 4-10")
    print("=" * 70)

    events = load_event_times()
    at = _load_aerotrak()

    # Pass 1: detect saturated windows to learn the median saturated half-width,
    # which anchors the AeroTrak/OPC fallbacks (methods b and c). The burn-log
    # fallback (a) does not need it, so most records resolve without pass 2.
    sat_half_widths = []
    for burn_id in BURNS:
        for unit in UNITS:
            df0 = load_5sec_burn(unit, burn_id)
            if df0 is None or df0.empty:
                continue
            ev = events.loc[burn_id] if burn_id in events.index else None
            ign = ev["ignition"] if ev is not None else pd.NaT
            gar = ev["garage_closed"] if ev is not None else pd.NaT
            pac = ev["pac_on"] if ev is not None else pd.NaT
            pw0 = _detect_peak_window(df0, ign, gar, pac)
            if pw0["saturated"] and np.isfinite(pw0["peak_window_duration_minutes"]):
                sat_half_widths.append(pw0["peak_window_duration_minutes"] / 2.0)
    median_half_width = float(np.median(sat_half_widths)) if sat_half_widths else np.nan
    print(
        f"\nMedian saturated-window half-width: "
        f"{_fmt(median_half_width)} min "
        f"(from {len(sat_half_widths)} saturated windows)."
    )

    results: list[dict] = []
    for burn_id in BURNS:
        print(f"--- {burn_id} ---")
        for unit in UNITS:
            rec = analyze_pair(burn_id, unit, events, at, median_half_width)
            results.append(rec)
            if rec.get("data_present"):
                print(
                    f"    {unit}: saturated={rec.get('saturated')} "
                    f"method={rec.get('peak_window_method')} "
                    f"peak_win={_fmt(rec.get('peak_window_duration_minutes'))} min "
                    f"bin0 ratio={_fmt(rec.get('ratio_bin0'), '.2f')} "
                    f"({rec.get('class_bin0')})"
                )

    print("\nWriting CSV outputs...")
    _write_per_burn_csv(results)
    _write_plateau_csv(results)
    summary = _write_cross_burn_csv(results)

    print("\nWriting Bokeh per-pair figures...")
    for rec in results:
        _bokeh_pair(rec)

    print("\nWriting matplotlib figures...")
    # The legacy bin-response grid and single-axis overlap chart draw the peak
    # window and are no longer manuscript figures, so they are not regenerated.
    _mpl_qaqc_timeseries_fig2(results, overwrite=args.overwrite)
    _mpl_opc_timeseries_main(results, overwrite=args.overwrite)
    _write_saturation_qaqc_table(results, overwrite=args.overwrite)

    print("\nWriting markdown outputs...")
    _write_summary_md(results, summary)

    print("\nDone. Check quantaq_analysis/ and quantaq_figures/ for outputs.")


if __name__ == "__main__":
    main()
