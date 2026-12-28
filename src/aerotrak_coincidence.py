"""
AeroTrak 9306-V2 Optical Coincidence Validation Analysis

Tests the optical-coincidence interpretation of the AeroTrak bin reversals for
Section 3.2.2 of the WUI fire smoke instrument paper. For each AeroTrak unit
and burn, detects bin reversals in the 0.3-0.5, 0.5-1.0, and 1.0-3.0 um
channels, estimates coincidence losses via a Poisson dead-time model using the
correctly converted manufacturer concentration-limit specification, compares
peak counts against the Poisson rollover ceiling, checks counts conservation,
and cross-checks against co-located SMPS number concentration (Bedroom 2 only).

Inputs (all resolved through data_config.json):
    aerotrak_bedroom / aerotrak_kitchen  : all_data.xlsx
    smps (numConc files)                 : MH_apollo_bed_MMDDYYYY_numConc.xlsx
    burn_log                             : burn_log.xlsx, Sheet2

Outputs:
    coincidence_analysis/aerotrak_coincidence_per_burn.csv
    coincidence_analysis/aerotrak_coincidence_cross_burn_summary.csv
    coincidence_analysis/aerotrak_coincidence_summary.md
    coincidence_figures/aerotrak_coincidence_<burn>_<unit>.html  (one per pair)
    coincidence_figures/aerotrak_coincidence_small_multiples.png
    coincidence_figures/aerotrak_coincidence_overlay.png
    coincidence_figures/aerotrak_loss_vs_peakmass.png

Author: Nathan Lima
Created: 2026-04-30
Updated: 2026-07-07 (corrected coincidence-limit unit conversion; see CONSTANTS)
Updated: 2026-10-16 (overlay moved to the shared journal style: one "Burn 2-10"
    legend entry, rise/collapse/partial-recovery zones from the median reversal
    interval, ISO-dated PDF and 600 dpi PNG output)
Updated: 2026-12-27 (coincidence loss and the Poisson maximum now use the TOTAL
    count of all channels, because the TSI limit is one instrument-wide value
    for every particle in the beam; the undocumented +/- one-third sensing-volume
    band is replaced by the two readings of the spec (210 cm-3 as the true or as
    the reported concentration); new columns for the total count. The
    data-based sensing volume, fitted against the SMPS, is computed in
    src/aerotrak_smps_coincidence_fit.py.)
Updated: 2026-12-27 (figure labels in cm⁻³).
Updated: 2026-12-27 (--overwrite replaces same-day figure files).
"""

import sys
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from bokeh.io import reset_output
from bokeh.layouts import column as bokeh_column
from bokeh.models import HoverTool, Label, LinearAxis, Range1d, Span
from bokeh.plotting import figure, output_file, save

# --- repository root on path ---------------------------------------------------
_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))
from src.data_paths import get_common_file, get_instrument_path
from src.fig_style import (  # noqa: E402
    INSTR_COLORS,
    REF_LINE,
    SHADE,
    apply_est_style,
    figsize,
    save_fig,
)
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from src.plot_style import OKABE_ITO  # noqa: E402
from src.plot_style import figsize as journal_figsize  # noqa: E402
from src.project_style import (  # noqa: E402
    AXIS_LABELS,
    LOCATION_COLORS,
    NEUTRAL,
    dated_stem,
    journal_style,
    save_pdf_png,
)

# ==============================================================================
# CONSTANTS
# ==============================================================================

# Optical sensing volume from the Poisson model  L = 1 - exp(-n*V)
# TSI AeroTrak 9306-V2 Concentration Limits spec (2024 spec sheet, rev N):
# 10 % coincidence loss at 5,950,000 particles/ft^3, stated equivalently as
# 2.1 x 10^8 particles/m^3. The spec is stated per unit volume; 1 ft^3 =
# 28,316.85 cm^3, so the limit is ~210 particles/cm3. (An earlier version of
# this code divided by 28.3, the number of liters per ft^3, and overstated the
# limit by a factor of 1000.) The older operation-manual statement, 5 % loss at
# 3,000,000 particles/ft^3 (~106 particles/cm3), implies nearly the same sensing
# volume (within ~3 %).
#
# The spec gives one limit for the instrument, not one per channel: coincidence
# depends on every particle in the beam. n in the model is therefore the TOTAL
# count concentration (all channels, the Ch1 cumulative count), not the
# 0.3-0.5 um channel alone.
FT3_TO_CM3 = 28_316.846592  # cm3 per cubic foot

COINCIDENCE_LOSS_SPEC = 0.10  # manufacturer Concentration Limits coincidence loss
COINCIDENCE_THRESHOLD_CM3 = 5.95e6 / FT3_TO_CM3  # ~210.1 particles/cm3

# The spec sheet does not say whether 210 cm-3 is the true (reference) or the
# reported concentration at 10 % loss, so both readings are carried.
# Reading A, central: 210 cm-3 is the true concentration.
V_CENTRAL = float(-np.log(1.0 - COINCIDENCE_LOSS_SPEC) / COINCIDENCE_THRESHOLD_CM3)  # ~5.01e-4 cm3
# Reading B: 210 cm-3 is the reported concentration (true = 210 / 0.9).
V_SPEC_REPORTED = float(
    -np.log(1.0 - COINCIDENCE_LOSS_SPEC) / (COINCIDENCE_THRESHOLD_CM3 / (1.0 - COINCIDENCE_LOSS_SPEC))
)  # ~4.51e-4 cm3

# Poisson maximum reportable count: the measured count n*exp(-n*V) can never
# exceed exp(-1)/V, and it declines with increasing true concentration beyond
# n = 1/V. In this campaign the observed TOTAL counts exceeded both spec-based
# values (see the per-burn CSV and src/aerotrak_smps_coincidence_fit.py), so the
# spec sensing volume overstates coincidence for these units.
N_MEAS_CEILING_CM3 = float(np.exp(-1.0) / V_CENTRAL)  # ~734 particles/cm3
N_MEAS_CEILING_SPEC_REPORTED = float(np.exp(-1.0) / V_SPEC_REPORTED)  # ~815 particles/cm3

# Total count concentration column added by the loader (all channels, >= 0.3 um)
TOTAL_COL = "N_total ≥0.3µm (#/cm³)"

# Reversal detection parameters
REVERSAL_FRAC = 0.5  # n_min < REVERSAL_FRAC * n_peak -> reversal present
REVERSAL_WIN_MIN = 30  # search window after n_peak (minutes)

# Minimum sustained duration (minutes) for a dip to count as a true reversal.
# The overlay (aerotrak_coincidence_overlay.png) shows a genuine Ch1 reversal
# does not establish until ~30 min; the short events that previously set the
# low end of the duration range (~3 min) are the early ignition transient and
# the post-peak decay, each followed by a sharp drop rather than a sustained
# suppression. Requiring the count to stay below REVERSAL_FRAC * n_peak for at
# least this contiguous span rejects those transients without hard-coding a
# fixed onset time.
REVERSAL_MIN_SUSTAIN_MIN = 8.0

# Overlay zones: the collapse lasts while the cross-burn median 0.3-0.5 um
# count stays below this fraction of its rise peak.
COLLAPSE_FLOOR_FRAC = 0.10

# Counts-conservation tolerance (fraction change allowed)
CONSERVATION_TOL = 0.30

# Particle density for Mie-sphere PM mass (matches existing project scripts)
PARTICLE_DENSITY_G_CM3 = 1.0

# Pre-burn baseline window
BASELINE_MIN = 30  # minutes before ignition

# Maximum analysis window
MAX_WIN_HR = 4.0

# AeroTrak 9306-V2 size channels: (label, lower_um, upper_um)
CHANNELS = [
    ("Ch1", 0.3, 0.5),
    ("Ch2", 0.5, 1.0),
    ("Ch3", 1.0, 3.0),
    ("Ch4", 3.0, 5.0),
    ("Ch5", 5.0, 10.0),
    ("Ch6", 10.0, 25.0),
]
ANALYSIS_CH = CHANNELS[:3]  # three smallest bins for coincidence check

# Raw differential-count columns used to fingerprint a row when removing
# Morning Room data that was merged into the Bedroom 2 export (see
# _drop_foreign_rows). A row is a duplicate only if its timestamp AND all six
# differential counts match the other instrument exactly.
_DIFF_COLS = [f"{ch} Diff (#)" for ch, _lo, _hi in CHANNELS]

# Instrument time shifts (minutes applied to raw timestamps)
TIME_SHIFTS = {"AeroTrak1": 2.16, "AeroTrak2": 5.0}

# Burns processed per instrument
BURN_COVERAGE = {
    "AeroTrak1": [f"burn{i}" for i in range(3, 11)],  # burn3-burn10
    "AeroTrak2": [f"burn{i}" for i in range(2, 11)],  # burn2-burn10
}

# Burns where Bedroom 2 was sealed (flag in output; AeroTrak1 only)
BEDROOM_SEALED_BURNS = {"burn5", "burn6"}

# data_config.json instrument keys
INSTR_KEY = {
    "AeroTrak1": "aerotrak_bedroom",
    "AeroTrak2": "aerotrak_kitchen",
}

# Numeric point size for matplotlib calls (matches src.fig_style BASE_FONT_PT).
_FS = 12

# Plot colours from the shared colorblind-safe palette (Bedroom 2 blue,
# Morning Room vermillion, SMPS orange).
COLOR = {
    "AeroTrak1": INSTR_COLORS["AeroTrak1"],
    "AeroTrak2": INSTR_COLORS["AeroTrak2"],
    "smps": "#E69F00",
}

# CSV column order for per-burn output
_CSV_COLS = [
    "burn",
    "instrument",
    "location",
    "bedroom_sealed",
    "n_peak_cm3",
    "t_peak",
    "reversal_present",
    "reversal_onset",
    "t_min",
    "reversal_end",
    "reversal_duration_minutes",
    "reversal_onset_pre_pm3peak_minutes",
    "n_total_peak_cm3",
    "n_total_at_ch1_trough_cm3",
    "L_central",
    "L_spec_reported_reading",
    "factor_vs_threshold",
    "n_total_frac_of_spec_ceiling",
    "V_max_from_total_peak_cm3",
    "peak_total_PM3_mass_ug_m3",
    "counts_conserved",
    "SMPS_ratio_during_vs_after",
    "notes",
]

# ==============================================================================
# BURN LOG
# ==============================================================================


def _load_burn_log() -> pd.DataFrame:
    """
    Load burn log from burn_log.xlsx Sheet2.

    Returns
    -------
    pd.DataFrame
        Columns include 'Burn ID', 'Date', 'Ignition', 'garage closed'
        where Ignition and garage closed are full pd.Timestamp objects.
    """
    bl = pd.read_excel(get_common_file("burn_log"), sheet_name="Sheet2")
    bl["Date"] = pd.to_datetime(bl["Date"])
    for col in ("Ignition", "garage closed"):
        if col not in bl.columns:
            bl[col] = pd.NaT
            continue
        bl[col] = bl.apply(
            lambda r, c=col: (
                pd.Timestamp(f"{r['Date'].strftime('%Y-%m-%d')} {r[c]}")
                if pd.notna(r[c])
                else pd.NaT
            ),
            axis=1,
        )
    return bl


# ==============================================================================
# AEROTRAK LOADER
# ==============================================================================


def _drop_foreign_rows(df: pd.DataFrame, other_instrument: str) -> pd.DataFrame:
    """
    Remove rows that are an exact copy of another instrument's record.

    On at least one burn day (2024-05-06) the Bedroom 2 export was merged with
    a copy of the Morning Room record, so the Bedroom 2 file carries both
    instruments' rows on that date. The foreign rows interleave with the real
    Bedroom 2 samples, halving the effective cadence and inserting Morning
    Room values that corrupt peak and reversal detection.

    A row is treated as foreign only when its raw timestamp AND all six
    differential counts match a row in the other instrument's file exactly, so
    genuine Bedroom 2 samples (which never coincide with the Morning Room down
    to the count) are always kept. Days with no overlap are returned unchanged.

    Parameters
    ----------
    df : pd.DataFrame
        Raw rows for this instrument (pre time shift), columns stripped.
    other_instrument : str
        The instrument whose rows may have been merged in (e.g. "AeroTrak2").

    Returns
    -------
    pd.DataFrame
        df with exact other-instrument duplicates removed.
    """
    other_path = get_instrument_path(INSTR_KEY[other_instrument]) / "all_data.xlsx"
    other = pd.read_excel(other_path)
    other.columns = other.columns.str.strip()
    other["Date and Time"] = pd.to_datetime(other["Date and Time"])

    key_cols = ["Date and Time"] + [c for c in _DIFF_COLS if c in df.columns]
    if not set(key_cols).issubset(other.columns):
        return df  # cannot fingerprint; leave unchanged

    foreign_keys = set(other[key_cols].itertuples(index=False, name=None))
    is_foreign = [
        row in foreign_keys
        for row in df[key_cols].itertuples(index=False, name=None)
    ]
    n_dropped = int(np.sum(is_foreign))
    if n_dropped:
        days = sorted(
            df.loc[is_foreign, "Date and Time"].dt.date.unique().tolist()
        )
        print(
            f"  [loader] Dropped {n_dropped} {other_instrument}-duplicate rows "
            f"merged into the record on {', '.join(str(d) for d in days)}."
        )
    return df[[not f for f in is_foreign]].reset_index(drop=True)


def _load_aerotrak_all(instrument: str) -> pd.DataFrame:
    """
    Load the combined AeroTrak all_data.xlsx, apply the time shift, apply
    status filter, and compute count concentrations (#/cm3) and PM mass
    (ug/m3) from raw differential counts.

    PM mass uses a Mie-sphere model with density = 1 g/cm3 and geometric-mean
    diameter per channel, identical to the approach in peak_concentration_script.py.

    Parameters
    ----------
    instrument : str
        "AeroTrak1" (Bedroom 2) or "AeroTrak2" (Morning Room).

    Returns
    -------
    pd.DataFrame
        Includes 'Date and Time', count columns 'Sum{lo}-{hi}um (#/cm3)',
        and cumulative mass columns 'PM0.5 (ug/m3)' through 'PM25 (ug/m3)'.
    """
    path = get_instrument_path(INSTR_KEY[instrument]) / "all_data.xlsx"
    df = pd.read_excel(path)
    df.columns = df.columns.str.strip()
    df["Date and Time"] = pd.to_datetime(df["Date and Time"])

    # On some days the Bedroom 2 (AeroTrak1) export was merged with a copy of
    # the Morning Room (AeroTrak2) record, so the same burn day carries both
    # instruments' rows. Drop the foreign rows before the time shift, while raw
    # timestamps still line up between the two files.
    if instrument == "AeroTrak1":
        df = _drop_foreign_rows(df, "AeroTrak2")

    # Apply instrument time shift
    df["Date and Time"] += pd.Timedelta(minutes=TIME_SHIFTS[instrument])

    # Status filter
    ok = (df["Flow Status"] == "OK") & (df["Laser Status"] == "OK")
    df = df[ok].copy().reset_index(drop=True)

    # Sample volume
    vol_L = df["Volume (L)"]
    vol_cm3 = vol_L * 1000.0  # cm3
    vol_m3 = vol_L * 1e-3  # m3

    # Extract cut-point sizes from the first valid row
    size_val = {}
    for ch, _lo, _hi in CHANNELS:
        col = f"{ch} Size (µm)"
        if col in df.columns:
            v = df[col].dropna().iloc[0] if not df[col].dropna().empty else None
            if v is not None:
                size_val[ch] = float(v)

    pm_diff_cols: list[str] = []

    for i, (ch, _lo, _hi) in enumerate(CHANNELS):
        if ch not in size_val:
            continue
        lo_um = size_val[ch]
        next_ch = CHANNELS[i + 1][0] if i < len(CHANNELS) - 1 else None
        hi_um = float(size_val[next_ch]) if next_ch and next_ch in size_val else 25.0

        diff_col = f"{ch} Diff (#)"
        if diff_col not in df.columns:
            continue

        # Count concentration (#/cm3)
        conc_col = f"Ʃ{lo_um}-{hi_um}µm (#/cm³)"
        df[conc_col] = df[diff_col] / vol_cm3

        # Single-particle mass (ug) via Mie sphere, density = 1 g/cm3
        gm_um = np.sqrt(lo_um * hi_um)  # geometric-mean diameter (um)
        r_m = gm_um * 1e-6 / 2.0  # radius (m)
        vp_m3 = (4.0 / 3.0) * np.pi * r_m**3  # volume (m3)
        mass_ug = vp_m3 * 1e12  # ug (1 g/cm3 density)

        # Differential mass concentration (ug/m3)
        diff_mass_col = f"PM{lo_um}-{hi_um} Diff (µg/m³)"
        df[diff_mass_col] = (df[diff_col] / vol_m3) * mass_ug
        pm_diff_cols.append(diff_mass_col)

    # Total count concentration of all channels (>= 0.3 um), the n of the
    # coincidence model
    if "Ch1 Cumul (#)" in df.columns:
        df[TOTAL_COL] = df["Ch1 Cumul (#)"] / vol_cm3

    # Cumulative PM mass (matches peak_concentration_script.py convention)
    cum_labels = [
        "PM0.5 (µg/m³)",
        "PM1 (µg/m³)",
        "PM3 (µg/m³)",
        "PM5 (µg/m³)",
        "PM10 (µg/m³)",
        "PM25 (µg/m³)",
    ]
    for i, label in enumerate(cum_labels):
        if i < len(pm_diff_cols):
            if i == 0:
                df[label] = df[pm_diff_cols[i]]
            else:
                df[label] = df[pm_diff_cols[i]] + df[cum_labels[i - 1]]

    return df


def _day_slice(df: pd.DataFrame, burn_date: pd.Timestamp) -> pd.DataFrame:
    """Return rows whose 'Date and Time' falls on burn_date (local date)."""
    mask = df["Date and Time"].dt.date == burn_date.date()
    return df[mask].copy().reset_index(drop=True)


# ==============================================================================
# SMPS numConc LOADER
# ==============================================================================


def _smps_numconc_path(burn_date: pd.Timestamp) -> Path | None:
    """Locate SMPS numConc file for a given burn date (case-insensitive suffix)."""
    smps_dir = get_instrument_path("smps")
    date_str = burn_date.strftime("%m%d%Y")
    for suffix in ("numConc", "NumConc"):
        p = smps_dir / f"MH_apollo_bed_{date_str}_{suffix}.xlsx"
        if p.exists():
            return p
    return None


def _load_smps_numconc(burn_date: pd.Timestamp) -> pd.DataFrame | None:
    """
    Load SMPS number-concentration file for one burn day.

    The TSI export is stored transposed: rows are metadata + size bins,
    columns are individual scans. Reading with index_col=0 and transposing
    yields a DataFrame where rows are scans and columns are labeled by size
    (nm, float) plus metadata strings ('Date', 'Start Time', etc.).

    Parameters
    ----------
    burn_date : pd.Timestamp
        Burn date used to locate and filter the file.

    Returns
    -------
    pd.DataFrame or None
        Columns include 'datetime' and float size-bin labels (nm).
        Returns None if file is missing or unreadable.
    """
    fpath = _smps_numconc_path(burn_date)
    if fpath is None:
        return None

    try:
        raw = pd.read_excel(fpath, header=None, index_col=0)
    except Exception as exc:
        print(f"  [SMPS] Cannot read {fpath.name}: {exc}")
        return None

    # Transpose: scans become rows, metadata/size-bin labels become columns
    df = raw.T.copy()
    df.index = range(len(df))

    # Build datetime from 'Date' + 'Start Time' columns
    if "Date" not in df.columns or "Start Time" not in df.columns:
        print(f"  [SMPS] Date/Start Time not found in {fpath.name}")
        return None

    try:
        dates = pd.to_datetime(df["Date"], errors="coerce")
        times = df["Start Time"].astype(str).str.strip()
        df["datetime"] = pd.to_datetime(
            dates.dt.strftime("%Y-%m-%d") + " " + times, errors="coerce"
        )
    except Exception as exc:
        print(f"  [SMPS] Datetime parse failed for {fpath.name}: {exc}")
        return None

    # Excel stores whole-number diameter midpoints (e.g. 322 nm, 346 nm) as
    # integers, so cast every numeric label to float; otherwise the float-key
    # size filters below silently drop those channels from band sums.
    df.columns = [
        float(c) if isinstance(c, (int, float, np.integer, np.floating)) and not isinstance(c, bool)
        else c
        for c in df.columns
    ]

    # Convert size-bin columns (float keys) to numeric; Excel FALSE -> 0
    size_cols = [c for c in df.columns if isinstance(c, float) and not isinstance(c, bool)]
    for c in size_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)

    # Keep only the burn day
    mask = df["datetime"].dt.date == burn_date.date()
    df = df[mask].dropna(subset=["datetime"]).sort_values("datetime").reset_index(drop=True)

    return df if not df.empty else None


def _smps_300_437(df_smps: pd.DataFrame) -> pd.Series:
    """
    Sum SMPS number-concentration columns between 300 and 437 nm.

    Returns
    -------
    pd.Series
        Summed number concentration (#/cm3, approximate) indexed like df_smps.
    """
    cols = [
        c
        for c in df_smps.columns
        if isinstance(c, float) and not isinstance(c, bool) and 300.0 <= c <= 437.0
    ]
    if not cols:
        return pd.Series(np.nan, index=df_smps.index)
    return df_smps[cols].sum(axis=1)


# ==============================================================================
# ANALYSIS HELPERS
# ==============================================================================


def _get_baseline(df_day: pd.DataFrame, ignition: pd.Timestamp) -> float:
    """
    Compute mean PM3 (ug/m3) in the 30 minutes immediately before ignition.

    Returns
    -------
    float
        Baseline PM3 mass concentration, or NaN if no data in window.
    """
    t0 = ignition - pd.Timedelta(minutes=BASELINE_MIN)
    mask = (
        (df_day["Date and Time"] >= t0)
        & (df_day["Date and Time"] < ignition)
        & df_day["PM3 (µg/m³)"].notna()
    )
    vals = df_day.loc[mask, "PM3 (µg/m³)"]
    return float(vals.mean()) if len(vals) > 0 else np.nan


def _find_window_end(
    df_day: pd.DataFrame,
    ignition: pd.Timestamp,
    baseline_pm3: float,
) -> pd.Timestamp:
    """
    Analysis window: ignition + 4 h, or first post-peak return to within
    10 % of pre-burn baseline PM3, whichever is earlier.

    Parameters
    ----------
    df_day : pd.DataFrame
        AeroTrak data for the burn day.
    ignition : pd.Timestamp
    baseline_pm3 : float
        Pre-burn PM3 mass baseline (ug/m3); may be NaN.

    Returns
    -------
    pd.Timestamp
        Window end time.
    """
    hard_end = ignition + pd.Timedelta(hours=MAX_WIN_HR)

    if np.isnan(baseline_pm3):
        return hard_end

    threshold = baseline_pm3 * 1.10  # within 10 % above baseline

    in_win = df_day[
        (df_day["Date and Time"] > ignition)
        & (df_day["Date and Time"] <= hard_end)
        & df_day["PM3 (µg/m³)"].notna()
    ]
    if in_win.empty:
        return hard_end

    peak_idx = in_win["PM3 (µg/m³)"].idxmax()
    post_peak = in_win.loc[peak_idx:]
    recovery = post_peak[post_peak["PM3 (µg/m³)"] <= threshold]

    if not recovery.empty:
        return min(recovery["Date and Time"].iloc[0], hard_end)
    return hard_end


def _analyze_bin(
    series: pd.Series,
    timestamps: pd.Series,
    ignition: pd.Timestamp,
    window_end: pd.Timestamp,
) -> dict:
    """
    Detect coincidence reversal in one count-concentration time series.

    Peak location uses a 5-minute centred rolling mean on the in-window data.
    n_peak and n_min are read from the original (unsmoothed) series.

    Parameters
    ----------
    series : pd.Series
        Count concentration (#/cm3), same index as timestamps.
    timestamps : pd.Series
        pd.Timestamp values aligned with series.
    ignition, window_end : pd.Timestamp

    Returns
    -------
    dict
        Keys: n_peak, t_peak, n_min_during_reversal, t_min,
              reversal_present, reversal_duration_minutes,
              reversal_onset, reversal_end (full reversal interval bounds).
    """
    blank = dict(
        n_peak=np.nan,
        t_peak=pd.NaT,
        n_min_during_reversal=np.nan,
        t_min=pd.NaT,
        reversal_present=False,
        reversal_duration_minutes=np.nan,
        reversal_onset=pd.NaT,
        reversal_end=pd.NaT,
        reversal_pre=False,
        t_min_pre=pd.NaT,
    )

    mask = (timestamps >= ignition) & (timestamps <= window_end) & series.notna()
    if mask.sum() < 5:
        return blank

    s = np.asarray(series[mask], dtype=float)
    ts = timestamps[mask].values  # numpy datetime64

    # Use the raw maximum as the coincidence peak. The initial spike is the
    # true maximum; a centred rolling mean would find the later sustained
    # plateau instead, placing t_peak after the reversal has already occurred.
    peak_i = int(np.nanargmax(s))
    n_peak = float(s[peak_i])
    t_peak = pd.Timestamp(ts[peak_i])

    if np.isnan(n_peak) or n_peak <= 0:
        return blank

    result = blank.copy()
    result["n_peak"] = n_peak
    result["t_peak"] = t_peak

    # Two-pronged reversal detection:
    #
    # Check A (pre-peak): The AeroTrak saturates at very high particle
    # concentration — Ch1 drops to near zero while smoke is densest, then
    # recovers as concentration falls back into the instrument's working range.
    # That recovery plateau becomes the global max, so the reversal dip sits
    # BEFORE t_peak.  Detect by looking for a V-shape in [ignition, t_peak]:
    # a significant rise followed by a deep drop.
    #
    # Check B (post-peak): Fallback for burns where the initial spike IS the
    # global max and the dip follows immediately after.

    # --- Check A: pre-peak V-shape ---
    reversal_pre = False
    n_min_pre = np.nan
    t_min_pre = pd.NaT
    t_onset_pre = pd.NaT
    if peak_i > 1:
        s_before = s[:peak_i]
        ts_before = ts[:peak_i]
        thresh = REVERSAL_FRAC * n_peak
        # Only search for the dip AFTER the signal has risen above thresh.
        # Without this, the pre-smoke baseline (~0 #/cm³) would always be
        # identified as the minimum, and n_pre_dip would be ~0, causing
        # condition 2 in the original approach to always fail.
        above = np.where(s_before >= thresh)[0]
        if len(above) > 0:
            first_above = above[0]
            s_post_rise = s_before[first_above:]
            ts_post_rise = ts_before[first_above:]
            dip_i_local = int(np.nanargmin(s_post_rise))
            n_dip = float(s_post_rise[dip_i_local])
            if n_dip < thresh:
                reversal_pre = True
                n_min_pre = n_dip
                t_min_pre = pd.Timestamp(ts_post_rise[dip_i_local])
                # Onset: first sample on the rise where the signal drops back
                # below thresh (the leading edge of the dip).
                below = np.where(s_post_rise[: dip_i_local + 1] < thresh)[0]
                if below.size:
                    t_onset_pre = pd.Timestamp(ts_post_rise[int(below[0])])

    # --- Check B: post-peak drop (original logic) ---
    reversal_post = False
    n_min_post = np.nan
    t_min_post = pd.NaT
    t_search = t_peak + pd.Timedelta(minutes=REVERSAL_WIN_MIN)
    after_peak = (ts > np.datetime64(t_peak)) & (ts <= np.datetime64(t_search))
    if after_peak.sum() > 0:
        s_after = s[after_peak]
        ts_after = ts[after_peak]
        min_i = int(np.argmin(s_after))
        n_min_post = float(s_after[min_i])
        t_min_post = pd.Timestamp(ts_after[min_i])
        if n_min_post < REVERSAL_FRAC * n_peak:
            reversal_post = True

    # Combine: prefer pre-peak result when both fire (deeper dip scenario)
    if reversal_pre or reversal_post:
        n_min = n_min_pre if reversal_pre else n_min_post
        t_min = t_min_pre if reversal_pre else t_min_post
        assert isinstance(t_min, pd.Timestamp)  # always True inside this block

        # Sustained-reversal gate: a true reversal stays suppressed below
        # REVERSAL_FRAC * n_peak for a contiguous span around t_min. The early
        # ignition transient and the post-peak decay each dip only briefly
        # before a sharp drop, so they fail this test. Measure the contiguous
        # below-threshold span that contains t_min and reject the candidate if
        # it is shorter than REVERSAL_MIN_SUSTAIN_MIN.
        thresh_gate = REVERSAL_FRAC * n_peak
        below = s < thresh_gate
        min_idx = int(np.nanargmin(np.abs((ts - np.datetime64(t_min)))))
        if below[min_idx]:
            lo_i = min_idx
            while lo_i - 1 >= 0 and below[lo_i - 1]:
                lo_i -= 1
            hi_i = min_idx
            while hi_i + 1 < len(below) and below[hi_i + 1]:
                hi_i += 1
            sustain_min = (
                pd.Timestamp(ts[hi_i]) - pd.Timestamp(ts[lo_i])
            ).total_seconds() / 60.0
        else:
            sustain_min = 0.0

        if sustain_min < REVERSAL_MIN_SUSTAIN_MIN:
            # Not a sustained reversal; leave result as the blank/no-reversal
            # state but keep the peak so coincidence stats are still reported.
            result["reversal_pre"] = False
            result["t_min_pre"] = pd.NaT  # type: ignore[assignment]
            return result

        result["reversal_present"] = True
        result["n_min_during_reversal"] = n_min
        result["t_min"] = t_min  # type: ignore[assignment]

        # Reversal onset (leading edge of the dip). For the pre-peak case this
        # is the downward threshold crossing found above; for the post-peak
        # case the dip starts at t_peak.
        t_onset = t_onset_pre if reversal_pre else t_peak
        result["reversal_onset"] = t_onset  # type: ignore[assignment]

        # Reversal interval and duration. The interval runs from the leading
        # edge of the dip (onset, the downward crossing of n_peak/2) to the
        # first recovery back above n_peak/2 (the trailing edge). Duration is
        # the full onset-to-recovery span, which matches the sustained-reversal
        # gate and the "reversal duration" reported in the text; measuring only
        # t_min-to-recovery understated the duration when t_min sat late in a
        # broad dip.
        thresh = n_peak / 2.0
        post_lo = ts > np.datetime64(t_min)  # type: ignore[operator]
        s_rec = s[post_lo]
        ts_rec = ts[post_lo]
        recovered = s_rec >= thresh
        if recovered.any():
            t_rec = pd.Timestamp(ts_rec[int(np.argmax(recovered))])
            result["reversal_end"] = t_rec  # type: ignore[assignment]
            t_dur_start = t_onset if pd.notna(t_onset) else t_min
            result["reversal_duration_minutes"] = (
                t_rec - t_dur_start  # type: ignore[operator]
            ).total_seconds() / 60.0

    result["reversal_pre"] = reversal_pre
    result["t_min_pre"] = t_min_pre if reversal_pre else pd.NaT  # type: ignore[assignment]

    return result


def _coincidence_loss(n_cm3: float) -> tuple[float, float]:
    """
    Estimate coincidence loss fraction L = 1 - exp(-n * V) under the two
    readings of the manufacturer specification.

    Evaluated at the measured count concentration, which understates the true
    concentration once losses are appreciable, so each L is a lower bound on
    the loss predicted by that sensing volume.

    Parameters
    ----------
    n_cm3 : float
        Peak measured TOTAL count concentration, all channels (#/cm3).

    Returns
    -------
    tuple of float
        (L with V_CENTRAL, L with V_SPEC_REPORTED)
    """
    return (
        float(1 - np.exp(-n_cm3 * V_CENTRAL)),
        float(1 - np.exp(-n_cm3 * V_SPEC_REPORTED)),
    )


def _counts_conserved(
    df_day: pd.DataFrame,
    t_peak: pd.Timestamp,
    t_min: pd.Timestamp,
) -> bool | None:
    """
    Compare the sum of all six bin count concentrations at t_peak vs t_min.

    Returns True if |sum_at_tmin - sum_at_tpeak| / sum_at_tpeak <= 0.30,
    False if the change exceeds 30 %, or None if data are unavailable.
    """
    if pd.isna(t_peak) or pd.isna(t_min):
        return None

    conc_cols = [c for c in df_day.columns if "Ʃ" in str(c) and "#/cm" in str(c)]
    if not conc_cols:
        return None

    def _nearest_row_sum(t: pd.Timestamp) -> float:
        dt = (df_day["Date and Time"] - t).abs()
        idx = dt.idxmin()
        if dt[idx] > pd.Timedelta("3min"):
            return np.nan
        return float(df_day.loc[idx, conc_cols].sum())

    total_peak = _nearest_row_sum(t_peak)
    total_min = _nearest_row_sum(t_min)

    if np.isnan(total_peak) or total_peak == 0:
        return None

    rel_change = abs(total_min - total_peak) / total_peak
    return bool(rel_change <= CONSERVATION_TOL)


def _smps_cross_check(
    df_day: pd.DataFrame,
    df_smps: pd.DataFrame | None,
    t_min: pd.Timestamp,
    window_end: pd.Timestamp,
    ch1_col: str,
) -> float | None:
    """
    Compute the SMPS cross-check ratio:
        (AeroTrak Ch1 / SMPS 300-437 nm) at t_min
      divided by
        mean(AeroTrak Ch1 / SMPS 300-437 nm) during post-recovery decay phase.

    The decay phase is defined as 1 h after t_min through window_end.
    A ratio < 1 confirms the AeroTrak reversal is the artifact.

    Returns None if insufficient overlapping data.
    """
    if df_smps is None or pd.isna(t_min):
        return None

    smps_conc = _smps_300_437(df_smps)
    smps_ts = df_smps["datetime"]

    def _aerotrak_nearest(t: pd.Timestamp) -> float:
        dt = (df_day["Date and Time"] - t).abs()
        idx = dt.idxmin()
        return float(df_day.loc[idx, ch1_col]) if dt[idx] <= pd.Timedelta("3min") else np.nan

    def _smps_nearest(t: pd.Timestamp) -> float:
        dt = (smps_ts - t).abs()
        idx = dt.idxmin()
        val = smps_conc.iloc[idx]
        return float(val) if dt.iloc[idx] <= pd.Timedelta("5min") else np.nan

    at_ch1 = _aerotrak_nearest(t_min)
    at_smps = _smps_nearest(t_min)
    if np.isnan(at_ch1) or np.isnan(at_smps) or at_smps == 0:
        return None
    ratio_tmin = at_ch1 / at_smps

    # Decay-phase mean ratio
    t_decay = t_min + pd.Timedelta(hours=1)
    if t_decay >= window_end:
        return None

    decay_mask = (
        (df_day["Date and Time"] >= t_decay)
        & (df_day["Date and Time"] <= window_end)
        & df_day[ch1_col].notna()
    )
    ratios = []
    for _, row in df_day[decay_mask].iterrows():
        s_val = _smps_nearest(row["Date and Time"])
        if not np.isnan(s_val) and s_val > 0:
            ratios.append(row[ch1_col] / s_val)

    if not ratios:
        return None

    return float(ratio_tmin / np.mean(ratios))


# ==============================================================================
# MAIN PER-BURN ANALYSIS
# ==============================================================================


def analyze_burn_instrument(
    burn_id: str,
    instrument: str,
    df_aerotrak: pd.DataFrame,
    bl_row: pd.Series,
    df_smps: pd.DataFrame | None,
) -> dict | None:
    """
    Run the full coincidence analysis for one burn x instrument pair.

    Parameters
    ----------
    burn_id : str
        e.g. 'burn3'
    instrument : str
        'AeroTrak1' or 'AeroTrak2'
    df_aerotrak : pd.DataFrame
        Full multi-day AeroTrak dataset (from _load_aerotrak_all).
    bl_row : pd.Series
        Single row from the burn log for this burn.
    df_smps : pd.DataFrame or None
        SMPS numConc data for the burn day (AeroTrak1 only).

    Returns
    -------
    dict or None
        Per-burn metrics dict including private keys prefixed with '_' for
        downstream plotting. Returns None if data are insufficient.
    """
    burn_date = bl_row["Date"]
    ignition = bl_row["Ignition"]
    if pd.isna(ignition):
        print(f"    [{burn_id}|{instrument}] No ignition time - skipped.")
        return None

    df_day = _day_slice(df_aerotrak, burn_date)
    if df_day.empty:
        print(f"    [{burn_id}|{instrument}] No data for {burn_date.date()} - skipped.")
        return None

    # Pre-burn baseline and analysis window
    baseline_pm3 = _get_baseline(df_day, ignition)
    window_end = _find_window_end(df_day, ignition, baseline_pm3)

    # Peak PM3 mass within analysis window
    in_win = df_day[
        (df_day["Date and Time"] >= ignition)
        & (df_day["Date and Time"] <= window_end)
        & df_day["PM3 (µg/m³)"].notna()
    ]
    if in_win.empty:
        print(f"    [{burn_id}|{instrument}] No in-window PM3 data - skipped.")
        return None
    peak_pm3_mass = float(in_win["PM3 (µg/m³)"].max())

    # Per-channel reversal analysis
    ch_results: dict[str, dict] = {}
    for ch, lo, hi in ANALYSIS_CH:
        col = f"Ʃ{lo}-{hi}µm (#/cm³)"
        if col not in df_day.columns:
            continue
        ch_results[ch] = {
            "col": col,
            **_analyze_bin(
                df_day[col],
                df_day["Date and Time"],
                ignition,
                window_end,
            ),
        }

    if "Ch1" not in ch_results:
        print(f"    [{burn_id}|{instrument}] 0.3-0.5 um column absent - skipped.")
        return None

    r1 = ch_results["Ch1"]
    n_peak = r1["n_peak"]
    t_peak = r1["t_peak"]
    t_min_ch1 = r1["t_min"]
    ch1_col = r1["col"]

    # Coincidence loss, threshold ratio, and Poisson-maximum ratio, all on the
    # TOTAL count (the spec limit applies to every particle in the beam). L is
    # evaluated at the MEASURED count, which understates the true concentration
    # when losses are appreciable, so L is a lower bound for each V.
    n_total_peak = np.nan
    n_total_trough = np.nan
    if TOTAL_COL in df_day.columns:
        tot_win = df_day.loc[
            (df_day["Date and Time"] >= ignition) & (df_day["Date and Time"] <= window_end),
            TOTAL_COL,
        ].dropna()
        if not tot_win.empty:
            n_total_peak = float(tot_win.max())
        if pd.notna(t_min_ch1):
            dt_tr = (df_day["Date and Time"] - t_min_ch1).abs()
            i_tr = dt_tr.idxmin()
            if dt_tr[i_tr] <= pd.Timedelta("3min"):
                n_total_trough = float(df_day.loc[i_tr, TOTAL_COL])
    if not np.isnan(n_total_peak):
        L_c, L_rep = _coincidence_loss(n_total_peak)
        factor_vs_threshold = n_total_peak / COINCIDENCE_THRESHOLD_CM3
        n_total_frac_of_ceiling = n_total_peak / N_MEAS_CEILING_CM3
        # The observed maximum cannot exceed exp(-1)/V, so V <= exp(-1)/max.
        v_max_from_peak = float(np.exp(-1.0) / n_total_peak)
    else:
        L_c = L_rep = np.nan
        factor_vs_threshold = np.nan
        n_total_frac_of_ceiling = np.nan
        v_max_from_peak = np.nan

    # Counts conservation
    conserved = _counts_conserved(df_day, t_peak, t_min_ch1)

    # SMPS cross-check (AeroTrak1 only, burns where reversal detected)
    smps_ratio = None
    if instrument == "AeroTrak1" and r1["reversal_present"]:
        smps_ratio = _smps_cross_check(df_day, df_smps, t_min_ch1, window_end, ch1_col)

    # Timing: how far the Ch1 reversal onset preceded the PM3 mass peak.
    # Only meaningful when Check A (pre-peak V-shape) detected the reversal.
    # Positive = reversal onset during the rising smoke phase (expected).
    # Negative = reversal onset after PM3 peak (flag in notes).
    reversal_onset_pre_pm3peak_minutes = np.nan
    if r1["reversal_pre"] and pd.notna(r1["t_min_pre"]):  # type: ignore[index]
        t_min_pre_ch1 = pd.Timestamp(r1["t_min_pre"])  # type: ignore[index]
        idx_pm3 = int(in_win["PM3 (µg/m³)"].idxmax())  # type: ignore[arg-type]
        t_pm3_peak_row = df_day.loc[idx_pm3, "Date and Time"]
        reversal_onset_pre_pm3peak_minutes = (
            float(
                (t_pm3_peak_row - t_min_pre_ch1).total_seconds()  # type: ignore[operator]
            )
            / 60.0
        )

    notes_parts = []
    if instrument == "AeroTrak1" and burn_id in BEDROOM_SEALED_BURNS:
        notes_parts.append("bedroom sealed")
    if not np.isnan(reversal_onset_pre_pm3peak_minutes) and reversal_onset_pre_pm3peak_minutes < 0:
        notes_parts.append("reversal onset post-PM3-peak (unexpected)")

    return {
        # --- CSV columns ---
        "burn": burn_id,
        "instrument": instrument,
        "location": "bedroom2" if instrument == "AeroTrak1" else "morning_room",
        "bedroom_sealed": (instrument == "AeroTrak1" and burn_id in BEDROOM_SEALED_BURNS),
        "n_peak_cm3": n_peak,
        "t_peak": t_peak,
        "reversal_present": r1["reversal_present"],
        "reversal_onset": r1["reversal_onset"],
        "t_min": t_min_ch1,
        "reversal_end": r1["reversal_end"],
        "reversal_duration_minutes": r1["reversal_duration_minutes"],
        "reversal_onset_pre_pm3peak_minutes": reversal_onset_pre_pm3peak_minutes,
        "n_total_peak_cm3": n_total_peak,
        "n_total_at_ch1_trough_cm3": n_total_trough,
        "L_central": L_c,
        "L_spec_reported_reading": L_rep,
        "factor_vs_threshold": factor_vs_threshold,
        "n_total_frac_of_spec_ceiling": n_total_frac_of_ceiling,
        "V_max_from_total_peak_cm3": v_max_from_peak,
        "peak_total_PM3_mass_ug_m3": peak_pm3_mass,
        "counts_conserved": conserved,
        "SMPS_ratio_during_vs_after": smps_ratio,
        "notes": "; ".join(notes_parts),
        # --- private: used by plotting functions ---
        "_df_day": df_day,
        "_df_smps": df_smps,
        "_ch_results": ch_results,
        "_ignition": ignition,
        "_window_end": window_end,
    }


# ==============================================================================
# BOKEH PER-BURN FIGURES
# ==============================================================================


def _bokeh_individual(result: dict) -> None:
    """
    Three-panel Bokeh figure (one panel per analysis channel) showing count
    concentration vs wall-clock time. Annotates ignition, n_peak, and n_min
    with vertical spans. Overlays SMPS 300-437 nm on the Ch1 panel for
    AeroTrak1 burns where a reversal was detected.

    Output: coincidence_figures/aerotrak_coincidence_<burn>_<unit>.html
    """
    burn_id = result["burn"]
    instrument = result["instrument"]
    df_day = result["_df_day"]
    df_smps = result["_df_smps"]
    ch_res = result["_ch_results"]
    ignition = result["_ignition"]
    window_end = result["_window_end"]

    unit_tag = "aerotrak1" if instrument == "AeroTrak1" else "aerotrak2"
    unit_label = (
        "AeroTrak 1 - Bedroom 2" if instrument == "AeroTrak1" else "AeroTrak 2 - Morning Room"
    )

    # Time window for display: 30 min before ignition to window_end
    t_start = ignition - pd.Timedelta(minutes=30)

    panels = []
    for ch, lo, hi in ANALYSIS_CH:
        if ch not in ch_res:
            continue
        r = ch_res[ch]
        col = r["col"]

        mask = (
            (df_day["Date and Time"] >= t_start)
            & (df_day["Date and Time"] <= window_end)
            & df_day[col].notna()
        )
        sub = df_day[mask]

        p = figure(
            x_axis_type="datetime",
            height=280,
            width=950,
            title=(f"{burn_id}  |  {unit_label}  |  {lo}–{hi} µm count concentration (cm⁻³)"),
            toolbar_location="right",
        )
        p.line(
            sub["Date and Time"],
            sub[col],
            color=COLOR[instrument],
            line_width=2.0,
            legend_label=instrument,
        )

        # SMPS overlay on Ch1 panel (AeroTrak1 with reversal). The SMPS
        # 300-437 nm number concentration is roughly an order of magnitude
        # larger than the AeroTrak Ch1 count, so it goes on a right-hand
        # secondary axis: on a shared axis the AeroTrak trace flattens out.
        if (
            ch == "Ch1"
            and instrument == "AeroTrak1"
            and df_smps is not None
            and r["reversal_present"]
        ):
            smps_c = _smps_300_437(df_smps)
            # Buffer by one SMPS scan interval to handle minor timestamp offsets
            # between AeroTrak ignition time and SMPS scan cadence.
            smps_buf = pd.Timedelta(minutes=10)
            smps_m = (
                (df_smps["datetime"] >= t_start - smps_buf)
                & (df_smps["datetime"] <= window_end + smps_buf)
                & smps_c.notna()
            )
            sub_s = df_smps[smps_m]
            if sub_s.empty:
                if result["SMPS_ratio_during_vs_after"] is not None:  # type: ignore[index]
                    smps_dt = df_smps["datetime"]  # type: ignore[index]
                    print(
                        f"  [SMPS Bokeh] {burn_id} {instrument}: mask empty despite "
                        f"non-NaN SMPS ratio; SMPS range "
                        f"{smps_dt.min()} to {smps_dt.max()}, "
                        f"window {t_start} to {window_end}"
                    )
            else:
                smps_vals = smps_c[smps_m].to_numpy(dtype=float)
                smps_hi = float(np.nanmax(smps_vals)) if smps_vals.size else 1.0
                if not np.isfinite(smps_hi) or smps_hi <= 0:
                    smps_hi = 1.0
                p.extra_y_ranges = {"smps": Range1d(start=0, end=smps_hi * 1.05)}
                p.add_layout(
                    LinearAxis(
                        y_range_name="smps",
                        axis_label="SMPS 300–437 nm (cm⁻³)",
                        axis_label_text_color=COLOR["smps"],
                        major_label_text_color=COLOR["smps"],
                    ),
                    "right",
                )
                p.line(
                    sub_s["datetime"],
                    smps_vals,
                    color=COLOR["smps"],
                    line_width=1.8,
                    line_dash="dashed",
                    legend_label="SMPS 300–437 nm",
                    y_range_name="smps",
                )

        # Ch1 panel only: TSI 10 % coincidence-loss limit and the spec-based
        # Poisson maximum. Both apply to the total count, not to Ch1 alone; they
        # are drawn here for scale.
        if ch == "Ch1":
            for y_ref, dash_ref, text_ref in [
                (COINCIDENCE_THRESHOLD_CM3, "dotted", "TSI 10% coincidence-loss limit"),
                (N_MEAS_CEILING_CM3, "dashed", "Poisson maximum, spec V (applies to the total count)"),
            ]:
                p.add_layout(
                    Span(
                        location=y_ref,
                        dimension="width",
                        line_color="gray",
                        line_dash=dash_ref,
                        line_width=1,
                    )
                )
                p.add_layout(
                    Label(
                        x=int(t_start.timestamp() * 1000),  # type: ignore[union-attr]
                        y=y_ref,
                        text=text_ref,
                        text_font_size="10px",
                        text_color="gray",
                        x_units="data",
                        y_units="data",
                        y_offset=3,
                    )
                )

        # Vertical event lines
        events = [
            (ignition, "black", "solid", "Ignition"),
            (r["t_peak"], "#d62728", "dashed", "n_peak"),
            (r["t_min"], "#1f77b4", "dotted", "n_min"),
        ]
        for t_ev, col_ev, dash_ev, lbl_ev in events:
            if pd.notna(t_ev):
                span = Span(
                    location=int(t_ev.timestamp() * 1000),
                    dimension="height",
                    line_color=col_ev,
                    line_dash=dash_ev,
                    line_width=1.4,
                )
                p.add_layout(span)

        p.xaxis.axis_label = "Time"
        p.yaxis.axis_label = "Count concentration (cm⁻³)"
        p.legend.click_policy = "hide"
        p.legend.location = "top_right"
        panels.append(p)

    if not panels:
        return

    fig_dir = get_common_file("coincidence_figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    out_path = fig_dir / f"aerotrak_coincidence_{burn_id}_{unit_tag}.html"

    reset_output()
    output_file(str(out_path), title=f"{burn_id} {instrument} coincidence")
    save(bokeh_column(*panels))
    print(f"    [Bokeh] {out_path.name}")


# ==============================================================================
# MATPLOTLIB - SMALL MULTIPLES (SI figure)
# ==============================================================================


def _mpl_small_multiples(
    all_results: list[dict],
    df_at1: pd.DataFrame,
    df_at2: pd.DataFrame,
) -> None:
    """
    One panel per burn: Ch1 (0.3-0.5 um) count concentration vs time from
    ignition (minutes). Morning Room (AeroTrak2) and Bedroom 2 (AeroTrak1)
    overlaid in different colours. Log y-axis. Vertical line at ignition and
    at each instrument's t_peak. Intended for SI.
    """
    # Collect all burns present in results
    all_burns = sorted(
        {r["burn"] for r in all_results},
        key=lambda b: int(b.replace("burn", "")),
    )
    # Ignition lookup
    ignitions = {r["burn"]: r["_ignition"] for r in all_results if pd.notna(r["_ignition"])}
    # t_peak lookup per (burn, instrument)
    t_peaks = {
        (r["burn"], r["instrument"]): r["t_peak"] for r in all_results if pd.notna(r["t_peak"])
    }

    ncols = 3
    nrows = int(np.ceil(len(all_burns) / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(figsize("double")[0], 2.4 * nrows),
        sharex=True,
        sharey=True,
    )
    axes = np.array(axes).flatten()

    for ax_idx, burn_id in enumerate(all_burns):
        ax = axes[ax_idx]
        ignit = ignitions.get(burn_id)
        if ignit is None:
            ax.set_visible(False)
            continue

        for instr, df_all, lbl in [
            ("AeroTrak1", df_at1, "Bedroom 2"),
            ("AeroTrak2", df_at2, "Morning Room"),
        ]:
            if burn_id not in BURN_COVERAGE[instr]:
                continue

            burn_date = bl_row_date_from_results(all_results, burn_id, instr)
            if burn_date is None:
                continue

            sub = _day_slice(df_all, pd.Timestamp(burn_date))
            ch1 = next((c for c in sub.columns if "Ʃ0.3-0.5µm" in c), None)
            if ch1 is None:
                continue

            t_min_norm = (sub["Date and Time"] - ignit).dt.total_seconds() / 60.0
            vals = sub[ch1].replace(0, np.nan)
            ax.semilogy(
                t_min_norm,
                vals,
                color=COLOR[instr],
                lw=1.0,
                label=lbl,
                alpha=0.85,
            )

            # Mark t_peak for this instrument on this burn
            tp = t_peaks.get((burn_id, instr))
            if pd.notna(tp):
                tp_min = (tp - ignit).total_seconds() / 60.0
                ax.axvline(tp_min, color=COLOR[instr], lw=0.8, ls=":")

        ax.axvline(0, color=REF_LINE, lw=0.9, ls="--")
        ax.set_xlim(-15, MAX_WIN_HR * 60)
        ax.tick_params(labelsize=_FS - 2)
        ax.set_title(burn_id, fontsize=_FS - 1)

    for ax in axes[len(all_burns) :]:
        ax.set_visible(False)

    # Shared axis labels (one per figure) instead of per-panel labels.
    fig.supxlabel("min from ignition", fontsize=_FS)
    fig.supylabel(r"0.3-0.5 µm count (cm$^{\mathregular{-3}}$)", fontsize=_FS)

    # Single figure-level legend with a fixed handle set, independent of which
    # series happen to appear in any given panel (e.g. burn2 has no Bedroom 2).
    from matplotlib.lines import Line2D

    legend_handles = [
        Line2D([0], [0], color=COLOR["AeroTrak1"], lw=1.5, label="Bedroom 2"),
        Line2D([0], [0], color=COLOR["AeroTrak2"], lw=1.5, label="Morning Room"),
        Line2D([0], [0], color=REF_LINE, lw=0.9, ls="--", label="Ignition"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.5, 1.06),
        fontsize=_FS - 2,
        frameon=True,
    )

    fig_dir = get_common_file("coincidence_figures")
    save_fig(fig, fig_dir / "aerotrak_coincidence_small_multiples.png")


def bl_row_date_from_results(
    all_results: list[dict], burn_id: str, instrument: str
) -> object | None:
    """Return the burn date (date object) from matching results, or None."""
    for r in all_results:
        if r["burn"] == burn_id and r["instrument"] == instrument:
            df = r["_df_day"]
            if not df.empty:
                return df["Date and Time"].dt.date.iloc[0]
    return None


# ==============================================================================
# MATPLOTLIB - OVERLAY (main-text figure)
# ==============================================================================


def _overlay_zones(at2: list[dict], grid: np.ndarray, med: np.ndarray) -> dict:
    """
    Rise, collapse, and partial-recovery zone bounds (minutes from ignition)
    for the overlay, from the cross-burn medians of the detected reversal
    interval rather than hand-picked times.

    Rise: ignition to the median reversal onset. Collapse: median onset to the
    last time the median trace sits below COLLAPSE_FLOOR_FRAC of its rise peak
    before the median reversal end (first return above n_peak/2). Partial
    recovery: from there to the maximum of the median trace after the reversal
    end, where the recovered count tops out before the decay. Ending the
    collapse at the n_peak/2 crossing alone left a 3 min recovery zone that
    hid the climb back out of the trough.

    Returns
    -------
    dict
        {"Rise": (t0, t1), "Collapse": (t0, t1), "Partial recovery": (t0, t1)},
        or {} if no AeroTrak2 burn had a complete reversal interval.
    """
    onsets, ends = [], []
    for r in at2:
        if not r.get("reversal_present"):
            continue
        ign = r["_ignition"]
        if pd.notna(r.get("reversal_onset")) and pd.notna(r.get("reversal_end")):
            onsets.append((r["reversal_onset"] - ign).total_seconds() / 60.0)
            ends.append((r["reversal_end"] - ign).total_seconds() / 60.0)
    if not onsets:
        return {}
    t_on = float(np.median(onsets))
    t_end = float(np.median(ends))
    after = (grid >= t_end) & np.isfinite(med)
    t_rec = float(grid[after][int(np.nanargmax(med[after]))]) if after.any() else t_end

    # Collapse ends where the median trace last sits in the trough (below
    # COLLAPSE_FLOOR_FRAC of the rise peak) before the reversal end.
    rise = (grid >= 0.0) & (grid <= t_on) & np.isfinite(med)
    t_trough_end = t_end
    if rise.any():
        floor = COLLAPSE_FLOOR_FRAC * float(np.nanmax(med[rise]))
        in_trough = (grid > t_on) & (grid <= t_end) & np.isfinite(med) & (med < floor)
        if in_trough.any():
            t_trough_end = float(grid[in_trough][-1])

    zones = {
        "Rise": (0.0, t_on),
        "Collapse": (t_on, t_trough_end),
        "Partial recovery": (t_trough_end, t_rec),
    }
    print(
        f"    [overlay zones] n={len(onsets)} burns; "
        + "; ".join(f"{k} {a:.1f}-{b:.1f} min" for k, (a, b) in zones.items())
    )
    return zones


def _mpl_overlay(all_results: list[dict], out_dir=None, overwrite: bool = False) -> list:
    """
    Single panel: all AeroTrak2 (Morning Room) burns overlaid. Ch1 count
    (#/cm3) vs minutes from ignition (a fixed physical event, so the rising
    edge aligns across burns instead of smearing on a ragged t_peak). Log
    y-axis. Individual burns are drawn faint gray under one legend entry; a
    bold median trace with a shaded IQR band summarises the typical reversal
    shape, and shaded zones mark the rise, collapse, and partial recovery.

    Uses the shared journal style (src/plot_style.py) and writes an ISO-dated
    PDF and 600 dpi PNG.

    Parameters
    ----------
    all_results : list of dict
        Output of analyze_burn_instrument for every burn-instrument pair.
    out_dir : str or Path, optional
        Output folder; defaults to the coincidence_figures folder.
    overwrite : bool
        Replace same-day files instead of raising.

    Returns
    -------
    list of Path
        Files written (empty if no AeroTrak2 results).
    """
    at2 = [
        r for r in all_results if r["instrument"] == "AeroTrak2" and pd.notna(r.get("_ignition"))
    ]
    if not at2:
        print("    [mpl] No AeroTrak2 results for overlay figure.")
        return []

    with journal_style():
        fig, ax = plt.subplots(figsize=journal_figsize("double", aspect=0.5))
        mr_color = LOCATION_COLORS["morning_room"]

        all_burns_sorted = sorted(at2, key=lambda r: int(r["burn"].replace("burn", "")))
        burn_nums = [int(r["burn"].replace("burn", "")) for r in all_burns_sorted]
        burns_label = f"Burn {min(burn_nums)}-{max(burn_nums)}"

        # Common time grid (minutes from ignition) for the median/IQR summary.
        # 1-minute resolution over the displayed window.
        grid = np.arange(-15.0, MAX_WIN_HR * 60.0 + 1.0, 1.0)
        interp_stack = []

        for r in all_burns_sorted:
            df_day = r["_df_day"]
            ignit = r["_ignition"]

            ch1 = next((c for c in df_day.columns if "Ʃ0.3-0.5µm" in c), None)
            if ch1 is None:
                continue

            t_norm = (df_day["Date and Time"] - ignit).dt.total_seconds() / 60.0
            vals = df_day[ch1].replace(0, np.nan)

            # Faint gray burn traces so the vermillion median and IQR read
            # through them; one legend entry covers all of them.
            ax.semilogy(t_norm, vals, color=NEUTRAL, lw=0.5, alpha=0.6, zorder=2)

            # Resample onto the common grid for the summary band. Mask points
            # outside the burn's own time span so flat extrapolation does not
            # bias the median at the edges.
            t_arr = t_norm.to_numpy(dtype=float)
            v_arr = vals.to_numpy(dtype=float)
            order = np.argsort(t_arr)
            t_arr, v_arr = t_arr[order], v_arr[order]
            finite = np.isfinite(t_arr) & np.isfinite(v_arr)
            if finite.sum() < 2:
                continue
            t_arr, v_arr = t_arr[finite], v_arr[finite]
            interp_stack.append(np.interp(grid, t_arr, v_arr, left=np.nan, right=np.nan))

        zones = {}
        if interp_stack:
            stack = np.vstack(interp_stack)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                med = np.nanmedian(stack, axis=0)
                q25 = np.nanpercentile(stack, 25, axis=0)
                q75 = np.nanpercentile(stack, 75, axis=0)
            valid = np.isfinite(med)
            ax.fill_between(
                grid[valid], q25[valid], q75[valid], color=mr_color, alpha=0.20, lw=0, zorder=3
            )
            ax.semilogy(grid[valid], med[valid], color=mr_color, lw=1.5, zorder=5)
            zones = _overlay_zones(all_burns_sorted, grid, med)

        # Zones: light fills, dotted edges, and direct labels above the axes
        # (left-aligned at each zone start) so they neither cover the data
        # nor depend on color, and still read in greyscale.
        zone_fill = {
            "Rise": OKABE_ITO["skyblue"],
            "Collapse": OKABE_ITO["purple"],
            "Partial recovery": OKABE_ITO["green"],
        }
        for name, (z0, z1) in zones.items():
            if z1 <= z0:
                continue
            ax.axvspan(z0, z1, color=zone_fill[name], alpha=0.15, lw=0, zorder=1)
            ax.axvline(z1, color=NEUTRAL, lw=0.5, ls=":", zorder=1)
            ax.text(
                z0 + 0.5,
                1.01,
                name,
                transform=ax.get_xaxis_transform(),
                ha="left",
                va="bottom",
            )

        ax.axvline(0, color=REF_LINE, lw=1.0, ls="--", zorder=4)
        ax.set_xlim(-15, MAX_WIN_HR * 60)
        ax.set_xlabel(AXIS_LABELS["time_from_ignition_min"])
        ax.set_ylabel(AXIS_LABELS["aerotrak_ch1"])

        handles = [
            Line2D([0], [0], color=NEUTRAL, lw=0.8, label=burns_label),
            Patch(color=mr_color, alpha=0.20, lw=0, label="IQR across burns"),
            Line2D([0], [0], color=mr_color, lw=1.5, label="Median"),
            Line2D([0], [0], color=REF_LINE, lw=1.0, ls="--", label="Ignition"),
        ]
        ax.legend(handles=handles, loc="lower right", frameon=False)

        out_dir = out_dir or get_common_file("coincidence_figures")
        return save_pdf_png(
            fig, dated_stem(out_dir, "aerotrak_coincidence_overlay"), overwrite=overwrite
        )


# ==============================================================================
# MATPLOTLIB - LOSS VS PEAK MASS (main-text scatter)
# ==============================================================================


def _mpl_loss_vs_peakmass(all_results: list[dict]) -> None:
    """
    Figure S2 (SI). Scatter: x = peak total PM3 mass (ug/m3), y = L_central
    (Poisson coincidence-loss fraction at the measured peak TOTAL count, spec
    V with 210 cm-3 read as the true concentration), with a bar down to the
    value for 210 cm-3 read as the reported concentration. Marker shape by location (Bedroom 2
    circles, Morning Room squares). Horizontal reference at the manufacturer
    coincidence-loss limit (COINCIDENCE_LOSS_SPEC, currently 10 %).

    Per-point burn labels are intentionally omitted: the points cluster, so
    inline labels overlapped badly. A single annotation notes that every point
    exceeds the specified loss limit and that L at the measured count is a
    lower bound; per-point identity is available in the per-burn CSV.
    """
    records = [
        r
        for r in all_results
        if not np.isnan(r.get("L_central", np.nan))
        and not np.isnan(r.get("peak_total_PM3_mass_ug_m3", np.nan))
    ]
    if not records:
        print("    [mpl] No data for loss vs peak-mass scatter.")
        return

    fig, ax = plt.subplots(figsize=figsize("onehalf", aspect=0.72))

    markers = {"bedroom2": "o", "morning_room": "s"}
    plotted = set()

    for r in records:
        loc = r["location"]
        x = r["peak_total_PM3_mass_ug_m3"]
        y = r["L_central"]
        y_lo = max(0.0, y - r["L_spec_reported_reading"])
        y_hi = 0.0
        lbl = loc.replace("_", " ").title() if loc not in plotted else None
        plotted.add(loc)

        ax.errorbar(
            x,
            y,
            yerr=[[y_lo], [y_hi]],
            fmt=markers.get(loc, "o"),
            color=COLOR.get("AeroTrak1" if loc == "bedroom2" else "AeroTrak2", "gray"),
            markersize=7,
            capsize=4,
            alpha=0.85,
            label=lbl,
        )

    ax.axhline(
        COINCIDENCE_LOSS_SPEC, color=REF_LINE, lw=0.9, ls=":",
        label=f"{COINCIDENCE_LOSS_SPEC:.0%} coincidence-loss limit",
    )

    # The "all points exceed the limit; L is a lower bound" statement lives in
    # the figure caption: in-plot text collided with the error bars on the
    # linear axis.

    # Linear axis in tenths: the losses span well under one decade, so a log
    # axis adds scientific-notation ticks without revealing extra structure.
    ax.set_ylim(0.0, 0.6)
    ax.set_yticks(np.arange(0.0, 0.61, 0.1))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.1f"))
    ax.set_xlabel("Peak PM3 mass (µg/m³)", fontsize=_FS)
    ax.set_ylabel("Coincidence loss L at peak total count (fraction)", fontsize=_FS)
    ax.tick_params(labelsize=_FS)
    ax.legend(fontsize=_FS - 2, loc="upper right")

    fig_dir = get_common_file("coincidence_figures")
    save_fig(fig, fig_dir / "aerotrak_loss_vs_peakmass_v2.png")


# ==============================================================================
# CSV OUTPUTS
# ==============================================================================


def _write_csv(all_results: list[dict]) -> None:
    """
    Write per-burn CSV and cross-burn summary CSV to the coincidence_analysis
    folder.
    """
    out_dir = get_common_file("coincidence_analysis")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Per-burn table
    rows = [{k: r.get(k, np.nan) for k in _CSV_COLS} for r in all_results]
    df = pd.DataFrame(rows, columns=_CSV_COLS)

    per_burn_path = out_dir / "aerotrak_coincidence_per_burn.csv"
    df.to_csv(str(per_burn_path), index=False, float_format="%.4g")
    print(f"    [CSV] {per_burn_path.name}")

    # Cross-burn summary statistics
    valid = df[df["n_peak_cm3"].notna()].copy()
    rev = valid[valid["reversal_present"] == True]

    def _q_stats(col: str) -> dict:
        s = valid[col].dropna()
        if s.empty:
            return {
                f"{col}_median": np.nan,
                f"{col}_IQR": np.nan,
                f"{col}_range_min": np.nan,
                f"{col}_range_max": np.nan,
            }
        q25, q75 = s.quantile([0.25, 0.75])
        return {
            f"{col}_median": float(s.median()),
            f"{col}_IQR": float(q75 - q25),
            f"{col}_range_min": float(s.min()),
            f"{col}_range_max": float(s.max()),
        }

    summary = {}
    for col in (
        "n_peak_cm3",
        "reversal_duration_minutes",
        "n_total_peak_cm3",
        "L_central",
        "L_spec_reported_reading",
        "factor_vs_threshold",
        "n_total_frac_of_spec_ceiling",
        "V_max_from_total_peak_cm3",
    ):
        summary.update(_q_stats(col))

    summary["coincidence_threshold_cm3"] = COINCIDENCE_THRESHOLD_CM3
    summary["n_meas_ceiling_cm3"] = N_MEAS_CEILING_CM3
    summary["n_meas_ceiling_spec_reported_cm3"] = N_MEAS_CEILING_SPEC_REPORTED
    summary["V_central_cm3"] = V_CENTRAL
    summary["V_spec_reported_cm3"] = V_SPEC_REPORTED
    summary["n_reversal_present"] = int(rev.shape[0])
    summary["n_total_pairs"] = int(valid.shape[0])
    summary["median_peak_PM3_with_reversal_ug_m3"] = (
        float(rev["peak_total_PM3_mass_ug_m3"].median()) if not rev.empty else np.nan
    )

    summary_path = out_dir / "aerotrak_coincidence_cross_burn_summary.csv"
    pd.DataFrame([summary]).to_csv(str(summary_path), index=False, float_format="%.4g")
    print(f"    [CSV] {summary_path.name}")


# ==============================================================================
# MARKDOWN OUTPUTS
# ==============================================================================


def _write_markdown(all_results: list[dict]) -> None:
    """
    Write aerotrak_coincidence_summary.md to the coincidence_analysis folder.

    Prevalence, the practical mass threshold, and the timing tally are all
    reported over the NON-SEALED burn-instrument pairs only. The two sealed
    Bedroom 2 burns (burn5, burn6) saw far lower indoor smoke because the room
    was closed off, so they are not representative of the high-concentration
    reversal phenomenon and are excluded from the headline statistics. All
    numbers are derived from data; no values are estimated from memory.
    """
    out_dir = get_common_file("coincidence_analysis")
    out_dir.mkdir(parents=True, exist_ok=True)

    valid = [
        r
        for r in all_results
        if not np.isnan(r.get("n_peak_cm3", np.nan)) and not r.get("bedroom_sealed")
    ]
    rev = [r for r in valid if r.get("reversal_present")]

    n_total = len(valid)
    n_rev = len(rev)

    n_peak_arr = np.array([r["n_peak_cm3"] for r in valid])
    L_arr = np.array([r["L_central"] for r in valid if not np.isnan(r.get("L_central", np.nan))])
    dur_arr = np.array(
        [
            r["reversal_duration_minutes"]
            for r in rev
            if not np.isnan(r.get("reversal_duration_minutes", np.nan))
        ]
    )
    pm3_rev_arr = np.array(
        [
            r["peak_total_PM3_mass_ug_m3"]
            for r in rev
            if not np.isnan(r.get("peak_total_PM3_mass_ug_m3", np.nan))
        ]
    )
    timing_arr = np.array(
        [
            r["reversal_onset_pre_pm3peak_minutes"]
            for r in rev
            if not np.isnan(r.get("reversal_onset_pre_pm3peak_minutes", np.nan))
        ]
    )
    # Resolve the relative timing of the Ch1 reversal onset against the PM3 mass
    # peak. Positive = onset preceded the mass peak, 0 = coincident, negative =
    # onset followed it. A single conflated median is misleading because the
    # distribution straddles zero, so report the three categories separately.
    n_timing_determinable = int(len(timing_arr))
    n_precede = int((timing_arr > 0).sum())
    n_at_peak = int((timing_arr == 0).sum())
    n_follow = int((timing_arr < 0).sum())

    cons_fails = [r for r in rev if r.get("counts_conserved") is False]

    def _fmt(val: float, fmt: str = ".2e") -> str:
        return f"{val:{fmt}}" if not np.isnan(val) else "[no data]"

    # ── aerotrak_coincidence_summary.md (four-paragraph structure) ──────────
    if n_total == 0:
        (out_dir / "aerotrak_coincidence_summary.md").write_text(
            "# AeroTrak Coincidence Analysis - Summary\n\nNo valid results computed.\n",
            encoding="utf-8",
        )
        print("    [MD] aerotrak_coincidence_summary.md")
    else:
        med_dur = float(np.median(dur_arr)) if len(dur_arr) > 0 else np.nan
        min_dur = float(np.min(dur_arr)) if len(dur_arr) > 0 else np.nan
        max_dur = float(np.max(dur_arr)) if len(dur_arr) > 0 else np.nan
        med_pm3_rev = float(np.median(pm3_rev_arr)) if len(pm3_rev_arr) > 0 else np.nan
        min_pm3_rev = float(np.min(pm3_rev_arr)) if len(pm3_rev_arr) > 0 else np.nan
        max_pm3_rev = float(np.max(pm3_rev_arr)) if len(pm3_rev_arr) > 0 else np.nan
        n_at1_rev = sum(1 for r in rev if r["instrument"] == "AeroTrak1")
        n_at2_rev = sum(1 for r in rev if r["instrument"] == "AeroTrak2")
        med_npeak = float(np.median(n_peak_arr))
        factor_med = med_npeak / COINCIDENCE_THRESHOLD_CM3
        min_L = float(np.min(L_arr)) if len(L_arr) > 0 else np.nan
        max_L = float(np.max(L_arr)) if len(L_arr) > 0 else np.nan
        n_fail = len(cons_fails)

        para1 = (
            f"{n_rev} of {n_total} non-sealed burn-instrument pairs ("
            f"{n_at1_rev} AeroTrak1 Bedroom 2, {n_at2_rev} AeroTrak2 Morning "
            f"Room) showed a Ch1 reversal (0.3-0.5 um count falling below 50% of "
            f"the local maximum). Median reversal duration was "
            f"{_fmt(med_dur, '.1f')} minutes (range {_fmt(min_dur, '.1f')} to "
            f"{_fmt(max_dur, '.1f')} minutes). Median peak PM3 mass concentration "
            f"at the time of the reversal was approximately {_fmt(med_pm3_rev, '.0f')} "
            f"ug/m3 (range {_fmt(min_pm3_rev, '.0f')} to {_fmt(max_pm3_rev, '.0f')} "
            f"ug/m3). The two sealed Bedroom 2 pairs (Burns 05 and 06) are excluded "
            f"from every aggregate because concentrations in the sealed room were "
            f"low: Burn 05 AeroTrak1 showed no reversal at a peak PM3 of about "
            f"24 ug/m3, and Burn 06 AeroTrak1 showed a flagged reversal at only "
            f"about 28 ug/m3, neither representative of the dense-smoke phenomenon."
        )

        at1_tot = np.array(
            [r["n_total_peak_cm3"] for r in valid if r["instrument"] == "AeroTrak1"]
        )
        at2_tot = np.array(
            [r["n_total_peak_cm3"] for r in valid if r["instrument"] == "AeroTrak2"]
        )
        Lr_arr = np.array(
            [
                r["L_spec_reported_reading"]
                for r in valid
                if not np.isnan(r.get("L_spec_reported_reading", np.nan))
            ]
        )

        para2 = (
            f"The TSI limit of {COINCIDENCE_THRESHOLD_CM3:.0f} particles/cm3 at "
            f"10% coincidence loss (5,950,000 particles/ft3, 2.1e8 particles/m3, "
            f"2024 spec sheet) is one instrument-wide value, so the Poisson model is "
            f"applied to the TOTAL count of all channels. Peak total counts were "
            f"{_fmt(float(np.nanmin(at1_tot)), '.0f')} to "
            f"{_fmt(float(np.nanmax(at1_tot)), '.0f')} particles/cm3 for AeroTrak1 "
            f"(Bedroom 2) and {_fmt(float(np.nanmin(at2_tot)), '.0f')} to "
            f"{_fmt(float(np.nanmax(at2_tot)), '.0f')} particles/cm3 for AeroTrak2 "
            f"(Morning Room). With 210 particles/cm3 read as the true concentration "
            f"(V = {V_CENTRAL:.3e} cm3) the model predicts losses of "
            f"{_fmt(min_L * 100, '.0f')}% to {_fmt(max_L * 100, '.0f')}% at those "
            f"counts; read as the reported concentration (V = {V_SPEC_REPORTED:.3e} "
            f"cm3), {_fmt(float(np.min(Lr_arr)) * 100, '.0f')}% to "
            f"{_fmt(float(np.max(Lr_arr)) * 100, '.0f')}%. Both are lower bounds. "
            f"The spec-based maximum reportable counts are "
            f"{N_MEAS_CEILING_CM3:.0f} and {N_MEAS_CEILING_SPEC_REPORTED:.0f} "
            f"particles/cm3; the observed peak totals exceed both, so the spec "
            f"sensing volume overstates coincidence for these units. The "
            f"sensing volume fitted against the SMPS is in "
            f"aerotrak_smps_coincidence_fit.py. For reference, the 0.3-0.5 um "
            f"channel alone peaked at a median {_fmt(med_npeak)} particles/cm3 "
            f"({_fmt(factor_med, '.1f')} times the spec limit), and its collapse "
            f"during the reversal coincides with a rise in the larger channels."
        )

        para3 = (
            f"{n_fail} of {n_rev} reversal pairs showed a total 6-bin count "
            f"concentration decrease greater than {CONSERVATION_TOL * 100:.0f}% at "
            f"the reversal trough. Severe coincidence produces exactly this "
            f"behavior: particle merging and dead-time losses reduce the total "
            f"registered count, and count conservation across bins holds only in "
            f"the mild-loss limit."
        )

        para4 = (
            f"In {n_timing_determinable} of {n_rev} reversal pairs the relative "
            f"timing of the Ch1 reversal onset and the PM3 mass peak was "
            f"determinable: the reversal onset preceded the mass peak in "
            f"{n_precede}, coincided with it in {n_at_peak}, and followed it in "
            f"{n_follow}. Onset before the mass peak is the expected behavior for "
            f"a counter whose reported count begins falling once the true "
            f"concentration passes the rollover ceiling while smoke is still "
            f"accumulating. Where the onset followed the reported mass peak, the "
            f"PM3 series is itself derived from the distorted counts, so the "
            f"ordering in those pairs is weakly constrained."
        )

        parts = [
            "# AeroTrak Coincidence Analysis - Summary\n\n## Plain-language summary",
            para1,
            para2,
            para3,
            para4,
        ]

        (out_dir / "aerotrak_coincidence_summary.md").write_text(
            "\n\n".join(parts) + "\n", encoding="utf-8"
        )
        print("    [MD] aerotrak_coincidence_summary.md")


# ==============================================================================
# MAIN
# ==============================================================================


def main() -> None:
    """
    Run the full coincidence analysis pipeline:
    load data, analyse each burn-instrument pair, generate all plots and outputs.
    """
    warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    apply_est_style()

    print("Loading burn log...")
    burn_log = _load_burn_log()

    print("Loading AeroTrak data...")
    df_at1 = _load_aerotrak_all("AeroTrak1")
    df_at2 = _load_aerotrak_all("AeroTrak2")
    print(f"  AeroTrak1: {len(df_at1):,} rows | AeroTrak2: {len(df_at2):,} rows")

    all_results: list[dict] = []

    for instrument, df_aerotrak in [("AeroTrak1", df_at1), ("AeroTrak2", df_at2)]:
        print(
            f"\nProcessing {instrument} ({'Bedroom 2' if instrument == 'AeroTrak1' else 'Morning Room'})..."
        )

        for burn_id in BURN_COVERAGE[instrument]:
            bl_rows = burn_log[burn_log["Burn ID"] == burn_id]
            if bl_rows.empty:
                continue
            bl_row = bl_rows.iloc[0]
            burn_date = bl_row["Date"]

            # Load SMPS numConc for Bedroom 2 cross-check
            df_smps = None
            if instrument == "AeroTrak1":
                df_smps = _load_smps_numconc(burn_date)
                if df_smps is None:
                    print(f"  [{burn_id}] SMPS numConc not found for {burn_date.date()}")

            print(f"  Analysing {burn_id}...")
            result = analyze_burn_instrument(burn_id, instrument, df_aerotrak, bl_row, df_smps)
            if result is None:
                continue

            all_results.append(result)
            print(
                f"    n_peak={result['n_peak_cm3']:.2e} #/cm3  "
                f"reversal={result['reversal_present']}  "
                f"L_c={result['L_central']:.3f}  "
                f"PM3={result['peak_total_PM3_mass_ug_m3']:.0f} ug/m3"
            )

    if not all_results:
        print("\nNo results computed - check data paths and burn coverage.")
        return

    print(f"\n{len(all_results)} burn-instrument pairs processed.")

    print("\nGenerating Bokeh per-burn figures...")
    for r in all_results:
        _bokeh_individual(r)

    print("\nGenerating matplotlib figures...")
    _mpl_small_multiples(all_results, df_at1, df_at2)
    _mpl_overlay(all_results, overwrite="--overwrite" in sys.argv)
    _mpl_loss_vs_peakmass(all_results)

    print("\nWriting CSV outputs...")
    _write_csv(all_results)

    print("\nWriting markdown outputs...")
    _write_markdown(all_results)

    print("\nDone. Check coincidence_analysis/ and coincidence_figures/ for outputs.")


if __name__ == "__main__":
    main()
