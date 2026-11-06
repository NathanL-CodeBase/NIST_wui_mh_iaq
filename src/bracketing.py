"""
Bracketing analysis for true PM mass concentration (Section 3.2.4).

For every burn with a co-located DustTrak (photometer) and AeroTrak (OPC) at
the same location, this script brackets the true peak PM mass concentration:

    Upper bound  = DustTrak total mass corrected by literature biomass-smoke
                   factors (1.6 to 4).
    Lower bound  = AeroTrak PM3 mass (computed at unit density, 1.0 g/cm3)
                   multiplied by the Reid et al. (2005) biomass-smoke
                   effective-density factor (1.2 to 1.5). The unit-density
                   value (factor 1.0) is also reported. No coincidence
                   correction is applied: above the Poisson rollover ceiling
                   the measured count does not uniquely determine the true
                   count (each reported value maps to one concentration below
                   and one above the ceiling), so any multiplicative
                   correction would be arbitrary.

A qualitative suppression caveat is attached to the lower bound when the
AeroTrak Ch1 channel was in reversal during the peak interval (the true lower
bound is then higher than reported by an unknown factor).

Cross-checks (not bounds):
    MODULAIR-PM portal PM2.5, flagged when the PMS5003 nephelometer reached
    its 16-bit ceiling (saturation table from modulair_5sec_peak_window.py).
    PurpleAir PA-II PM2.5. The portal export is cf_atm (sensor registered as
    outdoor); it is converted to cf_1 and corrected two ways in
    src/purpleair_corrections.py: Delp and Singer (2020) adjustment factors
    (site medians 0.419 to 0.635, regional 0.485) and the Barkjohn et al.
    (2022) extended correction.

Spreads:
    spread_uncorrected  = raw DustTrak / raw AeroTrak PM3 (the bracket pair).
    spread_raw_all      = max / min of all raw readings at the location.
    spread_corrected    = mass_upper_high / mass_lower_low.

All instrument readings are the top-10th-percentile of the peak interval, not
the single-scan maximum. The peak interval runs from the later of garage-door
closure and ignition to portable-air-cleaner (PAC / CR Box) activation.

Inputs (resolved through data_config.json):
    dusttrak                          : all_data.xlsx (TOTAL mass)
    aerotrak_bedroom/aerotrak_kitchen : all_data.xlsx (via aerotrak_coincidence)
    quantaq portal products           : via modulair_5sec_io.load_portal_burn
    purpleair                         : garage-kitchen.xlsx, (P2)kitchen sheet;
                                        */*PA2_humidity.csv (RH for Barkjohn)
    coincidence_analysis CSV          : reversal_present flag
    quantaq_analysis CSVs             : portal QA/QC removal window and
                                        *_modulair_5sec_saturation_qaqc_table.csv
    burn_log                          : burn_log.xlsx, Sheet2

Outputs:
    bracketing_analysis/bracketing_per_burn.csv
    bracketing_analysis/bracketing_cross_burn_summary.csv
    bracketing_analysis/bracketing_burn09_sensitivity.csv   (long form)
    bracketing_analysis/bracketing_burn09_sensitivity_grid.csv (Table S5)
    bracketing_analysis/bracketing_summary.md
    bracketing_figures/YYYY-MM-DD_bracketing_burn09_morning_room.pdf/.png
    bracketing_figures/YYYY-MM-DD_bracketing_cross_burn.pdf/.png

Author: Nathan Lima
Created: 2026-06-26
Update log:
    2026-10-16: Burn 09 worked-example figure moved to the shared journal
        style at 6.00 x 4.25 in (20 % wider, same height) with the Burn 09
        comparison instrument colors and ISO-dated PDF/PNG output.
    2026-11-06: v6 revision. Fixed the stale coincidence-loss statement
        (L < 0.1 % came from the pre-rollover analysis). spread_uncorrected
        is now DustTrak / AeroTrak only; the old value mixed in PurpleAir
        and MODULAIR readings. PurpleAir: cf_atm to cf_1 conversion, Delp
        and Singer (2020) AF range and Barkjohn et al. (2022) extended
        correction replace the unsourced 1.6 to 2.1 divisor. MODULAIR
        saturation flag added. Sensitivity now writes the full Table S5
        grid (density 1.0 to 1.5 by DustTrak CF 1.6 to 4); the unsourced
        density 2.0 scenario was dropped. Cross-burn figure moved to the
        journal style with dated 600 dpi PNG and PDF. Removed the one-off
        OLD vs NEW console block. Corrected the Burn 05-06 exclusion reason
        (sealed Bedroom 2, not a missing DustTrak).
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
from src.aerotrak_coincidence import _load_aerotrak_all  # noqa: E402
from src.data_paths import get_common_file, get_instrument_path  # noqa: E402
from src.fig_style import LOC_COLORS, apply_est_style  # noqa: E402
from src.modulair_5sec_io import BURN_DATES, load_event_times, load_portal_burn  # noqa: E402
from src.purpleair_corrections import (  # noqa: E402
    DS_AF_REGIONAL,
    DS_AF_SITE_MAX,
    DS_AF_SITE_MIN,
    correct_series,
    load_purpleair_rh,
)
from src.plot_style import figsize as journal_figsize  # noqa: E402
from src.project_style import (  # noqa: E402
    AXIS_LABELS,
    INSTRUMENT_COLORS,
    dated_stem,
    journal_style,
    save_pdf_png,
)

# ==============================================================================
# CONSTANTS
# ==============================================================================

# Qualifying burn-location pairs: a co-located DustTrak AND AeroTrak.
#   Bedroom 2  : DustTrak deployed burns 01-06 (Table 3); AeroTrak1 from burn 03.
#   Morning Room: DustTrak moved here 2024-05-19, burns 07-10; AeroTrak2 present.
# Burn 02 is dropped: the DustTrak record begins 2024-05-05, so there is no
# co-located DustTrak on the burn-02 day (2024-05-02). Burns 05-06 are dropped
# because the DustTrak and AeroTrak1 were inside the sealed Bedroom 2
# (mitigation test; peak PM3 24 to 28 ug/m3), far below the high-concentration
# regime the bracket addresses, and the Morning Room had no DustTrak.
QUALIFYING_PAIRS = [
    ("burn3", "bedroom2"),
    ("burn4", "bedroom2"),
    ("burn7", "morning_room"),
    ("burn8", "morning_room"),
    ("burn9", "morning_room"),
    ("burn10", "morning_room"),
]

# Location -> AeroTrak instrument label used by aerotrak_coincidence loader.
LOC_AEROTRAK = {"bedroom2": "AeroTrak1", "morning_room": "AeroTrak2"}

# Location -> MODULAIR-PM unit label used by modulair_5sec_io loaders.
LOC_MODULAIR = {"bedroom2": "MODULAIR-PM1", "morning_room": "MODULAIR-PM2"}

# Burns flagged sealed-bedroom in the wider study (none qualify for the bracket,
# but the flag is carried for any future row).
BEDROOM_SEALED_BURNS = {"burn5", "burn6"}

# DustTrak 7-minute clock shift (matches project scripts and data_config notes).
DUSTTRAK_TIME_SHIFT_MIN = 7.0

# DustTrak correction factors (raw / reference).
#   4.0: Delp and Singer (2020), DustTrak AF 0.25 against a TEOM-FDMS in Camp
#        Fire smoke inside a ventilated LBNL laboratory.
#   1.6: McNamara et al. (2011), wood-smoke correction factor of about 1.65.
DUSTTRAK_CF_LOW = 4.0    # gives mass_upper_low
DUSTTRAK_CF_HIGH = 1.6   # gives mass_upper_high
# AeroTrak mass is computed at unit density; Reid et al. (2005) biomass-smoke
# effective density 1.2 to 1.5 g/cm3 scales it.
DENSITY_UNIT = 1.0
DENSITY_LOW = 1.2
DENSITY_HIGH = 1.5

# Table S5 grid.
SENS_DENSITIES = [1.0, 1.2, 1.3, 1.4, 1.5]
SENS_DUSTTRAK_CFS = [1.6, 2.0, 2.5, 3.0, 4.0]

# Top-percentile used for the sustained peak reading.
PEAK_PCTL = 0.90  # mean of readings at/above the 90th percentile (top 10%)

# Worked-example pair for the sensitivity analysis and the bar figure.
EXAMPLE_BURN = "burn9"
EXAMPLE_LOC = "morning_room"

# Input CSVs from earlier prompts.
COINCIDENCE_CSV = "aerotrak_coincidence_per_burn.csv"
MODULAIR_CSV = "modulair_5sec_peak_per_burn.csv"
MODULAIR_SAT_GLOB = "*_modulair_5sec_saturation_qaqc_table.csv"

# CSV column order for the per-burn output.
_PER_BURN_COLS = [
    "burn", "location", "bedroom_sealed",
    "dusttrak_ug", "aerotrak_pm3_ug", "aerotrak_suppressed",
    "modulair_pm25_ug", "modulair_saturated", "modulair_qaqc_bounded",
    "purpleair_atm_ug", "purpleair_cf1_ug",
    "purpleair_ds_low_ug", "purpleair_ds_regional_ug", "purpleair_ds_high_ug",
    "purpleair_bk_ext_ug",
    "mass_upper_low", "mass_upper_high", "mass_lower_unit",
    "mass_lower_low", "mass_lower_high",
    "spread_uncorrected", "spread_raw_all", "spread_corrected",
    "bracket_consistent", "bracket_inverted", "notes",
]


# ==============================================================================
# PEAK-INTERVAL HELPERS
# ==============================================================================


def _peak_interval(events: pd.DataFrame, burn_id: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    """
    Peak interval for one burn: from the later of garage-door closure and
    ignition, to PAC (CR Box) activation.

    Parameters
    ----------
    events : pd.DataFrame
        Output of modulair_5sec_io.load_event_times (indexed by 'Burn ID').
    burn_id : str
        e.g. 'burn9'.

    Returns
    -------
    tuple of pd.Timestamp
        (interval_start, interval_end); either may be NaT if the burn-log
        entry is missing the corresponding event.
    """
    if burn_id not in events.index:
        return pd.NaT, pd.NaT
    row = events.loc[burn_id]
    ignition = row["ignition"]
    garage = row["garage_closed"]
    pac = row["pac_on"]

    starts = [t for t in (garage, ignition) if pd.notna(t)]
    start = max(starts) if starts else pd.NaT
    return start, pac


def _top_pctl_mean(values: pd.Series) -> float:
    """
    Mean of the readings at or above the 90th percentile (the sustained peak).

    Returns NaN if the input is empty after dropping NaN.
    """
    v = pd.to_numeric(values, errors="coerce").dropna()
    if v.empty:
        return np.nan
    thr = v.quantile(PEAK_PCTL)
    top = v[v >= thr]
    return float(top.mean()) if not top.empty else float(v.max())


# ==============================================================================
# INSTRUMENT READINGS OVER THE PEAK INTERVAL
# ==============================================================================


def _dusttrak_peak(df_dt: pd.DataFrame, t0: pd.Timestamp, t1: pd.Timestamp) -> float:
    """
    DustTrak TOTAL mass top-10th-percentile (ug/m3) over the peak interval.

    df_dt carries 'datetime' (already time-shifted) and 'TOTAL [mg/m3]'.
    """
    if pd.isna(t0) or pd.isna(t1):
        return np.nan
    mask = (df_dt["datetime"] >= t0) & (df_dt["datetime"] <= t1)
    sub = df_dt.loc[mask, "TOTAL [mg/m3]"]
    return _top_pctl_mean(sub * 1000.0)  # mg/m3 -> ug/m3


def _aerotrak_pm3_peak(
    df_at: pd.DataFrame, burn_date: pd.Timestamp, t0: pd.Timestamp, t1: pd.Timestamp
) -> float:
    """
    AeroTrak PM3 mass top-10th-percentile (ug/m3) over the peak interval.

    df_at is the full multi-day AeroTrak frame from _load_aerotrak_all, which
    already computes the cumulative 'PM3 (µg/m³)' column from per-bin
    differential counts (Mie sphere, geometric-mean diameter, unit density).
    """
    if pd.isna(t0) or pd.isna(t1):
        return np.nan
    mask = (df_at["Date and Time"] >= t0) & (df_at["Date and Time"] <= t1)
    sub = df_at.loc[mask, "PM3 (µg/m³)"]
    return _top_pctl_mean(sub)


def _modulair_pm25_peak(unit: str, burn_id: str, t0: pd.Timestamp, t1: pd.Timestamp) -> float:
    """
    MODULAIR-PM portal PM2.5 top-10th-percentile (ug/m3) over the peak interval.

    Returns NaN if the unit was not deployed for this burn (MODULAIR-PM units
    cover burns 04 and 07-10 only) or the portal product has no in-window data.
    """
    if pd.isna(t0) or pd.isna(t1) or burn_id not in BURN_DATES:
        return np.nan
    portal = load_portal_burn(unit, burn_id)
    if portal is None or "pm25" not in portal.columns:
        return np.nan
    mask = (portal["timestamp"] >= t0) & (portal["timestamp"] <= t1)
    return _top_pctl_mean(portal.loc[mask, "pm25"])


_PA_KEYS = {
    "purpleair_atm_ug": "Average",
    "purpleair_cf1_ug": "cf1",
    "purpleair_ds_low_ug": "ds_low",
    "purpleair_ds_regional_ug": "ds_regional",
    "purpleair_ds_high_ug": "ds_high",
    "purpleair_bk_ext_ug": "bk_ext",
}


def _purpleair_peak(df_pa: pd.DataFrame | None, t0: pd.Timestamp, t1: pd.Timestamp) -> dict:
    """
    PurpleAir top-10th-percentile readings (ug/m3) over the peak interval.

    Each column is corrected point by point first and the top-10th-percentile
    mean is taken afterwards, so the nonlinear Barkjohn correction is applied
    to individual 2-min readings rather than to the mean. Morning Room only.

    Returns
    -------
    dict
        Keys of _PA_KEYS; NaN when no data fall in the interval.
    """
    if df_pa is None or pd.isna(t0) or pd.isna(t1):
        return {k: np.nan for k in _PA_KEYS}
    mask = (df_pa["DateTime"] >= t0) & (df_pa["DateTime"] <= t1)
    sub = df_pa.loc[mask]
    return {k: _top_pctl_mean(sub[c]) for k, c in _PA_KEYS.items()}


# ==============================================================================
# AUXILIARY CSV LOADERS (Prompt 1 reversal flag, Prompt 2 QA/QC window)
# ==============================================================================


def _load_reversal_flags() -> pd.DataFrame:
    """
    Load the AeroTrak coincidence per-burn CSV and return the reversal flag
    keyed by (burn, location).

    Returns
    -------
    pd.DataFrame
        Columns 'burn', 'location', 'reversal_present' (bool).
    """
    path = get_common_file("coincidence_analysis") / COINCIDENCE_CSV
    df = pd.read_csv(path)
    df = df[["burn", "location", "reversal_present"]].copy()
    df["reversal_present"] = df["reversal_present"].astype(bool)
    return df


def _load_qaqc_windows() -> pd.DataFrame:
    """
    Load the MODULAIR-PM peak-window CSV and return the portal QA/QC removal
    interval keyed by (burn, unit).

    Returns
    -------
    pd.DataFrame
        Columns 'burn', 'unit', 'portal_qaqc_removal_start',
        'portal_qaqc_removal_end' (pd.Timestamp / NaT).
    """
    path = get_common_file("quantaq_analysis") / MODULAIR_CSV
    df = pd.read_csv(path)
    keep = ["burn", "unit", "portal_qaqc_removal_start", "portal_qaqc_removal_end"]
    df = df[[c for c in keep if c in df.columns]].copy()
    for c in ("portal_qaqc_removal_start", "portal_qaqc_removal_end"):
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce")
    return df


def _load_saturation_flags() -> pd.DataFrame:
    """
    Load the newest MODULAIR-PM nephelometer saturation table.

    Returns
    -------
    pd.DataFrame
        Columns 'burn' (e.g. 'burn9'), 'unit', 'saturated' (bool). Empty if
        no table is found.
    """
    files = sorted(get_common_file("quantaq_analysis").glob(MODULAIR_SAT_GLOB))
    if not files:
        print("  [warn] no MODULAIR saturation table found; flag set False")
        return pd.DataFrame(columns=["burn", "unit", "saturated"])
    df = pd.read_csv(files[-1], dtype={"Burn": str})
    return pd.DataFrame({
        "burn": "burn" + df["Burn"].astype(int).astype(str),
        "unit": df["Unit"],
        "saturated": df["Nephelometer saturated"].astype(str).str.lower().eq("yes"),
    })


def _qaqc_bounded(
    qaqc: pd.DataFrame, burn_id: str, unit: str, t0: pd.Timestamp, t1: pd.Timestamp
) -> bool:
    """
    True if the peak interval [t0, t1] overlaps the portal QA/QC removal window
    for this burn-unit pair, meaning the portal-delivered PM2.5 reading at peak
    is partially filtered (a data gap) and should be treated as bounded.
    """
    if pd.isna(t0) or pd.isna(t1):
        return False
    row = qaqc[(qaqc["burn"] == burn_id) & (qaqc["unit"] == unit)]
    if row.empty:
        return False
    q0 = row["portal_qaqc_removal_start"].iloc[0]
    q1 = row["portal_qaqc_removal_end"].iloc[0]
    if pd.isna(q0) or pd.isna(q1):
        return False
    # Intervals overlap when each starts before the other ends.
    return bool((q0 <= t1) and (t0 <= q1))


# ==============================================================================
# BRACKET COMPUTATION
# ==============================================================================


def _compute_bracket(
    dusttrak_ug: float,
    aerotrak_pm3_ug: float,
    purpleair_atm_ug: float,
    modulair_pm25_ug: float,
) -> dict:
    """
    Compute the corrected bracket bounds and spread metrics from the
    peak-interval instrument readings.

    Returns
    -------
    dict
        mass_upper_low/high, mass_lower_unit/low/high, spread_uncorrected,
        spread_raw_all, spread_corrected, bracket_consistent, bracket_inverted.
    """
    # Upper bound: DustTrak corrected by biomass-smoke factors (1.6 to 4).
    mass_upper_low = dusttrak_ug / DUSTTRAK_CF_LOW
    mass_upper_high = dusttrak_ug / DUSTTRAK_CF_HIGH

    # Lower bound: AeroTrak unit-density PM3 scaled by effective density.
    # No coincidence term (see module docstring).
    mass_lower_unit = aerotrak_pm3_ug * DENSITY_UNIT
    mass_lower_low = aerotrak_pm3_ug * DENSITY_LOW
    mass_lower_high = aerotrak_pm3_ug * DENSITY_HIGH

    # Uncorrected spread of the bracket pair itself, so it compares directly
    # with spread_corrected.
    spread_uncorrected = (
        dusttrak_ug / aerotrak_pm3_ug if aerotrak_pm3_ug and aerotrak_pm3_ug > 0 else np.nan
    )
    raw_vals = [v for v in (dusttrak_ug, aerotrak_pm3_ug, purpleair_atm_ug, modulair_pm25_ug)
                if not np.isnan(v) and v > 0]
    spread_raw_all = (max(raw_vals) / min(raw_vals)) if len(raw_vals) >= 2 else np.nan

    # Corrected spread: widest upper over lowest lower.
    spread_corrected = (
        mass_upper_high / mass_lower_low
        if (not np.isnan(mass_upper_high) and not np.isnan(mass_lower_low) and mass_lower_low > 0)
        else np.nan
    )

    bracket_consistent = bool(mass_lower_high < mass_upper_low)
    bracket_inverted = bool(mass_lower_high > mass_upper_high)

    return dict(
        mass_upper_low=mass_upper_low,
        mass_upper_high=mass_upper_high,
        mass_lower_unit=mass_lower_unit,
        mass_lower_low=mass_lower_low,
        mass_lower_high=mass_lower_high,
        spread_uncorrected=spread_uncorrected,
        spread_raw_all=spread_raw_all,
        spread_corrected=spread_corrected,
        bracket_consistent=bracket_consistent,
        bracket_inverted=bracket_inverted,
    )


# ==============================================================================
# DATA LOADING
# ==============================================================================


def _load_dusttrak() -> pd.DataFrame:
    """
    Load the combined DustTrak all_data.xlsx, apply the 7-minute clock shift,
    and return a frame with 'datetime' and the mass columns.
    """
    path = get_instrument_path("dusttrak") / "all_data.xlsx"
    df = pd.read_excel(path)
    df.columns = df.columns.str.strip()
    df["datetime"] = pd.to_datetime(df["datetime"]) + pd.Timedelta(
        minutes=DUSTTRAK_TIME_SHIFT_MIN
    )
    tot = pd.to_numeric(df["TOTAL [mg/m3]"], errors="coerce") * 1000.0
    print(f"  [check] DustTrak TOTAL converted mg/m3 -> ug/m3: "
          f"min {tot.min():.1f}, max {tot.max():.1f} ug/m3")
    return df


def _load_purpleair() -> pd.DataFrame | None:
    """
    Load the PurpleAir Morning Room (kitchen) sheet and add cf_1 and the
    corrected PM2.5 columns (src.purpleair_corrections.correct_series).

    'Average' in the sheet is an Excel formula averaging the A and B
    Plantower channels; it is recomputed here from those columns because
    openpyxl-written or never-recalculated files can carry empty formula
    caches. The values are cf_atm (sensor registered as outdoor). No time
    shift is applied (matches the existing PurpleAir comparison script).

    Returns None if the file or sheet is unavailable.
    """
    pa_dir = get_instrument_path("purpleair")
    path = pa_dir / "garage-kitchen.xlsx"
    if not path.exists():
        return None
    df = pd.read_excel(path, sheet_name="(P2)kitchen")
    df.columns = df.columns.str.strip()
    df["DateTime"] = pd.to_datetime(df["DateTime"])
    ab = [c for c in df.columns if c.endswith(" A") or c.endswith(" B")]
    if len(ab) == 2:
        df["Average"] = df[ab].apply(pd.to_numeric, errors="coerce").mean(axis=1)
    rh = load_purpleair_rh(pa_dir, "PA2")
    print(f"  [check] PurpleAir RH rows: {len(rh)}"
          + (f" (min {rh['RH'].min():.0f} %, max {rh['RH'].max():.0f} %)" if len(rh) else ""))
    out = correct_series(df, rh)
    print(f"  [check] PurpleAir cf_atm -> cf_1: cf_atm max {out['Average'].max():.0f} ug/m3, "
          f"cf_1 max {out['cf1'].max():.0f} ug/m3; Barkjohn extended max "
          f"{out['bk_ext'].max():.0f} ug/m3")
    return out


# ==============================================================================
# PER-PAIR DRIVER
# ==============================================================================


def analyze_pair(
    burn_id: str,
    location: str,
    events: pd.DataFrame,
    df_dt: pd.DataFrame,
    df_at_by_loc: dict[str, pd.DataFrame],
    df_pa: pd.DataFrame | None,
    reversal: pd.DataFrame,
    qaqc: pd.DataFrame,
    sat: pd.DataFrame,
) -> dict:
    """
    Compute the full bracket row for one qualifying burn-location pair.

    Returns the per-burn CSV dict plus private '_t0'/'_t1' keys for any
    downstream use.
    """
    t0, t1 = _peak_interval(events, burn_id)
    burn_date = events.loc[burn_id, "Date"] if burn_id in events.index else pd.NaT

    # Peak-interval instrument readings (top 10th percentile).
    dusttrak_ug = _dusttrak_peak(df_dt, t0, t1)
    aerotrak_pm3_ug = _aerotrak_pm3_peak(df_at_by_loc[location], burn_date, t0, t1)
    unit = LOC_MODULAIR[location]
    modulair_pm25_ug = _modulair_pm25_peak(unit, burn_id, t0, t1)
    pa = _purpleair_peak(df_pa if location == "morning_room" else None, t0, t1)

    # Reversal suppression flag (Prompt 1) and QA/QC bounding (Prompt 2).
    rev_row = reversal[(reversal["burn"] == burn_id) & (reversal["location"] == location)]
    aerotrak_suppressed = bool(rev_row["reversal_present"].iloc[0]) if not rev_row.empty else False
    modulair_qaqc_bounded = _qaqc_bounded(qaqc, burn_id, unit, t0, t1)
    sat_row = sat[(sat["burn"] == burn_id) & (sat["unit"] == unit)]
    modulair_saturated = bool(sat_row["saturated"].iloc[0]) if not sat_row.empty else False

    bracket = _compute_bracket(
        dusttrak_ug,
        aerotrak_pm3_ug,
        pa["purpleair_atm_ug"],
        modulair_pm25_ug,
    )

    # Notes.
    notes_parts = []
    if aerotrak_suppressed:
        notes_parts.append(
            "AeroTrak Ch1 reversal present during peak; mass_lower_* is a "
            "further underestimate of unknown magnitude."
        )
    if modulair_saturated:
        notes_parts.append(
            "MODULAIR nephelometer reached its 16-bit ceiling; portal PM2.5 is "
            "a lower limit."
        )
    if modulair_qaqc_bounded:
        notes_parts.append(
            "MODULAIR portal PM2.5 peak reading overlaps the QA/QC removal "
            "window; treat as partially filtered."
        )
    if bracket["bracket_inverted"]:
        notes_parts.append(
            "bracket inverted: corrected lower bound exceeds corrected upper "
            "bound (see summary for likely-responsible factor)."
        )

    return {
        "burn": burn_id,
        "location": location,
        "bedroom_sealed": burn_id in BEDROOM_SEALED_BURNS,
        "dusttrak_ug": dusttrak_ug,
        "aerotrak_pm3_ug": aerotrak_pm3_ug,
        "aerotrak_suppressed": aerotrak_suppressed,
        "modulair_pm25_ug": modulair_pm25_ug,
        "modulair_saturated": modulair_saturated,
        "modulair_qaqc_bounded": modulair_qaqc_bounded,
        **pa,
        **bracket,
        "notes": " ".join(notes_parts),
        "_t0": t0,
        "_t1": t1,
    }


# ==============================================================================
# SENSITIVITY ANALYSIS (Burn 09 Morning Room worked example)
# ==============================================================================


def _sensitivity(example: dict) -> pd.DataFrame:
    """
    Full density by DustTrak correction-factor grid for the worked example
    (Table S5). Each row holds one (density, CF) pair with the resulting
    lower bound, upper bound, and corrected spread (upper / lower).
    """
    at = example["aerotrak_pm3_ug"]
    dt = example["dusttrak_ug"]
    rows = []
    for dens in SENS_DENSITIES:
        for cf in SENS_DUSTTRAK_CFS:
            lower = at * dens
            upper = dt / cf
            rows.append({
                "density_g_cm3": dens,
                "dusttrak_cf": cf,
                "mass_lower": lower,
                "mass_upper": upper,
                "spread_corrected": upper / lower if lower > 0 else np.nan,
                "inverted": bool(lower > upper),
            })
    return pd.DataFrame(rows)


# ==============================================================================
# CSV WRITERS
# ==============================================================================


def _write_per_burn(results: list[dict], out_dir: Path) -> pd.DataFrame:
    """Write bracketing_per_burn.csv and return the DataFrame."""
    rows = [{k: r.get(k, np.nan) for k in _PER_BURN_COLS} for r in results]
    df = pd.DataFrame(rows, columns=_PER_BURN_COLS)
    path = out_dir / "bracketing_per_burn.csv"
    df.to_csv(path, index=False, float_format="%.4g")
    print(f"    [CSV] {path.name}")
    return df


def _write_cross_burn(df: pd.DataFrame, out_dir: Path) -> dict:
    """
    Write bracketing_cross_burn_summary.csv: median and range of the lower
    bracket, upper bracket, and corrected/uncorrected spreads across all
    qualifying pairs. Returns the summary dict for the markdown writers.
    """

    def _stat(col: str) -> dict:
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        if s.empty:
            return {f"{col}_median": np.nan, f"{col}_min": np.nan, f"{col}_max": np.nan}
        return {
            f"{col}_median": float(s.median()),
            f"{col}_min": float(s.min()),
            f"{col}_max": float(s.max()),
        }

    summary = {"n_pairs": int(len(df))}
    for col in (
        "mass_lower_unit",
        "mass_lower_low",
        "mass_lower_high",
        "mass_upper_low",
        "mass_upper_high",
        "spread_corrected",
        "spread_uncorrected",
        "spread_raw_all",
    ):
        summary.update(_stat(col))
    summary["n_bracket_consistent"] = int(df["bracket_consistent"].sum())
    summary["n_bracket_inverted"] = int(df["bracket_inverted"].sum())

    path = out_dir / "bracketing_cross_burn_summary.csv"
    pd.DataFrame([summary]).to_csv(path, index=False, float_format="%.4g")
    print(f"    [CSV] {path.name}")
    return summary


def _write_sensitivity(sens: pd.DataFrame, out_dir: Path) -> None:
    """
    Write the long-form grid and a Table S5 layout: rows = density with its
    lower bound, columns = DustTrak CF, cells = corrected spread. The upper
    bound for each CF is written as the first data row.
    """
    path = out_dir / "bracketing_burn09_sensitivity.csv"
    sens.to_csv(path, index=False, float_format="%.4g")
    print(f"    [CSV] {path.name}")

    grid = sens.pivot(index="density_g_cm3", columns="dusttrak_cf", values="spread_corrected")
    lower = sens.groupby("density_g_cm3")["mass_lower"].first()
    upper = sens.groupby("dusttrak_cf")["mass_upper"].first()
    table = grid.round(1)
    table.insert(0, "lower_bound_ug_m3", lower.round(-1))
    head = pd.DataFrame([["upper_bound_ug_m3", np.nan] + list(upper.round(-1))],
                        columns=["density_g_cm3"] + list(table.columns))
    table = table.reset_index()
    table = pd.concat([head, table], ignore_index=True)
    path = out_dir / "bracketing_burn09_sensitivity_grid.csv"
    table.to_csv(path, index=False)
    print(f"    [CSV] {path.name}")


# ==============================================================================
# FIGURES
# ==============================================================================


def _fig_burn09_bars(example: dict, fig_dir: Path, overwrite: bool = False) -> list:
    """
    Worked-example figure (main text Figure 6): one row per instrument with
    the raw reading (circle) and the corrected range (shaded band).

    DustTrak and AeroTrak rows are the bracket. PurpleAir and MODULAIR-PM2
    rows are cross-checks. The PurpleAir band is the Delp and Singer (2020)
    site-median AF range applied to cf_1, and the diamond is the Barkjohn et
    al. (2022) extended correction; marker shape carries the distinction so
    the figure reads in greyscale. The MODULAIR-PM2 row has no band because
    its reading is held at nephelometer saturation.

    Uses the shared journal style at 6.00 x 4.25 in and writes an ISO-dated
    PDF and 600 dpi PNG.

    Returns
    -------
    list of Path
        Files written.
    """
    aerotrak_name = "AeroTrak2" if example.get("location") == "morning_room" else "AeroTrak1"
    dt = example["dusttrak_ug"]
    at = example["aerotrak_pm3_ug"]
    pa = example["purpleair_atm_ug"]
    mod = example["modulair_pm25_ug"]

    # (label, raw, band_low, band_high, color, note, extra_point)
    bars = [(
        "DustTrak\n(upper bound)", dt, example["mass_upper_low"], example["mass_upper_high"],
        INSTRUMENT_COLORS["DustTrak"],
        "raw / 1.6 to 4 (McNamara 2011; Delp & Singer 2020)", np.nan,
    )]
    at_note = "raw x 1.2 to 1.5 (Reid 2005); raw is unit density"
    if example["aerotrak_suppressed"]:
        at_note += "\nCh1 reversal: true value likely higher"
    bars.append((
        f"{aerotrak_name} PM3\n(lower bound)", at, example["mass_lower_low"],
        example["mass_lower_high"], INSTRUMENT_COLORS["AeroTrak2"], at_note, np.nan,
    ))
    if not np.isnan(pa):
        bars.append((
            "PurpleAir\n(cross-check)", pa, example["purpleair_ds_low_ug"],
            example["purpleair_ds_high_ug"], INSTRUMENT_COLORS["PurpleAir"],
            f"cf_atm to cf_1; band: AF {DS_AF_SITE_MIN:.2f} to {DS_AF_SITE_MAX:.2f} "
            "(Delp & Singer 2020)\ndiamond: extended correction (Barkjohn et al. 2022)",
            example["purpleair_bk_ext_ug"],
        ))
    if not np.isnan(mod):
        mod_note = ("nephelometer saturated: lower limit (Section 3.2.3)"
                    if example.get("modulair_saturated") else "portal PM2.5, no correction")
        bars.append((
            "MODULAIR-PM2\n(cross-check)", mod, np.nan, np.nan,
            INSTRUMENT_COLORS["MODULAIR-PM2"], mod_note, np.nan,
        ))

    with journal_style():
        fig, ax = plt.subplots(figsize=journal_figsize(6.0, aspect=4.25 / 6.0))
        y_positions = list(range(len(bars)))[::-1]

        all_vals = [v for bar in bars for v in (bar[1], bar[2], bar[3], bar[6])
                    if not np.isnan(v)]
        x_lo = min(all_vals) / 4.0
        x_hi = max(all_vals) * 4.0
        ax.set_xlim(x_lo, x_hi)
        note_x_center = np.sqrt(x_lo * x_hi)

        for y, (label, raw, lo, hi, color, note, extra) in zip(y_positions, bars):
            if not (np.isnan(lo) or np.isnan(hi)):
                ax.barh(y, hi - lo, left=lo, height=0.45, color=color, alpha=0.30,
                        edgecolor=color, linewidth=0.75)
            ax.plot(raw, y, "o", color=color, markersize=5, zorder=5)
            # Black text: the lighter Wong colors fall under 4.5:1 contrast.
            ax.annotate(f"raw {raw:,.0f}", xy=(raw, y), xytext=(0, -7),
                        textcoords="offset points", ha="center", va="top")
            if not np.isnan(extra):
                ax.plot(extra, y, "D", color=color, markeredgecolor="black",
                        markeredgewidth=0.6, markersize=5.5, zorder=6)
                ax.annotate(f"{extra:,.0f}", xy=(extra, y), xytext=(0, -7),
                            textcoords="offset points", ha="center", va="top")
            ax.annotate(note, xy=(note_x_center, y + 0.225), xytext=(0, 2),
                        textcoords="offset points", ha="center", va="bottom")

        ax.set_yticks(y_positions)
        ax.set_yticklabels([bar[0] for bar in bars])
        ax.set_ylim(-0.8, len(bars) - 0.1)
        ax.set_xscale("log")
        ax.set_xlabel(AXIS_LABELS["pm_mass"])
        ax.grid(axis="x", ls=":", lw=0.5, alpha=0.5)

        return save_pdf_png(
            fig, dated_stem(fig_dir, "bracketing_burn09_morning_room"), overwrite=overwrite
        )


def _fig_cross_burn(df: pd.DataFrame, fig_dir: Path, overwrite: bool = False) -> list:
    """
    Cross-burn figure (Figure S9): one panel per location, x = burn number,
    y = corrected bracket from mass_lower_low to mass_upper_high on a shared
    log axis, with both endpoints annotated. Journal style, ISO-dated PDF and
    600 dpi PNG.

    Returns
    -------
    list of Path
        Files written.
    """
    locations = ["bedroom2", "morning_room"]
    loc_labels = {"bedroom2": "Bedroom 2", "morning_room": "Morning Room"}

    with journal_style():
        fig, axes = plt.subplots(1, 2, figsize=journal_figsize(7.0, aspect=0.5), sharey=True)
        for ax, loc in zip(axes, locations):
            sub = df[df["location"] == loc].copy()
            sub = sub.sort_values("burn", key=lambda s: s.str.replace("burn", "").astype(int))
            if sub.empty:
                ax.set_visible(False)
                continue
            color = LOC_COLORS[loc]
            xs = [int(b.replace("burn", "")) for b in sub["burn"]]
            for x, (_, row) in zip(xs, sub.iterrows()):
                lo = row["mass_lower_low"]
                hi = row["mass_upper_high"]
                ax.vlines(x, lo, hi, color=color, lw=8, alpha=0.45)
                ax.plot(x, lo, "_", color=color, markersize=14)
                ax.plot(x, hi, "_", color=color, markersize=14)
                ax.annotate(f"{hi:.0f}", xy=(x, hi), xytext=(6, 2),
                            textcoords="offset points", va="bottom")
                ax.annotate(f"{lo:.0f}", xy=(x, lo), xytext=(6, -2),
                            textcoords="offset points", va="top")
            ax.set_yscale("log")
            ax.set_xticks(xs)
            ax.set_xticklabels([str(x) for x in xs])
            ax.set_xlim(min(xs) - 0.8, max(xs) + 0.8)
            ax.set_xlabel("Burn number")
            ax.set_title(loc_labels[loc])
            ax.grid(axis="y", ls=":", alpha=0.4)
        axes[0].set_ylabel("Corrected PM mass bracket (µg/m³)")
        return save_pdf_png(fig, dated_stem(fig_dir, "bracketing_cross_burn"), overwrite=overwrite)


# ==============================================================================
# MARKDOWN WRITERS
# ==============================================================================


def _fmt(v: float, fmt: str = ".0f") -> str:
    """Format a float for prose, or '[no data]' if NaN."""
    return f"{v:{fmt}}" if (v is not None and not np.isnan(v)) else "[no data]"


def _write_summary_md(df: pd.DataFrame, summary: dict, out_dir: Path) -> None:
    """Write bracketing_summary.md (plain-language synthesis plus table)."""
    n = summary["n_pairs"]
    n_consistent = summary["n_bracket_consistent"]
    n_inverted = summary["n_bracket_inverted"]

    lines = [
        "# Bracketing analysis for true PM mass - summary",
        "",
        "## Method",
        "",
        "For each qualifying burn-location pair (co-located DustTrak and "
        "AeroTrak), the true peak PM mass concentration is bracketed between a "
        "DustTrak-derived upper bound (raw reading divided by literature "
        "biomass-smoke correction factors of 1.6 to 4) and an AeroTrak-derived "
        "lower bound (unit-density PM3 reading multiplied by the Reid et al. "
        "2005 effective-density factor of 1.2 to 1.5; the unit-density value is "
        "also reported). No coincidence correction is applied to the AeroTrak: "
        "above the Poisson rollover ceiling the measured count does not "
        "uniquely determine the true count, so any multiplicative correction "
        "would be arbitrary. All readings are the mean of the top 10th "
        "percentile of each instrument over the peak interval (later of "
        "garage-door closure and ignition, to PAC activation).",
        "",
        "PurpleAir and MODULAIR-PM readings are cross-checks, not bounds. The "
        "PurpleAir export is cf_atm (sensor registered as outdoor); it is "
        "converted to cf_1 and corrected with the Delp and Singer (2020) "
        f"adjustment factors ({DS_AF_SITE_MIN} to {DS_AF_SITE_MAX}, regional "
        f"{DS_AF_REGIONAL}) and with the Barkjohn et al. (2022) extended "
        "correction, each applied to the 2-min readings before the top-10th-"
        "percentile mean.",
        "",
        "## Coverage",
        "",
        f"{n} qualifying burn-location pairs: Bedroom 2 burns 3 and 4 "
        "(DustTrak in Bedroom 2 for burns 01-06), Morning Room burns 7-10 "
        "(DustTrak moved to the Morning Room on 2024-05-19). Burn 02 is excluded "
        "because the DustTrak record begins 2024-05-05, so no DustTrak was "
        "co-located on the burn-02 day. Burns 05 and 06 are excluded because "
        "the DustTrak and AeroTrak1 were inside the sealed Bedroom 2 (peak PM3 "
        "24 to 28 ug/m3), far below the high-concentration regime the bracket "
        "addresses, and no DustTrak was in the Morning Room.",
        "",
        "## Cross-burn result",
        "",
        f"The corrected lower bracket (mass_lower_low) ranged from "
        f"{_fmt(summary['mass_lower_low_min'])} to "
        f"{_fmt(summary['mass_lower_low_max'])} ug/m3 "
        f"(median {_fmt(summary['mass_lower_low_median'])}). The corrected upper "
        f"bracket (mass_upper_high) ranged from "
        f"{_fmt(summary['mass_upper_high_min'])} to "
        f"{_fmt(summary['mass_upper_high_max'])} ug/m3 "
        f"(median {_fmt(summary['mass_upper_high_median'])}). The corrected "
        f"spread (mass_upper_high / mass_lower_low) ranged from "
        f"{_fmt(summary['spread_corrected_min'], '.2f')} to "
        f"{_fmt(summary['spread_corrected_max'], '.2f')} "
        f"(median {_fmt(summary['spread_corrected_median'], '.2f')}), versus an "
        f"uncorrected DustTrak / AeroTrak ratio of "
        f"{_fmt(summary['spread_uncorrected_min'], '.2f')} to "
        f"{_fmt(summary['spread_uncorrected_max'], '.2f')} "
        f"(median {_fmt(summary['spread_uncorrected_median'], '.2f')}).",
        "",
        f"The corrected bounds did not overlap (mass_lower_high < "
        f"mass_upper_low) in {n_consistent} of {n} pairs, leaving an explicit "
        f"gap that contains the true value. {n_inverted} of {n} pairs were "
        f"inverted (corrected lower bound exceeds corrected upper bound).",
        "",
    ]

    if n_inverted > 0:
        inv = df[df["bracket_inverted"]]
        for _, r in inv.iterrows():
            lines.append(
                f"- Inversion in {r['burn']} {r['location']}: "
                f"mass_lower_high {_fmt(r['mass_lower_high'])} > mass_upper_high "
                f"{_fmt(r['mass_upper_high'])} ug/m3. The most likely-responsible "
                f"input is the DustTrak upper-bound correction factor (a /4 "
                f"correction may be too aggressive for this burn's smoke), or the "
                f"AeroTrak density factor at the high end (x1.5)."
            )
        lines.append("")

    # Per-pair table.
    lines.append("## Per-pair brackets")
    lines.append("")
    lines.append(
        "| burn | location | DustTrak | AeroTrak PM3 | upper (low-high) | "
        "lower (low-high) | spread corr | DT/AT raw | consistent | inverted | "
        "PurpleAir cf_atm | PurpleAir D&S | PurpleAir Barkjohn ext |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for _, r in df.iterrows():
        lines.append(
            f"| {r['burn']} | {r['location']} | {_fmt(r['dusttrak_ug'])} | "
            f"{_fmt(r['aerotrak_pm3_ug'])} | "
            f"{_fmt(r['mass_upper_low'])}-{_fmt(r['mass_upper_high'])} | "
            f"{_fmt(r['mass_lower_low'])}-{_fmt(r['mass_lower_high'])} | "
            f"{_fmt(r['spread_corrected'], '.2f')} | "
            f"{_fmt(r['spread_uncorrected'], '.2f')} | "
            f"{r['bracket_consistent']} | {r['bracket_inverted']} | "
            f"{_fmt(r['purpleair_atm_ug'])} | "
            f"{_fmt(r['purpleair_ds_low_ug'])}-{_fmt(r['purpleair_ds_high_ug'])} | "
            f"{_fmt(r['purpleair_bk_ext_ug'])} |"
        )

    path = out_dir / "bracketing_summary.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"    [MD] {path.name}")


# ==============================================================================
# MAIN
# ==============================================================================


def main() -> None:
    """Run the full bracketing pipeline and write all outputs."""
    warnings.filterwarnings("ignore", category=FutureWarning)
    apply_est_style()
    overwrite = "--overwrite" in sys.argv

    out_dir = get_common_file("bracketing_analysis")
    fig_dir = get_common_file("bracketing_figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    print("Loading event times and instrument data...")
    events = load_event_times()
    df_dt = _load_dusttrak()
    df_pa = _load_purpleair()
    df_at_by_loc = {
        "bedroom2": _load_aerotrak_all("AeroTrak1"),
        "morning_room": _load_aerotrak_all("AeroTrak2"),
    }
    reversal = _load_reversal_flags()
    qaqc = _load_qaqc_windows()
    sat = _load_saturation_flags()

    print("Computing brackets...")
    results = []
    for burn_id, location in QUALIFYING_PAIRS:
        r = analyze_pair(
            burn_id, location, events, df_dt, df_at_by_loc, df_pa, reversal, qaqc, sat
        )
        results.append(r)
        print(
            f"  {burn_id} {location}: DT={_fmt(r['dusttrak_ug'])} "
            f"AT={_fmt(r['aerotrak_pm3_ug'])} "
            f"upper={_fmt(r['mass_upper_low'])}-{_fmt(r['mass_upper_high'])} "
            f"lower={_fmt(r['mass_lower_low'])}-{_fmt(r['mass_lower_high'])} "
            f"inverted={r['bracket_inverted']}"
        )

    print("\nWriting CSVs...")
    df = _write_per_burn(results, out_dir)
    summary = _write_cross_burn(df, out_dir)

    example = next(
        r for r in results if r["burn"] == EXAMPLE_BURN and r["location"] == EXAMPLE_LOC
    )
    sens = _sensitivity(example)
    _write_sensitivity(sens, out_dir)

    print("\nWriting figures...")
    _fig_burn09_bars(example, fig_dir, overwrite=overwrite)
    _fig_cross_burn(df, fig_dir, overwrite=overwrite)

    print("\nWriting markdown...")
    _write_summary_md(df, summary, out_dir)

    print("\nDone. Check bracketing_analysis/ and bracketing_figures/ for outputs.")


if __name__ == "__main__":
    main()
