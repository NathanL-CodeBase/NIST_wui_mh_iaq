"""
Peak PM mass: DustTrak upper bound and co-located readings (Section 3.2.4).

For every burn with a co-located DustTrak and AeroTrak, this script bounds the
true peak PM mass concentration from above and reports the other instruments
at the same location as readings, not bounds:

    Upper bound  = DustTrak total mass divided by literature biomass-smoke
                   correction factors (CF = reading / reference) of 1.6 to 4.
                   Dividing by a factor smaller than the true one overestimates
                   mass, so DustTrak / 1.6 is an upper bound as long as the
                   true WUI-smoke CF is at least 1.6; the campaign data imply
                   CF of about 5 to 54 against the co-located instruments.

No lower bound is set. At the peak, no instrument here has a known bias
direction:
    AeroTrak PM3   most of the PM3 mass at the peak sits in the 1.0-3.0 um
                   channel while the 0.3-0.5 um channel collapses (coincident
                   particles counted as one larger particle), so oversizing
                   adds mass while coincidence removes counts. The share of
                   PM3 in that channel over the peak interval is reported.
    MODULAIR-PM    portal PM2.5 is held at nephelometer saturation (Morning
                   Room) and is a lower limit of unknown size.
    PurpleAir      the published smoke corrections (Delp and Singer 2020;
                   Barkjohn et al. 2022) disagree in direction above their
                   tested range; the export is cf_atm, converted to cf_1 in
                   src/purpleair_corrections.py.

All readings are the mean of the top 10th percentile over the peak interval:
from the later of garage-door closure and ignition to portable air cleaner
(PAC) activation.

Inputs (resolved through data_config.json):
    dusttrak                          : all_data.xlsx (TOTAL mass)
    aerotrak_bedroom/aerotrak_kitchen : all_data.xlsx (via aerotrak_coincidence)
    quantaq portal products           : via modulair_5sec_io.load_portal_burn
    purpleair                         : garage-kitchen.xlsx, (P2)kitchen sheet;
                                        */*PA2_humidity.csv (RH for Barkjohn)
    coincidence_analysis CSV          : reversal_present flag
    quantaq_analysis CSV              : *_modulair_5sec_saturation_qaqc_table.csv,
                                        modulair_5sec_peak_per_burn.csv
    burn_log                         : burn_log.xlsx, Sheet2

Outputs:
    bracketing_analysis/peak_mass_upper_bound_per_burn.csv
    bracketing_analysis/peak_mass_upper_bound_summary.csv
    bracketing_analysis/peak_mass_burn09_upper_bound_by_cf.csv
    bracketing_analysis/peak_mass_upper_bound_summary.md
    bracketing_figures/YYYY-MM-DD_peak_mass_burn09_morning_room.pdf/.png
    bracketing_figures/YYYY-MM-DD_peak_mass_upper_bound_cross_burn.pdf/.png

Author: Nathan Lima
Created: 2026-06-26
Update log:
    2026-10-16: Burn 09 worked-example figure moved to the shared journal
        style at 6.00 x 4.25 in with ISO-dated PDF/PNG output.
    2026-11-06: v6 revision. PurpleAir cf_atm to cf_1 conversion with the
        Delp and Singer (2020) and Barkjohn et al. (2022) corrections;
        MODULAIR saturation flag; journal-style cross-burn figure.
    2026-12-27: Decision D9 of the v6 revision. The AeroTrak lower bound is
        removed: at the PM3 maximum, 93 % to 96 % of AeroTrak PM3 came from the
        1.0-3.0 um channel during the 0.3-0.5 um collapse
        (src/aerotrak_smps_coincidence_fit.py), so its bias direction at the
        peak is unknown. The script now reports the DustTrak upper bound and
        the other instruments as readings, with the AeroTrak 1.0-3.0 um share
        of PM3. The density by CF grid (Table S5), spreads, and inversion
        checks are removed; the per-CF upper bound for Burn 9 replaces
        Table S5. Same six burn-location pairs. Output file names changed;
        load_inputs() added for scripts/make_poster_figures.py.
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
# Burn 02 is dropped: no co-located DustTrak on the burn-02 day. Burns 05-06
# are dropped because the DustTrak and AeroTrak1 were inside the sealed
# Bedroom 2 (mitigation test; peak PM3 24 to 28 ug/m3), far below the
# high-concentration regime this section addresses.
QUALIFYING_PAIRS = [
    ("burn3", "bedroom2"),
    ("burn4", "bedroom2"),
    ("burn7", "morning_room"),
    ("burn8", "morning_room"),
    ("burn9", "morning_room"),
    ("burn10", "morning_room"),
]

LOC_MODULAIR = {"bedroom2": "MODULAIR-PM1", "morning_room": "MODULAIR-PM2"}

# DustTrak 7-minute clock shift (matches project scripts and data_config notes).
DUSTTRAK_TIME_SHIFT_MIN = 7.0

# DustTrak correction factors (reading / reference).
#   4.0: Delp and Singer (2020), DustTrak AF 0.25 against a TEOM-FDMS in Camp
#        Fire smoke inside a ventilated LBNL laboratory.
#   1.6: McNamara et al. (2011), wood-smoke correction factor of about 1.65.
DUSTTRAK_CF_LOW = 1.6   # gives mass_upper_high (the upper bound)
DUSTTRAK_CF_HIGH = 4.0  # gives mass_upper_low
SENS_DUSTTRAK_CFS = [1.6, 2.0, 2.5, 3.0, 4.0]

# Top-percentile used for the sustained peak reading.
PEAK_PCTL = 0.90  # mean of readings at/above the 90th percentile (top 10%)

# AeroTrak PM3 column from _load_aerotrak_all; the 1.0-3.0 um differential
# mass column name follows the export's size labels, so it is found by pattern.
AT_PM3 = "PM3 (µg/m³)"
AT_CH3_MASS_PATTERN = r"^PM1(\.0)?-3(\.0)? Diff \(µg/m³\)$"

EXAMPLE_BURN = "burn9"
EXAMPLE_LOC = "morning_room"

COINCIDENCE_CSV = "aerotrak_coincidence_per_burn.csv"
MODULAIR_CSV = "modulair_5sec_peak_per_burn.csv"
MODULAIR_SAT_GLOB = "*_modulair_5sec_saturation_qaqc_table.csv"

_PER_BURN_COLS = [
    "burn", "location", "t_interval_start", "t_interval_end",
    "dusttrak_ug", "mass_upper_low", "mass_upper_high",
    "aerotrak_pm3_ug", "aerotrak_ch3_share_of_pm3", "aerotrak_ch1_reversal",
    "modulair_pm25_ug", "modulair_saturated", "modulair_qaqc_bounded",
    "purpleair_atm_ug", "purpleair_cf1_ug",
    "purpleair_ds_low_ug", "purpleair_ds_regional_ug", "purpleair_ds_high_ug",
    "purpleair_bk_ext_ug",
    "implied_cf_vs_aerotrak", "implied_cf_vs_modulair", "implied_cf_vs_purpleair_cf1",
    "notes",
]


# ==============================================================================
# PEAK-INTERVAL HELPERS
# ==============================================================================


def _peak_interval(events: pd.DataFrame, burn_id: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    """
    Peak interval for one burn: from the later of garage-door closure and
    ignition, to portable air cleaner (PAC) activation.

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
    starts = [t for t in (row["garage_closed"], row["ignition"]) if pd.notna(t)]
    start = max(starts) if starts else pd.NaT
    return start, row["pac_on"]


def _top_pctl_mask(values: pd.Series) -> pd.Series:
    """Boolean mask of readings at or above the 90th percentile."""
    v = pd.to_numeric(values, errors="coerce")
    if v.dropna().empty:
        return pd.Series(False, index=values.index)
    return v >= v.quantile(PEAK_PCTL)


def _top_pctl_mean(values: pd.Series) -> float:
    """Mean of the readings at or above the 90th percentile (the sustained peak)."""
    v = pd.to_numeric(values, errors="coerce").dropna()
    if v.empty:
        return np.nan
    top = v[v >= v.quantile(PEAK_PCTL)]
    return float(top.mean()) if not top.empty else float(v.max())


# ==============================================================================
# INSTRUMENT READINGS OVER THE PEAK INTERVAL
# ==============================================================================


def _dusttrak_peak(df_dt: pd.DataFrame, t0: pd.Timestamp, t1: pd.Timestamp) -> float:
    """DustTrak TOTAL mass top-10th-percentile (ug/m3) over the peak interval."""
    if pd.isna(t0) or pd.isna(t1):
        return np.nan
    mask = (df_dt["datetime"] >= t0) & (df_dt["datetime"] <= t1)
    return _top_pctl_mean(df_dt.loc[mask, "TOTAL [mg/m3]"] * 1000.0)  # mg/m3 -> ug/m3


def _aerotrak_peak(df_at: pd.DataFrame, t0: pd.Timestamp, t1: pd.Timestamp) -> tuple[float, float]:
    """
    AeroTrak PM3 top-10th-percentile (ug/m3) and the mean share of PM3 in the
    1.0-3.0 um channel over those same samples.
    """
    if df_at is None or pd.isna(t0) or pd.isna(t1):
        return np.nan, np.nan
    sub = df_at[(df_at["Date and Time"] >= t0) & (df_at["Date and Time"] <= t1)]
    if sub[AT_PM3].dropna().empty:
        return np.nan, np.nan
    top = sub[_top_pctl_mask(sub[AT_PM3])]
    pm3 = float(top[AT_PM3].mean())
    ch3 = [c for c in top.columns if pd.Series([c]).str.match(AT_CH3_MASS_PATTERN).iloc[0]]
    share = float((top[ch3[0]] / top[AT_PM3]).mean()) if ch3 else np.nan
    return pm3, share


def _modulair_pm25_peak(unit: str, burn_id: str, t0: pd.Timestamp, t1: pd.Timestamp) -> float:
    """MODULAIR-PM portal PM2.5 top-10th-percentile (ug/m3); NaN if not deployed."""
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
    Each column is corrected point by point before the top-10th-percentile mean.
    """
    if df_pa is None or pd.isna(t0) or pd.isna(t1):
        return {k: np.nan for k in _PA_KEYS}
    sub = df_pa[(df_pa["DateTime"] >= t0) & (df_pa["DateTime"] <= t1)]
    return {k: _top_pctl_mean(sub[c]) for k, c in _PA_KEYS.items()}


# ==============================================================================
# AUXILIARY CSV LOADERS
# ==============================================================================


def _load_reversal_flags() -> pd.DataFrame:
    """AeroTrak Ch1 reversal flag keyed by (burn, location)."""
    df = pd.read_csv(get_common_file("coincidence_analysis") / COINCIDENCE_CSV)
    df = df[["burn", "location", "reversal_present"]].copy()
    df["reversal_present"] = df["reversal_present"].astype(bool)
    return df


def _load_qaqc_windows() -> pd.DataFrame:
    """MODULAIR-PM portal QA/QC removal interval keyed by (burn, unit)."""
    df = pd.read_csv(get_common_file("quantaq_analysis") / MODULAIR_CSV)
    keep = ["burn", "unit", "portal_qaqc_removal_start", "portal_qaqc_removal_end"]
    df = df[[c for c in keep if c in df.columns]].copy()
    for c in ("portal_qaqc_removal_start", "portal_qaqc_removal_end"):
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce")
    return df


def _qaqc_bounded(qaqc: pd.DataFrame, burn_id: str, unit: str,
                  t0: pd.Timestamp, t1: pd.Timestamp) -> bool:
    """True if the portal QA/QC removal window overlaps the peak interval."""
    row = qaqc[(qaqc["burn"] == burn_id) & (qaqc["unit"] == unit)]
    if row.empty or pd.isna(t0) or pd.isna(t1):
        return False
    q0 = row["portal_qaqc_removal_start"].iloc[0]
    q1 = row["portal_qaqc_removal_end"].iloc[0]
    if pd.isna(q0) or pd.isna(q1):
        return False
    return bool((q0 <= t1) and (t0 <= q1))


def _load_saturation_flags() -> pd.DataFrame:
    """Newest MODULAIR-PM nephelometer saturation table: burn, unit, saturated."""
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


# ==============================================================================
# DATA LOADING
# ==============================================================================


def _load_dusttrak() -> pd.DataFrame:
    """Combined DustTrak all_data.xlsx with the 7-minute clock shift applied."""
    df = pd.read_excel(get_instrument_path("dusttrak") / "all_data.xlsx")
    df.columns = df.columns.str.strip()
    df["datetime"] = pd.to_datetime(df["datetime"]) + pd.Timedelta(minutes=DUSTTRAK_TIME_SHIFT_MIN)
    tot = pd.to_numeric(df["TOTAL [mg/m3]"], errors="coerce") * 1000.0
    print(f"  [check] DustTrak TOTAL converted mg/m3 -> ug/m3: "
          f"min {tot.min():.1f}, max {tot.max():.1f} ug/m3")
    return df


def _load_purpleair() -> pd.DataFrame | None:
    """
    PurpleAir Morning Room (kitchen) sheet with cf_1 and the corrected PM2.5
    columns. 'Average' is recomputed from the A and B channels because
    never-recalculated files can carry empty formula caches. Values are
    cf_atm (sensor registered as outdoor). None if unavailable.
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
    out = correct_series(df, rh)
    print(f"  [check] PurpleAir cf_atm max {out['Average'].max():.0f} ug/m3, "
          f"cf_1 max {out['cf1'].max():.0f} ug/m3")
    return out


# ==============================================================================
# PER-PAIR DRIVER
# ==============================================================================


def analyze_pair(
    burn_id: str,
    location: str,
    events: pd.DataFrame,
    df_dt: pd.DataFrame,
    df_at_by_loc: dict,
    df_pa: pd.DataFrame | None,
    reversal: pd.DataFrame,
    qaqc: pd.DataFrame,
    sat: pd.DataFrame,
) -> dict:
    """
    DustTrak upper bound and co-located readings for one burn-location pair.

    Returns
    -------
    dict
        Keys of _PER_BURN_COLS.
    """
    t0, t1 = _peak_interval(events, burn_id)
    dusttrak_ug = _dusttrak_peak(df_dt, t0, t1)
    at_pm3, at_share = _aerotrak_peak(df_at_by_loc.get(location), t0, t1)
    unit = LOC_MODULAIR[location]
    mod = _modulair_pm25_peak(unit, burn_id, t0, t1)
    pa = _purpleair_peak(df_pa if location == "morning_room" else None, t0, t1)

    rev = reversal[(reversal["burn"] == burn_id) & (reversal["location"] == location)]
    sat_row = sat[(sat["burn"] == burn_id) & (sat["unit"] == unit)]

    def implied(ref: float) -> float:
        return dusttrak_ug / ref if ref and np.isfinite(ref) and ref > 0 else np.nan

    notes = []
    saturated = bool(sat_row["saturated"].iloc[0]) if not sat_row.empty else False
    if saturated:
        notes.append("MODULAIR nephelometer at its 16-bit ceiling; portal PM2.5 is a lower limit")
    qaqc_bounded = _qaqc_bounded(qaqc, burn_id, unit, t0, t1)
    if qaqc_bounded:
        notes.append("MODULAIR peak overlaps the portal QA/QC removal window")

    return {
        "burn": burn_id,
        "location": location,
        "t_interval_start": t0,
        "t_interval_end": t1,
        "dusttrak_ug": dusttrak_ug,
        "mass_upper_low": dusttrak_ug / DUSTTRAK_CF_HIGH,
        "mass_upper_high": dusttrak_ug / DUSTTRAK_CF_LOW,
        "aerotrak_pm3_ug": at_pm3,
        "aerotrak_ch3_share_of_pm3": at_share,
        "aerotrak_ch1_reversal": bool(rev["reversal_present"].iloc[0]) if not rev.empty else False,
        "modulair_pm25_ug": mod,
        "modulair_saturated": saturated,
        "modulair_qaqc_bounded": qaqc_bounded,
        **pa,
        "implied_cf_vs_aerotrak": implied(at_pm3),
        "implied_cf_vs_modulair": implied(mod),
        "implied_cf_vs_purpleair_cf1": implied(pa["purpleair_cf1_ug"]),
        "notes": "; ".join(notes),
    }


# ==============================================================================
# CSV WRITERS
# ==============================================================================


def _write_per_burn(results: list[dict], out_dir: Path) -> pd.DataFrame:
    """Write peak_mass_upper_bound_per_burn.csv and return it."""
    df = pd.DataFrame([{k: r.get(k, np.nan) for k in _PER_BURN_COLS} for r in results],
                      columns=_PER_BURN_COLS)
    path = out_dir / "peak_mass_upper_bound_per_burn.csv"
    df.to_csv(path, index=False, float_format="%.4g")
    print(f"    [CSV] {path.name}")
    return df


def _write_summary_csv(df: pd.DataFrame, out_dir: Path) -> dict:
    """Median and range across the qualifying pairs."""
    sub = df

    def stat(col: str) -> dict:
        s = pd.to_numeric(sub[col], errors="coerce").dropna()
        if s.empty:
            return {f"{col}_median": np.nan, f"{col}_min": np.nan, f"{col}_max": np.nan, f"{col}_n": 0}
        return {f"{col}_median": float(s.median()), f"{col}_min": float(s.min()),
                f"{col}_max": float(s.max()), f"{col}_n": int(s.size)}

    summary = {"n_pairs": int(len(sub))}
    for col in ("dusttrak_ug", "mass_upper_low", "mass_upper_high", "aerotrak_ch3_share_of_pm3",
                "implied_cf_vs_aerotrak", "implied_cf_vs_modulair", "implied_cf_vs_purpleair_cf1"):
        summary.update(stat(col))
    path = out_dir / "peak_mass_upper_bound_summary.csv"
    pd.DataFrame([summary]).to_csv(path, index=False, float_format="%.4g")
    print(f"    [CSV] {path.name}")
    return summary


def _write_cf_table(example: dict, out_dir: Path) -> pd.DataFrame:
    """Burn 9 Morning Room upper bound at each literature CF."""
    tab = pd.DataFrame({"dusttrak_cf": SENS_DUSTTRAK_CFS})
    tab["upper_bound_ug_m3"] = example["dusttrak_ug"] / tab["dusttrak_cf"]
    path = out_dir / "peak_mass_burn09_upper_bound_by_cf.csv"
    tab.to_csv(path, index=False, float_format="%.4g")
    print(f"    [CSV] {path.name}")
    return tab


# ==============================================================================
# FIGURES
# ==============================================================================


def _fig_burn09(example: dict, fig_dir: Path, overwrite: bool = False) -> list:
    """
    Burn 9 Morning Room readings (main text): one row per instrument with the
    raw reading (circle); the DustTrak row carries the upper-bound band
    (raw / 4 to raw / 1.6); the PurpleAir row carries the Delp and Singer band
    and the Barkjohn extended value (diamond) as context. No lower bound is
    drawn. Journal style, ISO-dated PDF and 600 dpi PNG.
    """
    # Methods:
    # 1. Each value is the mean of the top 10th percentile over garage closure to air cleaner start.
    # 2. DustTrak band: total mass divided by CF 4 (Delp and Singer 2020) to 1.6 (McNamara et al. 2011).
    # 3. AeroTrak2 PM3 at unit density, with its 1.0-3.0 um share over the same samples.
    # 4. PurpleAir: cf_atm converted to cf_1; band from Delp and Singer site-median AFs; diamond from Barkjohn et al. 2022.
    # 5. MODULAIR-PM2 portal PM2.5, held at nephelometer saturation.
    at_name = "AeroTrak2" if example["location"] == "morning_room" else "AeroTrak1"
    rows = [(
        "DustTrak\n(upper bound)", example["dusttrak_ug"], example["mass_upper_low"],
        example["mass_upper_high"], INSTRUMENT_COLORS["DustTrak"],
        "upper bound: raw / 4 to raw / 1.6 (Delp and Singer 2020; McNamara et al. 2011)", np.nan,
    )]
    if np.isfinite(example["aerotrak_pm3_ug"]):
        rows.append((
            f"{at_name} PM3\n(reading)", example["aerotrak_pm3_ug"], np.nan, np.nan,
            INSTRUMENT_COLORS["AeroTrak2"],
            f"{example['aerotrak_ch3_share_of_pm3'] * 100:.0f} % of PM3 in the 1.0-3.0 µm channel "
            "during overload; not a bound", np.nan,
        ))
    if np.isfinite(example["purpleair_atm_ug"]):
        rows.append((
            "PurpleAir\n(reading)", example["purpleair_atm_ug"], example["purpleair_ds_low_ug"],
            example["purpleair_ds_high_ug"], INSTRUMENT_COLORS["PurpleAir"],
            f"band: cf_1 × AF {DS_AF_SITE_MIN:.2f} to {DS_AF_SITE_MAX:.2f} (Delp and Singer 2020); "
            "diamond: Barkjohn et al. 2022", example["purpleair_bk_ext_ug"],
        ))
    if np.isfinite(example["modulair_pm25_ug"]):
        rows.append((
            "MODULAIR-PM2\n(reading)", example["modulair_pm25_ug"], np.nan, np.nan,
            INSTRUMENT_COLORS["MODULAIR-PM2"],
            "nephelometer saturated: lower limit" if example["modulair_saturated"]
            else "portal PM2.5, no correction", np.nan,
        ))

    with journal_style():
        fig, ax = plt.subplots(figsize=journal_figsize(6.0, aspect=4.25 / 6.0))
        ys = list(range(len(rows)))[::-1]
        vals = [v for r in rows for v in (r[1], r[2], r[3], r[6]) if np.isfinite(v)]
        x_lo, x_hi = min(vals) / 4.0, max(vals) * 4.0
        ax.set_xlim(x_lo, x_hi)
        note_x = x_lo * 1.15
        for y, (label, raw, lo, hi, color, note, extra) in zip(ys, rows):
            if np.isfinite(lo) and np.isfinite(hi):
                ax.barh(y, hi - lo, left=lo, height=0.30, color=color, alpha=0.30,
                        edgecolor=color, linewidth=0.75)
            ax.plot(raw, y, "o", color=color, markersize=5, zorder=5)
            ax.annotate(f"raw {raw:,.0f}", xy=(raw, y), xytext=(0, -8),
                        textcoords="offset points", ha="center", va="top")
            if np.isfinite(extra):
                ax.plot(extra, y, "D", color=color, markeredgecolor="black",
                        markeredgewidth=0.6, markersize=5.5, zorder=6)
                ax.annotate(f"{extra:,.0f}", xy=(extra, y), xytext=(0, -7),
                            textcoords="offset points", ha="center", va="top")
            ax.annotate(note, xy=(note_x, y + 0.2), xytext=(0, 2),
                        textcoords="offset points", ha="left", va="bottom")
        ax.set_yticks(ys)
        ax.set_yticklabels([r[0] for r in rows])
        ax.set_ylim(-0.8, len(rows) - 0.1)
        ax.set_xscale("log")
        ax.set_xlabel(AXIS_LABELS["pm_mass"])
        ax.grid(axis="x", ls=":", lw=0.5, alpha=0.5)
        return save_pdf_png(fig, dated_stem(fig_dir, "peak_mass_burn09_morning_room"), overwrite=overwrite)


def _fig_cross_burn(df: pd.DataFrame, fig_dir: Path, overwrite: bool = False) -> list:
    """
    Cross-burn figure (SI): one panel per location, x = burn number, y = the
    DustTrak upper-bound range (raw / 4 to raw / 1.6) with the co-located
    AeroTrak PM3 reading as an open marker (a reading, not a bound).
    """
    # Methods:
    # 1. Peak interval: later of garage closure and ignition to air cleaner start.
    # 2. Bar: DustTrak top-10th-percentile total mass divided by CF 4 to 1.6.
    # 3. Open square: AeroTrak PM3 top-10th-percentile reading at unit density, same interval.
    locs = [("bedroom2", "Bedroom 2"), ("morning_room", "Morning Room")]
    with journal_style():
        fig, axes = plt.subplots(1, 2, figsize=journal_figsize(7.0, aspect=0.5), sharey=True)
        for ax, (loc, title) in zip(axes, locs):
            sub = df[df["location"] == loc].copy()
            sub["n"] = sub["burn"].str.replace("burn", "").astype(int)
            sub = sub.sort_values("n")
            color = LOC_COLORS[loc]
            for _, r in sub.iterrows():
                ax.vlines(r["n"], r["mass_upper_low"], r["mass_upper_high"], color=color, lw=8, alpha=0.45)
                ax.annotate(f"{r['mass_upper_high']:.0f}", xy=(r["n"], r["mass_upper_high"]),
                            xytext=(6, 2), textcoords="offset points", va="bottom")
                if np.isfinite(r["aerotrak_pm3_ug"]):
                    ax.plot(r["n"], r["aerotrak_pm3_ug"], "s", mfc="none", mec="black", ms=5)
            ax.set_yscale("log")
            ax.set_ylim(100, 20000)
            ax.set_xticks(sub["n"])
            ax.set_xlim(sub["n"].min() - 0.8, sub["n"].max() + 0.8)
            ax.set_xlabel("Burn number")
            ax.set_title(title)
            ax.grid(axis="y", ls=":", alpha=0.4)
        axes[0].set_ylabel("PM mass concentration (µg/m³)")
        handles = [
            plt.Line2D([], [], color="0.5", lw=6, alpha=0.45, label="DustTrak upper bound, raw / 4 to raw / 1.6"),
            plt.Line2D([], [], marker="s", ls="none", mfc="none", mec="black", label="AeroTrak PM3 reading (not a bound)"),
        ]
        fig.legend(handles=handles, loc="outside upper center", ncol=2, frameon=False, fontsize=7)
        return save_pdf_png(fig, dated_stem(fig_dir, "peak_mass_upper_bound_cross_burn"), overwrite=overwrite)


# ==============================================================================
# MARKDOWN
# ==============================================================================


def _fmt(v, fmt: str = ".0f") -> str:
    """Format a float for prose, or '[no data]' if NaN."""
    return f"{v:{fmt}}" if (v is not None and np.isfinite(v)) else "[no data]"


def _write_summary_md(df: pd.DataFrame, summary: dict, cf_tab: pd.DataFrame, out_dir: Path) -> None:
    """Plain-language summary and per-pair table."""
    s = summary
    lines = [
        "# Peak PM mass: DustTrak upper bound and co-located readings - summary",
        "",
        "The DustTrak total mass divided by literature biomass-smoke correction factors "
        "(CF = reading / reference, 1.6 to 4) bounds the true peak mass from above, as long "
        "as the true WUI-smoke CF is at least 1.6. No lower bound is set: at the peak no "
        "instrument here has a known bias direction (AeroTrak PM3 is dominated by the "
        "1.0-3.0 um channel during overload, MODULAIR-PM2 is held at nephelometer "
        "saturation, and the PurpleAir smoke corrections disagree in direction above their "
        "tested range). Readings are the mean of the top 10th percentile over the peak "
        "interval (later of garage closure and ignition, to air cleaner start).",
        "",
        f"Qualifying burn-location pairs (n = {s['n_pairs']}): DustTrak "
        f"{_fmt(s['dusttrak_ug_min'])} to {_fmt(s['dusttrak_ug_max'])} ug/m3; upper bound "
        f"(raw / 1.6) {_fmt(s['mass_upper_high_min'])} to {_fmt(s['mass_upper_high_max'])} ug/m3. "
        f"AeroTrak PM3 1.0-3.0 um share over the top-10th-percentile samples "
        f"{_fmt(s['aerotrak_ch3_share_of_pm3_min'], '.2f')} to "
        f"{_fmt(s['aerotrak_ch3_share_of_pm3_max'], '.2f')}. Implied DustTrak CF against the "
        f"co-located readings: AeroTrak {_fmt(s['implied_cf_vs_aerotrak_min'], '.1f')} to "
        f"{_fmt(s['implied_cf_vs_aerotrak_max'], '.1f')}; MODULAIR-PM "
        f"{_fmt(s['implied_cf_vs_modulair_min'], '.1f')} to {_fmt(s['implied_cf_vs_modulair_max'], '.1f')}; "
        f"PurpleAir cf_1 {_fmt(s['implied_cf_vs_purpleair_cf1_min'], '.1f')} to "
        f"{_fmt(s['implied_cf_vs_purpleair_cf1_max'], '.1f')}.",
        "",
        "Burn 9 Morning Room upper bound by CF: "
        + "; ".join(f"CF {r.dusttrak_cf:g}: {r.upper_bound_ug_m3:.0f} ug/m3" for r in cf_tab.itertuples())
        + ".",
        "",
        "| burn | location | DustTrak | upper (raw/4 to raw/1.6) | AeroTrak PM3 | 1.0-3.0 um share | "
        "MODULAIR PM2.5 | PurpleAir cf_atm | PurpleAir cf_1 | notes |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"| {r['burn']} | {r['location']} | {_fmt(r['dusttrak_ug'])} | "
            f"{_fmt(r['mass_upper_low'])} to {_fmt(r['mass_upper_high'])} | {_fmt(r['aerotrak_pm3_ug'])} | "
            f"{_fmt(r['aerotrak_ch3_share_of_pm3'], '.2f')} | {_fmt(r['modulair_pm25_ug'])} | "
            f"{_fmt(r['purpleair_atm_ug'])} | {_fmt(r['purpleair_cf1_ug'])} | {r['notes']} |"
        )
    path = out_dir / "peak_mass_upper_bound_summary.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"    [MD] {path.name}")


# ==============================================================================
# MAIN
# ==============================================================================


def load_inputs() -> dict:
    """Load every input once (also used by scripts/make_poster_figures.py)."""
    return {
        "events": load_event_times(),
        "df_dt": _load_dusttrak(),
        "df_pa": _load_purpleair(),
        "df_at_by_loc": {
            "bedroom2": _load_aerotrak_all("AeroTrak1"),
            "morning_room": _load_aerotrak_all("AeroTrak2"),
        },
        "reversal": _load_reversal_flags(),
        "qaqc": _load_qaqc_windows(),
        "sat": _load_saturation_flags(),
    }


def main() -> None:
    """Run the upper-bound analysis and write all outputs."""
    warnings.filterwarnings("ignore", category=FutureWarning)
    apply_est_style()
    overwrite = "--overwrite" in sys.argv

    out_dir = get_common_file("bracketing_analysis")
    fig_dir = get_common_file("bracketing_figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    print("Loading event times and instrument data...")
    inp = load_inputs()

    print("Computing upper bounds and readings...")
    results = []
    for burn_id, location in QUALIFYING_PAIRS:
        r = analyze_pair(burn_id, location, inp["events"], inp["df_dt"], inp["df_at_by_loc"],
                         inp["df_pa"], inp["reversal"], inp["qaqc"], inp["sat"])
        results.append(r)
        print(f"  {burn_id} {location}: DT={_fmt(r['dusttrak_ug'])} "
              f"upper={_fmt(r['mass_upper_low'])}-{_fmt(r['mass_upper_high'])} "
              f"AT={_fmt(r['aerotrak_pm3_ug'])} ch3share={_fmt(r['aerotrak_ch3_share_of_pm3'], '.2f')}")

    print("\nWriting CSVs...")
    df = _write_per_burn(results, out_dir)
    summary = _write_summary_csv(df, out_dir)
    example = next(r for r in results if r["burn"] == EXAMPLE_BURN and r["location"] == EXAMPLE_LOC)
    cf_tab = _write_cf_table(example, out_dir)

    print("\nWriting figures...")
    _fig_burn09(example, fig_dir, overwrite=overwrite)
    _fig_cross_burn(df, fig_dir, overwrite=overwrite)

    print("\nWriting markdown...")
    _write_summary_md(df, summary, cf_tab, out_dir)
    print("\nDone. Check bracketing_analysis/ and bracketing_figures/ for outputs.")


if __name__ == "__main__":
    main()
