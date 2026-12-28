"""
Bedroom 2 AeroTrak: remove rows copied from the Morning Room record

The Bedroom 2 AeroTrak export (aerotraks/bedroom2/all_data.xlsx) carries 10,000
exact copies of Morning Room rows dated 2024-05-01 to 2024-05-08 (Burns 2 and
3). They interleave with the genuine Bedroom 2 samples on 2024-05-06 and are the
only Bedroom 2 rows before Burn 3. Every script that reads the raw Bedroom 2 file
calls drop_copied_rows() so peaks, decays, CADRs and inter-room ratios use the
Bedroom 2 record alone.

A row is dropped only when its raw timestamp and all six differential counts
match a Morning Room row exactly; genuine Bedroom 2 samples never coincide with
the Morning Room down to the count.

Author: Nathan Lima
Created: 2026-12-27
Update log:
    2026-12-27: created; replaces the copies in aerotrak_coincidence.py and
        spatial_variation_analysis.py and is used by every raw Bedroom 2 loader.
"""

from functools import lru_cache
from pathlib import Path

import pandas as pd

try:
    from src.data_paths import get_instrument_path
except ImportError:  # scripts that put src/ itself on sys.path
    from data_paths import get_instrument_path

DIFF_COLS = [f"Ch{i} Diff (#)" for i in range(1, 7)]


@lru_cache(maxsize=4)
def _source_keys(path_str, mtime_ns):
    """Fingerprints (timestamp plus six differential counts) of a source file.

    Cached on path and modification time, because loaders call this once per
    burn and the Morning Room file takes several seconds to read.
    """
    other = pd.read_excel(path_str)
    other.columns = other.columns.str.strip()
    other["Date and Time"] = pd.to_datetime(other["Date and Time"])
    key_cols = ["Date and Time"] + [c for c in DIFF_COLS if c in other.columns]
    return tuple(key_cols), frozenset(other[key_cols].itertuples(index=False, name=None))


def drop_copied_rows(df, source_key="aerotrak_kitchen", verbose=True):
    """Remove Bedroom 2 rows that are exact copies of the Morning Room record.

    Parameters
    ----------
    df : pd.DataFrame
        Raw Bedroom 2 rows before any time shift, column names stripped.
    source_key : str
        data_config instrument key of the record the rows were copied from.
    verbose : bool
        Print how many rows were dropped and on which days.

    Returns
    -------
    pd.DataFrame
        Copy of df without the copied rows, index reset. Returned unchanged
        when the fingerprint columns are missing.
    """
    if "Date and Time" not in df.columns:
        return df
    path = Path(get_instrument_path(source_key)) / "all_data.xlsx"
    key_cols, keys = _source_keys(str(path), path.stat().st_mtime_ns)
    if not set(key_cols).issubset(df.columns):
        return df

    df = df.copy()
    df["Date and Time"] = pd.to_datetime(df["Date and Time"])
    is_copy = [row in keys for row in df[list(key_cols)].itertuples(index=False, name=None)]
    n_dropped = sum(is_copy)
    if n_dropped and verbose:
        days = sorted(df.loc[is_copy, "Date and Time"].dt.date.unique().tolist())
        print(
            f"  [loader] Dropped {n_dropped} Morning Room rows copied into the "
            f"Bedroom 2 record on {', '.join(str(d) for d in days)}."
        )
    return df.loc[[not c for c in is_copy]].reset_index(drop=True)
