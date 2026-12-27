"""
SMPS export units: per-channel concentration (dW) to dW/dlogDp.

Purpose: The TSI AIM exports used in this project (NumConc and MassConc .xlsx,
         and the KCl .txt) are written with "Units: Concentration (DW)", so each
         size channel holds the concentration in that channel, not the
         concentration per unit log10 diameter. Plots labelled dN/dlogDp or
         dM/dlogDp must multiply the channel values by the number of channels
         per decade (64 in this campaign). Band totals (sums of channels) and
         moments such as the geometric mean diameter need no conversion.
Author: Nathan Lima
Created: 2026-12-27
Update log:
    2026-12-27  First version.
"""

import numpy as np

# AIM header "Channels/Decade" for every WUI campaign export and the KCl file
DEFAULT_CHANNELS_PER_DECADE = 64


def channels_per_decade(diameters_nm) -> int:
    """
    Infer channels per decade from log-uniform diameter midpoints.

    Parameters
    ----------
    diameters_nm : array-like
        SMPS channel midpoints (nm), ascending, log-uniformly spaced.

    Returns
    -------
    int
        Channels per decade from the end points, (n - 1) / log10(Dmax / Dmin),
        rounded. The midpoints are stored to three significant figures, so the
        end points are used instead of single-channel steps. Falls back to
        DEFAULT_CHANNELS_PER_DECADE when fewer than two positive midpoints exist.
    """
    d = np.asarray(diameters_nm, dtype=float)
    d = d[np.isfinite(d) & (d > 0)]
    if d.size < 2:
        return DEFAULT_CHANNELS_PER_DECADE
    d = np.sort(d)
    span = np.log10(d[-1] / d[0])
    if span <= 0:
        return DEFAULT_CHANNELS_PER_DECADE
    return int(round((d.size - 1) / span))


def dw_to_dw_dlogdp(values, diameters_nm):
    """
    Convert per-channel concentration (dW) to dW/dlogDp.

    Parameters
    ----------
    values : array-like or DataFrame
        Per-channel concentration, any shape whose channel axis matches the
        diameters (#/cm3 for number, ug/m3 for mass).
    diameters_nm : array-like
        Channel midpoints (nm).

    Returns
    -------
    Same type as values
        values * channels_per_decade(diameters_nm).
    """
    return values * channels_per_decade(diameters_nm)
