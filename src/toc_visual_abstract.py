"""
Visual abstract (TOC graphic) for the instrument paper (ES&T Air, v6).

Purpose:
    Draws the visual abstract at its published size, 3.25 x 1.75 in, the ACS
    limit for TOC/abstract graphics. The left half is a schematic floor plan of
    the manufactured house: smoke from the barrel enters the garage through the
    open overhead door, passes the garage-to-house door, and reaches the
    Morning Room before Bedroom 2, the two instrument locations. The right half
    shows how three co-located instrument classes report the same smoke peak:
    the photometer reads highest, the optical particle counter's count dips at
    the peak (coincidence loss), and the low-cost sensor flattens at its
    ceiling (saturation). The curves are invented shapes that follow the
    behavior reported in Section 3.2, not measured data, so the graphic does
    not repeat Figure 2. Instrument classes, not model names, keep the graphic
    clear of the ACS rule on trademarked products.

    Coordinates follow the original SVG drawing: 100 units = 1 inch, origin at
    the top-left corner, y increasing downward, so 1 unit = 0.72 pt. House
    geometry is in feet (garage 18 x 23 ft, house 56 x 27 ft) at 2.15 units/ft,
    traced from manuscript Figure 1 and simplified (no fixtures, windows or door
    swings) so the graphic does not repeat Figure 1.

    ACS rules applied: sans serif text no smaller than 6 pt; no logos, products
    or people; original artwork. Room colors are the project location colors
    (project_style.LOCATION_COLORS), so the rooms match the instrument figures.

Outputs (output_figures from data_config.json):
    YYYY-MM-DD_toc_visual_abstract.pdf, .png (600 dpi) and .tif (600 dpi)

Usage:
    python src/toc_visual_abstract.py [--overwrite]

Author: Nathan Lima
Created: 2026-12-27
Update log:
    2026-12-27: Ported from general_utils/wui_iaq/floorplan.py (SVG writer) to
        matplotlib in the journal style. The garage's top wall now has the
        overhead door opening (1.9 to 11.0 ft from the garage's left wall,
        Figure 1), with the barrel above it, so smoke no longer crosses a wall.
        Room labels added; Morning Room fill uses the project vermillion.
        Smoke arrows opaque; TIF saved as RGB.
    2026-12-27: Right half added: schematic responses of a photometer, an
        optical particle counter and a low-cost sensor to one smoke peak,
        linked to the Morning Room by an arrow.
    2026-12-27: TIF rendered in memory and written once (Windows OSError 22
        when reopening the just-written file).
    2026-12-27: Placeholder layout engine set explicitly, which stops the
        constrained-layout warning at save; duplicate file names no longer printed.
"""

import argparse
import io
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, PathPatch, Polygon, Rectangle  # noqa: E402
from matplotlib.path import Path as MplPath  # noqa: E402
from PIL import Image  # noqa: E402

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))
from src.data_paths import get_common_file  # noqa: E402
from src.project_style import LOCATION_COLORS, dated_stem, journal_style, save_pdf_png  # noqa: E402

# ==============================================================================
# CANVAS AND GEOMETRY
# ==============================================================================

CANVAS_W, CANVAS_H = 325.0, 175.0  # units; 100 units = 1 in
FIG_W_IN, FIG_H_IN = CANVAS_W / 100.0, CANVAS_H / 100.0
UNIT_PT = 0.72  # 1 unit = 0.01 in = 0.72 pt

S = 2.15  # units per foot
X_GARAGE = 12.0  # garage left wall
X_HOUSE = X_GARAGE + 18.0 * S  # garage right wall = house left wall
Y_HOUSE = 68.0  # house top wall

# Overhead garage door opening and barrel position, from manuscript Figure 1
GD0, GD1 = X_GARAGE + 1.9 * S, X_GARAGE + 11.0 * S
BX, BY = X_GARAGE + 8.0 * S, Y_HOUSE - 21.0

WALL_COLOR = "#374151"
OUTER_W = 1.6 * UNIT_PT  # pt
INNER_W = 1.0 * UNIT_PT
SMOKE_COLOR = "#9499A4"  # #6B7280 at 72 % over white, opaque so arrowheads show no doubled outline
PLUME_COLOR = "#9CA3AF"
GARAGE_FILL = "#E5E7EB"
ROOM_ALPHA = 0.30
LABEL_PT = 7  # ACS: 8 pt preferred, 6 pt minimum


def hx(ft):
    """House x in units (0 ft = house left wall, 56 ft = right wall)."""
    return X_HOUSE + ft * S


def hy(ft):
    """House y in units (0 ft = house top wall, 27 ft = bottom wall)."""
    return Y_HOUSE + ft * S


def bezier_path(start, segments, close=False):
    """
    Build a matplotlib Path from SVG-style segments.

    Parameters
    ----------
    start : tuple
        (x, y) of the first point (SVG 'M').
    segments : list
        Each item is ('C', c1, c2, p) for a cubic Bezier or ('L', p) for a line.
    close : bool
        Close the path (SVG 'Z').

    Returns
    -------
    matplotlib.path.Path
    """
    verts, codes = [start], [MplPath.MOVETO]
    for seg in segments:
        if seg[0] == "C":
            verts += [seg[1], seg[2], seg[3]]
            codes += [MplPath.CURVE4] * 3
        else:
            verts.append(seg[1])
            codes.append(MplPath.LINETO)
    if close:
        verts.append(start)
        codes.append(MplPath.CLOSEPOLY)
    return MplPath(verts, codes)


# ==============================================================================
# FLOOR PLAN
# ==============================================================================

# Wall segments in units: (x1, y1, x2, y2, width_pt)
def _walls():
    o, i = OUTER_W, INNER_W
    w = [
        # Garage: top wall with the overhead door opening, left and bottom walls
        (X_GARAGE, hy(1), GD0, hy(1), o),
        (GD1, hy(1), hx(0), hy(1), o),
        (X_GARAGE, hy(1), X_GARAGE, hy(24), o),
        (X_GARAGE, hy(24), hx(0), hy(24), o),
        # House outer walls
        (hx(0), hy(0), hx(56), hy(0), o),
        (hx(56), hy(0), hx(56), hy(27), o),
        (hx(0), hy(27), hx(56), hy(27), o),
        # Garage-to-house wall with the door into the Utility Room (7.2 to 10.2 ft)
        (hx(0), hy(0), hx(0), hy(7.2), o),
        (hx(0), hy(10.2), hx(0), hy(27), o),
        # Sealed-off fireplace
        (hx(0), hy(23.5), hx(3.5), hy(27), i),
        # Utility Room and linen closet
        (hx(2.4), hy(0), hx(2.4), hy(3.0), i),
        (hx(2.4), hy(3.0), hx(5.5), hy(3.0), i),
        (hx(5.5), hy(0), hx(5.5), hy(11.5), i),
        (hx(0), hy(11.5), hx(0.6), hy(11.5), i),
        (hx(3.6), hy(11.5), hx(5.5), hy(11.5), i),
        # Bathroom 1
        (hx(5.5), hy(11.5), hx(13.8), hy(11.5), i),
        (hx(13.8), hy(0), hx(13.8), hy(7.5), i),
        (hx(13.8), hy(10.3), hx(13.8), hy(11.5), i),
        # Bedroom 1 and walk-in closet
        (hx(13.8), hy(11.5), hx(13.8), hy(20.0), i),
        (hx(26.5), hy(0), hx(26.5), hy(12.0), i),
        (hx(13.8), hy(15.5), hx(15.8), hy(15.5), i),
        (hx(18.5), hy(15.5), hx(29.0), hy(15.5), i),
        (hx(13.8), hy(20.0), hx(20.5), hy(20.0), i),
        (hx(20.5), hy(15.5), hx(20.5), hy(20.0), i),
        # Pantry
        (hx(23.5), hy(15.5), hx(23.5), hy(18.5), i),
        (hx(20.5), hy(18.5), hx(21.2), hy(18.5), i),
        # Bedroom 2 (door on its left wall, 10.6 to 14.0 ft)
        (hx(41.5), hy(0), hx(41.5), hy(10.6), i),
        (hx(41.5), hy(14.0), hx(41.5), hy(14.5), i),
        (hx(41.5), hy(14.5), hx(51.5), hy(14.5), i),
        (hx(51.5), hy(0), hx(51.5), hy(1.0), i),
        (hx(51.5), hy(3.6), hx(51.5), hy(14.5), i),
        # Walk-in closets 2 and 3
        (hx(51.5), hy(7.0), hx(56.0), hy(7.0), i),
        (hx(51.5), hy(14.5), hx(52.5), hy(14.5), i),
        (hx(55.0), hy(14.5), hx(56.0), hy(14.5), i),
        # Hall bathroom and HVAC
        (hx(41.0), hy(18.2), hx(41.0), hy(27.0), i),
        (hx(41.0), hy(18.2), hx(44.0), hy(18.2), i),
        (hx(41.0), hy(20.8), hx(44.0), hy(20.8), i),
        (hx(46.5), hy(18.2), hx(46.5), hy(27.0), i),
    ]
    return w


def _plume(ax):
    """Smoke plume from the barrel through the overhead door, fading with distance."""
    path = bezier_path(
        (BX - 1.5, BY + 2.5),
        [
            ("C", (BX - 5, BY + 12), (GD0 + 3, hy(1) - 4), (GD0 + 2, hy(1) + 2)),
            ("C", (GD0 + 1, hy(6)), (X_GARAGE + 6 * S, hy(11)), (hx(0) - 1.5, hy(9.8))),
            ("L", (hx(0) - 1.5, hy(7.6))),
            ("C", (hx(-4), hy(5)), (GD1, hy(3)), (GD1 - 1, hy(1) - 1)),
            ("C", (GD1 - 2, hy(1) - 6), (BX + 5, BY + 10), (BX + 1.5, BY + 2.5)),
        ],
        close=True,
    )
    clip = PathPatch(path, facecolor="none", edgecolor="none")
    ax.add_patch(clip)
    # Diagonal opacity ramp (0.45 at the barrel to 0.06 at the far end), clipped
    # to the plume outline; matches the gradient of the original SVG.
    x0, y0 = path.vertices.min(axis=0)
    x1, y1 = path.vertices.max(axis=0)
    n = 200
    gx, gy = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n))
    t = np.clip((gx + gy) / 2.0, 0, 1)
    alpha = np.interp(t, [0, 0.65, 1], [0.45, 0.22, 0.06])
    rgba = np.zeros((n, n, 4))
    rgba[..., :3] = to_rgb(PLUME_COLOR)
    rgba[..., 3] = alpha
    im = ax.imshow(rgba, extent=(x0, x1, y1, y0), origin="upper", zorder=1, interpolation="bilinear")
    im.set_clip_path(clip)


def _smoke_arrows(ax, ox, oy, b2x, b2y):
    """Smoke transport arrows: main path to Bedroom 2, branch to the Morning Room."""
    stem = bezier_path(
        (BX, BY + 3.8),
        [
            ("C", (BX + 0.5, hy(5.0)), (hx(-6.0), hy(8.7)), (hx(0.0), hy(8.7))),
            ("C", (hx(1.9), hy(8.8)), (hx(2.1), hy(10.0)), (hx(2.1), hy(11.8))),
            ("C", (hx(2.1), hy(17.5)), (hx(6.5), hy(22.5)), (hx(13.5), hy(22.6))),
            ("L", (hx(29.5), hy(22.6))),
            ("C", (hx(35.5), hy(22.6)), (hx(36.8), hy(18.5)), (hx(37.5), hy(15.2))),
            ("C", (hx(38.1), hy(12.6)), (hx(39.4), hy(12.3)), (hx(41.5), hy(12.3))),
            ("C", (hx(43.8), hy(12.3)), (hx(44.5), hy(10.0)), (b2x - 2.8, b2y + 1.6)),
        ],
    )
    branch = bezier_path(
        (hx(8.6), hy(21.4)),
        [("C", (hx(10.8), hy(22.6)), (hx(12.2), hy(23.8)), (ox - 3.0, oy - 0.3))],
    )
    for p in (stem, branch):
        ax.add_patch(
            FancyArrowPatch(
                path=p,
                arrowstyle="-|>,head_length=0.45,head_width=0.25",
                mutation_scale=6,
                lw=1.35 * UNIT_PT,
                color=SMOKE_COLOR,
                shrinkA=0,
                shrinkB=0,
                capstyle="round",
                zorder=4,
            )
        )


def draw_floorplan(ax):
    """
    Draw the schematic floor plan, smoke path and instrument locations.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes in canvas units (x 0 to 325, y 0 to 175 downward).

    Returns
    -------
    dict
        Canvas positions of the 'morning_room' and 'bedroom2' instrument dots,
        for the instrument panel to connect to.
    """
    mr_color = LOCATION_COLORS["morning_room"]
    b2_color = LOCATION_COLORS["bedroom2"]

    # Room fills (under the walls)
    ax.add_patch(Rectangle((X_GARAGE, hy(1)), 18 * S, 23 * S, facecolor=GARAGE_FILL, edgecolor="none", zorder=0))
    ax.add_patch(Rectangle((hx(13.8), hy(20.0)), 7.2 * S, 7.0 * S, facecolor=mr_color, alpha=ROOM_ALPHA,
                           edgecolor="none", zorder=0))
    ax.add_patch(Rectangle((hx(41.5), hy(0.0)), 10.0 * S, 14.5 * S, facecolor=b2_color, alpha=ROOM_ALPHA,
                           edgecolor="none", zorder=0))
    ax.add_patch(Polygon([(hx(0), hy(23.5)), (hx(3.5), hy(27)), (hx(0), hy(27))], facecolor=GARAGE_FILL,
                         edgecolor="none", zorder=0))

    _plume(ax)

    for x1, y1, x2, y2, lw in _walls():
        ax.plot([x1, x2], [y1, y2], color=WALL_COLOR, lw=lw, solid_capstyle="projecting", zorder=2)

    # Barrel
    ax.add_patch(Circle((BX, BY), 3.6, facecolor=PLUME_COLOR, edgecolor=WALL_COLOR, lw=1.0 * UNIT_PT, zorder=3))
    ax.add_patch(Circle((BX, BY), 2.2, facecolor="none", edgecolor=WALL_COLOR, lw=0.5 * UNIT_PT, alpha=0.6,
                        zorder=3))

    ox, oy = hx(15.2), hy(24.2)
    b2x, b2y = hx(46.8), hy(7.4)
    _smoke_arrows(ax, ox, oy, b2x, b2y)

    # Instrument locations, drawn over the arrows
    ax.add_patch(Circle((ox, oy), 2.6, facecolor=mr_color, edgecolor="none", zorder=5))
    ax.add_patch(Circle((b2x, b2y), 2.6, facecolor=b2_color, edgecolor="none", zorder=5))

    # Labels: inside the garage; the two rooms are too small for text at 7 pt,
    # so their labels sit just outside the house next to the fill.
    ax.text(X_GARAGE + 9 * S, hy(14), "Garage", ha="center", va="center", fontsize=LABEL_PT, color=WALL_COLOR)
    ax.text(hx(17.4), hy(27) + 3.0, "Morning Room", ha="center", va="top", fontsize=LABEL_PT, color=mr_color)
    ax.text(hx(46.5), hy(0) - 3.0, "Bedroom 2", ha="center", va="bottom", fontsize=LABEL_PT, color=b2_color)

    return {"morning_room": (ox, oy), "bedroom2": (b2x, b2y)}



# ==============================================================================
# INSTRUMENT RESPONSES (schematic)
# ==============================================================================

# Plot box in canvas units (x right, y down)
PLOT_X0, PLOT_X1 = 196.0, 318.0
PLOT_Y0, PLOT_Y1 = 18.0, 140.0

# One line style per instrument class, so the panel reads in greyscale
RESPONSES = [
    # key, label, color, linestyle
    ("photometer", "photometer", "#009E73", "-"),
    ("opc", "optical particle\ncounter", "#CC79A7", "--"),
    ("lowcost", "low-cost\nsensor", "#000000", "-."),
]


def response_curves(n=600):
    """
    Invented, unitless responses to one smoke peak.

    The shapes follow Section 3.2 only qualitatively: the photometer reads
    highest; the optical particle counter follows the Poisson coincidence form
    n exp(-k n), so its count dips while the concentration peaks; the low-cost
    sensor follows a soft minimum that flattens at its ceiling.

    Returns
    -------
    t : numpy.ndarray
        Time, 0 to 1.
    curves : dict
        Response per key of RESPONSES, all positive for a log axis.
    """
    t = np.linspace(0, 1, n)
    rise = 1.0 / (1.0 + np.exp(-(t - 0.20) / 0.022))
    decay = np.exp(-np.clip(t - 0.27, 0, None) / 0.25)
    g = rise * decay  # smoke peak, maximum near 1 at t = 0.27
    floor = 0.006
    photometer = 3.0 * g + 2.5 * floor
    opc = 0.35 * g * np.exp(-3.5 * g) + floor
    lin = 1.2 * g
    ceiling = 0.5
    lowcost = lin / (1.0 + (lin / ceiling) ** 8) ** (1.0 / 8.0) + 1.6 * floor
    return t, {"photometer": photometer, "opc": opc, "lowcost": lowcost}


def draw_responses(fig, ax_canvas, dots):
    """
    Draw the schematic response panel and the arrow from the Morning Room.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
    ax_canvas : matplotlib.axes.Axes
        Full-figure axes in canvas units (for the connecting arrow).
    dots : dict
        Instrument dot positions from draw_floorplan.
    """
    left = PLOT_X0 / CANVAS_W
    width = (PLOT_X1 - PLOT_X0) / CANVAS_W
    bottom = 1.0 - PLOT_Y1 / CANVAS_H
    height = (PLOT_Y1 - PLOT_Y0) / CANVAS_H
    ax = fig.add_axes([left, bottom, width, height])

    t, curves = response_curves()
    for key, label, color, ls in RESPONSES:
        ax.plot(t, curves[key], color=color, ls=ls, lw=1.0)
    ax.set_yscale("log")
    ax.set_xlim(0, 1)
    ax.set_ylim(0.003, 8.0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.minorticks_off()
    ax.set_xlabel("Time", fontsize=LABEL_PT, labelpad=2)
    ax.set_ylabel("Concentration", fontsize=LABEL_PT, labelpad=2)

    # Direct labels, each placed where its curve has room
    i_ph = np.searchsorted(t, 0.42)
    ax.text(0.44, curves["photometer"][i_ph] * 1.5, "photometer", color="#009E73",
            fontsize=LABEL_PT, ha="left", va="bottom")
    i_lc = np.searchsorted(t, 0.31)
    ax.text(0.31, curves["lowcost"][i_lc] / 2.0, "low-cost\nsensor", color="#000000",
            fontsize=LABEL_PT, ha="left", va="top", linespacing=0.95)
    i_op = np.searchsorted(t, 0.27)
    ax.text(0.31, curves["opc"][i_op] / 1.6, "optical particle\ncounter", color="#CC79A7",
            fontsize=LABEL_PT, ha="left", va="top", linespacing=0.95)

    # Arrow: the instruments sat together in the Morning Room
    start = (hx(17.4) + 36.0, hy(27) + 7.0)  # just right of the "Morning Room" label
    end = (PLOT_X0 - 3.0, PLOT_Y1 - 14.0)
    ax_canvas.add_patch(
        FancyArrowPatch(
            start, end,
            connectionstyle="arc3,rad=0.25",
            arrowstyle="-|>,head_length=0.45,head_width=0.25",
            mutation_scale=6,
            lw=1.0 * UNIT_PT,
            color=WALL_COLOR,
            shrinkA=0,
            shrinkB=0,
            zorder=6,
        )
    )
    return ax

# ==============================================================================
# FIGURE
# ==============================================================================


def make_figure():
    """Return the visual abstract figure at 3.25 x 1.75 in and the dot positions."""
    fig = plt.figure(figsize=(FIG_W_IN, FIG_H_IN))
    # Exact canvas. The explicit placeholder engine stays set; layout=None lets
    # savefig fall back to the journal style's constrained layout, which warns
    # on axes placed with add_axes.
    fig.set_layout_engine("none")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, CANVAS_W)
    ax.set_ylim(CANVAS_H, 0)  # y downward, as in the SVG coordinates
    ax.set_aspect("equal")
    ax.axis("off")
    dots = draw_floorplan(ax)
    draw_responses(fig, ax, dots)
    return fig, dots



def save_rgb_tif(fig, path, dpi=600, overwrite=False):
    """
    Save the figure as an RGB TIF in one write.

    ACS asks for an RGB TIF; Agg renders RGBA. Rendering to memory and writing
    the file once avoids reopening a just-written file, which Windows can
    refuse (OSError 22) while another process still holds it.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
    path : Path
        Output .tif path.
    dpi : int
        Raster resolution (at least 600).
    overwrite : bool
        If False, an existing file raises FileExistsError.

    Returns
    -------
    Path
    """
    path = Path(path)
    if dpi < 600:
        raise ValueError(f"dpi={dpi} is under the 600 dpi floor.")
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists. Rerun with --overwrite to replace it.")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi)
    buf.seek(0)
    with Image.open(buf) as im:
        rgb = im.convert("RGB")
    path.parent.mkdir(parents=True, exist_ok=True)
    rgb.save(path, format="TIFF", dpi=(dpi, dpi), compression="tiff_lzw")
    return path


def main():
    """Draw the visual abstract and save PDF, PNG and TIF at 600 dpi."""
    parser = argparse.ArgumentParser(description="Visual abstract (TOC graphic), instrument paper.")
    parser.add_argument("--overwrite", action="store_true", help="replace files already written today")
    args = parser.parse_args()

    out_dir = get_common_file("output_figures")
    stem = dated_stem(out_dir, "toc_visual_abstract")
    with journal_style():
        fig, dots = make_figure()
        # Methods:
        # 1. Floor plan traced from manuscript Figure 1 at 2.15 units/ft, simplified to walls only.
        # 2. Smoke path drawn through the overhead garage door, garage-to-house door and room doorways.
        # 3. Instrument locations: Morning Room and Bedroom 2, in the project location colors.
        # 4. Responses: invented curves on a log axis (no data); coincidence form n*exp(-k*n) for the counter.
        tif = save_rgb_tif(fig, stem.with_suffix(".tif"), overwrite=args.overwrite)
        written = save_pdf_png(fig, stem, overwrite=args.overwrite)
    print(f"[fig] {tif.name}")
    print(f"Instrument dots (canvas units): {dots}")


if __name__ == "__main__":
    main()
