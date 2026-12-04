"""RevTeX fonts and margins at a fixed column width."""

from __future__ import annotations

import os
from pathlib import Path

SINGLE_COLUMN = 3.375


def apply_style(
    font_pt: float = 10.0,
    tick_pt: float = 10.0,
    dpi: int = 720,
    usetex: bool = True,
    cache_dir: str | os.PathLike | None = None,
) -> None:
    """Set the fonts and physical sizes used in the paper figures.

    Matplotlib caches into cache_dir only if this runs before Matplotlib is imported.
    """
    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        os.environ.setdefault("XDG_CACHE_HOME", str(cache_dir))
        os.environ.setdefault("MPLCONFIGDIR", str(cache_dir / "matplotlib"))
    os.environ.setdefault("MPLBACKEND", "Agg")

    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "figure.dpi": dpi,
            "savefig.dpi": dpi,
            "text.usetex": usetex,
            "axes.unicode_minus": False,
            "font.size": font_pt,
            "axes.labelsize": font_pt,
            "axes.titlesize": font_pt,
            "xtick.labelsize": tick_pt,
            "ytick.labelsize": tick_pt,
            "legend.fontsize": font_pt,
            "legend.title_fontsize": font_pt,
            "figure.titlesize": font_pt,
            "figure.labelsize": font_pt,
            "font.family": "serif",
            "font.serif": ["Computer Modern Roman", "CMU Serif", "DejaVu Serif"],
            "mathtext.fontset": "cm",
            "lines.linewidth": 1.5,
            "axes.prop_cycle": mpl.cycler(color=trace_colors(10)),
            "axes.linewidth": 0.7,
            "axes.spines.left": True,
            "axes.spines.right": True,
            "axes.spines.top": True,
            "axes.spines.bottom": True,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.bottom": True,
            "xtick.top": False,
            "ytick.left": True,
            "ytick.right": False,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            # Keep the PDF at the specified column width
            "savefig.bbox": "standard",
            "savefig.pad_inches": 0.0,
        }
    )


def trace_colors(n: int, name: str = "muted"):
    """Sample Seaborn's muted palette for distinct curves or flare and rocket for ordered ones."""
    import seaborn as sns

    if name not in ("muted", "flare", "rocket"):
        raise ValueError(f"unsupported trace palette: {name!r}")
    return sns.color_palette(name, n_colors=n)


def _movable(ax) -> bool:
    """Only top-level axes move, since insets already follow their parents."""
    loc = ax.get_axes_locator()
    return loc is None or type(loc).__name__ != "_TransformedBoundsLocator"


def fit_to_canvas(
    fig, pad: float = 0.0, max_iter: int = 10, tol: float = 5e-4
) -> float:
    """Fit the axes within the fixed page size and return the remaining margin error in inches."""
    fig.canvas.draw()
    fw, fh = fig.get_size_inches()
    renderer = fig.canvas.get_renderer()
    movable = [ax for ax in fig.axes if _movable(ax)]
    residual = float("inf")
    for _ in range(max_iter):
        tb = fig.get_tightbbox(renderer)
        residual = max(
            abs(tb.x0 - pad),
            abs(fw - tb.x1 - pad),
            abs(tb.y0 - pad),
            abs(fh - tb.y1 - pad),
        )
        if residual < tol:
            break
        sx = (fw - 2 * pad) / (tb.x1 - tb.x0)
        sy = (fh - 2 * pad) / (tb.y1 - tb.y0)
        for ax in movable:
            p = ax.get_position()
            nx0 = (pad + (p.x0 * fw - tb.x0) * sx) / fw
            nx1 = (pad + (p.x1 * fw - tb.x0) * sx) / fw
            ny0 = (pad + (p.y0 * fh - tb.y0) * sy) / fh
            ny1 = (pad + (p.y1 * fh - tb.y0) * sy) / fh
            ax.set_position([nx0, ny0, nx1 - nx0, ny1 - ny0])
        fig.canvas.draw()
    return residual
