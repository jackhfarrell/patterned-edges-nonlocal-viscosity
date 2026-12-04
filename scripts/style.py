"""Colors, data loading and PDF output shared by the figure scripts."""

import numpy as np
import revtex as rt

from patterned_edges.paths import FIGURE_DATA, FIGURES, staged_file
from patterned_edges.response import MATCHED

# Set the backend and paper style before pyplot initializes
rt.apply_style()
import matplotlib.pyplot as plt

BLUE, ORANGE, GREEN, RED, PURPLE = rt.trace_colors(5)
MIRROR_LINES = {
    MATCHED: (ORANGE, "--", r"Dirac$^{*}$, $\ell_{\mathrm{mfp}}T=1/\pi$"),
    10: (GREEN, (0, (4, 2)), r"Dirac, $\ell_{\mathrm{mfp}}T=10$"),
    100: (RED, (0, (1.2, 2)), r"Dirac, $\ell_{\mathrm{mfp}}T=100$"),
}
OPEN = {"ls": "none", "mfc": "white", "mew": 1.1, "ms": 4.8, "zorder": 5}


def save(fig, name):
    """Fit the panel and labels to the page and write figures/<name>.pdf."""
    for ax in fig.axes:
        for spine in ax.spines.values():
            if spine.spine_type == "colorbar":
                continue
            spine.set_position(("outward", -spine.get_linewidth() / 2))
    if rt.fit_to_canvas(fig, pad=0.0) >= 5e-4:
        raise RuntimeError(f"{name}: margins missed the canvas")
    with staged_file(FIGURES / f"{name}.pdf") as temporary:
        fig.savefig(temporary)
    plt.close(fig)


def load(name):
    """Read the arrays that `patterned-edges figure-data` saved for one figure."""
    with np.load(FIGURE_DATA / f"{name}.npz", allow_pickle=False) as data:
        return dict(data)
