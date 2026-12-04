"""Supplement Fig. S1."""

import revtex as rt
from style import BLUE, MIRROR_LINES, load, plt, save


def response(data):
    """Compare the stress spectra at matched viscosity and long mean free paths."""
    fig = plt.figure(figsize=(rt.SINGLE_COLUMN, 2.05))
    ax = fig.add_axes([0.16, 0.22, 0.80, 0.72])
    q = data["q_over_T"]
    ax.loglog(q, data["holographic"], color=BLUE, label="Holographic", zorder=3)
    for spectrum, (color, style, label) in zip(
        data["dirac"], MIRROR_LINES.values(), strict=True
    ):
        ax.loglog(q, spectrum, color=color, ls=style, label=label)
    ax.set(
        xlim=(0.02, 30),
        ylim=(1e-7, 3),
        xlabel=r"Wave number $q/T$",
        ylabel=r"$\mathcal{S}(q)/4\eta$",
    )
    ax.set_xticks([0.1, 1, 10], ["0.1", "1", "10"])
    ax.set_yticks([1e-6, 1e-4, 1e-2, 1])
    ax.minorticks_off()
    ax.legend(
        frameon=False,
        loc="lower left",
        fontsize=8,
        handlelength=2,
        borderaxespad=0.12,
        labelspacing=0.08,
    )
    save(fig, "response")


if __name__ == "__main__":
    response(load("response"))
