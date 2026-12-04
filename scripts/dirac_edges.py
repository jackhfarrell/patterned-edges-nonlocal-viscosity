"""Supplement Fig. S3."""

import revtex as rt
from style import load, plt, save


def dirac_edges(data):
    """Show the slip exponent at reflecting Dirac edges."""
    xi = data["xi_T"]
    fig = plt.figure(figsize=(rt.SINGLE_COLUMN, 1.9))
    ax = fig.add_axes([0.16, 0.22, 0.8, 0.72])
    for value in (1, 4):
        ax.axhline(value, color="0.65", lw=0.8, ls=":", zorder=0)
    labels = (r"$\theta=0$", r"$\pi/6$", r"$\pi/3$", r"$0.45\pi$")
    for color, label, exponent in zip(
        rt.trace_colors(4, "flare"), labels, data["exponent"], strict=True
    ):
        ax.semilogx(xi, exponent, color=color, label=label)
    ax.legend(
        loc="upper right",
        ncols=2,
        fontsize=9,
        handlelength=1.2,
        columnspacing=0.8,
        borderaxespad=0.2,
        labelspacing=0.12,
        facecolor="white",
        edgecolor="none",
        framealpha=1,
    )
    ax.set(
        xlim=(0.01, 10),
        ylim=(-1.2, 5.6),
        yticks=[-1, 0, 1, 2, 3, 4],
        xlabel=r"Correlation length $\xi T$",
        ylabel=r"$-\mathrm{d}\ln b/\mathrm{d}\ln T$",
    )
    ax.set_xticks([0.01, 0.1, 1, 10], ["0.01", "0.1", "1", "10"])
    ax.minorticks_off()
    save(fig, "dirac_edges")


if __name__ == "__main__":
    dirac_edges(load("dirac_edges"))
