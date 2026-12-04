"""Supplement Fig. S2."""

import revtex as rt
from style import BLUE, MIRROR_LINES, load, plt, save


def slip(data):
    """Temperature exponent of the slip length at mirror walls."""
    xi = data["xi_T"]
    fig = plt.figure(figsize=(rt.SINGLE_COLUMN, 1.9))
    ax = fig.add_axes([0.16, 0.22, 0.8, 0.72])
    for value in (1, 4):
        ax.axhline(value, color="0.65", lw=0.8, ls=":", zorder=0)
    ax.semilogx(xi, data["exponent"][0], color=BLUE, label="Holographic", zorder=3)
    for exponent, (color, style, label) in zip(
        data["exponent"][1:], MIRROR_LINES.values(), strict=True
    ):
        ax.semilogx(xi, exponent, color=color, ls=style, label=label)
    ax.legend(
        frameon=False,
        loc="upper right",
        handlelength=1.8,
        borderaxespad=0.2,
        bbox_to_anchor=(1.0, 0.86),
        labelspacing=0.3,
    )
    ax.set(
        xlim=(0.03, 1000),
        ylim=(-0.25, 4.75),
        yticks=[0, 1, 2, 3, 4],
        xlabel=r"Correlation length $\xi T$",
        ylabel=r"$-\mathrm{d}\ln b/\mathrm{d}\ln T$",
    )
    ax.set_xticks([0.1, 1, 10, 100, 1000], ["0.1", "1", "10", "100", "1000"])
    ax.minorticks_off()
    save(fig, "slip")


if __name__ == "__main__":
    slip(load("slip"))
