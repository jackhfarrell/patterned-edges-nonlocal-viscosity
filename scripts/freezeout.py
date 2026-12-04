"""Letter Fig. 2."""

import revtex as rt
from style import BLUE, MIRROR_LINES, PURPLE, load, plt, save

LONG_PATH_LINES = {ell: MIRROR_LINES[ell] for ell in (10, 100)}


def freezeout(data):
    """Show the Gaussian-wall exponent and the single-ripple slope against T/k."""
    fig = plt.figure(figsize=(rt.SINGLE_COLUMN, 3.0))
    top = fig.add_axes([0.17, 0.64, 0.79, 0.34])
    bottom = fig.add_axes([0.17, 0.11, 0.79, 0.38])

    xi = data["xi_T"]
    for value in (1, 4):
        top.axhline(value, color="0.65", lw=0.7, ls=":", zorder=0)
    top.semilogx(xi, data["exponent"][0], color=BLUE, label="Holographic", zorder=3)
    for exponent, (color, style, label) in zip(
        data["exponent"][1:], LONG_PATH_LINES.values(), strict=True
    ):
        top.semilogx(xi, exponent, color=color, ls=style, label=label)
    top.set(
        xlim=(0.03, 1000),
        ylim=(-0.20, 4.55),
        yticks=[0, 1, 2, 3, 4],
        xlabel=r"Correlation length $\xi T$",
        ylabel=r"$-\mathrm{d}\ln b/\mathrm{d}\ln T$",
    )
    top.set_xticks([0.1, 1, 10, 100, 1000], ["0.1", "1", "10", "100", "1000"])
    top.legend(
        loc="upper right",
        fontsize=8,
        handlelength=2,
        borderaxespad=0.15,
        borderpad=0.12,
        labelspacing=0.13,
        facecolor="white",
        edgecolor="none",
        framealpha=1,
    )

    t, tt = data["T_over_k"], data["asymptotic_T_over_k"]
    bottom.plot(
        tt, data["asymptotic_holographic"], color="0.55", lw=0.7, ls=":", zorder=1
    )
    bottom.plot(
        tt, data["asymptotic_free_mirror"], color="0.55", lw=0.7, ls=":", zorder=1
    )
    bottom.plot(t, data["activation_holographic"], color=BLUE, zorder=3)
    bottom.plot(t, data["activation_free_mirror"], color="0.25", lw=1.2)
    bottom.plot(t, data["activation_flat_edge"], color=PURPLE, ls="-.", lw=1.1)

    resolved = data["resolved_T_over_k"]
    shown = resolved <= 1 / 4
    bottom.plot(
        resolved[shown],
        data["activation_resolved"][shown],
        "o",
        mec=BLUE,
        ms=4.0,
        mew=1.0,
        mfc="white",
        ls="none",
        zorder=5,
    )

    bottom.text(0.012, 0.648, "Holographic", color=BLUE, fontsize=8, va="bottom")
    bottom.text(0.145, 0.575, "Flat Dirac edge", color=PURPLE, fontsize=8, va="bottom")
    bottom.text(0.168, 0.458, "Free mirror", color="0.25", fontsize=8, va="bottom")
    bottom.set(
        xlim=(0, 0.25),
        ylim=(0.30, 0.72),
        xlabel=r"Temperature $T/k$",
        ylabel=r"$\Delta_k/k$",
    )
    bottom.set_xticks(
        [0, 0.05, 0.1, 0.15, 0.2, 0.25], ["0", "0.05", "0.1", "0.15", "0.2", "0.25"]
    )
    bottom.set_yticks(
        [0.3, 0.4, 0.5, 0.6, data["alpha"].item()],
        ["0.3", "0.4", "0.5", "0.6", r"$\alpha$"],
    )

    top.text(0.035, 0.065, "(a)", transform=top.transAxes)
    bottom.text(0.965, 0.935, "(b)", transform=bottom.transAxes, ha="right", va="top")
    for ax in (top, bottom):
        ax.minorticks_off()
        ax.yaxis.set_label_coords(-0.135, 0.5)
    save(fig, "freezeout")


if __name__ == "__main__":
    freezeout(load("freezeout"))
