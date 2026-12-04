"""Supplement Fig. S4."""

import revtex as rt
from style import BLUE, ORANGE, load, plt, save


def wall_axion_drag(data):
    """Use the straight strip to subtract wall drag at each temperature."""
    temperature = data["T_over_k"]

    fig = plt.figure(figsize=(rt.SINGLE_COLUMN, 3.55))
    top = fig.add_axes([0.19, 0.56, 0.77, 0.41])
    bottom = fig.add_axes([0.19, 0.11, 0.77, 0.39], sharex=top)
    top.plot(
        temperature, data["normalized_total"], "-s", color="0.25", mfc="white", ms=4
    )
    top.plot(
        temperature,
        data["normalized_straight"],
        "--^",
        color=ORANGE,
        mfc="white",
        ms=4.5,
    )
    top.plot(
        temperature, data["normalized_excess"], "-o", color=BLUE, mfc="white", ms=4
    )
    top.text(0.086, 0.060, "Rippled wall", color="0.25", ha="center")
    top.text(0.0785, 0.027, "Straight wall", color=ORANGE, ha="left")
    top.text(0.099, 0.017, "Excess", color=BLUE, ha="left")
    top.set(ylim=(0, 0.094), ylabel=r"$\Gamma/(\eta a^2 k^3)$")
    top.set_yticks([0, 0.03, 0.06, 0.09], ["0", "0.03", "0.06", "0.09"])
    top.tick_params(labelbottom=False)

    midpoint = data["midpoint_T_over_k"]
    bottom.axhline(0.5, color="0.5", linestyle=":", linewidth=0.9, zorder=0)
    bottom.text(0.0765, 0.5011, "Dirac threshold", color="0.35", va="bottom")
    bottom.plot(
        midpoint,
        data["activation_mirror"],
        "--o",
        color="0.30",
        ms=6.4,
        mfc="white",
        label="Mirror",
    )
    bottom.plot(
        midpoint,
        data["activation_excess"],
        "-+",
        color=BLUE,
        ms=5.5,
        mew=1.2,
        label="Wall axion",
    )
    bottom.legend(
        loc="upper right",
        frameon=False,
        fontsize=9,
        handlelength=1.6,
        borderaxespad=0.35,
        labelspacing=0.23,
    )
    bottom.set(
        xlim=(0.075, 0.114),
        ylim=(0.489, 0.535),
        xlabel=r"Temperature $T/k$",
        ylabel=r"$\Delta_{\rm ex}/k$",
    )
    bottom.set_xticks([0.08, 0.09, 0.10, 0.11], ["0.08", "0.09", "0.10", "0.11"])
    bottom.set_yticks(
        [0.49, 0.50, 0.51, 0.52, 0.53], ["0.49", "0.50", "0.51", "0.52", "0.53"]
    )
    top.text(0.025, 0.94, "(a)", transform=top.transAxes, va="top")
    bottom.text(0.97, 0.06, "(b)", transform=bottom.transAxes, ha="right")
    for ax in (top, bottom):
        ax.yaxis.set_label_coords(-0.17, 0.5)
    save(fig, "wall-axion-drag")


if __name__ == "__main__":
    wall_axion_drag(load("wall-axion-drag"))
