"""Supplement Fig. S6."""

import revtex as rt
from style import BLUE, OPEN, ORANGE, PURPLE, load, plt, save


def resolved(data):
    """Compare resolved charged strips with the clean response."""
    k = data["resolved_k_over_T"]
    fig = plt.figure(figsize=(rt.SINGLE_COLUMN, 3.4))
    top = fig.add_axes([0.16, 0.60, 0.8, 0.37])
    bottom = fig.add_axes([0.16, 0.11, 0.8, 0.37])
    top.axhline(data["curve_incoherent"][0], color=ORANGE)
    top.plot(data["curve_k_over_T"], data["curve_drift"], color=BLUE)
    top.plot(k, data["resolved_incoherent"], "s", mec=ORANGE, **OPEN)
    top.plot(k, data["resolved_drift"], "o", mec=BLUE, **OPEN)
    top.text(17.0, 0.90, "Incoherent current", color=ORANGE, ha="right", va="top")
    top.text(6.2, 0.33, "Drift", color=BLUE, ha="left", va="bottom")
    top.set(
        xlim=(0, 17.5),
        ylim=(-0.06, 1.14),
        xticks=[0, 4, 8, 12, 16],
        xlabel=r"Wave number $k/T$",
        ylabel="Relative to classical",
    )
    top.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
    for j, (color, marker, wave, x, y) in enumerate(
        ((BLUE, "o", 8, 1.06, 0.42), (PURPLE, "s", 16, 1.30, 0.068))
    ):
        bottom.semilogy(
            data["density_curve_temperature"],
            data["density_curve_resistance"][j],
            color=color,
        )
        bottom.semilogy(
            data["density_resolved_temperature"],
            data["density_resolved_resistance"][j],
            marker,
            mec=color,
            **OPEN,
        )
        bottom.text(x, y, rf"$k={wave}T_0$", color=color)
    bottom.axvline(data["crossing"].item(), color="0.55", ls=":", lw=0.9, zorder=0)
    bottom.set(
        xlim=(0.97, 2.03),
        ylim=(0.02, 5),
        xticks=[1, 1.25, 1.5, 1.75, 2],
        xlabel=r"Temperature $T/T_0$",
        ylabel=r"$r_k/(g_F^2a^2T_0^3)$",
    )
    bottom.set_xticks([1, 1.25, 1.5, 1.75, 2], ["1", "1.25", "1.5", "1.75", "2"])
    bottom.set_yticks([0.1, 1], ["0.1", "1"])
    bottom.minorticks_off()
    top.text(0.03, 0.06, "(a)", transform=top.transAxes)
    bottom.text(0.97, 0.06, "(b)", transform=bottom.transAxes, ha="right")
    for ax in (top, bottom):
        ax.yaxis.set_label_coords(-0.13, 0.5)
    save(fig, "resolved")


if __name__ == "__main__":
    resolved(load("resolved"))
