"""Letter Fig. 3 and Supplement Fig. S5."""

import revtex as rt
from style import BLUE, OPEN, ORANGE, PURPLE, load, plt, save


def walls(data):
    """Compare drag and electrical width for random and steep walls."""
    fig = plt.figure(figsize=(rt.SINGLE_COLUMN, 1.85))
    top = fig.add_axes([0.14, 0.23, 0.34, 0.73])
    bottom = fig.add_axes([0.66, 0.23, 0.33, 0.73])
    top.semilogx(data["random_curve_T"], data["random_heat_curve"], color=BLUE)
    top.axhline(data["random_charge_curve"][0], color=ORANGE)
    top.semilogx(data["random_T"], data["random_charge"], "s", mec=ORANGE, **OPEN)
    top.semilogx(data["random_T"], data["random_heat"], "o", mec=BLUE, **OPEN)
    top.text(
        0.086,
        1.04,
        r"Charge, $\delta_J/\delta_J^{\rm cl}$",
        color=ORANGE,
        va="bottom",
        fontsize=8,
    )
    top.text(
        1.9,
        0.04,
        "Heat,\n" r"$b_{\rm visc}/b$",
        color=BLUE,
        ha="right",
        va="bottom",
        fontsize=8,
        linespacing=1.1,
    )
    top.set(
        xlim=(0.08, 2),
        ylim=(-0.06, 1.32),
        xlabel=r"Temperature $\xi T$",
        ylabel="Relative to classical",
    )
    top.set_xticks([0.1, 0.3, 1], ["0.1", "0.3", "1"])
    top.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
    ka = data["classical_ka"]
    bottom.plot(ka, data["classical_stokes"], color="0.35", ls="--")
    bottom.plot(ka, data["classical_ohmic"], color=ORANGE)
    for kT, color, marker in ((2, BLUE, "o"), (6, PURPLE, "D")):
        selected = data["steep_k_over_T"] == kT
        x = data["steep_ka"][selected]
        heat = data["steep_heat"][selected]
        bottom.plot(x, heat, color=color, lw=0.7, zorder=1)
        bottom.plot(x, heat, marker, mec=color, **OPEN)
        bottom.plot(
            x,
            data["steep_charge"][selected],
            "s" if kT == 2 else "D",
            mec=ORANGE,
            ls="none",
            mfc="none",
            mew=1.0,
            ms=5.2 if kT == 2 else 3.4,
            zorder=5,
        )
    bottom.text(0.40, 1.62, "Stokes", color="0.35", ha="center", fontsize=8)
    bottom.text(0.02, 2.22, r"Heat, $k=2T$", color=BLUE, fontsize=8)
    bottom.text(0.02, 1.96, r"Heat, $k=6T$", color=PURPLE, fontsize=8)
    bottom.text(0.02, 0.66, "Charge", color=ORANGE, fontsize=8)
    bottom.set(
        xlim=(0, 0.95),
        ylim=(0.42, 2.5),
        yticks=[0.5, 1, 1.5, 2],
        xticks=[0, 0.4, 0.8],
        xlabel=r"Peak slope $ka$",
        ylabel="Relative to second order",
    )
    for ax, panel, y, va in (
        (top, "(a)", 0.96, "top"),
        (bottom, "(b)", 0.04, "bottom"),
    ):
        ax.yaxis.label.set_fontsize(9)
        ax.minorticks_off()
        ax.text(0.95, y, panel, transform=ax.transAxes, ha="right", va=va)
    bottom.yaxis.label.set_y(0.46)

    save(fig, "walls")


if __name__ == "__main__":
    walls(load("walls"))
