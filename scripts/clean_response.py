"""Letter Fig. 1."""

import numpy as np
import revtex as rt
from style import BLUE, MIRROR_LINES, load, plt, save

LONG_PATH_LINES = {ell: MIRROR_LINES[ell] for ell in (10, 100)}


def clean_response(data):
    """Show the metric profile and compare the stress spectrum with the ripple inverse."""
    fig = plt.figure(figsize=(rt.SINGLE_COLUMN, 3.35))
    coarse = fig.add_axes([0.17, 0.71, 0.29, 0.22])
    fine = fig.add_axes([0.50, 0.71, 0.29, 0.22])
    scale = fig.add_axes([0.83, 0.71, 0.031, 0.22])
    ax = fig.add_axes([0.17, 0.12, 0.79, 0.43])

    depth, along = data["depth"], data["along"]
    for panel, wave, field in zip(
        (coarse, fine), data["profile_waves"], data["field"], strict=True
    ):
        mesh = panel.pcolormesh(
            along,
            depth,
            field,
            cmap="RdBu_r",
            vmin=-1,
            vmax=1,
            shading="auto",
            rasterized=True,
        )
        panel.set(
            ylim=(1, 0),
            xlim=(0, along[-1]),
            xticks=[0, 1, 2],
            yticks=[0, 1],
            title=rf"$q/T={wave}$",
            xlabel=r"$xT$",
        )
    coarse.set_ylabel(r"$z/z_h$")
    fine.tick_params(labelleft=False)
    fig.colorbar(mesh, cax=scale, ticks=[-1, 0, 1], label="Metric modulation")

    q = data["q_over_T"]
    ax.loglog(q, data["holographic"], color=BLUE, label="Holographic", zorder=3)
    for spectrum, (color, style, label) in zip(
        data["dirac"], LONG_PATH_LINES.values(), strict=True
    ):
        ax.loglog(q, spectrum, color=color, ls=style, label=label)
    tail = data["tail_bound"]
    ax.errorbar(
        data["reconstructed_q_over_T"],
        data["reconstructed"],
        yerr=[np.zeros_like(tail), tail],
        fmt="o",
        ls="none",
        ms=3.8,
        mfc="white",
        mec=BLUE,
        mew=1.0,
        ecolor=BLUE,
        elinewidth=0.8,
        capsize=1.6,
        label="Ripple drag",
        zorder=4,
    )
    ax.set(
        xlim=(q[0], q[-1]),
        ylim=(3e-4, 2.2),
        xlabel=r"Wave number $q/T$",
        ylabel=r"$\mathcal S(q)/4\eta$",
    )
    ax.set_xticks([0.1, 1, 10], ["0.1", "1", "10"])
    ax.set_yticks([1e-3, 1e-2, 1e-1, 1])
    ax.minorticks_off()
    ax.legend(
        loc="lower left",
        frameon=False,
        fontsize=8,
        handlelength=1.6,
        handletextpad=0.5,
        borderaxespad=0.15,
        labelspacing=0.12,
    )
    coarse.text(-0.42, 1.12, "(a)", transform=coarse.transAxes, fontsize=9)
    ax.text(0.97, 0.94, "(b)", ha="right", va="top", transform=ax.transAxes, fontsize=9)
    save(fig, "clean_response")


if __name__ == "__main__":
    clean_response(load("clean_response"))
