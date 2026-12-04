"""Compute the paper's datasets and the arrays that the figure scripts plot."""

import argparse
from contextlib import redirect_stdout
from importlib import import_module

from .paths import DATA, FIGURE_DATA, staged_file

# Each stem is a filename that the Letter or Supplemental Material includes
FIGURES = {
    "clean_response": "clean_response",
    "freezeout": "freezeout",
    "walls": "walls",
    "response": "planar_response",
    "slip": "slip",
    "dirac_edges": "dirac_edges",
    "wall-axion-drag": "wall_axion_drag",
    "resolved": "resolved",
}
CALCULATIONS = {
    "neutral-spectrum": ("response", "prepare_spectrum"),
    "mirror-freezeout": ("calculations.freezeout", "main"),
    "wall-axion": ("calculations.axion_freezeout", "generate"),
    "classical-walls": ("calculations.mechanical_slip", "generate"),
    "incoherent-modulus": ("calculations.incoherent_modulus", "generate"),
    "wall-sweeps": ("calculations.wall_sweeps", "generate"),
    "fixed-density": ("calculations.fixed_density", "report"),
    "charged-spectrum": ("calculations.charged_spectrum", "generate"),
    "near-neutral-spectrum": ("calculations.charged_spectrum", "generate_near_neutral"),
    "charged-wall-matrix": ("calculations.strip_matrix", "main"),
    "tables": ("tables", "generate"),
    "quoted-numbers": ("quoted_numbers", "main"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("calculate").add_argument("name", choices=CALCULATIONS)
    commands.add_parser("figure-data").add_argument("name", choices=FIGURES)
    args = parser.parse_args()

    if args.command == "calculate":
        module, function = CALCULATIONS[args.name]
        run = getattr(import_module(f".{module}", __package__), function)
        if args.name == "quoted-numbers":
            with (
                staged_file(DATA / "quoted-numbers.txt") as temporary,
                temporary.open("w") as stream,
                redirect_stdout(stream),
            ):
                run()
        else:
            run()
        return

    import numpy as np

    data = getattr(import_module(".plot_data", __package__), FIGURES[args.name])()
    with staged_file(FIGURE_DATA / f"{args.name}.npz") as temporary:
        np.savez_compressed(temporary, **data)


if __name__ == "__main__":
    main()
