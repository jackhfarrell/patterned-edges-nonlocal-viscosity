"""Compare straight and rippled neutral channels with chi=kw*x, k=1 and W=60."""

import argparse
import itertools
from pathlib import Path
from types import SimpleNamespace

import holograpy as hp
import numpy as np

from ..paths import DATA, RESULTS, read_json, staged_file, write_json
from .freezeout import OUT as MIRROR_DATA
from .neutral_channel import ROOT as MIRROR_RESULTS
from .strip_matrix import entries


def measure(args, x, straight):
    """Measure the drag at k/T=x and check the horizon grid and fit window."""
    height = 0 if straight else args.height
    channel = hp.Channel.mirrored(2 * np.pi, hp.Wall(30.0, (height,), (0.0,)))
    mesh = hp.Mesh.near_wall(
        channel, order=args.order, nx=3 if straight else args.nx, T=1 / x
    )

    def same_channel(background):
        grid = background.grid
        return (
            grid.half
            and grid.width == channel.width
            and np.isclose(grid.length, channel.length)
            and np.isclose(background.parameters.T, 1 / x)
            and background.parameters.mu == 0
            and np.allclose(
                grid.width * grid.h / 2,
                channel.upper.mean + height * np.cos(grid.x),
                atol=1e-13,
                rtol=0,
            )
        )

    folder = (
        args.output
        / f"x{x:g}_a{0 if straight else args.height:g}_kw{args.kw!r}_p{args.order}_n{args.nx}"
    )
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "background.npz"
    if not path.exists():
        initial = None
        if args.seeds and not straight:
            for order, nx in ((args.order, args.nx), (10, 13)):
                seed = (
                    args.seeds
                    / f"freezeout_x{x:g}_a{height:g}_W60_p{order}_n{nx}"
                    / "background.npz"
                )
                if seed.exists():
                    old = hp.load_background(seed)
                    if not same_channel(old) or old.parameters.kw != 0:
                        raise ValueError(f"Unexpected physical parameters in {seed}")
                    initial = old
                    break
        background = hp.solve_background(
            channel,
            mesh=mesh,
            T=1 / x,
            kw=args.kw,
            seed=initial,
            tolerance=1e-9,
            restart=32,
            cycles=5,
            max_steps=30,
            callback=lambda i, e, n, d, f: print(folder.name, i, e, n, flush=True),
        )
        background.require_accepted()
        wall = background.wall_scalar(-1)
        background.diagnostics.update(
            scalar_residual=wall.scalar_residual,
            horizon_gradient_range=[
                float(wall.horizon_gradient.min()),
                float(wall.horizon_gradient.max()),
            ],
        )
        with staged_file(path) as temporary:
            background.save(temporary)
    else:
        background = hp.load_background(path)
    if not same_channel(background) or background.parameters.kw != args.kw:
        raise ValueError(f"Cached background has different sources in {path}")
    record = background.diagnostics
    if not background.accepted or not record["root_residual"] <= 1e-9:
        raise RuntimeError(f"Background fails the equilibrium checks in {folder}")
    dense = record["dense"]
    report = {
        "root_residual": record["root_residual"],
        "scalar_residual": record["scalar_residual"],
        "horizon_gradient_range": record["horizon_gradient_range"],
        "dense_einstein": dense["einstein_max"],
        "dense_junction": dense["junction_max"],
        "dense_deturck": dense["deturck_max"],
    }
    drags = []
    for nx, ny in ((17, 48), (25, 70)):
        solution = hp.horizon_transport(background, nx=nx, ny=ny)
        drags.extend(entries(solution, window)["UU"] for window in (10, 7.5))
    return dict(
        **report, drag=drags[-2], horizon_grid=drags[0], smaller_window=drags[-1]
    )


def activation(left, right, key):
    """Return the activation energy in units of k from two adjacent drag measurements."""

    def attenuation(row):
        return (row["ripple"][key] - row["straight"][key]) * row["x"] ** 2

    return np.log(attenuation(left) / attenuation(right)) / (right["x"] - left["x"])


def main():
    """Read the command-line settings and run the sweep."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=Path, help="mirror backgrounds to start from")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--kw", type=float, default=0.004137)
    parser.add_argument("--height", type=float, default=0.05)
    parser.add_argument("--order", type=int, default=10)
    parser.add_argument("--nx", type=int, default=13)
    parser.add_argument("x", type=float, nargs="+")
    args = parser.parse_args()
    scales = [args.kw, args.height, *args.x]
    if not all(np.isfinite(v) and v > 0 for v in scales):
        parser.error("wall gradient, height and k/T must be positive")
    sweep(args)


def sweep(args):
    """Compare straight and rippled walls at the same scalar gradient and temperature."""
    pairs = []
    for x in sorted(set(args.x)):
        name = (
            f"pair_x{x:g}_a{args.height:g}_kw{args.kw!r}_p{args.order}_n{args.nx}.json"
        )
        destination = args.output / name
        if destination.is_file():
            pairs.append(read_json(destination))
            continue
        flat = measure(args, x, True)
        ripple = measure(args, x, False)
        eta = (4 * np.pi / (3 * x)) ** 2
        excess = ripple["drag"] - flat["drag"]
        if not np.isfinite(excess) or excess <= 0:
            raise ValueError(f"Nonpositive excess drag at {x}")
        row = {
            "x": x,
            "kw": args.kw,
            "height": args.height,
            "order": args.order,
            "nx": args.nx,
            "straight": flat,
            "ripple": ripple,
            "excess": excess,
            "attenuation": excess / (eta * args.height**2),
            "straight_over_excess": flat["drag"] / excess,
        }
        write_json(destination, row)
        pairs.append(row)
    rates = [
        {
            "x_left": left["x"],
            "x_right": right["x"],
            "delta_over_k": activation(left, right, "drag"),
            "coarse_horizon": activation(left, right, "horizon_grid"),
            "narrow_fit": activation(left, right, "smaller_window"),
        }
        for left, right in itertools.pairwise(pairs)
    ]
    return {"pairs": pairs, "rates": rates}


def generate():
    """Write the wall-axion data and the resolution checks."""
    common = {
        "kw": 0.004137,
        "seeds": MIRROR_RESULTS,
        "output": RESULTS / "axion_freezeout",
    }
    main = sweep(
        SimpleNamespace(**common, height=0.05, order=10, nx=13, x=range(9, 14))
    )
    controls = {
        "refined": sweep(
            SimpleNamespace(**common, height=0.05, order=12, nx=17, x=(10, 11, 12))
        ),
        "half_height": sweep(
            SimpleNamespace(**common, height=0.025, order=10, nx=13, x=(10, 12))
        ),
    }
    mirror = {row["x"]: row["Gamma_UU"] for row in read_json(MIRROR_DATA)["rows"]}
    rows = [
        {
            "k_over_T": row["x"],
            "Gamma_straight": row["straight"]["drag"],
            "Gamma_ripple": row["ripple"]["drag"],
            "Gamma_mirror": mirror[row["x"]],
        }
        for row in main["pairs"]
    ]
    write_json(
        DATA / "wall_axion_drag.json",
        {
            "k": 1,
            "width": 60,
            "kw_over_k": common["kw"],
            "height": 0.05,
            "rows": rows,
            "main": main,
            "controls": controls,
        },
    )


if __name__ == "__main__":
    main()
