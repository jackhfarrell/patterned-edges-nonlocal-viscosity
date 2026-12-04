"""Output paths and safe file writes."""

import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

from holograpy import KERNEL_SOURCE_DIGEST

DATA = Path("data")
FIGURE_DATA = DATA / "figures"
FIGURES = Path("figures")
RESULTS = Path("results") / KERNEL_SOURCE_DIGEST


@contextmanager
def staged_file(path):
    """Yield a temporary path beside the destination so a failed run leaves the old file intact."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        dir=path.parent, suffix=path.suffix, delete=False
    ) as handle:
        temporary = Path(handle.name)
    try:
        yield temporary
        # NamedTemporaryFile is private to its owner, but the outputs need not be
        temporary.chmod(0o644)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def read_json(path):
    """Read a saved calculation report."""
    return json.loads(path.read_text())


def write_json(path, data):
    """Write the report, refusing any NaN or infinity."""
    with staged_file(path) as temporary:
        temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
