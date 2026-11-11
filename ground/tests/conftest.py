import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

GROUND = Path(__file__).resolve().parents[1]
REPO = GROUND.parent
CHECKPOINT = REPO / "checkpoints/drone/1794432049898/0000000399507456.bin"


@pytest.fixture(scope="session")
def parity_bin(tmp_path_factory):
    """Build tests/c/parity.c against the repo's src/puffercpu.c and ocean/drone/dronelib.h."""
    cc = shutil.which("clang") or shutil.which("cc")
    if cc is None:
        pytest.skip("no C compiler")
    out = tmp_path_factory.mktemp("c") / "parity"
    cmd = [cc, "-O1", "-w", f"-I{REPO}", f"-I{REPO / 'src'}", f"-I{REPO / 'ocean/drone'}",
           str(GROUND / "tests/c/parity.c"), "-lm", "-o", str(out)]
    subprocess.run(cmd, check=True, capture_output=True)
    return out


def run_c(binary, args, rows):
    """Feed rows of numbers to the harness, return its output as a float array."""
    inp = "\n".join(" ".join(f"{v:.9g}" for v in r) for r in rows) + "\n"
    out = subprocess.run([str(binary), *map(str, args)], input=inp, capture_output=True,
                         text=True, check=True).stdout
    return np.array([[float(x) for x in line.split()] for line in out.strip().splitlines()])
