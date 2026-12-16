"""Prepare the Trento scene for OI-Mamba without overwriting local data."""

import argparse
import hashlib
from io import BytesIO
from pathlib import Path
import subprocess
import sys
import time
from http.client import IncompleteRead
from urllib.request import urlopen

import numpy as np
from scipy.io import loadmat, savemat

DATA = Path(__file__).resolve().parent
REVISION = "929599b54968dbfaffe1d9511627fc8230ea732b"
BASE = f"https://raw.githubusercontent.com/tyust-dayu/Trento/{REVISION}/"
FILES = {
    "trento_hsi.mat": ("HSI", (166, 600, 63), "Italy_hsi.mat", "data",
                       "7b965fd405314b5c91451042e547a1923be6f5a38c6da83969032cff79729280"),
    "trento_lidar.mat": ("LiDAR", (166, 600), "Italy_lidar.mat", "data",
                         "a04dc90368d6a7b4f9d3936024ba9fef4105456c090daa14fff31b8b79e94ab1"),
    "trento_gt.mat": ("gt", (166, 600), "allgrd.mat", "mask_test",
                      "7e3fb2a2ea22c2661dfc768db3cb93c9643b324e7e64fadedfa57f5edbf1818f"),
}


def prepare(source=None):
    pending = {}
    for name, (key, shape, raw, field, digest) in FILES.items():
        path = DATA / name
        if path.exists():
            array = loadmat(path)[key]
        else:
            if source is None:
                print(f"Downloading {raw} ...", flush=True)
                for attempt in range(3):
                    try:
                        with urlopen(BASE + raw, timeout=90) as response:
                            payload = response.read()
                        break
                    except (OSError, IncompleteRead) as error:
                        if attempt == 2:
                            raise SystemExit(f"{error}. See README.md for --source instructions.")
                        time.sleep(2 ** attempt)
            else:
                payload = (source / raw).read_bytes()
            if hashlib.sha256(payload).hexdigest() != digest:
                raise ValueError(f"SHA-256 mismatch for {raw}. Check the source revision.")
            array = loadmat(BytesIO(payload))[field]
            if key == "LiDAR":
                array = array[:, :, 0]
            pending[path] = {key: array}
        if array.shape != shape or not np.isfinite(array).all():
            raise ValueError(f"Invalid {name}. Expected finite values of shape {shape}.")
        if key == "gt" and not np.array_equal(np.unique(array), np.arange(7)):
            raise ValueError("Expected background 0 and classes 1 through 6.")
        print(name, key, array.shape)
    for path, contents in pending.items():
        with path.open("xb") as stream:
            savemat(stream, contents, do_compression=True)
    print("Trento data ready.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Local folder with the three original MAT files")
    parser.add_argument("--run", action="store_true", help="Run one epoch using the installed CUDA extension")
    args = parser.parse_args()
    prepare(args.source)
    if args.run:
        subprocess.run(
            [sys.executable, "main.py", "--dataset", "Trento", "--window_size", "7",
             "--train_ratio", "0.1", "--gpu", "0", "--epochs", "1", "--runs", "1"],
            cwd=DATA.parent, check=True,
        )
