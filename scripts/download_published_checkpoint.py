"""Download and reassemble the published RoadVLA trainval checkpoint."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

BASE_URL = "https://github.com/StiphenLi/RoadVLA/releases/download/trainval-balanced-v1"
CHECKPOINT = "roadvla-trainval-epoch8.pt"
PARTS = (
    ("part01", "c335a936d0ae99d4c2fb72d234263aab9117335475ff44e6f8aa24bd64d86549"),
    ("part02", "7aaee0557b7bee1b810cebf0f8b573eea91818d297aaadb9a3049bf23ccebdc7"),
)
CHECKPOINT_SHA256 = "c249eecd9a4bb1e760b8dfdeaa74ad6597d345e853343fbcf95d49b5ff44c8db"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("checkpoints") / CHECKPOINT)
    parser.add_argument("--assets-dir", type=Path, help="Read previously downloaded parts from this directory")
    args = parser.parse_args()
    output = args.output
    if output.exists():
        digest = hashlib.sha256()
        with output.open("rb") as stream:
            while chunk := stream.read(8 * 1024 * 1024):
                digest.update(chunk)
        if digest.hexdigest() != CHECKPOINT_SHA256:
            raise ValueError(f"Existing checkpoint fails SHA-256 verification: {output}")
        print(output)
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    whole = hashlib.sha256()
    temporary_path = None
    try:
        with NamedTemporaryFile(dir=output.parent, prefix=f".{output.name}.", delete=False) as temporary:
            temporary_path = Path(temporary.name)
            for suffix, expected in PARTS:
                name = f"{CHECKPOINT}.{suffix}"
                print(f"Reading {name}", flush=True)
                digest = hashlib.sha256()
                source = (args.assets_dir / name).open("rb") if args.assets_dir else urlopen(
                    f"{BASE_URL}/{name}", timeout=120
                )
                with source:
                    while chunk := source.read(8 * 1024 * 1024):
                        temporary.write(chunk)
                        digest.update(chunk)
                        whole.update(chunk)
                if digest.hexdigest() != expected:
                    raise ValueError(f"SHA-256 mismatch for {name}")
        if whole.hexdigest() != CHECKPOINT_SHA256:
            raise ValueError("Reassembled checkpoint failed SHA-256 verification")
        temporary_path.replace(output)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    print(output)


if __name__ == "__main__":
    main()
