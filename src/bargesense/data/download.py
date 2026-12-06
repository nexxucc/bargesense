"""Download the source datasets into ``data/raw/<set>/`` and record checksums.

Run: ``python -m bargesense.data.download``
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
from pathlib import Path

RAW_DIR = Path("data/raw")
MANIFEST_NAME = "MANIFEST.sha256"

# name -> Kaggle dataset reference. Licences are listed in docs/DATASETS.md.
KAGGLE_SETS = {
    "acc-hinglish": "saisumathappala/acc-hinglish",
}


def fetch_kaggle(ref: str, dest: Path) -> None:
    """Download and unzip a Kaggle dataset unless ``dest`` already holds files."""
    if dest.is_dir() and any(dest.iterdir()):
        print(f"{dest}: present, skipping")
        return
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["kaggle", "datasets", "download", ref, "-p", str(dest), "--unzip", "-q"], check=True
    )


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_manifest(raw_dir: Path = RAW_DIR) -> Path:
    """Write ``<sha256>  <relative path>`` for every file under ``raw_dir``."""
    manifest = raw_dir / MANIFEST_NAME
    files = sorted(
        p
        for p in raw_dir.rglob("*")
        if p.is_file() and p != manifest
    )
    lines = [f"{sha256(p)}  {p.relative_to(raw_dir).as_posix()}\n" for p in files]
    manifest.write_text("".join(lines), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sets", nargs="*", help=f"subset of {sorted(KAGGLE_SETS)} (default: all)")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    args = parser.parse_args(argv)
    for name in args.sets or KAGGLE_SETS:
        fetch_kaggle(KAGGLE_SETS[name], args.raw_dir / name)
    print(f"checksums: {write_manifest(args.raw_dir)}")


if __name__ == "__main__":
    main()
