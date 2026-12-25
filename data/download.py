#!/usr/bin/env python3
"""Download South German Credit (UCI 573) into data/raw/.

This script only fetches the public archive. Loading, decoding, and splitting
the table belong to later lab work.
"""

from __future__ import annotations

import argparse
import io
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

DATASET_ID = 573
DATASET_PAGE = "https://archive.ics.uci.edu/dataset/573/south+german+credit+update"
DATASET_URL = (
    "https://archive.ics.uci.edu/static/public/573/south+german+credit+update.zip"
)
EXPECTED_FILES = (
    "SouthGermanCredit.asc",
    "codetable.txt",
    "read_SouthGermanCredit.R",
)
RAW_DIR = Path(__file__).resolve().parent / "raw"
USER_AGENT = "loan-decision-lab/0.1 (educational download of UCI 573)"


def raw_paths() -> list[Path]:
    return [RAW_DIR / name for name in EXPECTED_FILES]


def already_downloaded() -> bool:
    return all(path.is_file() and path.stat().st_size > 0 for path in raw_paths())


def fetch_zip(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return response.read()
    except urllib.error.URLError as exc:
        raise SystemExit(f"Failed to download {url}: {exc}") from exc


def extract_expected(archive: bytes, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(io.BytesIO(archive)) as zf:
            names = set(zf.namelist())
            missing = [name for name in EXPECTED_FILES if name not in names]
            if missing:
                raise SystemExit(
                    "Archive is missing expected files: " + ", ".join(missing)
                )
            for name in EXPECTED_FILES:
                target = destination / name
                target.write_bytes(zf.read(name))
    except zipfile.BadZipFile as exc:
        raise SystemExit(f"Downloaded file is not a valid zip archive: {exc}") from exc


def download(*, force: bool = False) -> list[Path]:
    if already_downloaded() and not force:
        return raw_paths()
    extract_expected(fetch_zip(DATASET_URL), RAW_DIR)
    if not already_downloaded():
        raise SystemExit("Download finished, but expected files are missing.")
    return raw_paths()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Download South German Credit (UCI 573) into data/raw/. "
            "This is a learning dataset, not a source for real lending decisions."
        )
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="re-download even if the expected files are already present",
    )
    args = parser.parse_args(argv)

    paths = download(force=args.force)
    print(f"South German Credit (UCI {DATASET_ID})")
    print(f"Source: {DATASET_PAGE}")
    for path in paths:
        print(f"  {path} ({path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
