"""
AASIST
Copyright (c) 2021-present NAVER Corp.
MIT license
"""

import os
import urllib.request
import zipfile
from pathlib import Path


DATASET_URL = (
    "https://datashare.ed.ac.uk/bitstream/handle/10283/3336/LA.zip"
    "?sequence=3&isAllowed=y"
)
ZIP_PATH = Path("./LA.zip")


def download_dataset(url: str, output_path: Path) -> None:
    if output_path.exists():
        print(f"{output_path} already exists. Reusing existing file.")
        return

    print(f"Downloading dataset from {url}...")
    urllib.request.urlretrieve(url, output_path)


def extract_dataset(zip_path: Path, destination: Path = Path(".")) -> None:
    print(f"Extracting {zip_path} to {destination}...")
    with zipfile.ZipFile(zip_path, "r") as archive:
        archive.extractall(destination)


if __name__ == "__main__":
    try:
        download_dataset(DATASET_URL, ZIP_PATH)
        extract_dataset(ZIP_PATH)
        print("Dataset is ready.")
    except Exception as exc:
        print(f"Failed to download or extract the dataset: {exc}")
        print("Try downloading the file manually from the ASVspoof dataset page and extract with:")
        print("  Expand-Archive -Path .\\LA.zip -DestinationPath .\\")
        print("or")
        print("  7z x LA.zip")
        raise