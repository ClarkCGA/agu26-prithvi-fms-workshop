"""Download and prepare the HLS Burn Scars dataset used by both EO notebooks.

Run it once before the workshop, from the repository root::

    pixi run download-eo

or call ``prepare_hls_burn_scars(root)`` from a notebook. It is safe to run
again: finished steps are skipped.

Resulting layout under ``prithvi-eo/``::

    data/hls_burn_scars/data/{training,validation}/   # *_merged.tif + *.mask.tif
    data/hls_burn_scars/splits/{train,val,test}.txt
"""

from __future__ import annotations

import tarfile
import urllib.request
from pathlib import Path

DATASET_REPO = "ibm-nasa-geospatial/hls_burn_scars"
ARCHIVE = "hls_burn_scars.tar.gz"
SPLIT_URL = ("https://raw.githubusercontent.com/IBM/peft-geofm/main/"
             "datasets_splits/burn_scars/{name}_data.txt")
SPLITS = ("train", "val", "test")


def _image_count(folder: Path) -> int:
    return sum(1 for _ in folder.glob("*/*_merged.tif")) if folder.is_dir() else 0


def prepare_hls_burn_scars(root: str | Path, *, keep_archive: bool = False) -> Path:
    """Download, extract and add split manifests. Returns the dataset folder.

    ``root`` is the ``prithvi-eo`` project folder.
    """
    from huggingface_hub import hf_hub_download

    dataset_dir = Path(root) / "data" / "hls_burn_scars"
    data_dir = dataset_dir / "data"
    split_dir = dataset_dir / "splits"
    data_dir.mkdir(parents=True, exist_ok=True)
    split_dir.mkdir(parents=True, exist_ok=True)

    completion_marker = dataset_dir / ".extracted"
    if completion_marker.is_file() and _image_count(data_dir):
        print(f"Images already extracted: {_image_count(data_dir)} chips in {data_dir}")
    else:
        print("Downloading the HLS Burn Scars archive (about 2.65 GB)...")
        archive = Path(hf_hub_download(repo_id=DATASET_REPO, filename=ARCHIVE,
                                       repo_type="dataset", local_dir=dataset_dir))
        print("Extracting (about 5.2 GB)...")
        with tarfile.open(archive) as tar:
            tar.extractall(data_dir, filter="data")
        completion_marker.touch()
        if not keep_archive:
            archive.unlink()
        print(f"Extracted {_image_count(data_dir)} chips into {data_dir}")

    for name in SPLITS:
        target = split_dir / f"{name}.txt"
        if not target.is_file() or target.stat().st_size == 0:
            temporary = target.with_suffix(".txt.part")
            urllib.request.urlretrieve(SPLIT_URL.format(name=name), temporary)
            temporary.replace(target)
        count = sum(bool(line.strip()) for line in target.read_text().splitlines())
        print(f"Split {name:>5}: {count} chips")
    return dataset_dir


if __name__ == "__main__":
    prepare_hls_burn_scars(Path(__file__).resolve().parents[1])
