"""Download everything the two Prithvi WxC notebooks need, ahead of time.

From the repository root::

    pixi run download-wxc                  # sample data + both checkpoints (about 58 GB)
    pixi run download-wxc --no-weights     # sample data and configs only (about 2 GB)
    pixi run download-wxc --only core      # notebook 01 only
    pixi run download-wxc --only rollout   # notebook 02 only

Files go to ``prithvi-wxc/data/``. Anything already downloaded is skipped, so
the notebooks start immediately afterwards.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

WXC_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(WXC_ROOT))

from utils import tutorial as tut  # noqa: E402

# Defaults used by the notebooks
ISSUE_TIME = "2020-01-01T06:00"
NOTEBOOKS = {
    "core": dict(repo=tut.CORE_REPO, input_time=-6, lead_time=18, step=None),
    "rollout": dict(repo=tut.ROLLOUT_REPO, input_time=-6, lead_time=24, step=6),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", choices=sorted(NOTEBOOKS), help="download for one notebook only")
    parser.add_argument("--no-weights", action="store_true", help="skip the 28 GB checkpoints")
    args = parser.parse_args()

    data_dir = WXC_ROOT / "data"
    for name, spec in NOTEBOOKS.items():
        if args.only and name != args.only:
            continue
        print(f"--- {name} notebook ---")
        inputs, targets = tut.sample_times(ISSUE_TIME, spec["input_time"], spec["lead_time"],
                                           step=spec["step"])
        tut.download_sample_data(data_dir, inputs, targets)
        print("config:", tut.download_config(data_dir, spec["repo"]))
        if not args.no_weights:
            print("weights:", tut.download_weights(data_dir, spec["repo"]))
    print("Done. Files are in", data_dir)


if __name__ == "__main__":
    main()
