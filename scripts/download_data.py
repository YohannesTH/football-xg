"""Download shots for every competition listed in xg.config.COMPETITIONS.

Safe to re-run: finished competitions are skipped, interrupted ones resume.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from xg.config import COMPETITIONS  # noqa: E402
from xg.data import download_competition  # noqa: E402


def main() -> None:
    for comp_id, season_id, label in COMPETITIONS:
        print(f"Downloading {label} ...", flush=True)
        shots = download_competition(comp_id, season_id, label)
        print(f"  {len(shots)} shots", flush=True)


if __name__ == "__main__":
    main()
