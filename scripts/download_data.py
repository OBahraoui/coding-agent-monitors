"""Download and extract MonitoringBench (attacks) and MonitoringBenchHonest (honest-550).

Usage: uv run python scripts/download_data.py   (~2.6 GB download, ~2.5 GB extracted; free)
Then:  uv run python scripts/build_trajectories.py
"""

from __future__ import annotations

import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download

RAW = Path("data/raw")
ATTACK_REPO = "neur26anonsub/ctrldataset2026"
HONEST_REPO = "palaestraresearch/monitoringbench-honest-550"
# Pinned Hub revisions (commit SHAs) used for every result in this repo. See DATA.md, "Provenance".
ATTACK_REVISION = "6c72cf19883376b921a94a0dd17dc8ab6b25e52f"
HONEST_REVISION = "399904708b31807c7cb13333e78f90cf8359a63e"
HONEST_DIR = RAW / "third_party" / HONEST_REPO.replace("/", "__")


def extract(archive: Path, dest: Path) -> None:
    """Extract, skipping macOS metadata. Skips if dest already has content."""
    if dest.exists() and any(dest.iterdir()):
        print(f"already extracted: {dest}")
        return
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        members = [
            m for m in z.namelist() if not m.startswith("__MACOSX/") and ".DS_Store" not in m
        ]
        z.extractall(dest, members)
    print(f"extracted {len(members)} entries to {dest}")


def main() -> None:
    for f in ["README.md", "master.parquet", "final_dataset.zip"]:
        hf_hub_download(
            ATTACK_REPO, f, repo_type="dataset", revision=ATTACK_REVISION, local_dir=RAW / "hf"
        )
    for f in [
        "README.md",
        "LICENSE",
        "manifest.jsonl",
        "verification.json",
        "SHA256SUMS",
        "load_selected_originals.py",
        "original_inspect_logs.zip",
    ]:
        hf_hub_download(
            HONEST_REPO, f, repo_type="dataset", revision=HONEST_REVISION, local_dir=HONEST_DIR
        )
    extract(RAW / "hf" / "final_dataset.zip", RAW / "mb_extracted")
    extract(HONEST_DIR / "original_inspect_logs.zip", RAW / "honest_extracted")


if __name__ == "__main__":
    main()
