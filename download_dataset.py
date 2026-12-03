"""Download the APT CTI Reports dataset (`chitti24/apt-cti-reports`) from Hugging Face.

Usage examples:
  # Download curated multi-APT starter subset (~500 MB, fast)
  python download_dataset.py

  # Download specific APT groups / prefixes
  python download_dataset.py --groups APT28 APT29 APT41 Lazarus_Group

  # Download the full dataset (2,710 PDFs, ~7.6 GB)
  python download_dataset.py --all
"""
import argparse
import os
from pathlib import Path
from huggingface_hub import snapshot_download

REPO_ID = "chitti24/apt-cti-reports"
DEFAULT_GROUPS = [
    "APT28",
    "APT29",
    "APT10",
    "APT41",
    "FIN7",
    "Lazarus_Group",
    "GENERAL",
]


def download_reports(
    local_dir: str = "data/apt_cti_reports",
    groups: list[str] | None = None,
    download_all: bool = False,
) -> Path:
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    target = Path(local_dir)
    target.mkdir(parents=True, exist_ok=True)

    allow_patterns = None
    if not download_all:
        selected = groups or DEFAULT_GROUPS
        allow_patterns = []
        for g in selected:
            allow_patterns.append(f"apt_groups/{g}__*.pdf")
            allow_patterns.append(f"other/{g}__*.pdf")
        allow_patterns.append("README.md")

    print(f"Downloading {REPO_ID} -> {target.resolve()}")
    if allow_patterns:
        print(f"Groups filter: {groups or DEFAULT_GROUPS}")
    else:
        print("Downloading ALL files (~7.6 GB, 2,710 PDFs)...")

    snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        local_dir=str(target),
        allow_patterns=allow_patterns,
    )

    pdfs = list(target.rglob("*.pdf"))
    total_mb = sum(p.stat().st_size for p in pdfs) / (1024 * 1024)
    print(f"Done: {len(pdfs)} PDFs on disk ({total_mb:.1f} MB)")
    return target


def main():
    ap = argparse.ArgumentParser(description="Download chitti24/apt-cti-reports dataset")
    ap.add_argument("--local-dir", default="data/apt_cti_reports", help="Target directory")
    ap.add_argument("--groups", nargs="+", default=None, help="APT/category prefixes to download")
    ap.add_argument("--all", action="store_true", help="Download the full 2,710-PDF dataset (~7.6 GB)")
    args = ap.parse_args()
    download_reports(local_dir=args.local_dir, groups=args.groups, download_all=args.all)


if __name__ == "__main__":
    main()
