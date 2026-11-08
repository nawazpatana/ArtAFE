"""Verify the raw dataset after selective Git LFS download (Python 3.12)."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def main():
    rows = json.loads((ROOT / "dataset/SOURCE_FILES.json").read_text())
    for i, row in enumerate(rows, 1):
        p = ROOT / row["path"]
        if not p.is_file() or p.stat().st_size != row["bytes"]:
            raise ValueError(f"Missing/wrong-size dataset file: {row['path']}; complete the dataset Git LFS pull")
        with p.open("rb") as f:
            actual = hashlib.file_digest(f, "sha256").hexdigest()
        if actual != row["sha256"]:
            raise ValueError(f"SHA-256 mismatch: {row['path']}")
        if i % 5000 == 0:
            print(f"Verified {i:,}/{len(rows):,}", flush=True)
    link = ROOT / "clean_artemis/images"
    if not link.is_symlink() or link.readlink() != Path("../archive/images") or not link.is_dir():
        raise ValueError("Expected clean_artemis/images -> ../archive/images")
    print(f"Verified {len(rows):,} raw dataset files and image-directory symlink")

if __name__ == "__main__":
    main()
