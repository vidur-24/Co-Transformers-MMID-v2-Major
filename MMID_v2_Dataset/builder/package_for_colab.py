"""Create a lightweight self-contained Colab upload bundle inside MMID_v2_Dataset/cache/exports/."""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MMID_ROOT, resolve_mmid_path


def build_bundle(out_zip: Path | None = None) -> Path:
    dest = (
        resolve_mmid_path(out_zip)
        if out_zip is not None
        else resolve_mmid_path("cache/exports/mmid_v2_colab_bundle.zip")
    )
    dest.parent.mkdir(parents=True, exist_ok=True)

    include_dirs = [MMID_ROOT / "builder"]
    include_files = [MMID_ROOT / "MMID_V2_PLAN.md"]
    skip_parts = {"__pycache__", ".ipynb_checkpoints"}

    added = 0
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in include_files:
            if f.exists():
                zf.write(f, arcname=f"MMID_v2_Dataset/{f.relative_to(MMID_ROOT).as_posix()}")
                added += 1
        for d in include_dirs:
            for item in sorted(d.rglob("*")):
                if item.is_dir() or any(part in skip_parts for part in item.parts):
                    continue
                rel = item.relative_to(MMID_ROOT).as_posix()
                zf.write(item, arcname=f"MMID_v2_Dataset/{rel}")
                added += 1

    size_kb = dest.stat().st_size / 1024.0
    print(f"[package_for_colab] Packaged {added} files ({size_kb:.1f} KB) -> {dest}")
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description="Bundle MMID_v2_Dataset/builder for one-step Colab upload.")
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()
    build_bundle(Path(args.out) if args.out else None)


if __name__ == "__main__":
    main()
