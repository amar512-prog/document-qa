from __future__ import annotations

import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = ROOT / "deploy" / "huggingface-space"
BUNDLE_ROOT = ROOT / "build" / "hf-space"


def copy_path(src: Path, dst: Path) -> None:
    if src.is_dir():
        shutil.copytree(src, dst, dirs_exist_ok=True)
    else:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def main() -> None:
    if BUNDLE_ROOT.exists():
        shutil.rmtree(BUNDLE_ROOT)
    BUNDLE_ROOT.mkdir(parents=True, exist_ok=True)

    copy_path(SOURCE_ROOT / "README.md", BUNDLE_ROOT / "README.md")
    copy_path(SOURCE_ROOT / "Dockerfile", BUNDLE_ROOT / "Dockerfile")
    copy_path(SOURCE_ROOT / "start-space.sh", BUNDLE_ROOT / "start-space.sh")

    for relative in [
        "requirements.txt",
        "alembic.ini",
        "app",
        "alembic",
        "scripts",
        "sample_docs",
    ]:
        copy_path(ROOT / relative, BUNDLE_ROOT / relative)

    print(BUNDLE_ROOT)


if __name__ == "__main__":
    main()
