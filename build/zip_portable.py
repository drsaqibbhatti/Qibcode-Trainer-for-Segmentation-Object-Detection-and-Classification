"""Zip dist/QibVision into dist/QibVision_portable_<version>.zip (fallback when Inno Setup is not installed)."""
from __future__ import annotations

import os
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)


def main() -> int:
    from qibvision import __version__

    src = os.path.join(ROOT, "dist", "QibVision")
    if not os.path.isdir(src):
        print("dist/QibVision not found - run the PyInstaller build first")
        return 1
    out = os.path.join(ROOT, "dist", f"QibVision_portable_{__version__}.zip")
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as zf:
        for dirpath, _dirs, files in os.walk(src):
            for f in files:
                full = os.path.join(dirpath, f)
                zf.write(full, os.path.relpath(full, os.path.join(ROOT, "dist")))
    print("written", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
