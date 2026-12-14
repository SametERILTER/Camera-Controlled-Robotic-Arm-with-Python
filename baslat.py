"""
Ana Başlatıcı (baslat.py)
-------------------------
Kullanım:
    python baslat.py
    python baslat.py --sim     (Sadece 3D simülasyon testi)
    python baslat.py --hand    (El verisi toplama aracı)
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def main() -> int:
    root = Path(__file__).resolve().parent
    venv_py = root / ".venv" / "Scripts" / "python.exe"
    py_exe = str(venv_py) if venv_py.exists() else sys.executable

    args = sys.argv[1:]
    if "--sim" in args:
        target = root / "sim_test.py"
        forward = [a for a in args if a != "--sim"]
    elif "--hand" in args:
        target = root / "scripts" / "collect_hand_data.py"
        forward = [a for a in args if a != "--hand"]
    else:
        target = root / "canli_demo.py"
        forward = args

    return subprocess.call([py_exe, str(target), *forward], cwd=str(root))


if __name__ == "__main__":
    raise SystemExit(main())
