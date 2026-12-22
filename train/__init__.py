"""LoRA training of the served model (train/README.md). Runs in its own venv, from the repo's root."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "tools"), str(ROOT)):          # tools/ holds plain modules, the root the `serve` package
    if _p not in sys.path:
        sys.path.insert(0, _p)
