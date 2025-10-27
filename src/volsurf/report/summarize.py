from __future__ import annotations

from pathlib import Path
from typing import Dict

import json


def write_summary(metrics: Dict[str, float], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(metrics, f, indent=2)

