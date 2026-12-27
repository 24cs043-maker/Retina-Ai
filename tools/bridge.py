"""In-memory research bridge for MATLAB or Python. Does not store a case."""

from pathlib import Path
import json
from utils.imaging import decode, screen
from utils.local28 import OPTIONS


def inspect_image(path, side, grader="mixed"):
    source = Path(path)
    if side not in ("Right", "Left") or grader not in (
        *OPTIONS,
        "original",
        "multi",
        "spatial",
        "pilot",
        "fusion",
        "mixed",
        "retina",
        "lite",
    ):
        raise ValueError("Choose Right or Left and an available grader.")
    if source.stat().st_size > 20 * 1024**2:
        raise ValueError("File exceeds 20 MB.")
    img = decode(source.read_bytes(), source.name)
    result = screen(
        {side: img},
        lite=grader == "lite",
        study={
            **{k: k for k in OPTIONS},
            "multi": "multi",
            "spatial": "spatial",
            "pilot": "pilot",
            "fusion": "fusion",
            "mixed": "mixed",
            "retina": True,
        }.get(grader, False),
        compact=True,
    )
    result["eyes"][side].pop("layers")
    result["scope"] = "Research only. Do not make clinical decisions from these scores."
    return json.dumps(result, allow_nan=False)
