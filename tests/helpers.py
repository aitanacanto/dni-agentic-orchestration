"""Piezas que comparten varios tests: el espécimen, palabras del OCR y una evidencia mínima."""
from __future__ import annotations

from pathlib import Path

from src.schemas import FieldEvidence

SPECIMEN_FRONT = "data/raw/4.0/front.jpg"
SPECIMEN_BACK = "data/raw/4.0/back.jpg"


def specimen_available() -> bool:
    """Si están las dos caras del espécimen del DNI 4.0."""
    return Path(SPECIMEN_FRONT).is_file() and Path(SPECIMEN_BACK).is_file()


def word(value: str, x0: float, y0: float, x1: float, y1: float) -> dict:
    """Palabra del OCR con confianza 1 y su caja."""
    return {"value": value, "confidence": 1.0,
            "bbox": {"x_min": x0, "y_min": y0, "x_max": x1, "y_max": y1}}


class SexEvidence:
    """Evidencia del documento con solo el sexo del anverso, que es lo que leen las herramientas."""

    def __init__(self, sex: str | None):
        self.sex = FieldEvidence(value=sex)
