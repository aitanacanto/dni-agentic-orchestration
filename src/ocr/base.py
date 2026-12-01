"""Interfaz común de los motores OCR."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TypedDict


class BBox(TypedDict):
    # PaddleOCR la da en píxeles; docTR y Tesseract, normalizada a [0, 1].
    x_min: float
    y_min: float
    x_max: float
    y_max: float


class OCRWord(TypedDict):
    value: str
    confidence: float
    bbox: BBox | None


class OCREngine(ABC):
    name: str

    @abstractmethod
    def extract_words(self, image_path: str, min_confidence: float = 0.5) -> list[OCRWord]:
        """Palabras leídas con confianza mayor o igual que min_confidence."""

    @abstractmethod
    def engine_version(self) -> str:
        ...
