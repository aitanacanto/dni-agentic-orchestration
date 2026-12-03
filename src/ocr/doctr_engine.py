"""Motor OCR de docTR: palabras con su confianza y su caja."""
from __future__ import annotations

from collections.abc import Iterator

from doctr.io import DocumentFile
from doctr.models import ocr_predictor

from src.ocr.base import BBox, OCREngine, OCRWord


class DoctrOCREngine(OCREngine):
    """docTR con sus modelos preentrenados. Las cajas salen en píxeles."""

    name = "doctr"

    def __init__(self, pretrained: bool = True) -> None:
        self.model = ocr_predictor(pretrained=pretrained)

    def engine_version(self) -> str:
        try:
            import doctr
            return doctr.__version__
        except Exception:
            return "unknown"

    def extract_words(self, image_path: str, min_confidence: float = 0.5) -> list[OCRWord]:
        document = DocumentFile.from_images(image_path)
        result = self.model(document)

        words: list[OCRWord] = []
        for word in _all_words(result):
            if word.confidence >= min_confidence:
                words.append(
                    OCRWord(
                        value=word.value,
                        confidence=float(word.confidence),
                        bbox=_to_bbox(word.geometry),
                    )
                )
        return words


def _all_words(result) -> Iterator:
    """Recorre las palabras de todas las páginas, bloques y líneas, en orden."""
    for page in result.pages:
        for block in page.blocks:
            for line in block.lines:
                yield from line.words


def _to_bbox(geometry) -> BBox:
    """Caja de docTR en nuestro formato."""
    top_left, bottom_right = geometry[0], geometry[1]  # ya normalizadas a [0, 1]
    return BBox(
        x_min=float(top_left[0]),
        y_min=float(top_left[1]),
        x_max=float(bottom_right[0]),
        y_max=float(bottom_right[1]),
    )
