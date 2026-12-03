"""Motor OCR de Tesseract, a través de pytesseract."""
from __future__ import annotations

from src.ocr.base import BBox, OCREngine, OCRWord


class TesseractOCREngine(OCREngine):
    """Tesseract 5 (LSTM). Necesita el binario `tesseract` con el idioma español."""

    name = "tesseract"

    def __init__(self, lang: str = "spa", oem: int = 1, psm: int = 6) -> None:
        try:
            import pytesseract  # type: ignore[import]
        except ImportError as exc:
            raise ImportError(
                "pytesseract no está instalado. Instala con: pip install -r requirements.txt"
            ) from exc
        self._pytesseract = pytesseract
        self._lang = lang
        self._oem = oem
        self._psm = psm

    def extract_words(self, image_path: str, min_confidence: float = 0.5) -> list[OCRWord]:
        from PIL import Image

        image = Image.open(image_path)
        width, height = image.size
        data = self._pytesseract.image_to_data(
            image,
            lang=self._lang,
            config=f"--oem {self._oem} --psm {self._psm}",
            output_type=self._pytesseract.Output.DICT,
        )

        words: list[OCRWord] = []
        for i in range(len(data.get("text", []))):
            text = (data["text"][i] or "").strip()
            if not text:
                continue
            confidence = _to_confidence(data["conf"][i])
            if confidence < min_confidence:
                continue
            bbox = _normalized_bbox(data, i, width, height)
            words.append(OCRWord(value=text, confidence=confidence, bbox=bbox))
        return words

    def engine_version(self) -> str:
        try:
            return str(self._pytesseract.get_tesseract_version())
        except Exception:
            return "unknown"


def _to_confidence(raw) -> float:
    """Confianza de Tesseract entre 0 y 1."""
    try:
        return float(raw) / 100.0  # Tesseract la da de 0 a 100
    except (TypeError, ValueError):
        return 0.0


def _normalized_bbox(data: dict, i: int, width: int, height: int) -> BBox:
    """Caja de la palabra i, normalizada a [0, 1] como en docTR."""
    left, top = int(data["left"][i]), int(data["top"][i])
    right = left + int(data["width"][i])
    bottom = top + int(data["height"][i])
    return BBox(
        x_min=left / width,
        y_min=top / height,
        x_max=right / width,
        y_max=bottom / height,
    )
