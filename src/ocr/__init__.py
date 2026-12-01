from __future__ import annotations

from src.ocr.base import OCREngine


def get_ocr_engine(name: str = "paddleocr", **kwargs) -> OCREngine:
    """Crea el motor OCR por su nombre. Cada motor se importa solo si se pide."""
    name = name.lower()
    if name == "paddleocr":
        from src.ocr.paddleocr_engine import PaddleOCREngine
        return PaddleOCREngine(**kwargs)
    if name == "doctr":
        from src.ocr.doctr_engine import DoctrOCREngine
        return DoctrOCREngine(**kwargs)
    if name == "tesseract":
        from src.ocr.tesseract_engine import TesseractOCREngine
        return TesseractOCREngine(**kwargs)
    raise ValueError(
        f"Motor OCR desconocido: '{name}'. Opciones válidas: paddleocr, doctr, tesseract."
    )
