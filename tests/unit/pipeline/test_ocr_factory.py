"""Tests unitarios del factory de motores OCR."""
from __future__ import annotations

import pytest


def test_get_ocr_engine_doctr_returns_doctr_engine() -> None:
    from src.ocr import get_ocr_engine
    from src.ocr.doctr_engine import DoctrOCREngine

    engine = get_ocr_engine("doctr")
    assert isinstance(engine, DoctrOCREngine)


def test_get_ocr_engine_tesseract_returns_tesseract_engine() -> None:
    pytest.importorskip("pytesseract", reason="pytesseract not installed")
    from src.ocr import get_ocr_engine
    from src.ocr.tesseract_engine import TesseractOCREngine

    engine = get_ocr_engine("tesseract")
    assert isinstance(engine, TesseractOCREngine)


def test_get_ocr_engine_unknown_raises_valueerror() -> None:
    from src.ocr import get_ocr_engine

    with pytest.raises(ValueError, match="Motor OCR desconocido"):
        get_ocr_engine("nonexistent_engine")


def test_get_ocr_engine_paddleocr_skip_if_not_installed() -> None:
    pytest.importorskip("paddleocr", reason="paddleocr not installed")
    from src.ocr import get_ocr_engine
    from src.ocr.paddleocr_engine import PaddleOCREngine

    engine = get_ocr_engine("paddleocr")
    assert isinstance(engine, PaddleOCREngine)


def test_get_ocr_engine_case_insensitive() -> None:
    from src.ocr import get_ocr_engine
    from src.ocr.doctr_engine import DoctrOCREngine

    engine = get_ocr_engine("DOCTR")
    assert isinstance(engine, DoctrOCREngine)


def test_ocr_engine_version_doctr() -> None:
    from src.ocr.doctr_engine import DoctrOCREngine

    engine = DoctrOCREngine()
    version = engine.engine_version()
    assert isinstance(version, str)
    assert len(version) > 0


def test_ocr_engine_version_paddleocr() -> None:
    pytest.importorskip("paddleocr", reason="paddleocr not installed")
    from src.ocr.paddleocr_engine import PaddleOCREngine

    engine = PaddleOCREngine()
    version = engine.engine_version()
    assert isinstance(version, str)
    assert version != "not-installed"
