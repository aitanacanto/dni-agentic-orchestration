"""Tests unitarios de las constantes de configuración y el nombre del motor PaddleOCREngine.

No instancian el motor (lo que dispararía descargas de modelos), así que
son rápidos y no necesitan GPU ni acceso a internet.
"""
from __future__ import annotations

import pytest

pytest.importorskip("paddleocr", reason="paddleocr not installed")


def test_detection_model_constant() -> None:
    from src.ocr.paddleocr_engine import DETECTION_MODEL
    assert DETECTION_MODEL == "PP-OCRv5_mobile_det"


def test_recognition_model_constant() -> None:
    from src.ocr.paddleocr_engine import RECOGNITION_MODEL
    assert RECOGNITION_MODEL == "latin_PP-OCRv5_mobile_rec"


def test_engine_name_attribute() -> None:
    from src.ocr.paddleocr_engine import PaddleOCREngine
    assert PaddleOCREngine.name == "paddleocr"


def test_factory_returns_paddleocr_engine() -> None:
    # Solo verificamos que la clase aparece en el código del factory, sin instanciarla
    import inspect

    import src.ocr as ocr_module
    src = inspect.getsource(ocr_module.get_ocr_engine)
    assert "PaddleOCREngine" in src
