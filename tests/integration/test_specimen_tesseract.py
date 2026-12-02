"""Test de integración: motor Tesseract sobre el espécimen del DNI.

Tesseract es el motor OCR de fallback. Llegar a decision == VALIDO es
deseable pero no garantizado — el test es xfail si el resultado no es VALIDO,
ya que Tesseract no es el motor principal de este pipeline.
"""
from __future__ import annotations

import pytest

from tests.helpers import SPECIMEN_BACK, SPECIMEN_FRONT, specimen_available

pytest.importorskip("pytesseract", reason="pytesseract not installed — skip Tesseract integration tests")


def _tesseract_binary_available() -> bool:
    """Si el programa de Tesseract está instalado y responde."""
    try:
        import pytesseract
        pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False


@pytest.mark.integration
@pytest.mark.skipif(not specimen_available(), reason="Specimen images not found")
@pytest.mark.skipif(not _tesseract_binary_available(), reason="Tesseract binary not in PATH")
@pytest.mark.xfail(
    reason="Tesseract es el motor de fallback; VALIDO es un objetivo best-effort, no obligatorio.",
    strict=False,
)
def test_tesseract_specimen_decision_valido() -> None:
    from src.pipeline.document_pipeline import DocumentPipeline
    from src.schemas import Decision

    pipeline = DocumentPipeline(ocr_engine="tesseract")
    result = pipeline.run(SPECIMEN_FRONT, SPECIMEN_BACK)
    vr = result["validation_result"]

    assert vr.decision == Decision.VALIDO, (
        f"Tesseract decision: {vr.decision.value}. "
        f"Reasons: {[r.message for r in vr.reasons]}"
    )


@pytest.mark.integration
@pytest.mark.skipif(not specimen_available(), reason="Specimen images not found")
@pytest.mark.skipif(not _tesseract_binary_available(), reason="Tesseract binary not in PATH")
def test_tesseract_extracts_some_words() -> None:
    """Sanity check: Tesseract extrae al menos 10 palabras del anverso."""
    from src.ocr.tesseract_engine import TesseractOCREngine

    engine = TesseractOCREngine()
    words = engine.extract_words(SPECIMEN_FRONT, min_confidence=0.5)
    assert len(words) >= 10, f"Expected >=10 words, got {len(words)}"
