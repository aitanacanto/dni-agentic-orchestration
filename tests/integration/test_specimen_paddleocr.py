"""Test de integración: PaddleOCR PP-OCRv5 mobile sobre el espécimen del DNI.

Verificaciones clave:
- line1_source == "ocr": PP-OCRv5 lee la línea 1 del MRZ del reverso en 30 chars completos.
- given_names.value == "CARMEN": el extractor del anverso funciona con latin_PP-OCRv5_mobile_rec.
- model_versions["ocr"] == "paddleocr": el nombre del motor se propaga correctamente.
- pipeline_version == "0.2.0-fase2".
"""
from __future__ import annotations

import pytest

from tests.helpers import SPECIMEN_BACK, SPECIMEN_FRONT, specimen_available

pytest.importorskip("paddleocr", reason="paddleocr not installed — skip PaddleOCR integration tests")


@pytest.fixture(scope="module")
def paddleocr_result():
    """El espécimen pasado por el pipeline con PaddleOCR, una vez por módulo."""
    from src.pipeline.document_pipeline import DocumentPipeline
    pipeline = DocumentPipeline(ocr_engine="paddleocr")
    return pipeline.run(SPECIMEN_FRONT, SPECIMEN_BACK)


@pytest.mark.integration
@pytest.mark.skipif(not specimen_available(), reason="Specimen images not found")
def test_paddleocr_specimen_decision_valido(paddleocr_result) -> None:
    from src.schemas import Decision
    vr = paddleocr_result["validation_result"]
    assert vr.decision == Decision.VALIDO, (
        f"Expected VALIDO, got {vr.decision.value}. "
        f"Reasons: {[r.message for r in vr.reasons]}"
    )
    assert vr.score_documental >= 0.90, f"Score too low: {vr.score_documental}"


@pytest.mark.integration
@pytest.mark.skipif(not specimen_available(), reason="Specimen images not found")
def test_paddleocr_mrz_line1_source_is_ocr(paddleocr_result) -> None:
    """PP-OCRv5 lee la línea 1 del MRZ del reverso en 30 chars completos — sin reconstrucción."""
    ev = paddleocr_result["validation_result"].evidence
    assert ev.mrz is not None, "MRZ should be parsed from back image"

    if ev.mrz.line1_source != "ocr":
        back_text = paddleocr_result.get("back", {}).get("clean_text", "")
        print(f"\n[diagnostic] back clean_text:\n{back_text[:500]}")
        print(f"[diagnostic] mrz.line1_source = {ev.mrz.line1_source}")

    assert ev.mrz.line1_source == "ocr", (
        f"Expected line1_source='ocr', got '{ev.mrz.line1_source}'"
    )


@pytest.mark.integration
@pytest.mark.skipif(not specimen_available(), reason="Specimen images not found")
def test_paddleocr_mrz_all_check_digits_valid(paddleocr_result) -> None:
    ev = paddleocr_result["validation_result"].evidence
    assert ev.mrz is not None
    for digit_name, is_valid in ev.mrz.valid_check_digits.items():
        assert is_valid, f"MRZ check digit '{digit_name}' failed with PaddleOCR"


@pytest.mark.integration
@pytest.mark.skipif(not specimen_available(), reason="Specimen images not found")
def test_paddleocr_nif_extracted_correctly(paddleocr_result) -> None:
    ev = paddleocr_result["validation_result"].evidence
    assert ev.document_number.value == "99999999R", (
        f"NIF: got '{ev.document_number.value}'"
    )
    assert ev.document_number.checksum_ok is True


@pytest.mark.integration
@pytest.mark.skipif(not specimen_available(), reason="Specimen images not found")
def test_paddleocr_given_name_extracted(paddleocr_result) -> None:
    """latin_PP-OCRv5_mobile_rec detecta CARMEN aunque falte la etiqueta NOMBRE en el OCR."""
    ev = paddleocr_result["validation_result"].evidence
    assert ev.given_names.value == "CARMEN", (
        f"Expected given_names='CARMEN', got '{ev.given_names.value}'"
    )
    assert "anverso_ocr" in ev.given_names.sources, (
        f"Expected 'anverso_ocr' in sources, got {ev.given_names.sources}"
    )


@pytest.mark.integration
@pytest.mark.skipif(not specimen_available(), reason="Specimen images not found")
def test_paddleocr_ocr_confidence_propagated(paddleocr_result) -> None:
    ev = paddleocr_result["validation_result"].evidence
    assert ev.surname_1.ocr_confidence > 0.0, (
        f"Expected ocr_confidence > 0, got {ev.surname_1.ocr_confidence}"
    )


@pytest.mark.integration
@pytest.mark.skipif(not specimen_available(), reason="Specimen images not found")
def test_paddleocr_name_mrz_match(paddleocr_result) -> None:
    """Nombre+apellidos del anverso deben coincidir por fuzzy con given_names+surname de la MRZ."""
    cv = paddleocr_result["validation"]["cross_validation"]
    nm = cv["name_mrz"]
    assert nm["status"] in {"match", "fuzzy_match"}, (
        f"Expected match/fuzzy_match, got {nm['status']}. "
        f"front={nm['front_value']!r}, back={nm['back_value']!r}"
    )
    assert nm["score"] >= 0.85, f"Score too low: {nm['score']}"


@pytest.mark.integration
@pytest.mark.skipif(not specimen_available(), reason="Specimen images not found")
def test_paddleocr_model_versions(paddleocr_result) -> None:
    vr = paddleocr_result["validation_result"]
    ocr_ver = vr.model_versions.get("ocr", "")
    assert "paddleocr" in ocr_ver, (
        f"Expected 'paddleocr' in model_versions['ocr'], got {vr.model_versions}"
    )
    assert vr.pipeline_version == "0.2.0-fase2", (
        f"Expected pipeline_version='0.2.0-fase2', got '{vr.pipeline_version}'"
    )
