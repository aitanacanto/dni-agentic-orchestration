"""Test de integración: motor docTR sobre el espécimen del DNI.

Contrato:
- line1_source == "reconstructed" (docTR degrada la línea 1 del MRZ del reverso,
  así que el pipeline la reconstruye desde NIF + número de soporte del anverso)
- decision == REVISION_MANUAL por cobertura insuficiente. Con docTR no se lee del
  reverso ni el NIF ni el soporte, y compararlos con una línea 1 reconstruida a
  partir del anverso sería circular: la regla de origen deja CROSS_NIF y
  CROSS_SUPPORT NO EVALUABLES y la de cobertura impide aceptar el documento.
"""
from __future__ import annotations

import pytest

from tests.helpers import SPECIMEN_BACK, SPECIMEN_FRONT, specimen_available


@pytest.mark.integration
@pytest.mark.skipif(not specimen_available(), reason="Specimen images not found")
def test_doctr_specimen_decision_revision_by_coverage() -> None:
    """Ver el docstring del módulo: sin NIF ni soporte del reverso no se acepta."""
    from src.pipeline.document_pipeline import DocumentPipeline
    from src.schemas import Decision

    pipeline = DocumentPipeline(ocr_engine="doctr")
    result = pipeline.run(SPECIMEN_FRONT, SPECIMEN_BACK)
    vr = result["validation_result"]
    verifs = {v.code: v for v in vr.verifications}

    assert (vr.decision, vr.decision_mode) == (Decision.REVISION_MANUAL, "insufficient_coverage"), (
        f"Got {vr.decision.value}/{vr.decision_mode}. "
        f"Reasons: {[r.message for r in vr.reasons]}"
    )
    assert verifs["CROSS_NIF"].passed is None
    assert verifs["CROSS_SUPPORT"].passed is None
    assert "INSUFFICIENT_COVERAGE" in {r.code for r in vr.reasons}
    # Todo lo que sí se ha podido evaluar se supera.
    assert vr.score_documental >= 0.90, f"Score too low: {vr.score_documental}"


@pytest.mark.integration
@pytest.mark.skipif(not specimen_available(), reason="Specimen images not found")
def test_doctr_mrz_line1_source_is_reconstructed() -> None:
    """docTR degrada la línea 1 del MRZ (27 chars en vez de 30), por lo que
    line1_source debe ser 'reconstructed' — el fallback de validación cruzada.
    """
    from src.pipeline.document_pipeline import DocumentPipeline

    pipeline = DocumentPipeline(ocr_engine="doctr")
    result = pipeline.run(SPECIMEN_FRONT, SPECIMEN_BACK)
    ev = result["validation_result"].evidence

    assert ev.mrz is not None, "MRZ should be parsed from back image"
    assert ev.mrz.line1_source == "reconstructed", (
        f"Expected 'reconstructed' for docTR, got '{ev.mrz.line1_source}'"
    )


@pytest.mark.integration
@pytest.mark.skipif(not specimen_available(), reason="Specimen images not found")
def test_doctr_mrz_all_check_digits_valid() -> None:
    from src.pipeline.document_pipeline import DocumentPipeline

    pipeline = DocumentPipeline(ocr_engine="doctr")
    result = pipeline.run(SPECIMEN_FRONT, SPECIMEN_BACK)
    ev = result["validation_result"].evidence

    assert ev.mrz is not None
    for digit_name, is_valid in ev.mrz.valid_check_digits.items():
        assert is_valid, f"MRZ check digit '{digit_name}' failed with docTR"
