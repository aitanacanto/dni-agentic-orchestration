"""Adaptador del contrato sobre los 27 casos adversariales (PaddleOCR).

- El adaptador no falla en ningún caso (modo estricto: cualquier mapeo ambiguo
  o incoherente lanza).
- Para cada caso y verificación, el estado del contrato es el de la verificación.

Tarda varios minutos.
"""
from __future__ import annotations

import pytest

pytest.importorskip("paddleocr", reason="paddleocr not installed")

from scripts.system_evaluation.evaluate_adversarial_cases import iter_cases  # noqa: E402
from src.contract import StepResult, StepStatus, status_from_passed  # noqa: E402
from src.contract.legacy_adapter import adapt_verifications  # noqa: E402

CASES = [(label, front, back) for _, label, front, back, _ in iter_cases() if front and back]
LABELS = [label for label, _, _ in CASES]
_PATHS = {label: (front, back) for label, front, back in CASES}

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def runs():
    """Ejecuta cada caso bajo demanda, una sola vez."""
    from src.pipeline.document_pipeline import DocumentPipeline

    pipeline = DocumentPipeline(ocr_engine="paddleocr")
    cache: dict[str, dict] = {}

    def get(label: str) -> dict:
        """Resultado del pipeline para un caso, calculado la primera vez."""
        if label not in cache:
            front, back = _PATHS[label]
            cache[label] = pipeline.run(front, back)
        return cache[label]

    return get


def test_all_27_cases_are_enumerated() -> None:
    assert len(CASES) == 27


@pytest.mark.parametrize("label", LABELS)
def test_adapter_keeps_current_states(runs, label) -> None:
    result = runs(label)
    verifications = result["validation_result"].verifications
    steps = adapt_verifications(result, strict=True)

    assert [s.step_id.value for s in steps] == [v.code for v in verifications]
    for v, s in zip(verifications, steps):
        assert s.status is status_from_passed(v.passed), (label, v.code)
        assert s.status is not StepStatus.NOT_APPLICABLE
        assert s.duration_ms is None
        assert StepResult.model_validate_json(s.model_dump_json()) == s

