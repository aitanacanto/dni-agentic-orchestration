"""El script de evaluación solo LEE los ground truth y escribe en --out-dir.

Usa un pipeline simulado (sin OCR) para comprobar la mecánica de E/S.
"""
from __future__ import annotations

import json
from pathlib import Path

from scripts.system_evaluation import evaluate_adversarial_cases as ev
from src.decision.decision_model import DecisionModel
from src.schemas import Decision, DocumentEvidence, FieldEvidence, ValidationResult, Verification


class _FakePipeline:
    """Pipeline que no lee las imágenes y siempre da el mismo resultado válido."""
    def __init__(self, ocr_engine: str = "paddleocr") -> None:
        pass

    def run(self, front: str, back: str) -> dict:
        evidence = DocumentEvidence(
            document_number=FieldEvidence(), surname_1=FieldEvidence(),
            surname_2=FieldEvidence(), given_names=FieldEvidence(),
            birth_date=FieldEvidence(), expiry_date=FieldEvidence(),
            sex=FieldEvidence(), nationality=FieldEvidence(),
        )
        vr = ValidationResult(
            decision=Decision.VALIDO, confidence=1.0, evidence=evidence, reasons=[],
            verifications=[Verification(code="NIF_MOD23", name="n", weight=0.2,
                                        is_hard_rule=True, passed=True, message="m")],
            explanation="", pipeline_version="fake", model_versions={"ocr": "fake"},
        )
        return {"validation_result": vr, "front": {"fields": {}}}


def _snapshot() -> dict[Path, bytes]:
    """Bytes de cada fichero de data/synthetic, para ver que nadie lo toca."""
    return {p: p.read_bytes() for p in ev.SYNTHETIC_DIR.rglob("*") if p.is_file()}


def test_evaluation_does_not_write_ground_truth(monkeypatch, tmp_path) -> None:
    import src.pipeline.document_pipeline as dp
    monkeypatch.setattr(dp, "DocumentPipeline", _FakePipeline)

    before = _snapshot()
    rows, results = ev.run_evaluation()
    ev.write_csv(rows, tmp_path / ev.CSV_NAME)
    ev.write_results(results, tmp_path / ev.RESULTS_NAME)

    assert _snapshot() == before
    assert len(rows) == 27
    saved = json.loads((tmp_path / ev.RESULTS_NAME).read_text(encoding="utf-8"))
    assert set(saved) == {"meta", "cases"}
    assert len(saved["cases"]) == 27
    assert saved["cases"]["case_21"]["verification_status"] == {"NIF_MOD23": "passed"}


def _mrz(line1_source: str, composite_ok: bool):
    """MRZ del espécimen con el compuesto bien o mal y la línea 1 del origen dado."""
    from src.mrz.td1_parser import _parse_td1_lines
    from tests.unit.pipeline.test_specimen_rules import MRZ_LINE1, MRZ_LINE2, MRZ_LINE3
    line2 = MRZ_LINE2 if composite_ok else MRZ_LINE2[:-1] + "0"
    return _parse_td1_lines(MRZ_LINE1, line2, MRZ_LINE3, line1_source=line1_source)


def test_failing_check_digits() -> None:
    assert DecisionModel.mrz_failed_check_digits(None) == []
    assert DecisionModel.mrz_failed_check_digits(_mrz("ocr", composite_ok=True)) == []
    assert DecisionModel.mrz_failed_check_digits(_mrz("ocr", composite_ok=False)) == ["composite"]


def test_failing_check_digits_ignores_unverifiable_digit() -> None:
    # Con la línea 1 reconstruida, el dígito del nº de documento no cuenta aunque
    # falle: lo calcula el sistema.
    mrz = _mrz("reconstructed", composite_ok=True)
    mrz = mrz.model_copy(update={"valid_check_digits": {**mrz.valid_check_digits,
                                                        "document_number": False}})
    assert DecisionModel.mrz_failed_check_digits(mrz) == []


def test_diagnosis_requires_expected_check_digits() -> None:
    expected = {"decision": "revision_manual", "failing_verifications": ["MRZ_ICAO"],
                "reason_codes": [], "failing_check_digits": ["document_number"]}
    actual = {"decision": "revision_manual", "failing_verifications": ["MRZ_ICAO"],
              "reason_codes": [], "failing_check_digits": ["composite"]}
    assert ev.diagnosis_matches(expected, actual) is False
    actual["failing_check_digits"] = ["document_number"]
    assert ev.diagnosis_matches(expected, actual) is True


def test_acceptable_decision() -> None:
    control = {"expected_decision": "valido", "acceptable_decisions": ["valido", "revision_manual"]}
    assert ev.acceptable_decision_matches(control, "revision_manual") is True
    assert ev.acceptable_decision_matches(control, "invalido") is False
    # Sin lista, la única decisión aceptable es la esperada.
    attack = {"expected_decision": "invalido"}
    assert ev.acceptable_decision_matches(attack, "invalido") is True
    assert ev.acceptable_decision_matches(attack, "revision_manual") is False


def test_acceptable_decisions_only_where_design_allowed_it() -> None:
    """Solo los casos cuya nota de diseño ya admitía otra decisión llevan la lista,
    y la decisión esperada siempre está en ella."""
    with_list = {}
    for p in ev.SYNTHETIC_DIR.glob("case*/ground_truth.json"):
        gt = json.loads(p.read_text(encoding="utf-8"))
        if "acceptable_decisions" in gt:
            with_list[gt["case_id"]] = gt
            assert gt["expected_decision"] in gt["acceptable_decisions"]
            assert "_degradation_tolerance_note" in gt
    assert sorted(with_list) == ["case_21", "case_22", "case_23", "case_24"]


def test_ground_truth_has_no_result_fields() -> None:
    result_keys = {"evaluated_at", "pipeline_version"}
    for p in ev.SYNTHETIC_DIR.glob("case*/ground_truth.json"):
        gt = json.loads(p.read_text(encoding="utf-8"))
        for block in [gt, *(gt.get("variants") or [])]:
            leaked = {k for k in block
                      if k.startswith(("actual_", "matches_")) or k in result_keys}
            assert not leaked, f"{p}: {sorted(leaked)}"
