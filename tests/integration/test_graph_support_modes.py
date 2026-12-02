"""Sistemas B y C sobre documentos del conjunto degradado: el filtro de calidad y la
relectura actúan donde deben."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration

MANIFEST = Path("data/degraded/manifest.json")


def _doc(doc_id: str) -> tuple[str, str]:
    """Anverso y reverso de un documento degradado, según el manifiesto."""
    docs = json.loads(MANIFEST.read_text(encoding="utf-8"))["documents"]
    (doc,) = [d for d in docs if d["id"] == doc_id]
    if not (Path(doc["front"]).is_file() and Path(doc["back"]).is_file()):
        pytest.skip("Faltan las imágenes degradadas, que no se versionan: "
                    "python scripts/data_generation/generate_degraded_set.py")
    return doc["front"], doc["back"]


@pytest.fixture(scope="module")
def systems():
    """Los grafos de B (always) y C (conditional) sobre un mismo pipeline."""
    from src.agentic.graph import GraphRunner
    from src.pipeline.document_pipeline import DocumentPipeline
    pipeline = DocumentPipeline(ocr_engine="paddleocr")
    return {m: GraphRunner(pipeline, mode=m) for m in ("always", "conditional")}


def _status(result: dict, step_id: str) -> tuple[str, str | None]:
    """Estado y motivo de un paso del resultado."""
    (s,) = [s for s in result["steps"] if s.step_id.value == step_id]
    return s.status.value, s.reason_code.value if s.reason_code else None


def _reread_log(result: dict) -> list[tuple[str, str]]:
    """(campo, acción) de cada relectura de campo del registro de apoyo."""
    return [(e["target"], e["action"]) for e in result["support_log"]
            if e["function"] == "FIELD_REREAD"]


def test_c_recovers_the_name_and_detects_the_manipulation(systems) -> None:
    r = systems["conditional"].run(*_doc("case_13__blur_s2"))
    assert r["first_pass"]["decision"] == "revision_manual"
    assert r["validation_result"].decision.value == "invalido"
    assert _status(r, "CROSS_NAME") == ("failed", "MRZ_NAME_MISMATCH")
    assert r["front"]["fields"]["name"] == "JUAN"
    assert r["front"]["fields"]["field_origins"]["name"] == "anverso_ocr"


def test_front_below_quality_blocks_reread_in_c_but_not_in_b(systems) -> None:
    c = systems["conditional"].run(*_doc("case_21__blur_s3"))
    b = systems["always"].run(*_doc("case_21__blur_s3"))
    for r in (b, c):
        assert r["quality_below"] == ["front"]
        assert _status(r, "CROSS_BIRTHDATE") == ("not_evaluable", "INSUFFICIENT_IMAGE_QUALITY")
        assert _status(r, "MRZ_ICAO")[0] == "passed"
        assert r["validation_result"].decision.value != "invalido"  # sin el falso inválido
    assert _reread_log(c) == []
    assert [f for f, _ in _reread_log(b)] == ["given_name", "surnames", "sex"]


def test_b_rereads_fields_already_read_and_discards_the_result(systems) -> None:
    b = systems["always"].run(*_doc("case_21__original"))
    c = systems["conditional"].run(*_doc("case_21__original"))
    assert _reread_log(b) == [("given_name", "descartar"), ("surnames", "descartar"),
                              ("sex", "descartar")]
    assert not any(e["discrepancy"] for e in b["support_log"])
    assert _reread_log(c) == []
    assert b["validation_result"].model_dump() == c["validation_result"].model_dump()
