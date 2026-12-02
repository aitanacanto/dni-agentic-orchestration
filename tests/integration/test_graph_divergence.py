"""El grafo sin funciones de apoyo (src/agentic, mode="off") reproduce
DocumentPipeline.run(): misma salida, campo a campo.

Es el test de divergencia del grafo; el de la web, que recorre este mismo grafo,
es test_web_graph_runner.py. Usa un subconjunto de casos que cubre las ramas principales: VALIDO,
fallo determinante, MRZ sin parsear, revisión por tope y cobertura insuficiente.
La comparación completa de los 27 casos y los 54 degradados la hacen
scripts/system_evaluation/evaluate_adversarial_cases.py y evaluate_degraded_set.py, los dos con
--system A_grafo.
"""
from __future__ import annotations

import pytest

from scripts.system_evaluation.evaluate_adversarial_cases import iter_cases
from src.agentic.nodes.pipeline_nodes import OUTPUT_KEYS

pytestmark = pytest.mark.integration

SPECIMEN = ("data/raw/4.0/front.jpg", "data/raw/4.0/back.jpg")
CASES = {
    "especimen": "válido",
    "case_07": "revisión por tope (MRZ_ICAO)",
    "case_08": "MRZ sin parsear",
    "case_11": "fallo determinante",
    "case_22": "cobertura insuficiente",
}


def _pair(label: str) -> tuple[str, str]:
    """Anverso y reverso de un documento, los mismos que evalúa evaluate_adversarial_cases."""
    if label == "especimen":
        return SPECIMEN
    return next((front, back) for _, lb, front, back, _ in iter_cases() if lb == label)


@pytest.fixture(scope="module")
def runners():
    """El pipeline y el grafo sin funciones de apoyo, con el mismo OCR."""
    from src.agentic.graph import GraphRunner
    from src.pipeline.document_pipeline import DocumentPipeline
    pipeline = DocumentPipeline(ocr_engine="paddleocr")
    return pipeline, GraphRunner(pipeline, mode="off")


@pytest.mark.parametrize("label", list(CASES))
def test_graph_reproduces_pipeline(runners, label) -> None:
    pipeline, graph = runners
    front, back = _pair(label)
    expected = pipeline.run(front, back)
    got = graph.run(front, back)
    assert set(OUTPUT_KEYS) <= set(got)
    for key in OUTPUT_KEYS:
        a, b = expected[key], got[key]
        if key == "validation_result":
            a, b = a.model_dump(), b.model_dump()
        assert a == b, f"{label}: {key} difiere"


def test_trace_records_every_node_in_order(runners) -> None:
    from src.agentic.nodes.pipeline_nodes import LINEAR_ORDER
    _, graph = runners
    got = graph.run(*_pair("especimen"))
    trace = got["graph_trace"]
    assert [t["node"] for t in trace] == LINEAR_ORDER
    assert [t["order"] for t in trace] == list(range(1, len(LINEAR_ORDER) + 1))
    assert all(t["duration_ms"] >= 0 for t in trace)
    assert [s.step_id.value for s in got["steps"]] == [
        v.code for v in got["validation_result"].verifications]
