"""Comparador de ejecuciones del conjunto degradado (scripts/agent/compare_degraded_runs.py)."""
from __future__ import annotations

import json

from scripts.agent.compare_degraded_runs import VERDICT_KEYS, compare


def _run(path, system, docs):
    """Carpeta con una ejecución del conjunto degradado escrita a mano."""
    path.mkdir()
    (path / "degraded_results.json").write_text(json.dumps({
        "meta": {"system": system, "head": "x", "manifest_sha256": "m"},
        "resumen": {"5_tiempo": {"segundos_ejecucion_completa": 1.0}},
        "documentos": docs}), encoding="utf-8")
    return path


def _doc(**kw):
    """Documento de una ejecución con las claves que compara el comparador."""
    base = {k: None for k in VERDICT_KEYS}
    base.update({"id": "d1", "decision": "valido", "seconds": 1.0,
                 "support_runs": [{"target": "given_name"}, {"target": "sex"}]})
    base.update(kw)
    return base


def test_verdicts_and_states_ignore_the_order_of_support_work(tmp_path) -> None:
    c = _run(tmp_path / "C", "C", [_doc()])
    d = _run(tmp_path / "D", "D_min", [_doc(support_runs=[{"target": "sex"},
                                                          {"target": "given_name"}])])
    assert compare(c, d) == 1                 # todas las claves: el orden cuenta
    assert compare(c, d, VERDICT_KEYS) == 0   # solo el resultado


def test_nested_times_are_ignored_but_nested_values_are_not(tmp_path) -> None:
    c = _run(tmp_path / "C", "C", [_doc(
        support_runs=[{"target": "sex", "value": "M", "duration_ms": 37.8}],
        agent_log=[{"accion": "releer_sexo", "duracion_ms": 0.02}])])
    same = _run(tmp_path / "C2", "C", [_doc(
        support_runs=[{"target": "sex", "value": "M", "duration_ms": 41.2}],
        agent_log=[{"accion": "releer_sexo", "duracion_ms": 0.05}])])
    other = _run(tmp_path / "C3", "C", [_doc(
        support_runs=[{"target": "sex", "value": "F", "duration_ms": 37.8}],
        agent_log=[{"accion": "releer_sexo", "duracion_ms": 0.02}])])
    assert compare(c, same) == 0
    assert compare(c, other) == 1


def test_verdicts_and_states_catch_a_different_state(tmp_path) -> None:
    c = _run(tmp_path / "C", "C", [_doc(verification_status={"CROSS_NAME": "passed"})])
    d = _run(tmp_path / "D", "D", [_doc(verification_status={
        "CROSS_NAME": "not_evaluable:FIELD_NOT_FOUND"})])
    assert compare(c, d, VERDICT_KEYS) == 1
