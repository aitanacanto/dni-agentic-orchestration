"""Métricas de evaluate_degraded_set.py, sin ejecutar ningún sistema."""
from __future__ import annotations

from scripts.system_evaluation.evaluate_degraded_set import unchecked_acceptances


def _row(doc_id, decision, **unchecked):
    """Documento con su veredicto y sus verificaciones sin comprobar."""
    return {"id": doc_id, "decision": decision, "unchecked": unchecked}


def test_acceptances_with_unchecked_front_redundancies() -> None:
    rows = [
        _row("a", "valido", FRONT_EXPIRY_CONSISTENCY="FIELD_NOT_FOUND"),
        _row("b", "valido"),
        _row("c", "valido", FRONT_NIF_CONSISTENCY="FIELD_NOT_FOUND",
             FRONT_SUPPORT_CONSISTENCY="LOW_OCR_CONFIDENCE"),
        # Fuera: no es válido, o lo que falta es central (eso ya lo impide la cobertura).
        _row("d", "revision_manual", FRONT_EXPIRY_CONSISTENCY="FIELD_NOT_FOUND"),
        _row("e", "valido", CROSS_NAME="FIELD_NOT_FOUND"),
    ]
    m = unchecked_acceptances(rows)
    assert (m["n"], m["de"]) == (2, 4)
    assert m["por_verificacion"] == {"FRONT_EXPIRY_CONSISTENCY": 1, "FRONT_NIF_CONSISTENCY": 1,
                                     "FRONT_SUPPORT_CONSISTENCY": 1}
    assert m["documentos"]["c"] == {"FRONT_NIF_CONSISTENCY": "FIELD_NOT_FOUND",
                                    "FRONT_SUPPORT_CONSISTENCY": "LOW_OCR_CONFIDENCE"}


def _entry(it, objetivo, accion, por="reglas", obs=None, **detalle):
    """Entrada del registro de decisiones del agente."""
    e = {"iteracion": it, "objetivo": objetivo, "accion": accion, "objetivo_hueco": None,
         "decidido_por": por, "motivo": "m", "observacion": obs or {"it": it}}
    if detalle:
        e["detalle"] = detalle
    return e


def _agent_row(doc_id, decision, mode, log, unchecked=None, avisos=()):
    """Documento de una ejecución del agente, con su registro y sus avisos."""
    return {"id": doc_id, "decision": decision, "decision_mode": mode,
            "unchecked": unchecked or {}, "agent_log": log, "avisos": list(avisos)}


def test_objective_reached() -> None:
    from scripts.system_evaluation.evaluate_degraded_set import objective_reached
    cob = [_entry(1, "completar_cobertura", "releer_sexo"), _entry(2, "ninguno", "terminar")]
    assert objective_reached(_agent_row("a", "valido", "weighted_score", cob)) is True
    assert objective_reached(_agent_row("a", "revision_manual", "insufficient_coverage",
                                        cob)) is False
    acc = [_entry(1, "verificar_aceptacion", "terminar")]
    assert objective_reached(_agent_row("b", "valido", "weighted_score", acc,
                                        {"FRONT_SUPPORT_CONSISTENCY": "FIELD_NOT_FOUND"})) is False
    assert objective_reached(_agent_row("b", "invalido", "hard_rule_failure", acc)) is True
    assert objective_reached(_agent_row("c", "invalido", "hard_rule_failure",
                                        [_entry(1, "ninguno", "terminar")])) is None


def test_agent_summary_counts_fallbacks_invalid_outputs_and_llm_time() -> None:
    from scripts.system_evaluation.evaluate_degraded_set import agent_summary
    rows = [
        _agent_row("a", "valido", "weighted_score",
                   [_entry(1, "completar_cobertura", "releer_sexo", "llm", llm_ms=100.0,
                           salidas_invalidas=0),
                    _entry(2, "verificar_aceptacion", "releer_validez", "respaldo", llm_ms=50.0,
                           salidas_invalidas=2),
                    _entry(3, "verificar_aceptacion", "terminar", "llm", llm_ms=10.0,
                           salidas_invalidas=0)],
                   avisos=[{"codigo": "ACEPTADO_SIN_COMPROBAR"}]),
        {"id": "sin_agente", "decision": "valido", "unchecked": {}},
    ]
    s = agent_summary(rows)
    assert s["acciones_por_documento"]["total"] == 2
    assert (s["usos_del_respaldo"], s["salidas_invalidas"]) == (1, 2)
    assert s["tiempo_llm_ms_por_documento"] == {"media": 160.0, "total": 160.0}
    assert s["cambios_de_objetivo"]["documentos"] == 1
    assert s["avisos"] == {"ACEPTADO_SIN_COMPROBAR": 1}


def test_compare_agent_runs_only_compares_identical_observations(tmp_path) -> None:
    import json

    from scripts.agent.compare_agent_runs import compare

    def run(folder, log):
        """Carpeta con una ejecución de un documento con ese registro del agente."""
        folder.mkdir()
        (folder / "degraded_results.json").write_text(json.dumps(
            {"documentos": [{"id": "d", "agent_log": log}]}), encoding="utf-8")
        return folder

    d = run(tmp_path / "D", [_entry(1, "c", "releer_sexo"), _entry(2, "c", "releer_nombre"),
                             _entry(3, "c", "terminar")])
    e = run(tmp_path / "E", [_entry(1, "c", "releer_sexo"),
                             _entry(2, "c", "terminar", obs={"it": 2}),
                             ])
    out = compare(d, e)
    assert (out["decisiones_comparables"], out["coinciden"]) == (2, 1)
    assert out["distintos"]["d"]["divergencia"] == 2
