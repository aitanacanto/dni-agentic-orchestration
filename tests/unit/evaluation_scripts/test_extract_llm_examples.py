"""Extracción de ejemplos del prompt desde decisiones de D (sin ejecutar nada)."""
from __future__ import annotations

from dataclasses import replace

from scripts.agent import extract_llm_examples as X
from src.agentic import planner as P
from src.agentic.planner import Accion, Candidata, Hueco, Observacion

OBS = Observacion(1, "valido", "weighted_score", "verificar_aceptacion",
                  (Hueco("FRONT_EXPIRY_CONSISTENCY", "not_evaluable", "FIELD_NOT_FOUND", False),),
                  (), (Candidata("releer_validez", "Relee la validez.",
                                 ("FRONT_EXPIRY_CONSISTENCY",), None),), (), 4)


def _run():
    """Ejecución de D con dos documentos y tres decisiones."""
    e1 = P.entrada_registro(OBS, Accion("releer_validez", "FRONT_EXPIRY_CONSISTENCY", "m"), 1.0)
    e2 = P.entrada_registro(replace(OBS, iteracion=2), Accion("terminar", None, "fin"), 1.0)
    return {"meta": {"agent_profile": "D"},
            "documentos": [{"id": "doc1", "agent_log": [e1, e2]},
                           {"id": "doc2", "agent_log": [e1]}]}


def test_the_stored_observation_round_trips() -> None:
    e = P.entrada_registro(OBS, Accion("terminar", None, "x"), 0.0)
    assert P.observacion_desde_dict(e["observacion"]) == OBS


def test_an_example_is_what_the_model_would_see_and_what_d_answered() -> None:
    (doc, e), = X.elegir(X.decisiones(_run()), ["doc1:1"], 0)[:1]
    ej = X.ejemplo(e)
    assert ej["salida"] == {"accion": "releer_validez",
                            "objetivo_hueco": "FRONT_EXPIRY_CONSISTENCY", "motivo": "m"}
    assert ej["entrada"]["objetivo"] == "verificar_aceptacion"


def test_auto_takes_one_decision_per_objective_and_action() -> None:
    elegidas = X.elegir(X.decisiones(_run()), [], 5)
    assert [(d, e["accion"]) for d, e in elegidas] == [("doc1", "releer_validez"),
                                                       ("doc1", "terminar")]


def test_benchmark_measures_validity_and_agreement_with_d() -> None:
    import json

    from scripts.agent.benchmark_llm_planner import medir, resumen
    from src.agentic.llm_planner import PlanificadorLLM

    class Simulado:
        """Modelo que da primero una acción válida y luego algo que no es JSON."""
        modelo = "simulado"
        salidas = [json.dumps({"accion": "releer_validez",
                               "objetivo_hueco": "FRONT_EXPIRY_CONSISTENCY", "motivo": "x"}),
                   "no es json"]

        def completar(self, msgs, esq):
            return self.salidas.pop(0)

    filas = medir(PlanificadorLLM(Simulado(), reintentos=0),
                  X.decisiones(_run())[:2])
    r = resumen(filas)
    assert (r["decisiones"], r["salidas_no_validas"], r["coinciden_con_d"]) == (2, 1, 1)
    assert filas[1]["accion_modelo"] is None and "JSON" in filas[1]["error"]
