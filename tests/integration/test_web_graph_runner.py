"""La web (web/traced_graph.py) da la misma salida que GraphRunner.

La web recorre el grafo con app.stream() para avisar de cada nodo, con el mismo
estado de entrada y la misma salida que GraphRunner (initial_state y output).
Este test comprueba, con el espécimen y en las cinco configuraciones de la web,
que esa salida es la de GraphRunner.run() con el mismo sistema, y que avisa de
cada nodo de la traza, en orden. Que el grafo `off` (sistema A) reproduce
DocumentPipeline.run() lo comprueba test_graph_divergence.py.

D y E se añadieron sin poder ejecutarlos en la nube (sin modelos de OCR):
PENDIENTE DEL PORTÁTIL (docs/agente/plan_portatil.md). E se prueba solo con un
modelo simulado, como en tests/unit/test_llm_planner.py: nunca con el real.
"""
from __future__ import annotations

import pytest

from src.agentic.nodes.pipeline_nodes import OUTPUT_KEYS

pytestmark = pytest.mark.integration

FRONT = "data/raw/4.0/front.jpg"
BACK = "data/raw/4.0/back.jpg"


@pytest.fixture(scope="module")
def pipeline():
    """Un pipeline con PaddleOCR para todo el módulo."""
    from src.pipeline.document_pipeline import DocumentPipeline
    return DocumentPipeline(ocr_engine="paddleocr")


# duration_ms es el tiempo medido en cada ejecución: no se compara.
def _steps(result: dict) -> list[dict]:
    """Los pasos del resultado sin sus tiempos."""
    return [s.model_dump(mode="json", exclude={"duration_ms"}) for s in result["steps"]]


def _support_log(result: dict) -> list[dict]:
    """El registro de apoyo sin sus tiempos."""
    return [{k: v for k, v in entry.items() if k != "duration_ms"}
            for entry in result["support_log"]]


def _agent_log(result: dict) -> list[dict]:
    """agent_log sin tiempos: la duración de cada decisión y la del modelo."""
    out = []
    for e in result["agent_log"]:
        e = {k: v for k, v in e.items() if k != "duracion_ms"}
        if "detalle" in e:
            e["detalle"] = {**{k: v for k, v in e["detalle"].items() if k != "llm_ms"},
                            "intentos": [{k: v for k, v in i.items() if k != "llm_ms"}
                                         for i in e["detalle"]["intentos"]]}
        out.append(e)
    return out


def _assert_same(system: str, got: dict, expected: dict, events: list, starts: list) -> None:
    """La web y GraphRunner dan la misma salida y la web emite todos sus eventos."""
    for key in OUTPUT_KEYS:
        a, b = expected[key], got[key]
        if key == "validation_result":
            a, b = a.model_dump(), b.model_dump()
        assert a == b, f"{system}: {key} difiere"
    assert _steps(got) == _steps(expected)
    assert _support_log(got) == _support_log(expected)
    for key in ("quality_below", "first_pass"):
        assert got[key] == expected[key], f"{system}: {key} difiere"
    if "agent_log" in expected:
        assert _agent_log(got) == _agent_log(expected)
        assert got["avisos"] == expected["avisos"]
        assert got["agent_profile"] == expected["agent_profile"]

    nodes = [t["node"] for t in got["graph_trace"]]
    assert nodes == [t["node"] for t in expected["graph_trace"]]
    assert starts == nodes
    assert [ev["step"] for ev in events] == nodes
    assert all(ev["type"] == "node_done" and ev["title"] for ev in events)


@pytest.mark.parametrize("system", ["A", "B", "C", "D"])
def test_web_runner_matches_graph_runner(pipeline, system) -> None:
    from src.agentic.graph import GraphRunner
    from web.traced_graph import WEB_SYSTEMS, TracedGraphRunner

    events, starts = [], []
    got = TracedGraphRunner(pipeline, system, events.append, starts.append).run(FRONT, BACK)
    expected = GraphRunner.for_system(WEB_SYSTEMS[system], pipeline).run(FRONT, BACK)
    _assert_same(system, got, expected, events, starts)
    if system == "D":
        from src.explanation import explain
        # La explicación de la web cuenta qué hizo el agente.
        assert "Qué hizo el agente:" in explain(got)


class _ModeloSimulado:
    """Elige la primera candidata y su primer hueco; sin candidatas, termina.
    Determinista: dos instancias deciden lo mismo ante la misma observación."""
    modelo = "simulado"

    def completar(self, msgs, esq):
        """Elige siempre la primera candidata, o termina si no hay ninguna."""
        import json
        entrada = json.loads(msgs[-1]["content"])
        if entrada["candidatas"]:
            c = entrada["candidatas"][0]
            return json.dumps({"accion": c["nombre"], "objetivo_hueco": c["cubre"][0],
                               "motivo": "primera candidata"})
        return json.dumps({"accion": "terminar", "objetivo_hueco": None, "motivo": "nada que hacer"})


def test_web_runner_matches_graph_runner_e_with_a_simulated_model(pipeline) -> None:
    from src.agentic.graph import GraphRunner
    from src.agentic.llm_planner import PlanificadorLLM
    from web.traced_graph import TracedGraphRunner

    events, starts = [], []
    got = TracedGraphRunner(pipeline, "E", events.append, starts.append,
                            planificador=PlanificadorLLM(_ModeloSimulado())).run(FRONT, BACK)
    expected = GraphRunner.for_system(
        "E", pipeline, planificador=PlanificadorLLM(_ModeloSimulado())).run(FRONT, BACK)
    _assert_same("E", got, expected, events, starts)
    assert {e["decidido_por"] for e in got["agent_log"][:-1]} <= {"llm"}
