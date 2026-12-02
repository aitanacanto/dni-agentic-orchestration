"""Bucle del agente (src/agentic/graph.py, modos agent_*) sin OCR: los nodos del
pipeline son dobles y los del agente, los reales con un catálogo de prueba."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.agentic import planner
from src.agentic.graph import AGENT_CHAIN, RECURSION_LIMIT, agent_topology
from src.agentic.nodes.agent_nodes import PRESUPUESTO_ACCIONES, make_agent_nodes
from src.agentic.planner import COMPLETAR_COBERTURA, RESPALDO, TERMINAR, Accion, Perfil
from src.agentic.tools import Ejecucion, Herramienta
from src.contract import CauseCode, StepId, StepStatus

GAPS = ("NIF_MOD23", "DATES", "CROSS_NIF", "CROSS_NAME", "CROSS_SEX", "CROSS_BIRTHDATE")
RECOMPUTE = ["refresh_fields", "validate", "build_evidence", "decide", "contract"]


def _tool(nombre, verificacion, coste, incorpora=True):
    """Herramienta de prueba que cubre una verificación con un coste dado."""
    def leer(state):
        """Lectura simulada: registra la relectura y, si toca, incorpora un valor."""
        reg = ({"function": "FIELD_REREAD", "target": nombre, "status": "passed",
                "cause": None, "incorporated": incorpora},)
        return Ejecucion(registro=reg, incorporado={nombre: ("v", "m")} if incorpora else {})
    return Herramienta(nombre=nombre, descripcion=nombre, verificaciones=(verificacion,),
                       cara="front", coste_ms=coste, coste_origen="results/prueba",
                       dato_vacio=lambda s: True, leer=leer)


def _catalogo(incorpora=True):
    """Seis herramientas para los seis huecos de GAPS, cada una más cara."""
    # Seis herramientas para seis huecos: el presupuesto (4) se agota antes.
    return {f"t{i}": _tool(f"t{i}", gap, 10.0 * (i + 1), incorpora)
            for i, gap in enumerate(GAPS)}


def _pipeline_nodes():
    """Primera pasada y recálculo de mentira: siempre revisión por cobertura con
    los mismos huecos, para que el planificador nunca se quede sin candidatas."""
    steps = [SimpleNamespace(step_id=StepId(g), status=StepStatus.NOT_EVALUABLE,
                             reason_code=CauseCode.FIELD_NOT_FOUND) for g in GAPS]
    vr = SimpleNamespace(decision=SimpleNamespace(value="revision_manual"),
                         decision_mode="insufficient_coverage")

    def nada(state):
        """Nodo vacío en el lugar de un nodo del pipeline."""
        return {}, ""
    nodes = {n: nada for n in ("read_back", "merge", "parse_mrz", "validate",
                               "build_evidence", "refresh_fields", "document_version")}
    nodes.update({
        "quality": lambda s: ({"quality_below": frozenset()}, ""),
        "read_front": lambda s: ({"front": {"fields": {}, "words": []}}, ""),
        "decide": lambda s: ({"validation_result": vr}, ""),
        "contract": lambda s: ({"verification_steps": steps}, ""),
        "assemble": lambda s: ({"result": {}}, ""),
    })
    return nodes


def _run(catalogo, planificador=planner.siguiente_accion, presupuesto=PRESUPUESTO_ACCIONES):
    """Ejecuta el bucle del agente sobre el estado de prueba."""
    perfil = Perfil("prueba", frozenset({COMPLETAR_COBERTURA}), True, tuple(catalogo))
    nodes = {**_pipeline_nodes(), **make_agent_nodes(catalogo, perfil, planificador)}
    app = agent_topology(nodes).compile()
    return app.invoke({"front_path": "x", "steps": [], "support_steps": [], "support_log": [],
                       "trace": [], "presupuesto": presupuesto, "intentos": [],
                       "agent_log": [], "avisos": []},
                      config={"recursion_limit": RECURSION_LIMIT})


def test_longest_path_fits_the_recursion_limit() -> None:
    final = _run(_catalogo())
    nodes = [t["node"] for t in final["trace"]]
    vuelta = ["actuar", *RECOMPUTE, "observar", "planificar"]
    assert nodes == [*AGENT_CHAIN, *vuelta * PRESUPUESTO_ACCIONES,
                     "document_version", "assemble"]
    assert len(nodes) == 45 <= RECURSION_LIMIT


def test_one_more_action_would_not_fit() -> None:
    # 11 + 8 por acción + 2: con 6 acciones serían 61 nodos.
    with pytest.raises(Exception, match="[Rr]ecursion"):
        _run(_catalogo(), presupuesto=6)


def test_budget_is_enforced_by_code_not_by_the_planner() -> None:
    final = _run(_catalogo())
    log = final["agent_log"]
    assert [e["accion"] for e in log] == ["t0", "t1", "t2", "t3", TERMINAR]
    assert log[-1]["motivo"] == "presupuesto agotado" and log[-1]["presupuesto"] == 0
    assert final["intentos"] == ["t0", "t1", "t2", "t3"] and final["presupuesto"] == 0


def test_an_action_that_incorporates_nothing_is_not_recomputed() -> None:
    final = _run(_catalogo(incorpora=False))
    nodes = [t["node"] for t in final["trace"]]
    assert nodes[len(AGENT_CHAIN):len(AGENT_CHAIN) + 3] == ["actuar", "observar", "planificar"]
    assert "refresh_fields" not in nodes


def test_support_log_links_each_reading_to_its_tool_and_iteration() -> None:
    final = _run(_catalogo())
    assert [(e["tool"], e["iteration"]) for e in final["support_log"]] == \
        [("t0", 1), ("t1", 2), ("t2", 3), ("t3", 4)]


def test_inadmissible_action_is_replaced_by_the_rules_and_logged_as_fallback() -> None:
    def tozudo(obs):  # siempre la misma herramienta, aunque ya no sea candidata
        """Pide siempre la primera herramienta, aunque ya no sea candidata."""
        return Accion("t0", "NIF_MOD23", "la primera", planner.LLM)
    log = _run(_catalogo(), planificador=tozudo)["agent_log"]
    assert [e["decidido_por"] for e in log[:4]] == [planner.LLM, RESPALDO, RESPALDO, RESPALDO]
    assert "respaldo: acción fuera de las candidatas" in log[1]["motivo"]
    assert [e["accion"] for e in log] == ["t0", "t1", "t2", "t3", TERMINAR]


def test_a_planner_that_never_terminates_is_bounded() -> None:
    def nunca_termina(obs):
        """Elige siempre la última candidata y nunca termina."""
        c = obs.candidatas[-1]
        return Accion(c.nombre, c.cubre[0], "la última", planner.LLM)
    final = _run(_catalogo(), planificador=nunca_termina)
    assert len(final["intentos"]) == PRESUPUESTO_ACCIONES
    assert final["agent_log"][-1]["accion"] == TERMINAR


def test_the_scripts_register_the_same_graph_systems() -> None:
    from scripts.system_evaluation import evaluate_adversarial_cases as adv
    from scripts.system_evaluation import evaluate_degraded_set as deg
    from src.agentic.graph import GRAPH_SYSTEMS
    assert adv.GRAPH_MODES == {s: m for s, (m, _) in GRAPH_SYSTEMS.items()}
    assert set(deg.SYSTEMS) == {"A", *GRAPH_SYSTEMS}
    assert all(p in planner.PERFILES for _, p in GRAPH_SYSTEMS.values() if p)


def test_support_info_counts_the_agent_loop_as_support_and_recompute() -> None:
    from scripts.system_evaluation.evaluate_degraded_set import support_info
    trace = [{"node": n, "duration_ms": 1.0} for n in
             [*AGENT_CHAIN, "actuar", *RECOMPUTE, "observar", "planificar",
              "actuar", "observar", "planificar", "document_version", "assemble"]]
    result = {
        "graph_trace": trace,
        "first_pass": {"statuses": {"CROSS_SEX": ["not_evaluable", "FIELD_NOT_FOUND"],
                                    "CROSS_NAME": ["not_evaluable", "FIELD_NOT_FOUND"]}},
        "support_log": [
            {"function": "FIELD_REREAD", "target": "sex", "incorporated": True},
            {"function": "FIELD_REREAD", "target": "given_name", "incorporated": False},
        ],
    }
    final = {"CROSS_SEX": ("passed", None), "CROSS_NAME": ("not_evaluable", "FIELD_NOT_FOUND")}
    info = support_info(result, final)
    assert [e["useful"] for e in info["runs"]] == [True, False]
    # Apoyo: quality, observar y planificar (3 veces cada uno) y actuar (2).
    assert info["ms"] == {"apoyo": 9.0, "recalculo": 5.0, "base": 10.0}


def test_warnings_are_added_when_the_agent_terminates() -> None:
    final = _run(_catalogo())
    # Revisión por cobertura sin caras bajo el umbral: nada que avisar.
    assert final["avisos"] == []


def _edges(mode: str) -> set[tuple[str, str, bool]]:
    """Aristas del grafo de un modo, con un pipeline que no lee nada."""
    from src.agentic.graph import build_graph
    from src.decision.decision_model import DecisionModel
    pipeline = SimpleNamespace(ocr=SimpleNamespace(_ocr=None), decision_model=DecisionModel())
    return {(e.source, e.target, e.conditional)
            for e in build_graph(pipeline, mode).get_graph().edges}


def _chain(*nodes):
    """Aristas fijas que encadenan los nodos en ese orden."""
    return {(a, b, False) for a, b in zip(nodes, nodes[1:])}


def test_a_grafo_b_and_c_keep_their_topology() -> None:
    """Añadir el agente no cambia los grafos de A_grafo, B y C."""
    assert _edges("off") == _chain("__start__", "read_front", "read_back", "merge",
                                   "parse_mrz", "validate", "build_evidence", "decide",
                                   "document_version", "assemble", "contract", "__end__")
    b_y_c = (_chain("__start__", "quality", "read_front", "read_back", "merge", "parse_mrz",
                    "validate", "build_evidence", "decide", "contract", "policy")
             | {("policy", "reread", True), ("policy", "document_version", True),
                ("reread", "refresh_fields", True), ("reread", "document_version", True),
                ("refresh_fields", "validate", False), ("document_version", "assemble", False),
                ("assemble", "__end__", False)})
    assert _edges("always") == _edges("conditional") == b_y_c


def test_agent_topology() -> None:
    assert _edges("agent_rules") == (
        _chain("__start__", *AGENT_CHAIN)
        | {("planificar", "actuar", True), ("planificar", "document_version", True),
           ("actuar", "refresh_fields", True), ("actuar", "observar", True),
           ("refresh_fields", "validate", False), ("document_version", "assemble", False),
           ("assemble", "__end__", False)})


def test_b4_is_b_with_the_redundancy_rereads_after_reread() -> None:
    b4 = _edges("always_all")
    assert b4 == ((_edges("always") - {("reread", "refresh_fields", True),
                                       ("reread", "document_version", True)})
                  | {("reread", "reread_redundancias", False),
                     ("reread_redundancias", "refresh_fields", True),
                     ("reread_redundancias", "document_version", True)})
