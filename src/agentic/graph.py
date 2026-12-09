"""Grafo de validación (LangGraph): el orquestador de los sistemas del experimento.

Sus nodos envuelven los pasos del pipeline; el grafo decide el orden y, de B a E, cuándo
usar las funciones de apoyo. Modos:
- off (A_grafo): lineal, sin apoyo. Reproduce DocumentPipeline.run().
- always (B), conditional (C) y always_all (B4):
      quality -> read_front -> ... -> decide -> contract -> policy
      policy --(plan)--> reread --(algo recuperado)--> refresh_fields -> validate ...
      policy --(sin plan)--> document_version -> assemble
  B y C solo difieren en la política; B4 añade reread_redundancias detrás de reread.
- agent_rules (D, D_min) y agent_llm (E):
      ... -> contract -> observar -> planificar --(herramienta)--> actuar
      actuar --(incorporó algo)--> refresh_fields -> validate -> ... -> observar
      planificar --(terminar)--> document_version -> assemble
  En E elige un modelo de lenguaje; si su respuesta no vale, el planificador de reglas.
  En D_lector las herramientas leen el recorte con el LLM en lugar de PaddleOCR.
"""
from __future__ import annotations

import time
from collections.abc import Callable

from langgraph.graph import END, START, StateGraph

from src.agentic import planner
from src.agentic.nodes.agent_nodes import PRESUPUESTO_ACCIONES, Planificador, make_agent_nodes
from src.agentic.nodes.always_redundancy_nodes import make_always_redundancy_node
from src.agentic.nodes.pipeline_nodes import LINEAR_ORDER, make_nodes
from src.agentic.nodes.support_nodes import make_support_nodes
from src.agentic.quality_gate import QualityMarkingModel
from src.agentic.state import GraphState, NodeTrace
from src.agentic.tools import catalogo
from src.reread.field_reread import OcrFn, paddle_ocr_fn

MODES = ("off", "always", "conditional", "always_all", "agent_rules", "agent_llm")
AGENT_MODES = ("agent_rules", "agent_llm")
RECURSION_LIMIT = 60

# Sistema del experimento -> (modo del grafo, perfil del agente). A no está: es el
# pipeline directo. Los scripts de evaluación leen de aquí.
GRAPH_SYSTEMS: dict[str, tuple[str, str | None]] = {
    "A_grafo": ("off", None),
    "B": ("always", None),
    "C": ("conditional", None),
    "B4": ("always_all", None),
    "D_min": ("agent_rules", "D_min"),
    "D": ("agent_rules", "D"),
    "E": ("agent_llm", "D"),
    "E_libre": ("agent_llm", "D_libre"),
    "D_lector": ("agent_rules", "D"),
}
# Sistemas cuyas herramientas leen con el LLM (llm_reader) en lugar de PaddleOCR.
LECTOR_LLM: frozenset[str] = frozenset({"D_lector"})

# Pasos comunes a todos los modos con apoyo, desde la calidad hasta el contrato.
PIPELINE_CHAIN = ["quality", "read_front", "read_back", "merge", "parse_mrz", "validate",
                  "build_evidence", "decide", "contract"]
# Primera pasada del bucle del agente, hasta la primera decisión del planificador.
AGENT_CHAIN = PIPELINE_CHAIN + ["observar", "planificar"]


def build_graph(pipeline, mode: str = "off", perfil: planner.Perfil | None = None,
                planificador: Planificador | None = None, lector: OcrFn | None = None):
    """Grafo compilado para un pipeline. Perfil, planificador y lector solo cuentan en el
    agente; sin lector, las herramientas leen con PaddleOCR."""
    if mode not in MODES:
        raise ValueError(f"modo desconocido: {mode} (disponibles: {MODES})")
    if mode == "off":
        graph = _linear(pipeline)
    elif mode in AGENT_MODES:
        graph = _agent(pipeline, mode, perfil or planner.D,
                       planificador or default_planner(mode), lector)
    elif mode == "always_all":
        graph = _with_support(pipeline, "always", redundancias=True)
    else:
        graph = _with_support(pipeline, mode)
    return graph.compile()


def default_planner(mode: str) -> Planificador | None:
    """El planificador de reglas en agent_rules; en agent_llm, el LLM según el entorno."""
    if mode == "agent_rules":
        return planner.siguiente_accion
    if mode == "agent_llm":
        from src.agentic.llm_planner import desde_entorno  # solo si se usa el LLM
        return desde_entorno()
    return None


def _linear(pipeline) -> StateGraph:
    """A_grafo: los pasos del pipeline uno detrás de otro."""
    graph = StateGraph(GraphState)
    _add_nodes(graph, make_nodes(pipeline))
    _add_chain(graph, LINEAR_ORDER)
    graph.add_edge(LINEAR_ORDER[-1], END)
    return graph


def _with_support(pipeline, mode: str, redundancias: bool = False) -> StateGraph:
    """B y C; con `redundancias`, B4 (las relecturas de redundancias detrás de reread)."""
    nodes = {**make_nodes(pipeline, QualityMarkingModel()), **make_support_nodes(pipeline, mode)}
    if redundancias:
        nodes.update(make_always_redundancy_node(paddle_ocr_fn(pipeline.ocr)))
    graph = StateGraph(GraphState)
    _add_nodes(graph, nodes)
    _add_chain(graph, PIPELINE_CHAIN + ["policy"])
    graph.add_conditional_edges(
        "policy", lambda s: "reread" if s.get("reread_plan") else "document_version",
        {"reread": "reread", "document_version": "document_version"})

    last_reread = "reread"
    if redundancias:
        graph.add_edge("reread", "reread_redundancias")
        last_reread = "reread_redundancias"
    graph.add_conditional_edges(
        last_reread, lambda s: "refresh_fields" if s.get("reread_injected") else "document_version",
        {"refresh_fields": "refresh_fields", "document_version": "document_version"})
    graph.add_edge("refresh_fields", "validate")
    _add_ending(graph)
    return graph


def _agent(pipeline, mode: str, perfil: planner.Perfil, planificador: Planificador,
           lector: OcrFn | None = None) -> StateGraph:
    """D, D_min, E y D_lector: el bucle del agente con sus herramientas."""
    support = make_support_nodes(pipeline, mode)
    nodes = {**make_nodes(pipeline, QualityMarkingModel()),
             "quality": support["quality"], "refresh_fields": support["refresh_fields"],
             **make_agent_nodes(catalogo(lector or paddle_ocr_fn(pipeline.ocr)), perfil,
                                planificador)}
    return agent_topology(nodes)


def agent_topology(nodes: dict[str, Callable]) -> StateGraph:
    """Topología del bucle del agente sobre unos nodos dados (separada para probarla sin OCR)."""
    graph = StateGraph(GraphState)
    _add_nodes(graph, nodes)
    _add_chain(graph, AGENT_CHAIN)
    graph.add_conditional_edges(
        "planificar",
        lambda s: "document_version" if s["accion"].accion == planner.TERMINAR else "actuar",
        {"actuar": "actuar", "document_version": "document_version"})
    graph.add_conditional_edges(
        "actuar", lambda s: "refresh_fields" if s.get("recalcular") else "observar",
        {"refresh_fields": "refresh_fields", "observar": "observar"})
    graph.add_edge("refresh_fields", "validate")
    _add_ending(graph)
    return graph


def _add_nodes(graph: StateGraph, nodes: dict[str, Callable]) -> None:
    """Añade los nodos, cada uno medido con _traced."""
    for name, fn in nodes.items():
        graph.add_node(name, _traced(name, fn))


def _add_chain(graph: StateGraph, chain: list[str]) -> None:
    """Une los nodos de la cadena en orden, empezando por START."""
    graph.add_edge(START, chain[0])
    for a, b in zip(chain, chain[1:]):
        graph.add_edge(a, b)


def _add_ending(graph: StateGraph) -> None:
    """El final común: versión del documento, resultado y fin."""
    graph.add_edge("document_version", "assemble")
    graph.add_edge("assemble", END)


def _traced(name: str, fn: Callable[[dict], tuple[dict, str]]) -> Callable[[dict], dict]:
    """El nodo, midiendo su duración y añadiendo su NodeTrace al historial."""
    def node(state: dict) -> dict:
        t0 = time.perf_counter()
        update, note = fn(state)
        trace = NodeTrace(order=len(state.get("trace") or []) + 1, node=name,
                          duration_ms=round((time.perf_counter() - t0) * 1000, 3), note=note)
        return {**update, "trace": [trace]}
    return node


class GraphRunner:
    """Ejecuta el grafo y devuelve lo mismo que DocumentPipeline.run() más los historiales.

    Añade graph_trace, steps, steps_history, support_log, quality_below y first_pass; en el
    agente, también agent_log, avisos y agent_profile.
    """

    def __init__(self, pipeline, mode: str = "off", perfil: planner.Perfil | None = None,
                 planificador: Planificador | None = None, lector: OcrFn | None = None) -> None:
        self.pipeline = pipeline
        self.mode = mode
        agent = mode in AGENT_MODES
        self.perfil = (perfil or planner.D) if agent else None
        self.planificador = (planificador or default_planner(mode)) if agent else None
        self.lector = lector if agent else None
        self.app = build_graph(pipeline, mode, self.perfil, self.planificador, self.lector)

    @classmethod
    def for_system(cls, system: str, pipeline, **kwargs) -> GraphRunner:
        """El runner de un sistema de GRAPH_SYSTEMS."""
        mode, perfil = GRAPH_SYSTEMS[system]
        if system in LECTOR_LLM and "lector" not in kwargs:
            from src.agentic.llm_reader import desde_entorno  # solo si se usa el LLM
            kwargs["lector"] = desde_entorno()
        return cls(pipeline, mode=mode,
                   perfil=planner.PERFILES[perfil] if perfil else None, **kwargs)

    def run(self, front_image_path: str, back_image_path: str | None = None) -> dict:
        final = self.app.invoke(self.initial_state(front_image_path, back_image_path),
                                config={"recursion_limit": RECURSION_LIMIT})
        return self.output(final)

    def initial_state(self, front_image_path: str, back_image_path: str | None = None) -> dict:
        """Estado de entrada del grafo; en el agente avisa al planificador del documento nuevo."""
        initial = {"front_path": front_image_path, "back_path": back_image_path,
                   "mode": self.mode,
                   "steps": [], "support_steps": [], "support_log": [], "trace": []}
        if self.mode in AGENT_MODES:
            initial.update({"presupuesto": PRESUPUESTO_ACCIONES, "intentos": [],
                            "agent_log": [], "avisos": []})
            empezar = getattr(self.planificador, "empezar_documento", None)
            if empezar is not None:  # el LLM graba y repite por documento
                empezar(front_image_path, back_image_path)
        return initial

    def output(self, final: dict) -> dict:
        """El dict de salida a partir del estado final del grafo."""
        out = {
            **final["result"],
            "graph_trace": final["trace"],
            "steps": list(final["verification_steps"]) + list(final["support_steps"]),
            "steps_history": final["steps"],
            "support_log": final["support_log"],
            "quality_below": sorted(final.get("quality_below") or ()),
            "first_pass": final.get("first_pass"),
        }
        if self.mode in AGENT_MODES:
            out.update({"agent_log": final["agent_log"], "avisos": final["avisos"],
                        "agent_profile": self.perfil.nombre})
        return out
