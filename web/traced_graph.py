"""El grafo de validación con trazas en vivo para la web.

Recorre el mismo grafo compilado que GraphRunner, con app.stream() en vez de app.invoke()
y con su misma entrada y salida, y avisa a la web de cada nodo: cuándo empieza (para
resaltarlo en el grafo) y cuándo termina (un evento con su duración y un resumen).

D_min y B4 no están: son un control y una medida de atribución de las evaluaciones, no
configuraciones que enseñar. E necesita el modelo local (`estado_llm`).
"""
from __future__ import annotations

import os
import urllib.request
from collections.abc import Callable
from datetime import datetime
from functools import cache
from types import SimpleNamespace

from src.agentic.graph import (
    AGENT_CHAIN,
    GRAPH_SYSTEMS,
    PIPELINE_CHAIN,
    RECURSION_LIMIT,
    GraphRunner,
)
from src.agentic.nodes.pipeline_nodes import LINEAR_ORDER

# Sistema de la web -> sistema del registro único (src/agentic/graph.py,
# GRAPH_SYSTEMS). La A de la web es el grafo sin herramientas (A_grafo).
WEB_SYSTEMS = {"A": "A_grafo", "B": "B", "C": "C", "D": "D", "E": "E"}
SYSTEM_MODES = {web: GRAPH_SYSTEMS[system][0] for web, system in WEB_SYSTEMS.items()}

# Nodos del camino más corto de cada sistema: B relee una vez sin recuperar nada, C no
# relee, y en D y E el planificador termina en la primera vuelta. Si recuperan algo,
# repiten validar y decidir, y la barra de progreso se ajusta en app.js.
_ENDING = ["document_version", "assemble"]
EXPECTED_NODES = {
    "A": len(LINEAR_ORDER),
    "B": len(PIPELINE_CHAIN + ["policy", "reread"] + _ENDING),
    "C": len(PIPELINE_CHAIN + ["policy"] + _ENDING),
    "D": len(AGENT_CHAIN + _ENDING),
    "E": len(AGENT_CHAIN + _ENDING),
}

NODE_TITLES = {
    "quality":          "Medir la calidad",
    "read_front":       "Leer el anverso",
    "read_back":        "Leer el reverso",
    "merge":            "Combinar campos",
    "parse_mrz":        "Interpretar la MRZ",
    "validate":         "Validar",
    "build_evidence":   "Reunir la evidencia",
    "decide":           "Decidir",
    "contract":         "Generar el contrato",
    "policy":           "Política",
    "reread":           "Releer campos",
    "refresh_fields":   "Actualizar campos",
    "document_version": "Detectar la versión",
    "assemble":         "Montar el informe",
    # Bucle del agente (D y E)
    "observar":         "Observar el estado",
    "planificar":       "Elegir la acción",
    "actuar":           "Usar la herramienta",
    # Herramientas del agente: el evento de `actuar` lleva el título de la que ejecutó.
    "releer_nombre":    "Releer nombre y apellidos",
    "releer_sexo":      "Releer el sexo",
    "releer_validez":   "Releer la validez",
    "releer_nif":       "Releer el NIF principal",
}

_DECISION_LABELS = {
    "valido":          "válido",
    "invalido":        "inválido",
    "revision_manual": "revisión manual",
}

# Campos de la relectura (src/agentic/policy.py, REREAD_FIELDS) y apariciones de
# las redundancias (src/reread/redundancy_reread.py).
_FIELD_LABELS = {
    "given_name": "nombre",
    "surnames":   "apellidos",
    "sex":        "sexo",
    "expiry_date": "validez",
    "document_number_principal": "NIF principal",
}

_OBJECTIVE_LABELS = {
    "completar_cobertura":  "completar las comprobaciones centrales",
    "verificar_aceptacion": "comprobar las redundancias antes de aceptar",
    "ninguno":              "ninguno",
}

_DECIDED_BY = {"reglas": "Planificador de reglas", "llm": "Modelo de lenguaje",
               "respaldo": "Respaldo de reglas (el modelo no dio una salida válida)"}

_READING_LABELS = {
    "passed":             "recuperado",
    "FIELD_NOT_FOUND":    "sin valor",
    "AMBIGUOUS_READING":  "lectura ambigua, no se elige",
    "REGION_NOT_FOUND":   "región no encontrada",
    "INPUT_NOT_PROVIDED": "sin imagen",
}

_LINE1_LABELS = {
    "ocr":           "línea 1 leída del OCR",
    "reconstructed": "línea 1 reconstruida desde el anverso",
}


def ocr_stats(words: list) -> dict:
    """Número de palabras del OCR y su confianza media (sin confianza cuenta como 0)."""
    n = len(words)
    avg = sum((w.get("confidence") or 0.0) for w in words) / max(1, n)
    return {"n_words": n, "avg_confidence": round(avg, 3)}


def _ocr_summary(words: list) -> str:
    """Resumen de la lectura de una cara."""
    if not words:
        return "Sin palabras leídas"
    stats = ocr_stats(words)
    text = f"{stats['n_words']} palabras, confianza media {stats['avg_confidence']:.3f}"
    return text.replace(".", ",")


def _upper_first(text: str) -> str:
    """Mayúscula inicial sin tocar el resto (capitalize() dejaría «Nif»)."""
    return text[:1].upper() + text[1:]


def _reading_label(reading: dict) -> str:
    """Cómo acabó una relectura: leída o la causa por la que no."""
    key = reading["status"] if reading["status"] == "passed" else reading.get("cause")
    return _READING_LABELS.get(key, reading.get("cause") or reading["status"])


def _tool_title(name: str) -> str:
    """Título de una herramienta del agente."""
    return NODE_TITLES.get(name, name)


def _agent_summary(node: str, state: dict) -> str | None:
    """Resumen de los nodos del bucle del agente, leído del estado."""
    if node == "observar":
        obs = state.get("observacion")
        if obs is None:
            return None
        verdict = _DECISION_LABELS.get(obs.veredicto, obs.veredicto)
        text = (f"Veredicto provisional: {verdict}. "
                f"Objetivo: {_OBJECTIVE_LABELS.get(obs.objetivo, obs.objetivo)}")
        if obs.huecos:
            text += f". Falta: {', '.join(h.verificacion for h in obs.huecos)}"
        if obs.candidatas:
            text += f". Puede {', '.join(_tool_title(c.nombre).lower() for c in obs.candidatas)}"
        return text
    if node == "planificar":
        log = state.get("agent_log") or []
        if not log:
            return None
        e = log[-1]
        who = _DECIDED_BY.get(e["decidido_por"], e["decidido_por"])
        if e["accion"] == "terminar":
            return f"{who}: terminar"
        return f"{who}: {_tool_title(e['accion']).lower()} para evaluar {e['objetivo_hueco']}"
    if node == "actuar":
        log = state.get("agent_log") or []
        iteration = log[-1]["iteracion"] if log else None
        readings = [r for r in state.get("support_log") or [] if r.get("iteration") == iteration]
        if not readings:
            return "Sin campos que leer"
        return "; ".join(
            f"{_upper_first(_FIELD_LABELS.get(r['target'], r['target']))}: "
            f"{_reading_label(r)}"
            for r in readings)
    return None


def _event_title(node: str, state: dict) -> str:
    """Título del evento: el del nodo o, en `actuar`, el de la herramienta."""
    if node == "actuar":
        log = state.get("agent_log") or []
        if log and log[-1]["accion"] in NODE_TITLES:
            return NODE_TITLES[log[-1]["accion"]]
    return NODE_TITLES.get(node, node)


def _summary(node: str, note: str, state: dict) -> str:
    """Resumen legible del nodo a partir de la nota de su traza y del estado."""
    if node == "read_front":
        return _ocr_summary((state.get("front") or {}).get("words") or [])
    if node == "read_back":
        if note == "sin reverso":
            return "Sin reverso"
        return _ocr_summary((state.get("back") or {}).get("words") or [])
    if node == "merge":
        return "Campos del anverso combinados"
    if node == "parse_mrz":
        if note == "sin MRZ":
            return "No se ha encontrado la zona MRZ"
        source = note.split("=", 1)[-1]
        return f"Zona MRZ TD1 interpretada, {_LINE1_LABELS.get(source, source)}"
    if node == "validate":
        return "Comprobaciones de formato calculadas"
    if node == "build_evidence":
        return note.capitalize() if note else "Evidencia del documento reunida"
    if node == "decide":
        decision = note.split(" ", 1)[0]
        return f"Decisión: {_DECISION_LABELS.get(decision, decision)}"
    if node == "contract":
        return "Contrato de salida generado"
    if node == "quality":
        return note.replace("passed", "por encima del umbral").capitalize()
    if node == "document_version":
        if note and note != "unknown":
            return f"Versión del documento: DNI {note}"
        return "Versión no determinada"
    if node == "assemble":
        return "Informe montado"
    agent = _agent_summary(node, state)
    if agent is not None:
        return agent
    # policy, reread y refresh_fields ya dejan una nota en español; solo se
    # traducen los nombres internos de los campos que se releen.
    for field, label in _FIELD_LABELS.items():
        note = note.replace(field, label)
    return _upper_first(note)


@cache
def graph_topology(system: str) -> dict:
    """Nodos y flechas del grafo compilado del sistema, tal como los recorre LangGraph.

    Se construye con un pipeline vacío: para la forma del grafo no hace falta el OCR.
    """
    from src.decision.decision_model import DecisionModel

    empty_pipeline = SimpleNamespace(ocr=SimpleNamespace(_ocr=None),
                                     decision_model=DecisionModel())
    graph = GraphRunner.for_system(WEB_SYSTEMS[system], empty_pipeline).app.get_graph()
    nodes = [n for n in graph.nodes if not n.startswith("__")]
    edges = [{"source": e.source, "target": e.target, "conditional": bool(e.conditional)}
             for e in graph.edges]
    return {"system": system, "mode": SYSTEM_MODES[system],
            "nodes": [{"id": n, "title": NODE_TITLES.get(n, n)} for n in nodes],
            "edges": edges}


LLM_NOTE = "necesita el modelo local"


def estado_llm(timeout_s: float = 1.0) -> dict:
    """Si E puede ejecutarse: hace falta un llama-server en DVA_LLM_URL que responda.

    La web nunca usa un modelo simulado ni repite grabaciones: con DVA_LLM_MODO=repetir,
    E no se ofrece.
    """
    url = os.environ.get("DVA_LLM_URL")
    if not url:
        return {"disponible": False, "nota": LLM_NOTE,
                "motivo": "no hay servidor del modelo configurado (DVA_LLM_URL)"}
    if os.environ.get("DVA_LLM_MODO", "directo") == "repetir":
        return {"disponible": False, "nota": LLM_NOTE,
                "motivo": "DVA_LLM_MODO=repetir: la web no repite grabaciones"}
    try:
        with urllib.request.urlopen(f"{url.rstrip('/')}/health", timeout=timeout_s) as r:
            ok = 200 <= r.status < 300
    except OSError:
        ok = False
    if not ok:
        return {"disponible": False, "nota": LLM_NOTE,
                "motivo": f"el servidor del modelo no responde en {url}"}
    return {"disponible": True, "nota": None, "motivo": None}


class TracedGraphRunner:
    """Ejecuta el grafo del sistema elegido y avisa de cada nodo.

    on_node_start(node) se llama al empezar cada nodo y on_event(ev) al terminarlo, con el
    evento que espera app.js. run() devuelve lo mismo que GraphRunner.run();
    `runner_kwargs` pasa a GraphRunner (p. ej. el planificador de E en los tests).
    """

    def __init__(
        self,
        pipeline,
        system: str,
        on_event: Callable[[dict], None],
        on_node_start: Callable[[str], None] | None = None,
        **runner_kwargs,
    ) -> None:
        self.system = system
        self.runner = GraphRunner.for_system(WEB_SYSTEMS[system], pipeline, **runner_kwargs)
        self.on_event = on_event
        self.on_node_start = on_node_start or (lambda node: None)

    def run(self, front_image_path: str, back_image_path: str | None = None) -> dict:
        initial = self.runner.initial_state(front_image_path, back_image_path)
        final: dict = {}
        seen = 0
        for kind, chunk in self.runner.app.stream(
            initial, config={"recursion_limit": RECURSION_LIMIT},
            stream_mode=["debug", "values"],
        ):
            if kind == "debug":
                if chunk.get("type") == "task":
                    self.on_node_start(chunk["payload"]["name"])
                continue
            final = chunk
            traces = chunk.get("trace") or []
            for trace in traces[seen:]:
                node = trace["node"]
                self.on_event({
                    "ts":          datetime.now().isoformat(timespec="milliseconds"),
                    "step":        node,
                    "type":        "node_done",
                    "title":       _event_title(node, chunk),
                    "summary":     _summary(node, trace.get("note") or "", chunk),
                    "duration_ms": round(trace["duration_ms"]),
                })
            seen = len(traces)

        return self.runner.output(final)
