"""Estado del grafo: lo que produce cada paso y los historiales, que solo crecen.

`steps` guarda los StepResult y `trace` un NodeTrace por nodo, con su duración. El agente
añade `intentos`, `agent_log` y `avisos`.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from src.contract import StepResult


class NodeTrace(TypedDict):
    order: int            # posición en la ejecución (1 = primer nodo)
    node: str
    duration_ms: float
    note: str             # resumen legible de lo que hizo el nodo


class GraphState(TypedDict, total=False):
    # Entrada
    front_path: str
    back_path: str | None
    mode: str                      # "off" (A reproducido), "always" (B), "conditional" (C),
                                   # "always_all" (B4), "agent_rules" (D y D_min),
                                   # "agent_llm" (E)
    # Artefactos del pipeline (los mismos que produce DocumentPipeline.run)
    front: dict
    back: dict
    merged_fields: dict
    mrz: Any                       # MRZTD1 | None
    validation: dict
    evidence: Any                  # DocumentEvidence
    validation_result: Any         # ValidationResult
    document_version: dict
    result: dict                   # el dict de salida, con la forma de run()
    # Funciones de apoyo (B y C)
    quality_below: frozenset       # caras por debajo del umbral ("front", "back")
    reread_plan: list              # [(campo, recuperar|descartar)] que decidió la política
    reread_done: bool              # un intento por campo
    reread_injected: dict          # {campo: (valor, método)} incorporado
    first_pass: dict               # decisión y estados antes de la relectura
    verification_steps: list       # los 11 StepResult de la última decisión
    # Agente (D y E). reread_injected acumula lo incorporado en todas las vueltas.
    objetivo: str                  # objetivo de la vuelta en curso (planner.py)
    presupuesto: int               # acciones que quedan; lo impone el código
    observacion: Any               # planner.Observacion: lo que ve el planificador
    accion: Any                    # planner.Accion: la última decisión
    recalcular: bool               # la última acción incorporó algo
    # Historiales (reducer: se concatenan, nunca se sobrescriben)
    steps: Annotated[list[StepResult], operator.add]          # todos, en orden
    support_steps: Annotated[list[StepResult], operator.add]  # IMAGE_QUALITY, FIELD_REREAD
    support_log: Annotated[list[dict], operator.add]          # cada ejecución de apoyo
    trace: Annotated[list[NodeTrace], operator.add]
    intentos: Annotated[list[str], operator.add]    # herramientas ya ejecutadas, en orden
    agent_log: Annotated[list[dict], operator.add]  # una entrada por decisión
    avisos: Annotated[list[dict], operator.add]     # lo que el agente no pudo comprobar
