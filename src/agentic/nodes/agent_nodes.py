"""Nodos del bucle del agente (D y E): observar -> planificar -> actuar.

planificar impone el presupuesto y sustituye por el planificador de reglas una acción que
no vale; actuar ejecuta la herramienta e incorpora lo recuperado con su origen. Ninguno
toca el veredicto: lo decide el modelo de decisión en decide.
"""

from __future__ import annotations

import time
from collections.abc import Callable

from src.agentic import planner
from src.agentic.planner import TERMINAR, Accion, Observacion, Perfil

# Acciones por documento. Con 4, el camino más largo son 45 nodos, por debajo del
# recursion_limit de 60.
PRESUPUESTO_ACCIONES = 4

Planificador = Callable[[Observacion], Accion]


def make_agent_nodes(catalogo: dict, perfil: Perfil,
                     planificador: Planificador = planner.siguiente_accion) -> dict:
    """Nodos del bucle, ligados a un catálogo, un perfil y un planificador."""

    def observar(state: dict) -> tuple[dict, str]:
        obs = planner.observar(state, catalogo, perfil)
        note = (f"{obs.veredicto} ({obs.modo_decision}) -> {obs.objetivo}; huecos: "
                f"{', '.join(h.verificacion for h in obs.huecos) or '-'}; candidatas: "
                f"{', '.join(c.nombre for c in obs.candidatas) or '-'}")
        return {"observacion": obs, "objetivo": obs.objetivo}, note

    def planificar(state: dict) -> tuple[dict, str]:
        obs: Observacion = state["observacion"]
        t0 = time.perf_counter()
        if obs.presupuesto <= 0:
            # El presupuesto lo impone el código, no el planificador.
            accion = Accion(TERMINAR, None, "presupuesto agotado")
        else:
            accion = planificador(obs)
            error = planner.validar(accion, obs)
            if error is not None:
                accion = planner.respaldo(obs, error, accion.detalle)
        entrada = planner.entrada_registro(obs, accion, (time.perf_counter() - t0) * 1000)
        update = {"accion": accion, "agent_log": [entrada]}
        if accion.accion == TERMINAR:
            # Lo que no se pudo comprobar se dice; el veredicto no se toca.
            update["avisos"] = planner.avisos(state, obs)
        return update, f"{accion.decidido_por}: {accion.accion} ({accion.motivo})"

    def actuar(state: dict) -> tuple[dict, str]:
        accion: Accion = state["accion"]
        herramienta = catalogo[accion.accion]
        iteracion = state["agent_log"][-1]["iteracion"]
        if not herramienta.aplicable(state):
            # Solo con el catálogo completo (E_libre): no se ejecuta y gasta una acción.
            presupuesto = int(state.get("presupuesto") or 0) - 1
            return ({"presupuesto": presupuesto, "recalcular": False},
                    f"{herramienta.nombre}: no aplicable, no se ejecuta")
        e = herramienta.ejecutar(state)
        registro = [{**r, "tool": herramienta.nombre, "iteration": iteracion}
                    for r in e.registro]
        update = {"intentos": [herramienta.nombre],
                  "presupuesto": int(state.get("presupuesto") or 0) - 1,
                  "support_steps": list(e.pasos), "steps": list(e.pasos),
                  "support_log": registro, "recalcular": bool(e.incorporado)}
        if e.incorporado:
            update["reread_injected"] = {**(state.get("reread_injected") or {}),
                                         **e.incorporado}
        if e.campos_anverso is not None:
            update["front"] = {**state["front"], "fields": e.campos_anverso}
        note = "; ".join(f"{r['target']}: {r['status']}"
                         + (f" ({r['cause']})" if r.get("cause") else "") for r in e.registro)
        return update, f"{herramienta.nombre}: {note or 'sin campos que leer'}"

    return {"observar": observar, "planificar": planificar, "actuar": actuar}
