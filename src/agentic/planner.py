"""Planificador de reglas del agente (D): qué herramienta usar a continuación.

En cada vuelta, `observar` reúne lo que ve el planificador y `siguiente_accion` elige una
herramienta o terminar. Todo es puro y determinista:
- objetivo: con un inválido por regla dura, ninguno (una herramienta no deshace un
  fallo); con revisión por cobertura, completarla; con un válido, verificar la aceptación.
- huecos: verificaciones sin evaluar por falta de un dato que importan para el objetivo.
- elección: primero las que cubren centrales, luego la más barata y, si empatan, el orden
  del catálogo.
La observación solo lleva códigos, estados y causas, nunca datos personales, así que el
LLM de E no puede verlos. El veredicto lo decide siempre el modelo de decisión. D_MIN usa
la regla de C y sus dos herramientas: es el control que debe reproducir C.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

from src.agentic.quality_gate import VERIFICATIONS_BY_FACE
from src.contract import CauseCode, StepStatus
from src.decision.decision_model import DecisionModel

NINGUNO = "ninguno"
COMPLETAR_COBERTURA = "completar_cobertura"
VERIFICAR_ACEPTACION = "verificar_aceptacion"
TERMINAR = "terminar"

CENTRALES: tuple[str, ...] = DecisionModel.CORE_VERIFICATIONS
REDUNDANCIAS: tuple[str, ...] = ("FRONT_NIF_CONSISTENCY", "FRONT_EXPIRY_CONSISTENCY",
                                 "FRONT_SUPPORT_CONSISTENCY")

REGLAS, LLM, RESPALDO = "reglas", "llm", "respaldo"  # quién tomó cada decisión

ACEPTADO_SIN_COMPROBAR = "ACEPTADO_SIN_COMPROBAR"
NUEVA_CAPTURA = "NUEVA_CAPTURA"
_CARA = {"front": "anverso", "back": "reverso"}


@dataclass(frozen=True)
class Perfil:
    """Qué puede perseguir el agente y con qué herramientas."""

    nombre: str
    objetivos: frozenset[str]
    # True: objetivo según el veredicto provisional; False: la regla de C, completar la
    # cobertura siempre que falte una central.
    segun_veredicto: bool
    herramientas: tuple[str, ...]
    # True: el planificador ve todo el catálogo en cada vuelta, aunque una herramienta no
    # se pueda usar o no cubra ningún hueco (E_libre); False: solo las candidatas.
    catalogo_completo: bool = False


D_MIN = Perfil("D_min", frozenset({COMPLETAR_COBERTURA}), segun_veredicto=False,
               herramientas=("releer_nombre", "releer_sexo"))
D = Perfil("D", frozenset({COMPLETAR_COBERTURA, VERIFICAR_ACEPTACION}), segun_veredicto=True,
           herramientas=("releer_nombre", "releer_sexo", "releer_validez", "releer_nif"))
D_LIBRE = Perfil("D_libre", D.objetivos, segun_veredicto=True, herramientas=D.herramientas,
                 catalogo_completo=True)
PERFILES: dict[str, Perfil] = {p.nombre: p for p in (D_MIN, D, D_LIBRE)}


@dataclass(frozen=True)
class Hueco:
    verificacion: str
    estado: str          # siempre not_evaluable
    causa: str           # siempre FIELD_NOT_FOUND
    central: bool


@dataclass(frozen=True)
class Candidata:
    nombre: str
    descripcion: str
    cubre: tuple[str, ...]   # huecos de esta vuelta que puede cubrir
    coste_ms: float | None   # None: sin medir
    # Solo con el catálogo completo: si se puede usar en esta vuelta. None en el resto.
    utilizable: bool | None = None


@dataclass(frozen=True)
class Intento:
    """Una acción ya ejecutada y lo que dio cada campo (estado y causa, sin valor)."""

    iteracion: int
    accion: str
    resultados: tuple[tuple[str, str, str | None], ...]   # (campo, estado, causa)


@dataclass(frozen=True)
class Observacion:
    iteracion: int
    veredicto: str               # veredicto provisional
    modo_decision: str
    objetivo: str
    huecos: tuple[Hueco, ...]
    caras_bajo_umbral: tuple[str, ...]
    candidatas: tuple[Candidata, ...]
    historial: tuple[Intento, ...]
    presupuesto: int             # acciones que quedan


@dataclass(frozen=True)
class Accion:
    accion: str                  # nombre de una candidata o TERMINAR
    objetivo_hueco: str | None   # verificación que se intenta dejar evaluable
    motivo: str
    decidido_por: str = REGLAS
    # Traza del planificador que no es parte de la decisión (en el LLM, reintentos y
    # tiempo): no cuenta al comparar acciones.
    detalle: dict | None = field(default=None, compare=False, hash=False)


def observar(estado: dict, catalogo: dict, perfil: Perfil) -> Observacion:
    """Lo que ve el planificador en esta vuelta."""
    vr = estado["validation_result"]
    obj = objetivo(estado, perfil)
    hs = huecos(estado, obj)
    return Observacion(
        iteracion=len(estado.get("agent_log") or []) + 1,
        veredicto=vr.decision.value,
        modo_decision=vr.decision_mode,
        objetivo=obj,
        huecos=hs,
        caras_bajo_umbral=tuple(sorted(estado.get("quality_below") or ())),
        candidatas=candidatas(estado, hs, catalogo, perfil),
        historial=historial(estado),
        presupuesto=int(estado.get("presupuesto") or 0),
    )


def objetivo(estado: dict, perfil: Perfil) -> str:
    """Qué persigue el agente en esta vuelta."""
    vr = estado["validation_result"]
    decision, modo = vr.decision.value, vr.decision_mode
    if not perfil.segun_veredicto:
        faltan = any(p.status is StepStatus.NOT_EVALUABLE
                     for v, p in _pasos(estado).items() if v in CENTRALES)
        if faltan and COMPLETAR_COBERTURA in perfil.objetivos:
            return COMPLETAR_COBERTURA
        return NINGUNO
    if decision == "invalido" and modo == "hard_rule_failure":
        return NINGUNO
    if decision == "revision_manual" and modo == "insufficient_coverage":
        return COMPLETAR_COBERTURA if COMPLETAR_COBERTURA in perfil.objetivos else NINGUNO
    if decision == "valido":
        return VERIFICAR_ACEPTACION if VERIFICAR_ACEPTACION in perfil.objetivos else NINGUNO
    return NINGUNO


def huecos(estado: dict, obj: str) -> tuple[Hueco, ...]:
    """Verificaciones del objetivo que quedaron sin evaluar por falta de un dato."""
    pasos = _pasos(estado)
    return tuple(
        Hueco(v, StepStatus.NOT_EVALUABLE.value, CauseCode.FIELD_NOT_FOUND.value, v in CENTRALES)
        for v in _verificaciones_del_objetivo(obj)
        if v in pasos and pasos[v].status is StepStatus.NOT_EVALUABLE
        and pasos[v].reason_code is CauseCode.FIELD_NOT_FOUND)


def candidatas(estado: dict, hs: tuple[Hueco, ...], catalogo: dict,
               perfil: Perfil) -> tuple[Candidata, ...]:
    """Herramientas del perfil, aplicables y que cubren algún hueco, en el orden del catálogo.

    Con el catálogo completo van todas, con lo que cubren y si se pueden usar.
    """
    objetivos = {h.verificacion for h in hs}
    out = []
    for nombre, h in catalogo.items():
        if nombre not in perfil.herramientas:
            continue
        cubre = tuple(v for v in h.verificaciones if v in objetivos)
        if perfil.catalogo_completo:
            out.append(Candidata(nombre, h.descripcion, cubre, h.coste_ms,
                                 utilizable=h.aplicable(estado)))
        elif cubre and h.aplicable(estado):
            out.append(Candidata(nombre, h.descripcion, cubre, h.coste_ms))
    return tuple(out)


def historial(estado: dict) -> tuple[Intento, ...]:
    """Acciones ya ejecutadas, con el estado y la causa de cada campo leído."""
    out = []
    for e in estado.get("agent_log") or []:
        if e["accion"] == TERMINAR:
            continue
        it = e["iteracion"]
        resultados = tuple((r["target"], r["status"], r.get("cause"))
                           for r in estado.get("support_log") or []
                           if r.get("iteration") == it)
        out.append(Intento(it, e["accion"], resultados))
    return tuple(out)


def siguiente_accion(obs: Observacion) -> Accion:
    """Planificador de reglas: la misma observación da siempre la misma acción."""
    if obs.presupuesto <= 0:
        return Accion(TERMINAR, None, "presupuesto agotado")
    if obs.objetivo == NINGUNO:
        return Accion(TERMINAR, None,
                      f"sin objetivo con veredicto provisional {obs.veredicto} "
                      f"({obs.modo_decision})")
    if not obs.huecos:
        return Accion(TERMINAR, None, f"{obs.objetivo}: no quedan huecos por campo no encontrado")
    # Con el catálogo completo, las reglas solo eligen entre las que sirven.
    utiles = [c for c in obs.candidatas if c.cubre and c.utilizable is not False]
    if not utiles:
        return Accion(TERMINAR, None,
                      f"{obs.objetivo}: ninguna herramienta aplicable cubre "
                      + ", ".join(h.verificacion for h in obs.huecos))

    centrales = {h.verificacion for h in obs.huecos if h.central}
    _, elegida = min(enumerate(utiles), key=lambda ic: _prioridad(ic, centrales))
    hueco = next(h for h in sorted(obs.huecos, key=lambda h: not h.central)
                 if h.verificacion in elegida.cubre)
    tipo = "central" if hueco.central else "redundancia"
    coste = "sin medir" if elegida.coste_ms is None else f"{elegida.coste_ms:g} ms"
    return Accion(elegida.nombre, hueco.verificacion,
                  f"{obs.objetivo}: cubre {hueco.verificacion} ({tipo}); coste {coste}")


def respaldo(obs: Observacion, error: str, detalle: dict | None) -> Accion:
    """La acción del planificador de reglas cuando la elegida no vale, marcada como respaldo."""
    regla = siguiente_accion(obs)
    return Accion(regla.accion, regla.objetivo_hueco, f"{regla.motivo} (respaldo: {error})",
                  RESPALDO, detalle=detalle)


def validar(accion: Accion, obs: Observacion) -> str | None:
    """Por qué una acción no es admisible, o None si lo es.

    Admisible es terminar, o una candidata con un hueco que esa candidata cubre. Con el
    catálogo completo basta con una herramienta del catálogo y un hueco de la vuelta (o
    ninguno): si no sirve, no se ejecuta y gasta una acción.
    """
    if accion.accion == TERMINAR:
        return None
    elegida = next((c for c in obs.candidatas if c.nombre == accion.accion), None)
    if elegida is None:
        return f"acción fuera de las candidatas: {accion.accion!r}"
    if es_catalogo_completo(obs):
        huecos = {h.verificacion for h in obs.huecos}
        if accion.objetivo_hueco is not None and accion.objetivo_hueco not in huecos:
            return f"el hueco {accion.objetivo_hueco!r} no está entre los de esta vuelta"
        return None
    if accion.objetivo_hueco not in elegida.cubre:
        return (f"{accion.accion} no cubre el hueco {accion.objetivo_hueco!r} "
                f"(cubre {', '.join(elegida.cubre)})")
    return None


def avisos(estado: dict, obs: Observacion) -> list[dict]:
    """Lo que el agente no pudo comprobar al terminar. Nunca cambia el veredicto.

    ACEPTADO_SIN_COMPROBAR: queda una redundancia sin evaluar al verificar la aceptación.
    NUEVA_CAPTURA: una cara por debajo del umbral deja sin evaluar algo que el objetivo
    necesitaba; en un despliegue real pediría otra foto.
    """
    pasos = _pasos(estado)
    out = []
    if obs.objetivo == VERIFICAR_ACEPTACION:
        for v in REDUNDANCIAS:
            p = pasos.get(v)
            if p is not None and p.status is StepStatus.NOT_EVALUABLE:
                causa = p.reason_code.value if p.reason_code else None
                out.append({"codigo": ACEPTADO_SIN_COMPROBAR, "verificacion": v, "causa": causa,
                            "texto": f"aceptado sin comprobar {v} ({causa})"})

    por_calidad = [v for v in _verificaciones_del_objetivo(obs.objetivo) if v in pasos
                   and pasos[v].reason_code is CauseCode.INSUFFICIENT_IMAGE_QUALITY]
    for cara in obs.caras_bajo_umbral:
        afectadas = [v for v in por_calidad if v in VERIFICATIONS_BY_FACE.get(cara, ())]
        if afectadas:
            out.append({"codigo": NUEVA_CAPTURA, "cara": cara, "verificaciones": afectadas,
                        "texto": f"nueva captura del {_CARA.get(cara, cara)}: por debajo del "
                                 f"umbral de calidad, deja sin comprobar "
                                 f"{', '.join(afectadas)}"})
    return out


def entrada_registro(obs: Observacion, accion: Accion, duracion_ms: float) -> dict:
    """Entrada de agent_log: qué vio el planificador, qué eligió, quién, por qué y cuánto."""
    entrada = {
        "iteracion": obs.iteracion,
        "veredicto_provisional": obs.veredicto,
        "modo_decision": obs.modo_decision,
        "objetivo": obs.objetivo,
        "huecos": [asdict(h) for h in obs.huecos],
        "candidatas": [c.nombre for c in obs.candidatas],
        "presupuesto": obs.presupuesto,
        "accion": accion.accion,
        "objetivo_hueco": accion.objetivo_hueco,
        "decidido_por": accion.decidido_por,
        "motivo": accion.motivo,
        "duracion_ms": round(duracion_ms, 3),
    }
    # La observación entera (anonimizada): de aquí salen los ejemplos del prompt de E.
    entrada["observacion"] = como_dict(obs)
    if accion.detalle:
        entrada["detalle"] = accion.detalle
    return entrada


def es_catalogo_completo(obs: Observacion) -> bool:
    """Si la observación lleva el catálogo completo (E_libre) en lugar de las candidatas."""
    return any(c.utilizable is not None for c in obs.candidatas)


def como_dict(x) -> dict:
    """Observacion o Accion como dict de JSON (listas en vez de tuplas), igual al guardarlo.

    `utilizable` solo se guarda con el catálogo completo, para que el registro de D y E no
    cambie.
    """
    d = json.loads(json.dumps(asdict(x), ensure_ascii=False))
    for c in d.get("candidatas") or []:
        if isinstance(c, dict) and c.get("utilizable") is None:
            c.pop("utilizable", None)
    return d


def observacion_desde_dict(d: dict) -> Observacion:
    """La Observacion guardada en agent_log, de vuelta a su tipo."""
    return Observacion(
        iteracion=d["iteracion"], veredicto=d["veredicto"], modo_decision=d["modo_decision"],
        objetivo=d["objetivo"], huecos=tuple(Hueco(**h) for h in d["huecos"]),
        caras_bajo_umbral=tuple(d["caras_bajo_umbral"]),
        candidatas=tuple(Candidata(c["nombre"], c["descripcion"], tuple(c["cubre"]),
                                   c["coste_ms"], c.get("utilizable")) for c in d["candidatas"]),
        historial=tuple(Intento(i["iteracion"], i["accion"],
                                tuple(tuple(r) for r in i["resultados"]))
                        for i in d["historial"]),
        presupuesto=d["presupuesto"])


def _pasos(estado: dict) -> dict:
    """Las verificaciones de la última decisión, por código."""
    return {s.step_id.value: s for s in estado.get("verification_steps") or []}


def _verificaciones_del_objetivo(obj: str) -> tuple[str, ...]:
    """Las centrales para completar la cobertura, las redundancias para verificar la aceptación."""
    if obj == COMPLETAR_COBERTURA:
        return CENTRALES
    if obj == VERIFICAR_ACEPTACION:
        return REDUNDANCIAS
    return ()


def _prioridad(indice_y_candidata: tuple[int, Candidata], centrales: set[str]) -> tuple:
    """Preferencia: cubre una central, luego menos coste (sin medir, detrás), luego catálogo."""
    indice, candidata = indice_y_candidata
    coste = float("inf") if candidata.coste_ms is None else candidata.coste_ms
    return (not set(candidata.cubre) & centrales, coste, indice)
