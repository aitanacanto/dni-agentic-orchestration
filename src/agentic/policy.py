"""Política de las relecturas: el único sitio donde difieren B y C.

B relee siempre los tres campos (los ya leídos, solo para medir). C relee un campo solo si
su verificación quedó sin evaluar por no encontrarlo, sigue sin leer y el anverso pasa el
filtro de calidad; nunca actúa sobre una verificación fallida.
"""

from __future__ import annotations

from src.contract import CauseCode, StepStatus

REREAD_FIELDS = ("given_name", "surnames", "sex")
# Verificación que usa cada campo del anverso.
FIELD_VERIFICATION = {"given_name": "CROSS_NAME", "surnames": "CROSS_NAME", "sex": "CROSS_SEX"}

RECOVER = "recuperar"   # campo sin leer: el resultado, si lo hay, se incorpora
DISCARD = "descartar"   # campo ya leído: se relee (coste) y el resultado se descarta


def current_values(state: dict) -> dict[str, str | None]:
    """Valor actual de cada campo del anverso, tal como lo usan las verificaciones."""
    fields = state["front"]["fields"]
    evidence = state.get("evidence")
    return {
        "given_name": fields.get("name"),
        "surnames": fields.get("surnames"),
        "sex": evidence.sex.value if evidence is not None and evidence.sex else None,
    }


def plan_reread(mode: str, state: dict) -> tuple[list[tuple[str, str]], str]:
    """(plan [(campo, recuperar|descartar)], motivo legible)."""
    if state.get("reread_done"):
        return [], "relectura ya hecha (un intento por campo)"
    if mode == "always":
        return _always_plan(state)
    if mode == "conditional":
        return _conditional_plan(state)
    return [], "sin funciones de apoyo"


def _always_plan(state: dict) -> tuple[list[tuple[str, str]], str]:
    """B: los tres campos, recuperando los que faltan y descartando los leídos."""
    values = current_values(state)
    plan = [(f, DISCARD if values[f] else RECOVER) for f in REREAD_FIELDS]
    return plan, "B: relectura siempre de los tres campos"


def _conditional_plan(state: dict) -> tuple[list[tuple[str, str]], str]:
    """C: solo los campos cuya verificación quedó sin evaluar por no encontrarlos."""
    if "front" in state.get("quality_below", ()):
        return [], "C: anverso bajo el umbral de calidad, no se relee"
    steps = {s.step_id.value: s for s in state["verification_steps"]}
    values = current_values(state)
    plan, why = [], []
    for field in REREAD_FIELDS:
        verification = FIELD_VERIFICATION[field]
        step = steps[verification]
        if (step.status is StepStatus.NOT_EVALUABLE
                and step.reason_code is CauseCode.FIELD_NOT_FOUND
                and not values[field]):
            plan.append((field, RECOVER))
            why.append(f"{field} ({verification} sin campo)")
    if not plan:
        return [], "C: ninguna verificación sin campo que releer"
    return plan, "C: releer " + ", ".join(why)
