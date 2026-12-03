"""Nodos de las funciones de apoyo (B y C; quality y refresh_fields también en D y E).

- quality: mide las dos caras antes de leerlas; su efecto lo aplica QualityMarkingModel.
- policy: deja en el estado el plan de relectura de la política (donde B y C difieren).
- reread: ejecuta el plan. Un campo sin leer se relee e incorpora con su origen; uno ya
  leído (solo en B) se relee, se apunta su coste y se descarta. Nunca sobrescribe.
- refresh_fields: vuelve a juntar los campos para recalcular tras incorporar algo.
Cada ejecución deja una entrada en support_log.
"""
from __future__ import annotations

import time

import cv2

from src.agentic.policy import DISCARD, RECOVER, current_values, plan_reread
from src.contract import StepStatus
from src.normalization.text_cleaner import normalize_reading
from src.quality.image_quality import assess_image_quality
from src.reread.field_reread import FIELD_PARAMS, paddle_ocr_fn, read_field, reread_field
from src.schemas import FieldEvidence

_FACE = {"front": "anverso", "back": "reverso"}
NAME_FIELDS = {"given_name": "name", "surnames": "surnames"}  # campo releído -> clave del anverso


def apply_reread_to_evidence(evidence, injected: dict, mrz):
    """Lleva a la evidencia los apellidos y el sexo recuperados, con su origen.

    El nombre de pila no hace falta: build_evidence ya lo toma de los campos del anverso.
    """
    update = {}
    if "surnames" in injected:
        value, method = injected["surnames"]
        parts = value.split()
        sources = ["anverso_ocr"] + (["mrz"] if mrz is not None and mrz.surname else [])
        update["surname_1"] = FieldEvidence(value=parts[0], sources=sources,
                                            origin="anverso_ocr", origin_method=method)
        second = parts[1] if len(parts) > 1 else None
        update["surname_2"] = FieldEvidence(value=second, sources=sources,
                                            origin="anverso_ocr" if second else None,
                                            origin_method=method if second else None)
    if "sex" in injected:
        value, method = injected["sex"]
        sources = ["anverso_ocr"] + (["mrz"] if mrz is not None and mrz.sex else [])
        update["sex"] = FieldEvidence(value=value, sources=sources,
                                      origin="anverso_ocr", origin_method=method)
    return evidence.model_copy(update=update) if update else evidence


def make_support_nodes(pipeline, mode: str) -> dict:
    """Nodos de apoyo ligados al pipeline, con la política del modo."""
    ocr_fn = paddle_ocr_fn(pipeline.ocr)  # el mismo motor ya cargado

    def quality(state: dict) -> tuple[dict, str]:
        steps, below, log, notes = [], [], [], []
        for side, key in (("front", "front_path"), ("back", "back_path")):
            r = assess_image_quality(state.get(key), side)
            is_below = r.status is StepStatus.FAILED
            if is_below:
                below.append(side)
            steps.append(r)
            log.append({"function": "IMAGE_QUALITY", "target": side, "action": "medir",
                        # la cara queda bajo el umbral: se marcan sus verificaciones
                        "marked": is_below,
                        "incorporated": False, "discarded": False,
                        "discrepancy": False, "status": r.status.value,
                        "duration_ms": r.duration_ms})
            notes.append(f"{_FACE[side]} {'bajo el umbral' if is_below else r.status.value}")
        return ({"quality_below": frozenset(below), "support_steps": steps, "steps": steps,
                 "support_log": log}, "; ".join(notes))

    def policy(state: dict) -> tuple[dict, str]:
        plan, why = plan_reread(mode, state)
        return {"reread_plan": plan}, why

    def reread(state: dict) -> tuple[dict, str]:
        front = state["front"]
        words = front.get("words") or []
        values = current_values(state)
        injected, steps, log, notes = {}, [], [], []
        image = None
        for field, action in state["reread_plan"]:
            if action == RECOVER:
                step, entry = recover_field(field, state["front_path"], words, values[field],
                                            ocr_fn)
                if entry["value"]:
                    injected[field] = (entry["value"], step.provenance.method)
                steps.append(step)
                log.append(entry)
                notes.append(f"{field}: {entry['value'] or step.reason_code.value}")
            elif action == DISCARD:
                if image is None:
                    image = cv2.imread(state["front_path"])
                entry = _reread_and_discard(field, image, words, values[field], ocr_fn)
                log.append(entry)
                discrepa = " (DISCREPA)" if entry["discrepancy"] else ""
                notes.append(f"{field}: descartada" + discrepa)

        update = {"reread_done": True, "reread_injected": injected, "support_steps": steps,
                  "steps": steps, "support_log": log}
        if any(field in injected for field in NAME_FIELDS):
            update["front"] = with_recovered_names(front, injected)
        return update, "; ".join(notes)

    def refresh_fields(state: dict) -> tuple[dict, str]:
        merged = pipeline.merge_fields(state["front"]["fields"], state["back"]["fields"])
        if state.get("mrz") is not None:
            merged["mrz_detected"] = True
        return {"merged_fields": merged}, "recálculo con los campos recuperados"

    return {"quality": quality, "policy": policy, "reread": reread,
            "refresh_fields": refresh_fields}


def recover_field(field: str, front_path: str, words: list[dict], previous, ocr_fn) -> tuple:
    """Relee un campo sin leer: (StepResult, entrada del support_log)."""
    # Se pasa el valor previo para que la propia relectura rechace un campo ya leído.
    r = reread_field(field, front_path, words, previous_value=previous, ocr_fn=ocr_fn)
    value = r.evidence.obtained_text if r.status is StepStatus.PASSED else None
    return r, recover_log_entry(field, r, value)


def recover_log_entry(field: str, step, value: str | None) -> dict:
    """Entrada del support_log de una relectura que intenta recuperar un dato."""
    return {"function": "FIELD_REREAD", "target": field, "action": RECOVER,
            "marked": False, "incorporated": bool(value), "discarded": False,
            "discrepancy": False,
            "status": step.status.value,
            "cause": step.reason_code.value if step.reason_code else None,
            "value": value, "duration_ms": step.duration_ms}


def _reread_and_discard(field: str, image, words: list[dict], previous, ocr_fn) -> dict:
    """Relee un campo ya leído solo para medir: entrada del support_log, con su coste."""
    t0 = time.perf_counter()
    attempt = read_field(field, image, words, FIELD_PARAMS[field], ocr_fn)
    ms = round((time.perf_counter() - t0) * 1000, 3)
    readings = list(attempt.readings)
    discrepancy = any(normalize_reading(x) != normalize_reading(previous) for x in readings)
    return {"function": "FIELD_REREAD", "target": field, "action": DISCARD,
            "marked": False, "incorporated": False, "discarded": True,
            "discrepancy": discrepancy,
            "previous": previous, "readings": readings, "duration_ms": ms}


def with_recovered_names(front: dict, injected: dict) -> dict:
    """El anverso con el nombre y los apellidos recuperados, y su origen anotado."""
    fields = dict(front["fields"])
    origins = dict(fields.get("field_origins") or {})
    for field, key in NAME_FIELDS.items():
        if field in injected:
            fields[key] = injected[field][0]
            origins[key] = "anverso_ocr"
    fields["field_origins"] = origins
    return {**front, "fields": fields}
