"""Nodo de B4: las relecturas de las dos redundancias del anverso, siempre.

B4 es B más las dos herramientas nuevas del agente, sin planificador: separa lo que aporta
una herramienta de lo que aporta decidir cuándo usarla. Si la aparición falta, se relee e
incorpora; si ya está leída, se relee igual, se apunta el coste y se descarta.
"""
from __future__ import annotations

import time

import cv2

from src.agentic import tools
from src.agentic.policy import DISCARD
from src.reread.redundancy_reread import REDUNDANCY_PARAMS, read_redundancy

_RECUPERAR = {"expiry_date": tools.releer_validez,
              "document_number_principal": tools.releer_nif}


def make_always_redundancy_node(ocr_fn) -> dict:
    """El nodo reread_redundancias, con el OCR del recorte dado."""
    def reread_redundancias(state: dict) -> tuple[dict, str]:
        image = cv2.imread(state["front_path"])
        ancho = image.shape[1] if image is not None else 0
        local = dict(state)
        injected = dict(state.get("reread_injected") or {})
        steps, log, notes = [], [], []
        for field, recuperar in _RECUPERAR.items():
            previo = _actual(field, local["front"]["fields"], ancho)
            if not previo:
                e = recuperar(local, ocr_fn)
                steps += e.pasos
                log += e.registro
                injected.update(e.incorporado)
                if e.campos_anverso is not None:
                    local["front"] = {**local["front"], "fields": e.campos_anverso}
                notes.append(f"{field}: {e.registro[0]['value'] or e.registro[0]['cause']}")
                continue
            words = local["front"].get("words") or []
            entry = _releer_y_descartar(field, image, words, previo, ocr_fn)
            log.append(entry)
            notes.append(f"{field}: descartada" + (" (DISCREPA)" if entry["discrepancy"] else ""))

        update = {"support_steps": steps, "steps": steps, "support_log": log,
                  "reread_injected": injected}
        if local["front"] is not state["front"]:
            update["front"] = local["front"]
        return update, "; ".join(notes)

    return {"reread_redundancias": reread_redundancias}


def _actual(field: str, fields: dict, ancho: int) -> str | None:
    """Valor ya leído de la aparición: la validez junto a su etiqueta o el NIF principal."""
    if field == "expiry_date":
        return (fields.get("dates_by_label") or {}).get("expiry_date")
    principal = [o for o in tools.apariciones_nif(fields) if not tools.es_lateral(o, ancho)]
    return principal[0]["value"] if principal else None


def _releer_y_descartar(field: str, image, words: list[dict], previo: str, ocr_fn) -> dict:
    """Relee una aparición ya leída solo para medir: entrada del support_log."""
    t0 = time.perf_counter()
    attempt = read_redundancy(field, image, words, REDUNDANCY_PARAMS[field], ocr_fn)
    ms = round((time.perf_counter() - t0) * 1000, 3)
    readings = list(attempt.readings)
    discrepancy = any(r != previo for r in readings)  # métrica 8
    return {"function": "FIELD_REREAD", "target": field, "action": DISCARD,
            "marked": False, "incorporated": False, "discarded": True,
            "discrepancy": discrepancy, "previous": previo, "readings": readings,
            "duration_ms": ms}
