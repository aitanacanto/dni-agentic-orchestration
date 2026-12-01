"""Parecido entre el nombre del anverso y el de la MRZ."""
from __future__ import annotations

from difflib import SequenceMatcher

from src.normalization.text_cleaner import normalize_text

# Se aplican a cada componente por separado para que un cambio del nombre de pila no
# se diluya entre apellidos que coinciden (case_13: JUAN frente a CARMEN daba 0,87).
COMPONENT_FUZZY = 0.92  # desde aquí, diferencias menores: coincide
COMPONENT_WEAK = 0.80   # desde aquí, se parecen pero no coinciden

_STATUS_RANK = {"match": 0, "fuzzy_match": 1, "weak_match": 2, "mismatch": 3}


def similarity_ratio(a: str | None, b: str | None) -> float:
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b).ratio()


def compare_name_component(
    front: str | None,
    mrz: str | None,
    *,
    mrz_truncated: bool = False,
) -> dict:
    """Compara un componente del nombre (nombre de pila o apellidos) con el de la MRZ.

    Si la línea 3 de la MRZ está llena, la MRZ pudo cortar el nombre y un prefijo cuenta
    como coincidencia.
    """
    front_norm, mrz_norm = normalize_text(front), normalize_text(mrz)
    if not front_norm or not mrz_norm:
        return {"status": "not_comparable", "score": 0.0, "truncated": False}
    if front_norm == mrz_norm:
        return {"status": "match", "score": 1.0, "truncated": False}
    if mrz_truncated and front_norm.replace(" ", "").startswith(mrz_norm.replace(" ", "")):
        return {"status": "match", "score": 1.0, "truncated": True}

    score = similarity_ratio(front_norm, mrz_norm)
    return {"status": _status_from_score(score), "score": score, "truncated": False}


def compare_name_components(
    front_given: str | None,
    front_surnames: str | None,
    mrz_given: str | None,
    mrz_surname: str | None,
    *,
    mrz_truncated: bool = False,
) -> dict:
    """Compara nombre de pila y apellidos por separado; manda el componente que peor sale.

    Solo cuentan los componentes con dato en los dos lados.
    """
    components = []
    for name, front, mrz in (
        ("nombre", front_given, mrz_given),
        ("apellidos", front_surnames, mrz_surname),
    ):
        result = compare_name_component(front, mrz, mrz_truncated=mrz_truncated)
        components.append({"component": name, "front_value": front, "mrz_value": mrz, **result})

    compared = [c for c in components if c["status"] != "not_comparable"]
    if not compared:
        return {"status": "not_comparable", "score": 0.0, "components": components}

    worst = max(compared, key=lambda c: _STATUS_RANK[c["status"]])
    return {
        "status": worst["status"],
        "score": min(c["score"] for c in compared),
        "components": components,
    }


def _status_from_score(score: float) -> str:
    """Estado según la puntuación de parecido."""
    if score >= COMPONENT_FUZZY:
        return "fuzzy_match"
    if score >= COMPONENT_WEAK:
        return "weak_match"
    return "mismatch"
