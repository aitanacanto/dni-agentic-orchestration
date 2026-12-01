"""Comparaciones entre las caras: el NIF del anverso con el del reverso y el nombre con la MRZ."""
from __future__ import annotations

from typing import TYPE_CHECKING

from src.validation.dni_rules import is_valid_spanish_dni
from src.validation.name_similarity import compare_name_components

if TYPE_CHECKING:
    from src.schemas import MRZTD1

_SEVERITY_BY_STATUS = {
    "match": "info",
    "fuzzy_match": "info",
    "weak_match": "warning",
    "mismatch": "error",
}


def cross_validate(front_fields: dict, back_fields: dict, mrz: MRZTD1 | None = None) -> dict:
    return {
        "document_number": compare_document_number(front_fields, back_fields),
        "name_mrz": compare_name_with_mrz(front_fields, mrz),
    }


def compare_document_number(front_fields: dict, back_fields: dict) -> dict:
    """NIF del anverso frente al del reverso, que suele salir de la línea 1 de la MRZ."""
    back_nif = back_fields.get("document_number")
    result = _compare_nifs(front_fields.get("document_number"), back_nif)
    if back_nif:
        read_from_mrz = back_fields.get("document_number_method") == "mrz_linea1"
        result["back_origin"] = "mrz" if read_from_mrz else "reverso_ocr"
    return result


def _compare_nifs(front_nif: str | None, back_nif: str | None) -> dict:
    """Estado de la comparación entre los dos NIF."""
    if not front_nif and not back_nif:
        return {"status": "not_comparable", "severity": "warning"}

    values = {"front_value": front_nif, "back_value": back_nif}
    if not front_nif or not back_nif or not is_valid_spanish_dni(front_nif):
        return {"status": "not_comparable", "severity": "warning", **values}
    if not is_valid_spanish_dni(back_nif):
        return {"status": "front_preferred_back_invalid", "severity": "warning", **values}
    if front_nif == back_nif:
        return {"status": "match", "severity": "info", **values}
    return {"status": "mismatch", "severity": "error", **values}


def compare_name_with_mrz(front_fields: dict, mrz: MRZTD1 | None) -> dict:
    """Nombre de pila y apellidos del anverso frente a los de la MRZ, por separado."""
    if mrz is None:
        return {
            "status": "not_comparable",
            "score": 0.0,
            "severity": "warning",
            "front_value": None,
            "back_value": None,
            "reason": "no_mrz",
        }

    line3 = mrz.raw_lines[2]
    mrz_truncated = len(line3) >= 30 and not line3.endswith("<")  # línea llena: pudo cortar
    result = compare_name_components(
        front_fields.get("name"),
        front_fields.get("surnames"),
        mrz.given_names,
        mrz.surname,
        mrz_truncated=mrz_truncated,
    )
    compared = [c for c in result["components"] if c["status"] != "not_comparable"]

    return {
        "status": result["status"],
        "score": result["score"],
        "severity": _SEVERITY_BY_STATUS.get(result["status"], "warning"),
        # Solo lo que se ha comparado de verdad, no el nombre completo.
        "front_value": " ".join(c["front_value"] for c in compared) or None,
        "back_value": " ".join(c["mrz_value"] for c in compared) or None,
        "partial_comparison": 0 < len(compared) < 2,
        "mrz_truncated": mrz_truncated,
        "components": result["components"],
    }
