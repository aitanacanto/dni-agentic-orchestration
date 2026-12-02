"""Motivos coherentes con el veredicto.

Se reutilizan los escenarios construidos de test_comparison_sources (componentes
reales del pipeline tras el OCR, sin imágenes).
"""
from __future__ import annotations

from src.decision.decision_model import DecisionModel
from src.mrz.td1_parser import _parse_td1_lines
from src.schemas import Decision
from tests.unit.pipeline.test_comparison_sources import _back, _front, _run
from tests.unit.pipeline.test_specimen_rules import MRZ_LINE1, MRZ_LINE2, MRZ_LINE3
from tests.unit.pipeline.test_step_contract import agent_reason_codes


def _codes(vr) -> list[str]:
    """Códigos de los motivos del resultado."""
    return [r.code for r in vr.reasons]


def _severity(vr, code: str) -> str:
    """Gravedad del motivo con ese código."""
    return next(r.severity for r in vr.reasons if r.code == code)


# Gravedad

def test_every_emitted_reason_code_has_a_severity() -> None:
    """Falla si el módulo de decisión puede emitir un motivo sin gravedad asignada."""
    unregistered = [c for c in sorted(agent_reason_codes())
                    if DecisionModel.reason_severity(c, []) is None]
    assert unregistered == []


def test_hard_rule_reason_is_error() -> None:
    front = _front()
    front["document_number"] = "99999999A"   # letra de control incorrecta
    vr, verifs, _ = _run(front, _back())
    assert verifs["NIF_MOD23"].passed is False and verifs["NIF_MOD23"].is_hard_rule
    assert _severity(vr, "NIF_CHECKSUM_FAIL") == "error"


def test_capped_reason_is_warning() -> None:
    # MRZ_ICAO es regla de tope, nunca determinante: sus motivos son "warning"
    # aunque fallen varios dígitos (también MULTIPLE).
    line2 = MRZ_LINE2[:6] + "0" + MRZ_LINE2[7:]          # dígito de nacimiento roto
    mrz = _parse_td1_lines(MRZ_LINE1, line2, MRZ_LINE3)   # -> falla también el compuesto
    vr, _, _ = _run(_front(), _back(), mrz=mrz)
    assert _severity(vr, "MRZ_MULTIPLE_CHECKDIGIT_FAIL") == "warning"


def test_rescue_warning_stays_warning() -> None:
    back = _back()
    back["document_number"] = "99999999X"
    vr, _, _ = _run(_front(), back)
    assert _severity(vr, "BACK_DNI_OCR_DEGRADATION") == "warning"


def test_every_reason_in_constructed_scenarios_has_table_severity() -> None:
    """Comprobación en ejecución: los motivos emitidos llevan la gravedad de la tabla."""
    front_bad = _front()
    front_bad["document_number"] = "99999999A"
    back_bad = _back()
    back_bad["document_number"] = "99999999X"
    for front, back in [(_front(), _back()), (front_bad, _back()), (_front(), back_bad)]:
        vr, _, _ = _run(front, back)
        for r in vr.reasons:
            assert r.severity == DecisionModel.reason_severity(r.code, vr.verifications), r.code


# Códigos MRZ: exactamente uno

def test_one_failing_digit_is_partial_only() -> None:
    line2 = MRZ_LINE2[:-1] + "0"                          # solo el compuesto
    vr, _, _ = _run(_front(), _back(), mrz=_parse_td1_lines(MRZ_LINE1, line2, MRZ_LINE3))
    codes = _codes(vr)
    assert "MRZ_PARTIAL_CHECKDIGIT_FAIL" in codes
    assert "MRZ_MULTIPLE_CHECKDIGIT_FAIL" not in codes


def test_several_failing_digits_is_multiple_only() -> None:
    line2 = MRZ_LINE2[:6] + "0" + MRZ_LINE2[7:]           # nacimiento + compuesto
    vr, _, _ = _run(_front(), _back(), mrz=_parse_td1_lines(MRZ_LINE1, line2, MRZ_LINE3))
    codes = _codes(vr)
    assert "MRZ_MULTIPLE_CHECKDIGIT_FAIL" in codes
    assert "MRZ_PARTIAL_CHECKDIGIT_FAIL" not in codes


# ALL_CHECKS_PASSED derivado de todas las verificaciones

def test_all_checks_passed_when_everything_passes() -> None:
    vr, _, _ = _run(_front(), _back())
    assert vr.decision is Decision.VALIDO
    assert "ALL_CHECKS_PASSED" in _codes(vr)


def test_all_checks_passed_never_with_a_failed_verification() -> None:
    front = _front()
    front["support_number_occurrences"] = [
        {"value": "CAA000000", "confidence": 0.99, "bbox": None},
        {"value": "XYZ123456", "confidence": 0.99, "bbox": None},
    ]
    vr, verifs, _ = _run(front, _back())
    assert verifs["FRONT_SUPPORT_CONSISTENCY"].passed is False
    assert "ALL_CHECKS_PASSED" not in _codes(vr)


def test_all_checks_passed_never_with_a_missing_core(monkeypatch) -> None:
    # Sin sexo legible en el anverso, CROSS_SEX (central) queda sin evaluar.
    from tests.unit.pipeline import test_comparison_sources as tcs
    monkeypatch.setattr(tcs, "FRONT_CLEAN_TEXT",
                        tcs.FRONT_CLEAN_TEXT.replace(" SEYO ", " ").replace(" F ESP ", " ESP "))
    vr, verifs, _ = _run(_front(), _back())
    assert verifs["CROSS_SEX"].passed is None
    assert "ALL_CHECKS_PASSED" not in _codes(vr)
    assert "INSUFFICIENT_COVERAGE" in _codes(vr)
    assert vr.decision is Decision.REVISION_MANUAL


def test_all_checks_passed_lists_pending_non_core() -> None:
    front = _front()
    front["compact_dates"] = []                           # FRONT_EXPIRY sin evaluar
    vr, verifs, _ = _run(front, _back())
    assert verifs["FRONT_EXPIRY_CONSISTENCY"].passed is None
    msg = next(r.message for r in vr.reasons if r.code == "ALL_CHECKS_PASSED")
    assert "Sin evaluar (no centrales): FRONT_EXPIRY_CONSISTENCY" in msg


def test_retired_code_is_not_emitted() -> None:
    assert "MRZ_NAME_NOT_COMPARABLE_SOFT" not in agent_reason_codes()


# MISSING_REQUIRED_FIELDS no convive con VALIDO

def test_missing_document_type_blocks_valido() -> None:
    # Hueco que la cobertura no cubre: ninguna verificación mira el tipo de documento.
    front = _front()
    front["document_type"] = None
    vr, _, _ = _run(front, _back())
    assert (vr.decision, vr.decision_mode) == (Decision.REVISION_MANUAL, "missing_required_fields")
    assert "MISSING_REQUIRED_FIELDS" in _codes(vr)
    assert "ALL_CHECKS_PASSED" not in _codes(vr)


def test_missing_given_name_blocks_valido() -> None:
    # Segundo hueco: sin nombre de pila en anverso ni MRZ, CROSS_NAME puede
    # compararse por los apellidos y superarse.
    front = _front()
    front["name"] = None
    line3 = "ESPANOLA<ESPANOLA<<<<<<<<<<<<<"
    vr, verifs, _ = _run(front, _back(), mrz=_parse_td1_lines(MRZ_LINE1, MRZ_LINE2, line3))
    assert verifs["CROSS_NAME"].passed is True
    assert (vr.decision, vr.decision_mode) == (Decision.REVISION_MANUAL, "missing_required_fields")


def test_missing_required_never_coexists_with_valido() -> None:
    scenarios = []
    for key in ("document_type", "name"):
        front = _front()
        front[key] = None
        scenarios.append(_run(front, _back())[0])
    scenarios.append(_run(_front(), _back())[0])
    for vr in scenarios:
        assert not ("MISSING_REQUIRED_FIELDS" in _codes(vr) and vr.decision is Decision.VALIDO)


# Mensajes que no contradicen el estado real

def test_birthdate_message_describes_membership_not_labeled_date() -> None:
    _, verifs, _ = _run(_front(), _back())
    msg = verifs["CROSS_BIRTHDATE"].message
    assert "figura entre las fechas impresas en el anverso" in msg
    assert "no se contrasta con la fecha etiquetada" in msg


def test_birthdate_not_comparable_says_which_side() -> None:
    front = _front()
    front["dates"] = []
    _, verifs, _ = _run(front, _back())
    assert verifs["CROSS_BIRTHDATE"].passed is None
    assert "no se leyeron fechas impresas en el anverso" in verifs["CROSS_BIRTHDATE"].message


def test_partial_name_comparison_is_stated() -> None:
    front = _front()
    front["name"] = None
    _, verifs, _ = _run(front, _back())
    assert verifs["CROSS_NAME"].passed is True
    msg = verifs["CROSS_NAME"].message
    assert "nombre de pila: no se compara (sin dato en el anverso)" in msg
    assert "apellidos coinciden" in msg


def test_cross_nif_message_names_the_back_source() -> None:
    _, verifs, _ = _run(_front(), _back())
    assert "línea 1 de la MRZ" in verifs["CROSS_NIF"].message


def test_capped_explanation_names_the_verification() -> None:
    line2 = MRZ_LINE2[:-1] + "0"
    vr, _, _ = _run(_front(), _back(), mrz=_parse_td1_lines(MRZ_LINE1, line2, MRZ_LINE3))
    assert vr.decision_mode == "capped_at_review"
    assert "MRZ_ICAO" in vr.explanation and "score ponderado" not in vr.explanation
