"""Regla de origen de las comparaciones.

Cada comparación exige un origen a cada lado: las cruzadas, lado A del OCR del
anverso y lado B del reverso (OCR o MRZ); las redundancias del anverso, los dos
lados del OCR del anverso. Si no se cumple, la verificación queda NO EVALUABLE
con INVALID_COMPARISON_SOURCE.

En los 27 casos adversariales la regla solo se activa en case_04, así que aquí se
construyen los datos: para cada una de las 8 comparaciones, un escenario con
origen válido (se evalúa) y otro con origen no válido. Se usan los componentes
reales (merge_fields, cross_validate, build_evidence, DecisionModel y el
adaptador del contrato); solo se sustituye el OCR por campos escritos a mano.
"""
from __future__ import annotations

import copy

import pytest

from src.contract import CauseCode, StepStatus
from src.contract.legacy_adapter import adapt_verifications
from src.decision.decision_model import DecisionModel
from src.extraction.field_extractor import FieldExtractor
from src.mrz.td1_parser import _parse_td1_lines
from src.pipeline.document_pipeline import DocumentPipeline
from src.validation.cross_validation import cross_validate
from tests.unit.pipeline.test_specimen_rules import (
    FRONT_CLEAN_TEXT,
    MRZ_LINE1,
    MRZ_LINE2,
    MRZ_LINE3,
)

ALL_FRONT_KEYS = ("document_type", "document_number", "support_number", "name", "surnames",
                  "dates", "document_number_occurrences", "support_number_occurrences",
                  "compact_dates", "dates_by_label")


def _occ(value: str, conf: float = 1.0) -> dict:
    """Aparición de un valor en el anverso, sin caja."""
    return {"value": value, "confidence": conf, "bbox": None}


def _front() -> dict:
    """Campos del anverso del espécimen, todos leídos del OCR del anverso."""
    return {
        "document_type": "DNI",
        "document_number": "99999999R", "document_number_method": "directo",
        "support_number": "CAA000000",
        "name": "CARMEN", "surnames": "ESPANOLA ESPANOLA",
        "dates": ["01/01/1980", "02/06/2021", "02/06/2031"], "dates_from_mrz_pattern": [],
        "document_number_occurrences": [_occ("99999999R"), _occ("99999999R")],
        "support_number_occurrences": [_occ("CAA000000", 0.99), _occ("CAA000000", 0.99)],
        "compact_dates": [_occ("020631")],
        "dates_by_label": {"birth_date": "01/01/1980", "issue_date": "02/06/2021",
                           "expiry_date": "02/06/2031"},
        "mrz_detected": False,
        "field_origins": {k: "anverso_ocr" for k in ALL_FRONT_KEYS},
    }


def _back() -> dict:
    """Campos del reverso del espécimen, con el NIF leído de la línea 1 de la MRZ."""
    return {"document_number": "99999999R", "document_number_method": "mrz_linea1",
            "dates": [], "dates_from_mrz_pattern": [], "mrz_detected": True}


_NO_MRZ = object()


def _run(front: dict, back: dict, *, line1_source: str = "ocr", sex_origin: str | None = None,
         mrz=None):
    """Ejecuta el tramo posterior al OCR del pipeline con campos construidos.

    `mrz`: por defecto la del espécimen; `_NO_MRZ` simula una MRZ no parseable.
    """
    pipeline = DocumentPipeline.__new__(DocumentPipeline)
    pipeline.extractor = FieldExtractor()
    if mrz is _NO_MRZ:
        mrz = None
    elif mrz is None:
        mrz = _parse_td1_lines(MRZ_LINE1, MRZ_LINE2, MRZ_LINE3, line1_source=line1_source)
    merged = pipeline.merge_fields(front, back)
    merged["mrz_detected"] = mrz is not None
    validation = {"cross_validation": cross_validate(front, back, mrz)}
    evidence = pipeline.build_evidence(front, back, merged, mrz, FRONT_CLEAN_TEXT)
    if sex_origin is not None:
        evidence.sex.origin = sex_origin
    vr = DecisionModel().decide_full(merged, validation, mrz, evidence, front_fields=front)
    result = {
        "validation_result": vr, "merged_fields": merged, "validation": validation,
        "front": {"fields": front}, "back": {"fields": back, "image_path": "back.jpg"},
    }
    steps = {s.step_id.value: s for s in adapt_verifications(result, strict=True)}
    verifs = {v.code: v for v in vr.verifications}
    return vr, verifs, steps


def _assert_invalid(verifs, steps, code: str) -> None:
    """La verificación queda sin evaluar por origen no válido."""
    assert verifs[code].passed is None, verifs[code].message
    assert verifs[code].message.startswith("No evaluable por origen")
    assert steps[code].status is StepStatus.NOT_EVALUABLE
    assert steps[code].reason_code is CauseCode.INVALID_COMPARISON_SOURCE
    assert steps[code].evidence.sources.valid is False


def _assert_evaluated(verifs, steps, code: str) -> None:
    """La verificación se evalúa y su origen es válido."""
    assert verifs[code].passed is not None, verifs[code].message
    assert steps[code].evidence.sources.valid is True


def test_baseline_all_checks_pass() -> None:
    vr, verifs, steps = _run(_front(), _back())
    assert {c: v.passed for c, v in verifs.items()} == {c: True for c in verifs}
    assert all(s.evidence.sources.valid for c, s in steps.items()
               if c in DecisionModel.REQUIRED_ORIGINS)


# Cruzadas

class TestCrossNif:
    def _rescue(self) -> tuple[dict, dict]:
        """Anverso y un reverso cuyo NIF tiene la letra mal y se rescata."""
        # NIF del reverso con letra inválida -> rama front_preferred_back_invalid,
        # que se rescata con el dígito de control del nº de documento de la línea 1.
        back = _back()
        back["document_number"] = "99999999X"
        return _front(), back

    def test_rescue_with_read_line1_is_evaluated(self) -> None:
        _, verifs, steps = _run(*self._rescue(), line1_source="ocr")
        _assert_evaluated(verifs, steps, "CROSS_NIF")
        assert verifs["CROSS_NIF"].passed is True

    def test_rescue_with_reconstructed_line1_is_invalid(self) -> None:
        # La línea 1 reconstruida sale del anverso: su dígito de control no puede
        # confirmar el NIF del anverso.
        _, verifs, steps = _run(*self._rescue(), line1_source="reconstructed")
        _assert_invalid(verifs, steps, "CROSS_NIF")
        assert steps["CROSS_NIF"].evidence.sources.origin_b == "anverso_ocr"

    def test_front_nif_with_other_origin_is_invalid(self) -> None:
        front = _front()
        front["field_origins"]["document_number"] = "reverso_ocr"
        _, verifs, steps = _run(front, _back())
        _assert_invalid(verifs, steps, "CROSS_NIF")


def _mrz_with_nif(nif: str, *, composite_ok: bool = True):
    """MRZ del espécimen con otro NIF en la línea 1 y el dígito compuesto
    recalculado (o corrompido a propósito)."""
    from src.mrz.td1_parser import icao_check
    line1 = f"{MRZ_LINE1[:15]}{nif}".ljust(30, "<")
    body2 = MRZ_LINE2[:29]
    composite = icao_check(line1[5:30] + body2[0:7] + body2[8:15] + body2[18:29])
    if not composite_ok:
        composite = (composite + 1) % 10
    return _parse_td1_lines(line1, f"{body2}{composite}", MRZ_LINE3, line1_source="ocr")


class TestCrossNifRescue:
    """Rescate: NIF del anverso válido y el del texto del reverso no. Solo el
    dígito compuesto, que cubre el NIF de la línea 1, puede darlo por verificado."""

    def _back_invalid(self) -> dict:
        """Reverso con un NIF de letra inválida."""
        back = _back()
        back["document_number"] = "99999999X"
        return back

    def test_composite_ok_and_same_nif_passes(self) -> None:
        vr, verifs, steps = _run(_front(), self._back_invalid())
        assert verifs["CROSS_NIF"].passed is True
        assert "verificado con la MRZ" in verifs["CROSS_NIF"].message
        assert steps["CROSS_NIF"].evidence.rescue_branch == "coincide"
        assert "CROSS_NIF_MRZ_MISMATCH_PENDING" not in {r.code for r in vr.reasons}

    def test_composite_ko_is_unverified_reading(self) -> None:
        mrz = _mrz_with_nif("99999999R", composite_ok=False)
        vr, verifs, steps = _run(_front(), self._back_invalid(), mrz=mrz)
        assert verifs["CROSS_NIF"].passed is None
        assert steps["CROSS_NIF"].status is StepStatus.NOT_EVALUABLE
        assert steps["CROSS_NIF"].reason_code is CauseCode.UNVERIFIED_READING
        # Ya no es regla determinante: el documento no sale INVALIDO por esto.
        assert vr.decision.value != "invalido"

    def test_no_mrz_is_dependency_not_evaluable(self) -> None:
        _, verifs, steps = _run(_front(), self._back_invalid(), mrz=_NO_MRZ)
        assert verifs["CROSS_NIF"].passed is None
        assert steps["CROSS_NIF"].reason_code is CauseCode.DEPENDENCY_NOT_EVALUABLE

    def test_composite_ok_and_different_nif_is_flagged_not_failed(self) -> None:
        # Regla pendiente: se mantiene "superada" y se señala con un aviso.
        mrz = _mrz_with_nif("12345678Z")
        vr, verifs, steps = _run(_front(), self._back_invalid(), mrz=mrz)
        assert verifs["CROSS_NIF"].passed is True
        assert steps["CROSS_NIF"].evidence.rescue_branch == "difiere"
        assert steps["CROSS_NIF"].evidence.mrz_nif_value == "12345678Z"
        pending = [r for r in vr.reasons if r.code == "CROSS_NIF_MRZ_MISMATCH_PENDING"]
        assert len(pending) == 1 and pending[0].severity == "warning"

    def test_support_check_digit_no_longer_decides(self) -> None:
        # El rescate no depende del dígito de control del nº de soporte.
        mrz = _mrz_with_nif("99999999R")
        mrz = mrz.model_copy(update={"valid_check_digits": {**mrz.valid_check_digits,
                                                            "document_number": False}})
        _, verifs, _ = _run(_front(), self._back_invalid(), mrz=mrz)
        assert verifs["CROSS_NIF"].passed is True


class TestCrossSupport:
    def test_read_line1_is_evaluated(self) -> None:
        _, verifs, steps = _run(_front(), _back())
        _assert_evaluated(verifs, steps, "CROSS_SUPPORT")

    def test_reconstructed_line1_is_invalid(self) -> None:
        _, verifs, steps = _run(_front(), _back(), line1_source="reconstructed")
        _assert_invalid(verifs, steps, "CROSS_SUPPORT")
        assert steps["CROSS_SUPPORT"].evidence.sources.origin_a == "anverso_ocr"
        assert steps["CROSS_SUPPORT"].evidence.sources.origin_b == "anverso_ocr"

    def test_support_filled_from_back_is_invalid(self) -> None:
        front, back = _front(), _back()
        front["support_number"] = None
        back["support_number"] = "CAA000000"
        _, verifs, steps = _run(front, back)
        _assert_invalid(verifs, steps, "CROSS_SUPPORT")
        assert steps["CROSS_SUPPORT"].evidence.front_value_origin == "reverso_ocr"

    def test_invalid_origin_suppresses_the_mismatch_reason(self) -> None:
        # Soporte rellenado desde el reverso y distinto del de la MRZ: sin la regla
        # saldría CROSS_SUPPORT_MISMATCH como regla determinante.
        front, back = _front(), _back()
        front["support_number"] = None
        back["support_number"] = "XYZ123456"
        vr, verifs, steps = _run(front, back)
        _assert_invalid(verifs, steps, "CROSS_SUPPORT")
        assert "CROSS_SUPPORT_MISMATCH" not in {r.code for r in vr.reasons}


class TestCrossName:
    def test_front_name_is_evaluated(self) -> None:
        _, verifs, steps = _run(_front(), _back())
        _assert_evaluated(verifs, steps, "CROSS_NAME")

    def test_name_with_mrz_origin_is_invalid(self) -> None:
        front = _front()
        front["field_origins"]["name"] = "mrz"
        _, verifs, steps = _run(front, _back())
        _assert_invalid(verifs, steps, "CROSS_NAME")


class TestCrossSex:
    def test_front_sex_is_evaluated(self) -> None:
        _, verifs, steps = _run(_front(), _back())
        _assert_evaluated(verifs, steps, "CROSS_SEX")

    def test_sex_with_mrz_origin_is_invalid(self) -> None:
        _, verifs, steps = _run(_front(), _back(), sex_origin="mrz")
        _assert_invalid(verifs, steps, "CROSS_SEX")


class TestCrossBirthdate:
    def test_printed_dates_are_evaluated(self) -> None:
        _, verifs, steps = _run(_front(), _back())
        _assert_evaluated(verifs, steps, "CROSS_BIRTHDATE")

    def test_dates_from_mrz_pattern_only_is_invalid(self) -> None:
        front = _front()
        front["dates"] = ["01/01/1980", "02/06/2031"]
        front["dates_from_mrz_pattern"] = ["01/01/1980", "02/06/2031"]
        _, verifs, steps = _run(front, _back())
        _assert_invalid(verifs, steps, "CROSS_BIRTHDATE")
        assert steps["CROSS_BIRTHDATE"].evidence.sources.origin_a == "mrz"

    def test_mrz_pattern_date_never_confirms_the_mrz(self) -> None:
        # La única fecha que coincide con la MRZ viene de un patrón MRZ; la impresa
        # (1985) no coincide -> discrepancia, no coincidencia.
        front = _front()
        front["dates"] = ["15/03/1985", "01/01/1980"]
        front["dates_from_mrz_pattern"] = ["01/01/1980"]
        _, verifs, steps = _run(front, _back())
        assert verifs["CROSS_BIRTHDATE"].passed is False
        assert steps["CROSS_BIRTHDATE"].evidence.front_dates == ("1985-03-15",)


# Redundancias del anverso

@pytest.mark.parametrize("code,key,bad_origin", [
    ("FRONT_NIF_CONSISTENCY", "document_number_occurrences", "mrz"),
    ("FRONT_EXPIRY_CONSISTENCY", "compact_dates", "mrz"),
    ("FRONT_EXPIRY_CONSISTENCY", "dates_by_label", "reverso_ocr"),
    ("FRONT_SUPPORT_CONSISTENCY", "support_number_occurrences", "reverso_ocr"),
])
class TestFrontRedundancies:
    def test_front_ocr_is_evaluated(self, code, key, bad_origin) -> None:
        _, verifs, steps = _run(_front(), _back())
        _assert_evaluated(verifs, steps, code)
        assert verifs[code].passed is True

    def test_other_origin_is_invalid(self, code, key, bad_origin) -> None:
        front = _front()
        front["field_origins"][key] = bad_origin
        _, verifs, steps = _run(front, _back())
        _assert_invalid(verifs, steps, code)


# MRZ_ICAO y mensaje de FRONT_EXPIRY_CONSISTENCY

class TestMrzReconstructedCheckDigit:
    def test_document_number_digit_not_counted(self) -> None:
        _, verifs, steps = _run(_front(), _back(), line1_source="reconstructed")
        ev = steps["MRZ_ICAO"].evidence
        assert ev.excluded_check_digits == ("document_number",)
        assert ev.check_digits.document_number is None
        assert ev.check_digits.composite is True
        # El estado no cambia: los otros tres dígitos cuadran.
        assert verifs["MRZ_ICAO"].passed is True
        assert "no verificado: document_number" in verifs["MRZ_ICAO"].message

    def test_read_line1_counts_every_digit(self) -> None:
        _, _, steps = _run(_front(), _back())
        assert steps["MRZ_ICAO"].evidence.excluded_check_digits == ()
        assert steps["MRZ_ICAO"].evidence.check_digits.document_number is True


class TestFrontExpiryMessage:
    def _message(self, front: dict) -> str:
        """Mensaje de FRONT_EXPIRY_CONSISTENCY sin evaluar con ese anverso."""
        _, verifs, _ = _run(front, _back())
        assert verifs["FRONT_EXPIRY_CONSISTENCY"].passed is None
        return verifs["FRONT_EXPIRY_CONSISTENCY"].message

    def test_missing_labeled_date(self) -> None:
        front = _front()
        front["dates_by_label"] = dict(front["dates_by_label"], expiry_date=None)
        msg = self._message(front)
        assert "fecha de validez junto a su etiqueta" in msg
        assert "compacto" not in msg

    def test_missing_compact(self) -> None:
        front = _front()
        front["compact_dates"] = []
        assert "No se detectó el número compacto de validez" in self._message(front)

    def test_several_compacts(self) -> None:
        front = _front()
        front["compact_dates"] = [_occ("020631"), _occ("150385")]
        assert "2 candidatos plausibles" in self._message(front)


def test_constructed_inputs_are_not_mutated() -> None:
    front, back = _front(), _back()
    snapshot = copy.deepcopy((front, back))
    _run(front, back, line1_source="reconstructed")
    assert (front, back) == snapshot
