"""Relectura de las redundancias del anverso (src/reread/redundancy_reread.py) y su
herramienta (releer_validez). Sin PaddleOCR: el OCR del recorte es un doble."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.agentic.tools import catalogo
from src.contract import CauseCode, StepId, StepKind, StepResult, StepStatus
from src.contract.evidence import RereadParams
from src.decision.decision_model import DecisionModel
from src.reread.redundancy_reread import (
    REDUNDANCY_PARAMS,
    REDUNDANCY_REGIONS_REF,
    crop_for_ocr,
    locate_redundancy,
    parse_date_readings,
    parse_nif_readings,
    reread_redundancy,
)
from src.validation.dni_rules import is_valid_spanish_dni
from tests.helpers import word

VALIDEZ = word("VALIDEZ", 586, 368, 645, 386)   # ancla del layout 4.0 en el espécimen


def _ocr(*lines):
    """OCR simulado del recorte que devuelve siempre esas líneas."""
    return lambda crop, params: list(lines)


FECHA_EN_TRES = _ocr(("02", (10, 8, 30, 30)), ("06", (40, 8, 60, 30)),
                     ("2031", (70, 8, 120, 30)))


class TestLectura:
    def test_a_date_split_in_three_detections_is_one_reading(self) -> None:
        assert parse_date_readings(FECHA_EN_TRES(None, None)) == ["02/06/2031"]

    def test_date_in_one_detection_with_separators(self) -> None:
        assert parse_date_readings([("02 06 2031", (0, 0, 100, 20))]) == ["02/06/2031"]
        assert parse_date_readings([("02.06.2031", (0, 0, 100, 20))]) == ["02/06/2031"]

    def test_impossible_dates_and_the_label_are_not_readings(self) -> None:
        assert parse_date_readings([("31 02 2031", (0, 0, 100, 20))]) == []
        assert parse_date_readings([("VALIDEZ", (0, 0, 100, 10)),
                                    ("020631", (0, 20, 60, 40))]) == []

    def test_two_readings_of_the_same_line_are_both_kept(self) -> None:
        lines = [("02 06 2031", (0, 0, 100, 20)), ("02 06 2081", (1, 1, 101, 21))]
        assert parse_date_readings(lines) == ["02/06/2031", "02/06/2081"]


class TestPaso:
    def test_recovered_appearance_is_passed_with_provenance(self, blank) -> None:
        r = reread_redundancy("expiry_date", blank, [VALIDEZ], ocr_fn=FECHA_EN_TRES)
        assert (r.step_id, r.kind, r.status) == (StepId.FIELD_REREAD, StepKind.SUPPORT,
                                                 StepStatus.PASSED)
        ev = r.evidence
        assert (ev.field, ev.strategy, ev.anchors, ev.obtained_text) == (
            "expiry_date", "posicion", ("VALIDEZ",), "02/06/2031")
        assert r.provenance.attempt == 1 and r.provenance.method == "relectura_posicion"
        assert r.provenance.fields[0].field == "expiry_date"
        assert StepResult.model_validate_json(r.model_dump_json()) == r

    def test_region_follows_the_anchors(self, blank) -> None:
        image = cv2.imread(blank)
        x0, y0, x1, y1 = REDUNDANCY_REGIONS_REF["expiry_date"]
        assert locate_redundancy("expiry_date", image, [VALIDEZ]).region == (x0, y0, x1, y1)
        movida = word("VALIDEZ", 596, 373, 655, 391)          # 10 px a la derecha, 5 abajo
        assert locate_redundancy("expiry_date", image, [movida]).region == (
            x0 + 10, y0 + 5, x1 + 10, y1 + 5)

    def test_no_anchors_and_no_flag_is_region_not_found(self, blank) -> None:
        r = reread_redundancy("expiry_date", blank, [], ocr_fn=FECHA_EN_TRES)
        assert (r.status, r.reason_code) == (StepStatus.NOT_EVALUABLE,
                                             CauseCode.REGION_NOT_FOUND)

    def test_distinct_readings_are_ambiguous_and_none_is_chosen(self, blank) -> None:
        r = reread_redundancy("expiry_date", blank, [VALIDEZ], ocr_fn=_ocr(
            ("02 06 2031", (0, 0, 100, 20)), ("02 06 2081", (1, 1, 101, 21))))
        assert (r.status, r.reason_code) == (StepStatus.NOT_EVALUABLE,
                                             CauseCode.AMBIGUOUS_READING)
        assert r.evidence.obtained_text is None

    def test_nothing_valid_is_field_not_found_never_failed(self, blank) -> None:
        r = reread_redundancy("expiry_date", blank, [VALIDEZ],
                              ocr_fn=_ocr(("31 02 2031", (0, 0, 100, 20))))
        assert (r.status, r.reason_code) == (StepStatus.NOT_EVALUABLE,
                                             CauseCode.FIELD_NOT_FOUND)

    def test_never_rereads_an_appearance_already_read(self, blank) -> None:
        with pytest.raises(ValueError, match="ya se leyó"):
            reread_redundancy("expiry_date", blank, [VALIDEZ], previous_value="02/06/2031",
                              ocr_fn=FECHA_EN_TRES)


def _state(path, *, labeled=None, compacts=("020631",), below=()):
    """Estado del grafo con la validez por etiqueta y los compactos del anverso."""
    return {
        "front_path": path,
        "front": {"words": [VALIDEZ], "fields": {
            "dates": ["01/01/1980"],
            "dates_by_label": {"birth_date": "01/01/1980", "issue_date": None,
                               "expiry_date": labeled},
            "compact_dates": [{"value": c} for c in compacts],
            "field_origins": {"dates_by_label": "anverso_ocr"}}},
        "quality_below": frozenset(below), "intentos": [],
    }


class TestHerramienta:
    def test_applicable_only_if_the_labeled_date_is_missing_and_its_pair_was_read(
            self, blank) -> None:
        h = catalogo(FECHA_EN_TRES)["releer_validez"]
        assert h.aplicable(_state(blank))
        assert not h.aplicable(_state(blank, labeled="02/06/2031"))
        assert not h.aplicable(_state(blank, compacts=()))
        assert not h.aplicable(_state(blank, compacts=("020631", "020628")))
        assert not h.aplicable(_state(blank, below={"front"}))

    def test_incorporates_only_the_missing_appearance_with_its_origin(self, blank) -> None:
        e = catalogo(FECHA_EN_TRES)["releer_validez"].ejecutar(_state(blank))
        f = e.campos_anverso
        assert f["dates_by_label"] == {"birth_date": "01/01/1980", "issue_date": None,
                                       "expiry_date": "02/06/2031"}
        assert f["dates"] == ["01/01/1980"]          # las fechas impresas no se tocan
        assert f["field_origins"]["dates_by_label"] == "anverso_ocr"
        assert e.incorporado == {"expiry_date": ("02/06/2031", "relectura_posicion")}
        assert e.registro[0]["target"] == "expiry_date" and e.registro[0]["incorporated"]

    def test_the_comparison_becomes_evaluable_match_or_mismatch(self, blank) -> None:
        h = catalogo(FECHA_EN_TRES)["releer_validez"]
        coincide = h.ejecutar(_state(blank)).campos_anverso
        assert DecisionModel.front_expiry_pair(coincide) == ("020631", "020631")
        difiere = h.ejecutar(_state(blank, compacts=("020628",))).campos_anverso
        assert DecisionModel.front_expiry_pair(difiere) == ("020631", "020628")

    def test_nothing_recovered_changes_nothing(self, blank) -> None:
        e = catalogo(_ocr())["releer_validez"].ejecutar(_state(blank))
        assert e.incorporado == {} and e.campos_anverso is None
        assert e.pasos[0].reason_code is CauseCode.FIELD_NOT_FOUND


def test_date_evidence_does_not_depend_on_dates_by_label() -> None:
    """Requisito: incorporar la validez etiquetada no cambia la evidencia de fechas
    que construye _build_evidence (DATES y CROSS_BIRTHDATE leen de ahí)."""
    from src.extraction.field_extractor import FieldExtractor
    from src.pipeline.document_pipeline import DocumentPipeline
    pipeline = object.__new__(DocumentPipeline)   # sin motor OCR: no hace falta
    pipeline.extractor = FieldExtractor()
    words = [word("VALIDEZ", 586, 368, 645, 386), word("02", 590, 392, 610, 412),
             word("06", 615, 392, 635, 412), word("2031", 640, 392, 690, 412)]
    front = {"dates": ["02/06/2031"], "dates_by_label": {"expiry_date": None},
             "field_origins": {}}
    merged = {"document_number": None, "dates": ["02/06/2031"], "field_sources": {}}
    sin = pipeline.build_evidence(front, {}, merged, None, "", front_words=words)
    con = pipeline.build_evidence(
        {**front, "dates_by_label": {"expiry_date": "02/06/2028"}}, {}, merged, None, "",
        front_words=words)
    assert con.model_dump() == sin.model_dump()


# NIF principal

LATERAL = {"value": "12345678Z", "confidence": 1.0,
           "bbox": {"x_min": 41, "y_min": 132, "x_max": 194, "y_max": 159}}
PRINCIPAL = {"value": "12345678Z", "confidence": 1.0,
             "bbox": {"x_min": 520, "y_min": 120, "x_max": 741, "y_max": 170}}
NIF_LATERAL = word("12345678Z", 41, 132, 194, 159)   # ancla del layout 4.0


class TestLecturaNif:
    def test_specimen_nif_is_valid(self) -> None:
        assert is_valid_spanish_dni("99999999R") and is_valid_spanish_dni("12345678Z")

    def test_whole_split_or_next_to_the_label(self) -> None:
        assert parse_nif_readings([("99999999R", (0, 0, 200, 40))]) == ["99999999R"]
        assert parse_nif_readings([("9999", (0, 0, 90, 40)),
                                   ("9999R", (95, 0, 200, 40))]) == ["99999999R"]
        assert parse_nif_readings([("DNI", (0, 5, 40, 35)),
                                   ("99999999R", (60, 0, 260, 40))]) == ["99999999R"]

    def test_a_reading_that_fails_mod_23_is_not_a_nif(self) -> None:
        assert parse_nif_readings([("99999999A", (0, 0, 200, 40))]) == []
        assert parse_nif_readings([("99R", (0, 0, 60, 40))]) == []

    def test_two_valid_readings_of_the_same_line_are_both_kept(self) -> None:
        lines = [("99999999R", (0, 0, 200, 40)), ("12345678Z", (2, 1, 202, 41))]
        assert sorted(parse_nif_readings(lines)) == ["12345678Z", "99999999R"]

    def test_the_principal_is_reread_with_a_light_blur(self) -> None:
        assert REDUNDANCY_PARAMS["document_number_principal"].blur_sigma == 1.0
        assert REDUNDANCY_PARAMS["expiry_date"].blur_sigma is None
        rng = np.random.default_rng(0)
        image = rng.integers(0, 255, (636, 1000, 3), dtype=np.uint8)
        region = (452, 113, 772, 178)
        sin = crop_for_ocr(image, region, RereadParams())
        con = crop_for_ocr(image, region, RereadParams(blur_sigma=1.0))
        assert sin.shape == con.shape == (65, 320, 3)
        assert con.std() < sin.std()          # el desenfoque suaviza el recorte


class TestPasoNif:
    def test_recovered_with_its_box_in_image_pixels(self, blank) -> None:
        r = reread_redundancy("document_number_principal", blank, [NIF_LATERAL],
                              ocr_fn=_ocr(("99999999R", (68, 7, 289, 57))))
        assert r.status is StepStatus.PASSED
        ev = r.evidence
        assert (ev.field, ev.obtained_text, ev.params.blur_sigma) == (
            "document_number_principal", "99999999R", 1.0)
        x0, y0, _, _ = REDUNDANCY_REGIONS_REF["document_number_principal"]
        assert (ev.obtained_bbox.x_min, ev.obtained_bbox.y_min) == (x0 + 68, y0 + 7)
        assert StepResult.model_validate_json(r.model_dump_json()) == r


def _nif_state(path, occurrences, below=()):
    """Estado del grafo con las apariciones del NIF del anverso."""
    return {"front_path": path, "quality_below": frozenset(below), "intentos": [],
            "front": {"words": [NIF_LATERAL], "fields": {
                "document_number": "12345678Z",
                "document_number_occurrences": list(occurrences),
                "field_origins": {"document_number_occurrences": "anverso_ocr"}}}}


class TestHerramientaNif:
    def test_applicable_only_when_just_the_lateral_was_read(self, blank) -> None:
        h = catalogo(_ocr())["releer_nif"]
        assert h.aplicable(_nif_state(blank, [LATERAL]))
        assert not h.aplicable(_nif_state(blank, [PRINCIPAL]))   # sería circular
        assert not h.aplicable(_nif_state(blank, []))
        assert not h.aplicable(_nif_state(blank, [LATERAL, PRINCIPAL]))
        assert not h.aplicable(_nif_state(blank, [LATERAL], below={"front"}))

    def test_adds_the_missing_appearance_and_never_touches_the_document_nif(
            self, blank) -> None:
        h = catalogo(_ocr(("99999999R", (68, 7, 289, 57))))["releer_nif"]
        e = h.ejecutar(_nif_state(blank, [LATERAL]))
        f = e.campos_anverso
        assert f["document_number"] == "12345678Z"
        nuevo = f["document_number_occurrences"][-1]
        assert (nuevo["value"], nuevo["confidence"]) == ("99999999R", 0.0)
        assert nuevo["bbox"]["x_min"] == 452 + 68
        assert e.incorporado == {"document_number_principal": ("99999999R",
                                                               "relectura_posicion")}
        # case_18a: la lateral alterada y la principal intacta difieren.
        assert DecisionModel._front_nif_distinct(f) == ["12345678Z", "99999999R"]

    def test_a_coherent_document_stays_coherent(self, blank) -> None:
        lateral = {**LATERAL, "value": "99999999R"}
        h = catalogo(_ocr(("99999999R", (68, 7, 289, 57))))["releer_nif"]
        f = h.ejecutar(_nif_state(blank, [lateral])).campos_anverso
        assert DecisionModel.front_nif_occurrences(f) == ["99999999R", "99999999R"]
        assert DecisionModel._front_nif_distinct(f) == ["99999999R"]

    def test_an_invalid_nif_is_not_incorporated(self, blank) -> None:
        h = catalogo(_ocr(("99999999A", (68, 7, 289, 57))))["releer_nif"]
        e = h.ejecutar(_nif_state(blank, [LATERAL]))
        assert e.incorporado == {} and e.campos_anverso is None
        assert e.pasos[0].reason_code is CauseCode.FIELD_NOT_FOUND
