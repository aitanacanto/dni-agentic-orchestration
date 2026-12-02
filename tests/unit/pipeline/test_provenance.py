"""Procedencia real de los datos que entran en las comparaciones.

Sin OCR: se usan textos del espécimen y campos construidos a mano.
"""
from __future__ import annotations

import pytest

from src.extraction.field_extractor import FieldExtractor
from src.pipeline.document_pipeline import DocumentPipeline
from src.schemas import MRZTD1, Sex
from tests.unit.pipeline.test_specimen_rules import BACK_CLEAN_TEXT, FRONT_CLEAN_TEXT


@pytest.fixture
def pipeline() -> DocumentPipeline:
    """Un pipeline sin motor OCR, para los pasos que van después de leer."""
    # Sin motor OCR: solo se usan merge_fields, _assign_dates* y _build_evidence.
    p = DocumentPipeline.__new__(DocumentPipeline)
    p.extractor = FieldExtractor()
    return p


def _mrz(birth: str = "800101", expiry: str = "310602") -> MRZTD1:
    """MRZ del espécimen con las fechas de nacimiento y caducidad indicadas."""
    return MRZTD1(
        raw_lines=["IDESPCAA000000499999999R<<<<<<", f"{birth}4F{expiry}8ESP<<<<<<<<<<<1",
                   "ESPANOLA<ESPANOLA<<CARMEN<<<<<"],
        document_type="ID", issuing_country="ESP", document_number="CAA000000",
        document_number_check="4", optional_data_1="99999999R", birth_date=birth,
        birth_date_check="4", sex=Sex.F, expiry_date=expiry, expiry_date_check="8",
        nationality="ESP", composite_check="1", surname="ESPANOLA ESPANOLA",
        given_names="CARMEN", valid_check_digits={"document_number": True},
        valid_score=100,
    )


class TestDocumentNumberMethod:
    @pytest.mark.parametrize("text,expected", [
        (FRONT_CLEAN_TEXT, ("99999999R", "directo")),
        ("IDESPCAA000000499999999R<<<<<< 8001014F3106028ESP", ("99999999R", "mrz_linea1")),
        ("DNI 9999999R NOMBRE", ("9999999R", "longitud_anomala")),
        ("DNI 99999999A NOMBRE", ("99999999A", "directo_invalido")),
        ("SIN NUMERO", (None, None)),
    ])
    def test_method_is_recorded(self, text, expected) -> None:
        fe = FieldExtractor()
        assert fe.extract_document_number_with_method(text) == expected

    def test_extract_exposes_method(self) -> None:
        fields = FieldExtractor().extract(FRONT_CLEAN_TEXT)
        assert (fields["document_number"], fields["document_number_method"]) == (
            "99999999R", "directo")


class TestDatesFromMrzPattern:
    def test_printed_dates_are_not_flagged(self) -> None:
        fields = FieldExtractor().extract(FRONT_CLEAN_TEXT)
        assert "01/01/1980" in fields["dates"]
        assert fields["dates_from_mrz_pattern"] == []

    def test_back_dates_come_from_mrz_pattern(self) -> None:
        fields = FieldExtractor().extract(BACK_CLEAN_TEXT)
        assert fields["dates"] == ["01/01/1980", "02/06/2031"]
        assert fields["dates_from_mrz_pattern"] == ["01/01/1980", "02/06/2031"]


class TestMergeFieldSources:
    def test_front_wins_back_fills(self, pipeline) -> None:
        merged = pipeline.merge_fields(
            {"document_number": "99999999R", "dates": []},
            {"document_number": "11111111H", "support_number": "CAA000000", "dates": []},
        )
        assert merged["document_number"] == "99999999R"
        assert merged["support_number"] == "CAA000000"
        assert merged["field_sources"] == {
            "document_type": None, "document_number": "anverso_ocr",
            "support_number": "reverso_ocr", "name": None, "surnames": None,
        }


class TestChronologicalDateOrigin:
    FRONT = {"dates": ["02/06/2021", "01/01/1980"], "dates_from_mrz_pattern": []}
    BACK = {"dates": ["02/06/2031"], "dates_from_mrz_pattern": ["02/06/2031"]}
    MERGED = ["02/06/2021", "01/01/1980", "02/06/2031"]

    def test_without_mrz_origin_is_the_side_that_read_it(self, pipeline) -> None:
        birth, issue, expiry = pipeline._assign_dates_with_origin(
            self.MERGED, None, self.FRONT, self.BACK)
        assert birth == ("1980-01-01", "anverso_ocr", "cronologica")
        assert issue == ("2021-06-02", "anverso_ocr", "cronologica")
        # En el reverso esa fecha salía de un patrón MRZ del texto, no de una fecha impresa.
        assert expiry == ("2031-06-02", "mrz", "cronologica")

    def test_with_mrz_the_anchor_wins(self, pipeline) -> None:
        birth, _, expiry = pipeline._assign_dates_with_origin(
            self.MERGED, _mrz(), self.FRONT, self.BACK)
        assert birth == ("1980-01-01", "mrz", "ancla_mrz")
        assert expiry == ("2031-06-02", "mrz", "ancla_mrz")


class TestBuildEvidenceOrigin:
    def test_nif_and_dates_origin_recorded(self, pipeline) -> None:
        front = {"document_number": "99999999R", "document_number_method": "directo",
                 "dates": ["01/01/1980", "02/06/2021", "02/06/2031"],
                 "dates_from_mrz_pattern": []}
        back = {"dates": []}
        merged = pipeline.merge_fields(front, back)
        ev = pipeline.build_evidence(front, back, merged, None, FRONT_CLEAN_TEXT)
        assert (ev.document_number.origin, ev.document_number.origin_method) == (
            "anverso_ocr", "directo")
        assert (ev.birth_date.origin, ev.birth_date.origin_method) == (
            "anverso_ocr", "cronologica")
        # `sources` conserva su significado: fuentes posibles, no la usada.
        assert ev.birth_date.sources == ["anverso_ocr"]

    def test_nif_filled_from_back(self, pipeline) -> None:
        front = {"dates": []}
        back = {"document_number": "99999999R", "document_number_method": "mrz_linea1",
                "dates": []}
        merged = pipeline.merge_fields(front, back)
        ev = pipeline.build_evidence(front, back, merged, None, "")
        assert (ev.document_number.origin, ev.document_number.origin_method) == (
            "reverso_ocr", "mrz_linea1")
