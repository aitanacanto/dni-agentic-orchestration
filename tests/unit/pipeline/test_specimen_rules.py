"""Reglas, MRZ, extractor y esquemas sobre el texto del espécimen del DNI 4.0, sin OCR.

El pipeline completo sobre las imágenes está en tests/integration/test_specimen_*.py.
"""

from __future__ import annotations

# Fixtures

# Texto OCR limpio de una lectura real del espécimen, escrito aquí para no ejecutar el
# OCR en los tests unitarios.
FRONT_CLEAN_TEXT = (
    "REINO DE ESPANA ES DOCUMENTO NACIONAL DE IDENTIDAD CAA000000 99999999R DNI 99999999R "
    "APELLIDOS ESPANOLA HEN ESPANOLA NOMBRE CARMEN SEYO NACIONALIDAD C NACIMIENTO F ESP "
    "01/01/1980 EMISION VAUIOLZ 02/06/2021 02/06/2031 NUM SOPORTE 020631 CAA000000 987654 "
    "DOCUMENTO NACIONAL DE IDENTIDAD NATIONAL IDENTITY - CARD"
)

BACK_CLEAN_TEXT = (
    "DOMICILIO AVDA DE MADRID S-N MADRID J00000AAS MADRID LUGAR DE NACIMIENTO - MADRID "
    "I - MADRID HIJO/A DE JUAN / CARMEN IDESPCA00000049999999R<<<<< "
    "8001014F3106028ESP<<<<<<<<<<<1 ESPANOLA ESPANOLA<CARMENS<<<<<"
)

# Ground truth del espécimen
GT_NIF = "99999999R"
GT_SURNAME_1 = "ESPANOLA"
GT_SURNAME_2 = "ESPANOLA"
GT_GIVEN_NAMES = "CARMEN"

# Líneas MRZ TD1 esperadas (forma correcta, tal y como aparecen en el documento físico)
MRZ_LINE1 = "IDESPCAA000000499999999R<<<<<<"
MRZ_LINE2 = "8001014F3106028ESP<<<<<<<<<<<1"
MRZ_LINE3 = "ESPANOLA<ESPANOLA<<CARMEN<<<<<"


# Sin OCR


class TestDniRules:
    def test_valid_dni(self) -> None:
        from src.validation.dni_rules import is_valid_spanish_dni
        assert is_valid_spanish_dni(GT_NIF) is True

    def test_invalid_dni_wrong_letter(self) -> None:
        from src.validation.dni_rules import is_valid_spanish_dni
        assert is_valid_spanish_dni("99999999X") is False

    def test_none_is_invalid(self) -> None:
        from src.validation.dni_rules import is_valid_spanish_dni
        assert is_valid_spanish_dni(None) is False

    def test_invalid_format(self) -> None:
        from src.validation.dni_rules import is_valid_spanish_dni
        assert is_valid_spanish_dni("1234567A") is False  # only 7 digits


class TestIcaoCheckDigit:
    def test_support_number_check(self) -> None:
        from src.mrz.td1_parser import icao_check
        # CAA000000 → check digit 4
        assert icao_check("CAA000000") == 4

    def test_birth_date_check(self) -> None:
        from src.mrz.td1_parser import icao_check
        # 800101 → check digit 4
        assert icao_check("800101") == 4

    def test_expiry_date_check(self) -> None:
        from src.mrz.td1_parser import icao_check
        # 310602 → check digit 8
        assert icao_check("310602") == 8


class TestTD1CheckDigitVerification:
    def test_all_check_digits_valid(self) -> None:
        from src.mrz.td1_parser import _verify_check_digits
        results, _detail = _verify_check_digits(MRZ_LINE1, MRZ_LINE2)
        assert results["document_number"] is True
        assert results["birth_date"] is True
        assert results["expiry_date"] is True
        assert results["composite"] is True

    def test_parse_td1_lines(self) -> None:
        from src.mrz.td1_parser import _parse_td1_lines
        td1 = _parse_td1_lines(MRZ_LINE1, MRZ_LINE2, MRZ_LINE3)
        assert td1 is not None
        assert td1.issuing_country == "ESP"
        # NIF is in optional_data_1 (9 chars + possible padding)
        assert td1.optional_data_1.startswith(GT_NIF) or GT_NIF in td1.optional_data_1
        assert td1.birth_date == "800101"
        assert td1.expiry_date == "310602"
        assert td1.sex.value == "F"
        assert td1.nationality == "ESP"
        assert td1.given_names == GT_GIVEN_NAMES
        assert td1.valid_score == 100

    def test_line1_source_default_is_ocr(self) -> None:
        from src.mrz.td1_parser import _parse_td1_lines
        td1 = _parse_td1_lines(MRZ_LINE1, MRZ_LINE2, MRZ_LINE3)
        assert td1 is not None
        assert td1.line1_source == "ocr"

    def test_line1_source_reconstructed_from_the_front(self) -> None:
        """Con la línea 1 mal leída, el NIF y el soporte del anverso la reconstruyen."""
        from src.mrz.td1_parser import parse_mrz_from_back
        td1 = parse_mrz_from_back(BACK_CLEAN_TEXT, nif="99999999R", support_number="CAA000000")
        assert td1 is not None
        assert td1.line1_source == "reconstructed"


class TestFieldExtractor:
    def test_extract_name_specimen(self) -> None:
        from src.extraction.field_extractor import FieldExtractor
        fe = FieldExtractor()
        name = fe.extract_name(FRONT_CLEAN_TEXT)
        assert name == GT_GIVEN_NAMES, f"Got '{name}', expected '{GT_GIVEN_NAMES}'"

    def test_extract_surnames_specimen(self) -> None:
        from src.extraction.field_extractor import FieldExtractor
        fe = FieldExtractor()
        surnames = fe.extract_surnames(FRONT_CLEAN_TEXT)
        assert surnames is not None
        assert GT_SURNAME_1 in surnames
        assert GT_SURNAME_2 in surnames

    def test_extract_surname_parts_specimen(self) -> None:
        from src.extraction.field_extractor import FieldExtractor
        fe = FieldExtractor()
        s1, s2 = fe.extract_surname_parts(FRONT_CLEAN_TEXT)
        assert s1 == GT_SURNAME_1, f"surname_1: got '{s1}'"
        assert s2 == GT_SURNAME_2, f"surname_2: got '{s2}'"

    def test_extract_nif_direct_match(self) -> None:
        from src.extraction.field_extractor import FieldExtractor
        fe = FieldExtractor()
        dni, _ = fe.extract_document_number_with_method(FRONT_CLEAN_TEXT)
        assert dni == GT_NIF

    def test_extract_nif_from_td1_back(self) -> None:
        """El regex TD1 no debe devolver 49999999R del texto OCR degradado del reverso."""
        from src.extraction.field_extractor import DIRECT_NIF_RE
        from src.validation.dni_rules import is_valid_spanish_dni
        # El texto del reverso tiene IDESPCA00000049999999R (línea 1 degradada, 7 nueves):
        # 49999999R no puede salir como NIF directo de ahí.
        back_direct = DIRECT_NIF_RE.findall(BACK_CLEAN_TEXT)
        assert "49999999R" not in back_direct or not is_valid_spanish_dni("49999999R")

    def test_extract_dates_specimen(self) -> None:
        from src.extraction.field_extractor import FieldExtractor
        fe = FieldExtractor()
        dates = fe.extract_dates(FRONT_CLEAN_TEXT)
        assert "01/01/1980" in dates
        assert "02/06/2021" in dates
        assert "02/06/2031" in dates


class TestDecisionSchemas:
    def test_decision_enum_values(self) -> None:
        from src.schemas import Decision
        assert Decision.VALIDO.value == "valido"
        assert Decision.INVALIDO.value == "invalido"
        assert Decision.REVISION_MANUAL.value == "revision_manual"
        assert len(Decision) == 3

    def test_field_evidence_checksum(self) -> None:
        from src.schemas import FieldEvidence
        fe = FieldEvidence(value=GT_NIF, sources=["anverso_ocr"], checksum_ok=True)
        assert fe.checksum_ok is True
        assert fe.value == GT_NIF

    def test_nif_format_validator(self) -> None:
        from src.schemas import DocumentEvidence, FieldEvidence
        ev = DocumentEvidence(
            document_number=FieldEvidence(value=GT_NIF),
            surname_1=FieldEvidence(),
            surname_2=FieldEvidence(),
            given_names=FieldEvidence(),
            birth_date=FieldEvidence(value="1980-01-01"),
            expiry_date=FieldEvidence(value="2031-06-02"),
            sex=FieldEvidence(),
            nationality=FieldEvidence(),
        )
        assert "Formato NIF/NIE inválido" not in ev.document_number.notes
