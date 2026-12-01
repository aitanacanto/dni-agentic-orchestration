"""Lectura de la MRZ del DNI (formato TD1) a partir del texto OCR del reverso."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from src.schemas import MRZTD1, Sex

Line1Source = Literal["ocr", "reconstructed"]

ICAO_WEIGHTS = (7, 3, 1)

# Línea 2: nacimiento, sexo, caducidad, nacionalidad, relleno y dígito compuesto.
# PaddleOCR a veces se come los '<' del relleno, por eso ese hueco admite de 0 a 11.
LINE2_PATTERN = re.compile(r"(\d{6}\d[MFX]\d{6}\d[A-Z]{3})([A-Z0-9<]{0,11})(\d)")
LINE1_PATTERN = re.compile(r"I[D<]?ESP[A-Z0-9<]{20,}")
MIN_LINE3_CHARS = 10

# Un nacimiento con año de dos cifras mayor que este es del siglo XX.
BIRTH_CENTURY_PIVOT = 26


@dataclass
class TD1Lines:
    line1: str
    line2: str
    line3: str
    line1_source: Line1Source = "ocr"


def icao_check(data: str) -> int:
    """Dígito de control de ICAO 9303: pesos 7-3-1, las letras valen de 10 a 35 y '<' vale 0."""
    total = 0
    for position, char in enumerate(data.upper()):
        total += _char_value(char) * ICAO_WEIGHTS[position % 3]
    return total % 10


def _char_value(char: str) -> int:
    """Valor de un carácter para el dígito de control."""
    if char == "<":
        return 0
    if char.isdigit():
        return int(char)
    if "A" <= char <= "Z":
        return ord(char) - ord("A") + 10
    return 0


def mrz_full_year(yy: int, is_expiry: bool) -> int:
    """Año con cuatro cifras de una fecha de la MRZ. La caducidad siempre es 20xx."""
    if is_expiry or yy <= BIRTH_CENTURY_PIVOT:
        return 2000 + yy
    return 1900 + yy


def parse_mrz_from_back(
    ocr_text: str,
    nif: str | None = None,
    support_number: str | None = None,
) -> MRZTD1 | None:
    """MRZ leída del texto OCR del reverso, o None si no se encuentra.

    Con el NIF y el soporte del anverso se rehace la línea 1 cuando el OCR la lee mal.
    """
    if not ocr_text:
        return None
    lines = _extract_td1_lines(ocr_text, nif, support_number)
    if lines is None:
        return None
    return _parse_td1_lines(lines.line1, lines.line2, lines.line3, lines.line1_source)


def _extract_td1_lines(
    ocr_text: str,
    nif: str | None,
    support_number: str | None,
) -> TD1Lines | None:
    """Las tres líneas de la MRZ dentro del texto OCR."""
    text = ocr_text.upper()

    # La línea 2 es la más fácil de reconocer y sirve de ancla para las otras dos.
    line2_match = LINE2_PATTERN.search(text)
    if line2_match is None:
        return None
    main, filler, composite = line2_match.groups()
    line2 = (main + filler).ljust(29, "<") + composite

    line1 = _find_line1(text[: line2_match.start()])
    line1_source: Line1Source = "ocr"
    if line1 is None and support_number and nif:
        line1 = _reconstruct_line1(support_number, nif)
        line1_source = "reconstructed"
    if line1 is None:
        return None

    line3 = _read_line3(text[line2_match.end():])
    if line3 is None:
        return None

    return TD1Lines(line1=line1, line2=line2, line3=line3, line1_source=line1_source)


def _find_line1(text_before_line2: str) -> str | None:
    """Línea 1 leída por el OCR, solo si cuadra el dígito de control del soporte."""
    match = LINE1_PATTERN.search(text_before_line2)
    if match is None:
        return None
    candidate = match.group(0)[:30].ljust(30, "<")
    check_char = candidate[14]
    if check_char.isdigit() and icao_check(candidate[5:14]) == int(check_char):
        return candidate
    return None


def _reconstruct_line1(support_number: str, nif: str) -> str:
    """Línea 1 hecha con datos del anverso: IDESP, soporte, su dígito de control y el NIF."""
    check = icao_check(support_number)
    nif_with_filler = (nif + "<<<<<<")[:15]
    return f"IDESP{support_number}{check}{nif_with_filler}"[:30].ljust(30, "<")


def _read_line3(text_after_line2: str) -> str | None:
    """Línea 3 a partir del texto que sigue a la línea 2."""
    chars: list[str] = []
    for char in text_after_line2.lstrip():
        if char.isalpha() and char.isupper():
            chars.append(char)
        elif char in ("<", " "):  # el OCR mete espacios dentro de la línea
            chars.append("<")
        else:
            break

    if len(chars) < MIN_LINE3_CHARS:
        return None
    return "".join(chars)[:30].ljust(30, "<")


def _parse_td1_lines(
    line1: str,
    line2: str,
    line3: str,
    line1_source: Line1Source = "ocr",
) -> MRZTD1 | None:
    """MRZTD1 a partir de las tres líneas, aunque vengan algo degradadas."""
    if len(line1) < 15 or len(line2) < 15:
        return None

    valid, detail = _verify_check_digits(line1, line2)
    surname, given_names = _split_names(line3)
    nationality = line2[15:18].replace("<", "").strip() if len(line2) >= 18 else ""
    composite_check = line2[29] if len(line2) >= 30 else ""

    return MRZTD1(
        raw_lines=[line1, line2, line3],
        document_type=line1[0:2].replace("<", "").strip() or "ID",
        issuing_country=line1[2:5].replace("<", "").strip(),
        document_number=line1[5:14].replace("<", "").strip(),
        document_number_check=line1[14],
        optional_data_1=line1[15:30].rstrip("<"),
        birth_date=line2[0:6],
        birth_date_check=line2[6],
        sex=_parse_sex(line2[7]),
        expiry_date=line2[8:14],
        expiry_date_check=line2[14],
        nationality=nationality,
        composite_check=composite_check,
        surname=surname,
        given_names=given_names,
        valid_check_digits=valid,
        check_digits_detail=detail,
        valid_score=_score_from_checks(valid),
        line1_source=line1_source,
    )


def _verify_check_digits(line1: str, line2: str) -> tuple[dict[str, bool], dict[str, dict]]:
    """Comprueba los cuatro dígitos de control. Devuelve si cuadra cada uno y su detalle."""
    valid = dict.fromkeys(("document_number", "birth_date", "expiry_date", "composite"), False)
    detail: dict[str, dict] = {}

    if len(line1) >= 15:
        valid["document_number"], detail["document_number"] = _check(line1[5:14], line1[14])
    if len(line2) >= 7:
        valid["birth_date"], detail["birth_date"] = _check(line2[0:6], line2[6])
    if len(line2) >= 15:
        valid["expiry_date"], detail["expiry_date"] = _check(line2[8:14], line2[14])
    if len(line1) == 30 and len(line2) == 30:
        composite_data = line1[5:30] + line2[0:7] + line2[8:15] + line2[18:29]
        valid["composite"], detail["composite"] = _check(
            composite_data, line2[29], shown_value="líneas 1+2"
        )
    return valid, detail


def _check(data: str, check_char: str, shown_value: str | None = None) -> tuple[bool, dict]:
    """Comprueba un dígito de control y devuelve su detalle."""
    calculated = icao_check(data)
    detail = {
        "field_value": shown_value or data,
        "calculated": str(calculated),
        "from_mrz": check_char,
        "valid": str(calculated) == check_char,
    }
    return calculated == int(check_char), detail


def _score_from_checks(valid: dict[str, bool]) -> int:
    """Porcentaje de dígitos de control correctos."""
    return int(sum(valid.values()) / len(valid) * 100)


def _split_names(line3: str) -> tuple[str, str]:
    """Apellidos y nombre de la línea 3 (APELLIDO1<APELLIDO2<<NOMBRE)."""
    line3 = line3.rstrip("<")
    if "<<" in line3:
        surnames, _, given_names = line3.partition("<<")
        return surnames.replace("<", " ").strip(), given_names.replace("<", " ").strip()

    parts = [part for part in line3.split("<") if part]
    if len(parts) >= 3:  # el OCR perdió el '<<': ESPANOLA<ESPANOLA<CARMEN
        return " ".join(parts[:2]).strip(), " ".join(parts[2:]).strip()
    return line3.replace("<", " ").strip(), ""


def _parse_sex(char: str) -> Sex:
    """Sexo de la MRZ; X si la letra no es válida."""
    return Sex(char) if char in ("M", "F", "X") else Sex.X
