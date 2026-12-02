"""Construye las tres líneas de la MRZ TD1 del DNI con sus dígitos de control ICAO 9303.

Estructura TD1 (30 caracteres por línea):
    Línea 1: tipo(2) + país(3) + soporte(9) + control(1) + NIF en optional_data(15)
    Línea 2: nacimiento(6) + control(1) + sexo(1) + caducidad(6) + control(1)
             + nacionalidad(3) + relleno(11) + control compuesto(1)
    Línea 3: APELLIDO1<APELLIDO2<<NOMBRE + relleno

El dígito de control es el de src/mrz/td1_parser.py (icao_check), no una copia.
"""
from __future__ import annotations

import re
import unicodedata

from src.mrz.td1_parser import icao_check

LINE_LEN = 30

# Datos y MRZ real del espécimen del DNI 4.0 (Carmen Española Española): la referencia
# que el generador tiene que reproducir carácter a carácter.
CARMEN = dict(
    support_number="CAA000000",
    nif="99999999R",
    birth_date="800101",
    sex="F",
    expiry_date="310602",
    nationality="ESP",
    surname1="ESPANOLA",
    surname2="ESPANOLA",
    given_name="CARMEN",
)
REF_LINE1 = "IDESPCAA000000499999999R<<<<<<"
REF_LINE2 = "8001014F3106028ESP<<<<<<<<<<<1"
REF_LINE3 = "ESPANOLA<ESPANOLA<<CARMEN<<<<<"

CORRUPT_KEYS = {
    "doc_number_check",  # control del soporte (L1, índice 14)
    "birth_check",       # control de nacimiento (L2, índice 6)
    "expiry_check",      # control de caducidad (L2, índice 14)
    "composite",         # control compuesto (L2, índice 29)
    "line2_truncate",    # recorta la línea 2 a N caracteres
}


def sanitize_name(value: str) -> str:
    """Translitera un nombre al juego de la MRZ: A-Z y '<' (espacios y guiones pasan a '<')."""
    value = unicodedata.normalize("NFD", value.upper())
    value = "".join(ch for ch in value if unicodedata.category(ch) != "Mn")
    value = value.replace(" ", "<").replace("-", "<")
    return "".join(ch for ch in value if ("A" <= ch <= "Z") or ch == "<")


def _pick_corrupt_digit(requested, original: str, corruptions: dict, key: str) -> str:
    """Dígito corrupto distinto del calculado; si coinciden, elige otro y lo anota.

    Un caso "corrupto" con el valor correcto no probaría nada.
    """
    req = str(requested)
    if not (len(req) == 1 and req.isdigit()):
        raise ValueError(f"corrupt[{key!r}] debe ser un dígito 0-9, recibido: {requested!r}")
    auto_adjusted = False
    if req == original:
        req = str((int(original) + 1) % 10)
        auto_adjusted = True
    corruptions[key] = {
        "original": original,
        "corrupted": req,
        "auto_adjusted": auto_adjusted,
    }
    return req


def build_mrz_td1(
    support_number: str,
    nif: str,
    birth_date: str,
    sex: str,
    expiry_date: str,
    nationality: str = "ESP",
    surname1: str = "ESPANOLA",
    surname2: str = "ESPANOLA",
    given_name: str = "CARMEN",
    corrupt: dict | None = None,
) -> tuple[list[str], dict]:
    """Las tres líneas TD1 y sus metadatos (controles calculados y corrupciones aplicadas).

    corrupt sobrescribe posiciones después del cálculo:
      {"doc_number_check": "5"}  control del soporte (L1 pos 15)
      {"birth_check": "7"}       control de nacimiento (L2 pos 7)
      {"expiry_check": "1"}      control de caducidad (L2 pos 15)
      {"composite": "0"}         control compuesto (L2 pos 30)
      {"line2_truncate": 28}     recorta la línea 2 a N caracteres

    Cada línea tiene 30 caracteres, salvo un truncado pedido.
    """
    # --- validación de entradas ---
    if not re.fullmatch(r"[A-Z0-9]{9}", support_number):
        raise ValueError(f"support_number debe ser 9 chars alfanuméricos: {support_number!r}")
    if not re.fullmatch(r"[A-Z0-9]{9}", nif):
        raise ValueError(f"nif debe ser 9 chars alfanuméricos: {nif!r}")
    for label, val in (("birth_date", birth_date), ("expiry_date", expiry_date)):
        if not re.fullmatch(r"\d{6}", val):
            raise ValueError(f"{label} debe ser YYMMDD (6 dígitos): {val!r}")
    if sex not in ("F", "M"):
        raise ValueError(f"sex debe ser 'F' o 'M': {sex!r}")
    if not re.fullmatch(r"[A-Z]{3}", nationality):
        raise ValueError(f"nationality debe ser código de 3 letras: {nationality!r}")

    corrupt = dict(corrupt or {})
    unknown = set(corrupt) - CORRUPT_KEYS
    if unknown:
        raise ValueError(f"Claves de corrupción desconocidas: {sorted(unknown)}")

    corruptions: dict = {}
    meta: dict = {"calculated_checks": {}, "corruptions": corruptions}

    # --- línea 1 ---
    doc_check = str(icao_check(support_number))
    meta["calculated_checks"]["doc_number_check"] = doc_check
    line1 = "ID" + "ESP" + support_number + doc_check + nif.ljust(15, "<")
    assert len(line1) == LINE_LEN, f"línea 1 con {len(line1)} chars, se esperaban 30"

    # --- controles de la línea 2 ---
    birth_check = str(icao_check(birth_date))
    expiry_check = str(icao_check(expiry_date))
    meta["calculated_checks"]["birth_check"] = birth_check
    meta["calculated_checks"]["expiry_check"] = expiry_check

    # Los controles de campo se corrompen ANTES de calcular el compuesto: así el compuesto
    # sale de los datos ya corruptos y falla exactamente el dígito atacado.
    if "doc_number_check" in corrupt:
        new = _pick_corrupt_digit(corrupt["doc_number_check"], doc_check, corruptions,
                                  "doc_number_check")
        line1 = line1[:14] + new + line1[15:]
    if "birth_check" in corrupt:
        birth_check = _pick_corrupt_digit(corrupt["birth_check"], birth_check, corruptions,
                                          "birth_check")
    if "expiry_check" in corrupt:
        expiry_check = _pick_corrupt_digit(corrupt["expiry_check"], expiry_check, corruptions,
                                           "expiry_check")

    line2_head = birth_date + birth_check + sex + expiry_date + expiry_check + nationality
    assert len(line2_head) == 18

    # Compuesto ICAO 9303 TD1: línea1[5:30] + línea2[0:7] + línea2[8:15] + línea2[18:29]
    composite_data = line1[5:30] + line2_head[0:7] + line2_head[8:15] + "<" * 11
    composite = str(icao_check(composite_data))
    meta["calculated_checks"]["composite"] = composite
    if "composite" in corrupt:
        composite = _pick_corrupt_digit(corrupt["composite"], composite, corruptions, "composite")

    line2 = line2_head + "<" * 11 + composite
    assert len(line2) == LINE_LEN, f"línea 2 con {len(line2)} chars, se esperaban 30"

    # --- línea 3 ---
    s1 = sanitize_name(surname1)
    s2 = sanitize_name(surname2)
    given = sanitize_name(given_name)
    line3 = f"{s1}<{s2}<<{given}"
    if len(line3) > LINE_LEN:
        raise ValueError(f"línea 3 excede 30 chars ({len(line3)}): {line3!r}")
    line3 = line3.ljust(LINE_LEN, "<")

    lines = [line1, line2, line3]

    # El truncado va al final, después de comprobar las longitudes canónicas.
    if "line2_truncate" in corrupt:
        n = int(corrupt["line2_truncate"])
        if not (0 < n < LINE_LEN):
            raise ValueError(f"line2_truncate debe estar en 1..29: {n}")
        corruptions["line2_truncate"] = {"original_length": LINE_LEN, "truncated_to": n}
        lines[1] = lines[1][:n]

    return lines, meta
