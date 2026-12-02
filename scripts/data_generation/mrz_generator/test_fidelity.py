"""Comprueba que el generador reproduce la MRZ del espécimen y que cada corrupción falla
exactamente el dígito atacado.

Uso:
    pytest scripts/data_generation/mrz_generator/test_fidelity.py -v
"""
from __future__ import annotations

from scripts.data_generation.mrz_generator.mrz_builder import build_mrz_td1
from src.mrz.td1_parser import _verify_check_digits

# MRZ real del espécimen (Carmen Española Española), 30 caracteres por línea.
REF_LINE1 = "IDESPCAA000000499999999R<<<<<<"
REF_LINE2 = "8001014F3106028ESP<<<<<<<<<<<1"
REF_LINE3 = "ESPANOLA<ESPANOLA<<CARMEN<<<<<"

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


def test_specimen_exact_reproduction():
    """Reproduce la MRZ del espécimen carácter a carácter."""
    lines, _ = build_mrz_td1(**CARMEN)
    assert lines == [REF_LINE1, REF_LINE2, REF_LINE3]


def test_all_check_digits_valid():
    """Los cuatro dígitos de control pasan con el parser del pipeline."""
    lines, _ = build_mrz_td1(**CARMEN)
    checks, _ = _verify_check_digits(lines[0], lines[1])
    assert checks == {
        "document_number": True,
        "birth_date": True,
        "expiry_date": True,
        "composite": True,
    }, f"checks fallidos: {checks}"


def test_corrupt_check_actually_fails():
    """Cada corrupción hace fallar ese dígito y solo ese."""
    for key, field in [
        ("doc_number_check", "document_number"),
        ("birth_check", "birth_date"),
        ("expiry_check", "expiry_date"),
        ("composite", "composite"),
    ]:
        lines, meta = build_mrz_td1(**CARMEN, corrupt={key: "9"})
        checks, _ = _verify_check_digits(lines[0], lines[1])
        assert checks[field] is False, f"{key}: el check {field} debería fallar"
        others = {k: v for k, v in checks.items() if k != field}
        assert all(others.values()), f"{key}: solo {field} debería fallar, checks={checks}"
        c = meta["corruptions"][key]
        assert c["corrupted"] != c["original"]


def test_corrupt_value_never_equals_calculated():
    """Si el valor corrupto pedido es el correcto, se cambia por otro y se anota."""
    # El control de nacimiento correcto de Carmen es "4".
    lines, meta = build_mrz_td1(**CARMEN, corrupt={"birth_check": "4"})
    c = meta["corruptions"]["birth_check"]
    assert c["original"] == "4"
    assert c["corrupted"] != "4"
    assert c["auto_adjusted"] is True
    assert lines[1][6] == c["corrupted"]


def test_line2_truncate():
    """El truncado recorta solo la línea 2."""
    lines, _ = build_mrz_td1(**CARMEN, corrupt={"line2_truncate": 28})
    assert lines[1] == REF_LINE2[:28]
    assert len(lines[0]) == 30 and len(lines[2]) == 30
