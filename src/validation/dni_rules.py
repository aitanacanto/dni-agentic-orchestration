"""Reglas del NIF español: formato y letra de control."""
from __future__ import annotations

import re

DNI_LETTERS = "TRWAGMYFPDXBNJZSQVHLCKE"
DNI_PATTERN = re.compile(r"\d{8}[A-Z]")


def is_dni_format(value: str | None) -> bool:
    """Ocho dígitos y una letra mayúscula."""
    if not value:
        return False
    return bool(DNI_PATTERN.fullmatch(value))


def is_valid_spanish_dni(value: str | None) -> bool:
    """Formato correcto y letra igual a la que toca por el resto de dividir entre 23."""
    if not is_dni_format(value):
        return False
    return value[8] == DNI_LETTERS[int(value[:8]) % 23]
