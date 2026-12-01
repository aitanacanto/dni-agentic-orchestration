"""Normalización del texto: limpieza del OCR y formas comunes para comparar."""
import re
import unicodedata

# Errores frecuentes del OCR en las etiquetas del DNI.
OCR_FIXES = {
    "DEIDENTIDAD": "DE IDENTIDAD",
    "DOCUMENTONACIONAL": "DOCUMENTO NACIONAL",
    "SOPORTI": "SOPORTE",
    "ESPANOLASESPANOLAS": "ESPANOLA ESPANOLA",
}


def strip_accents(text: str) -> str:
    return "".join(
        ch for ch in unicodedata.normalize("NFD", text)
        if unicodedata.category(ch) != "Mn"
    )


def clean_ocr_text(text: str) -> str:
    """Prepara el texto del OCR para extraer los campos."""
    text = strip_accents(text.upper())
    for wrong, right in OCR_FIXES.items():
        text = text.replace(wrong, right)
    text = re.sub(r"\b(\d{2})\s(\d{2})\s(\d{4})\b", r"\1/\2/\3", text)  # 01 01 1980 -> 01/01/1980
    return re.sub(r"\s+", " ", text).strip()


def normalize_text(text: str | None) -> str | None:
    """Mayúsculas, sin tildes y solo letras, dígitos y espacios."""
    if text is None:
        return None
    text = strip_accents(text.upper().strip())
    text = re.sub(r"[^A-Z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def normalize_reading(text: str | None) -> str | None:
    """Mayúsculas, sin tildes y con espacios simples, pero con la puntuación.

    Sirve para comparar dos lecturas de un mismo campo: ESPAÑOLA y ESPANOLA son la misma.
    """
    if text is None:
        return None
    decomposed = unicodedata.normalize("NFKD", text.upper())
    return " ".join("".join(c for c in decomposed if not unicodedata.combining(c)).split())
