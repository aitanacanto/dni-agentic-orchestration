"""Relectura dirigida de una aparición de las redundancias del anverso (FIELD_REREAD).

Recupera una aparición no leída de un dato que el anverso imprime dos veces, para que su
verificación de redundancia se pueda evaluar:
- expiry_date: la validez junto a su etiqueta; su pareja es la fecha compacta DDMMYY.
- document_number_principal: el NIF principal; su pareja es el NIF lateral. Se desenfoca
  un poco el recorte porque así el detector segmenta los dígitos repetidos (hallazgo 13).
Mismas reglas que field_reread. Solo se localiza por posición, y el valor se acepta por
su forma: una fecha que existe o un NIF con la letra correcta.
"""
from __future__ import annotations

import re
import statistics
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from src.contract import (
    CauseCode,
    FieldOrigin,
    FieldSource,
    ImageSide,
    Provenance,
    StepId,
    StepOutcome,
    StepResult,
    StepStatus,
    run_step,
)
from src.contract.evidence import BBox, FieldRereadEvidence, RereadParams
from src.reread.field_reread import (
    Box,
    Localization,
    OcrFn,
    locate_by_position,
    paddle_ocr_fn,
    prepare_crop,
    reading_order,
)
from src.validation.dni_rules import is_valid_spanish_dni

# Zona de cada aparición en el espécimen (px, 1000x636): la validez, bajo su etiqueta; el
# NIF principal, en la banda de arriba junto a la etiqueta DNI.
REDUNDANCY_REGIONS_REF: dict[str, tuple[float, float, float, float]] = {
    "expiry_date": (578, 380, 768, 418),
    "document_number_principal": (452, 113, 772, 178),
}
REDUNDANCY_PARAMS: dict[str, RereadParams] = {
    "expiry_date": RereadParams(upscale=1.0),
    "document_number_principal": RereadParams(upscale=1.0, blur_sigma=1.0),
}

Line = tuple[str, Box]

_DATE = re.compile(r"(?<!\d)(\d{2})[\s./-]*(\d{2})[\s./-]*(\d{4})(?!\d)")
# Ocho dígitos y letra, sin dígito delante ni letra o dígito detrás. Una etiqueta pegada
# delante ("DNI99999999R") sí vale.
_NIF = re.compile(r"(?<!\d)(\d{8}[A-Z])(?![A-Z0-9])")


@dataclass(frozen=True)
class RedundancyAttempt:
    """Una relectura sin las reglas: dónde se recortó, qué leyó el OCR y qué lecturas valen.

    La usa también B4, que relee apariciones ya leídas solo para medir.
    """

    localization: Localization | None
    lines: tuple[Line, ...] = ()
    readings: tuple[str, ...] = ()


def reread_redundancy(
    field: str,
    image_path: str | Path,
    words: list[dict],
    *,
    previous_value: str | None = None,
    params: RereadParams | None = None,
    ocr_fn: OcrFn | None = None,
    strict: bool | None = None,
) -> StepResult:
    """Relectura de una aparición no leída de una redundancia, como StepResult. Nunca FAILED.

    `words` son las palabras de la primera lectura; `previous_value`, el valor que ya tenía.
    """
    if field not in REDUNDANCY_REGIONS_REF:
        raise ValueError(f"aparición sin región definida: {field}")
    if previous_value:
        raise ValueError(f"{field} ya se leyó ({previous_value!r}): la relectura no lo toca")
    return run_step(StepId.FIELD_REREAD, _assess, field, image_path, words,
                    params or REDUNDANCY_PARAMS[field], ocr_fn or paddle_ocr_fn(),
                    strict=strict)


def _assess(field: str, image_path: str | Path, words: list[dict],
            params: RereadParams, ocr_fn: OcrFn) -> StepOutcome:
    """Relee la aparición y aplica las reglas al resultado."""
    image = cv2.imread(str(image_path))
    if image is None:
        return StepOutcome(status=StepStatus.NOT_EVALUABLE,
                           reason_code=CauseCode.INPUT_NOT_PROVIDED,
                           provenance=Provenance(image=ImageSide.FRONT),
                           detail=f"no hay imagen: {image_path}")
    attempt = read_redundancy(field, image, words, params, ocr_fn)
    loc, lines, readings = attempt.localization, list(attempt.lines), list(attempt.readings)
    if loc is None:
        return StepOutcome(status=StepStatus.NOT_EVALUABLE,
                           reason_code=CauseCode.REGION_NOT_FOUND,
                           provenance=Provenance(image=ImageSide.FRONT, attempt=1),
                           detail="No se localiza la región: ni anclas del layout ni bandera UE.")
    texts = tuple(t for t, _ in sorted(lines, key=reading_order))

    region = BBox(x_min=loc.region[0], y_min=loc.region[1],
                  x_max=loc.region[2], y_max=loc.region[3])
    method = f"relectura_{loc.strategy}"
    obtained = readings[0] if len(readings) == 1 else None
    box = _box_of(obtained, lines) if obtained else None
    evidence = FieldRereadEvidence(
        field=field, strategy=loc.strategy, anchors=loc.anchors, region=region,
        params=params, ocr_lines=texts, readings=tuple(readings), obtained_text=obtained,
        obtained_bbox=_to_image_bbox(box, loc.region, params.upscale) if box else None)
    provenance = Provenance(
        image=ImageSide.FRONT, attempt=1, region=region, method=method,
        fields=(FieldOrigin(field=field, source=FieldSource.FRONT_OCR, engine="paddleocr",
                            fallback=False, method=method),))

    if len(readings) > 1:
        return StepOutcome(status=StepStatus.NOT_EVALUABLE,
                           reason_code=CauseCode.AMBIGUOUS_READING,
                           evidence=evidence, provenance=provenance,
                           detail="Lecturas distintas de la misma aparición: "
                                  + " / ".join(readings) + ". No se elige ninguna.")
    if obtained is None:
        return StepOutcome(status=StepStatus.NOT_EVALUABLE,
                           reason_code=CauseCode.FIELD_NOT_FOUND,
                           evidence=evidence, provenance=provenance,
                           detail="El OCR del recorte no devuelve un valor válido para el campo.")
    return StepOutcome(status=StepStatus.PASSED, evidence=evidence, provenance=provenance,
                       detail=f"Recuperado por {loc.strategy}: {obtained}.")


def read_redundancy(field: str, image_bgr: np.ndarray, words: list[dict],
                    params: RereadParams, ocr_fn: OcrFn) -> RedundancyAttempt:
    """Localiza la aparición, pasa el OCR por el recorte y saca las lecturas válidas."""
    loc = locate_redundancy(field, image_bgr, words)
    if loc is None:
        return RedundancyAttempt(None)
    lines = tuple(ocr_fn(crop_for_ocr(image_bgr, loc.region, params), params))
    return RedundancyAttempt(loc, lines, tuple(PARSERS[field](list(lines))))


def locate_redundancy(field: str, image_bgr: np.ndarray, words: list[dict]
                      ) -> Localization | None:
    """Zona de la aparición, desplazada con las anclas del layout."""
    return locate_by_position(REDUNDANCY_REGIONS_REF[field], image_bgr, words)


def crop_for_ocr(image_bgr: np.ndarray, region: tuple[int, int, int, int],
                 params: RereadParams) -> np.ndarray:
    """El recorte de prepare_crop y, si los parámetros lo piden, desenfocado."""
    crop = prepare_crop(image_bgr, region, params)
    if params.blur_sigma:
        crop = cv2.GaussianBlur(crop, (0, 0), params.blur_sigma)
    return np.ascontiguousarray(crop)


def parse_date_readings(lines: list[Line]) -> list[str]:
    """Fechas DD/MM/AAAA que existen, sin repetir, en orden de lectura.

    Cada fila se lee entera (una fecha partida en tres detecciones) y detección a detección
    (dos detecciones superpuestas pueden dar dos fechas, y no se elige).
    """
    readings: list[str] = []
    for row in _rows(lines):
        texts = [" ".join(t for t, _ in row)] + [t for t, _ in row]
        for text in texts:
            for match in _DATE.finditer(text.upper()):
                value = _valid_date(*match.groups())
                if value and value not in readings:
                    readings.append(value)
    return readings


def parse_nif_readings(lines: list[Line]) -> list[str]:
    """NIF con la letra correcta, sin repetir, en orden de lectura.

    Cada fila se lee unida (el OCR puede partir el número), unida solo con lo que lleva
    dígitos (sin la etiqueta) y detección a detección.
    """
    readings: list[str] = []
    for row in _rows(lines):
        texts = ["".join(t for t, _ in row),
                 "".join(t for t, _ in row if any(c.isdigit() for c in t)),
                 *(t for t, _ in row)]
        for text in texts:
            for match in _NIF.finditer(text.upper().replace(" ", "")):
                value = match.group(1)
                if is_valid_spanish_dni(value) and value not in readings:
                    readings.append(value)
    return readings


PARSERS: dict[str, Callable[[list[Line]], list[str]]] = {
    "expiry_date": parse_date_readings,
    "document_number_principal": parse_nif_readings,
}


def _rows(lines: list[Line]) -> list[list[Line]]:
    """Agrupa las detecciones por filas y ordena cada fila de izquierda a derecha.

    Dos detecciones son de la misma fila si sus centros están a menos de media altura.
    """
    rows: list[list[Line]] = []
    for text, box in sorted(lines, key=reading_order):
        y_center, height = (box[1] + box[3]) / 2, box[3] - box[1]
        for row in rows:
            row_center = statistics.mean((b[1] + b[3]) / 2 for _, b in row)
            row_height = max(b[3] - b[1] for _, b in row)
            if abs(y_center - row_center) < max(height, row_height) / 2:
                row.append((text, box))
                break
        else:
            rows.append([(text, box)])
    return [sorted(row, key=lambda line: line[1][0]) for row in rows]


def _valid_date(dd: str, mm: str, yyyy: str) -> str | None:
    """DD/MM/AAAA si la fecha existe en el calendario."""
    try:
        datetime(int(yyyy), int(mm), int(dd))
    except ValueError:
        return None
    return f"{dd}/{mm}/{yyyy}"


def _box_of(reading: str, lines: list[Line]) -> Box | None:
    """Caja, en el recorte, de las detecciones con dígitos de la fila que contiene la lectura."""
    digits = "".join(c for c in reading if c.isdigit())
    for row in _rows(lines):
        parts = [(t, b) for t, b in row if any(c.isdigit() for c in t)]
        if digits and digits in "".join(c for t, _ in parts for c in t if c.isdigit()):
            return (min(b[0] for _, b in parts), min(b[1] for _, b in parts),
                    max(b[2] for _, b in parts), max(b[3] for _, b in parts))
    return None


def _to_image_bbox(box: Box, region: tuple[int, int, int, int], upscale: float) -> BBox:
    """Caja del recorte, quizá ampliado, en píxeles de la imagen original."""
    return BBox(x_min=region[0] + box[0] / upscale,
                y_min=region[1] + box[1] / upscale,
                x_max=region[0] + box[2] / upscale,
                y_max=region[1] + box[3] / upscale)
