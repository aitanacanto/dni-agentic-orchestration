"""Relectura dirigida de un campo del anverso: nombre, apellidos o sexo (FIELD_REREAD).

Si un campo no se ha leído, localiza la zona donde debería estar, la recorta y vuelve a
pasar el OCR solo sobre el recorte. Reglas:
1. Solo recupera un campo no leído; nunca contradice uno leído.
2. Dos lecturas distintas del mismo campo no se eligen: AMBIGUOUS_READING.
3. Un intento por campo.
4. No usa la confianza del OCR, solo la forma del texto.
La zona se localiza por su etiqueta o, si no, por la posición de otras etiquetas del 4.0
medida en el espécimen (1000x636 px). Si no se encuentra: REGION_NOT_FOUND.
"""
from __future__ import annotations

import re
import statistics
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from rapidfuzz import fuzz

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
from src.extraction.field_extractor import FieldExtractor
from src.extraction.version_detector import EU_FLAG_MIN_RATIO, eu_flag_blue_ratio, locate_card

REF_W, REF_H = 1000, 636  # tamaño del espécimen en el que se midieron las posiciones

# Zona de cada campo en el espécimen (px): de x=385, a la derecha de la foto, a x=700,
# antes del sello ESPECIMEN, con unos píxeles de margen sobre lo que lee el OCR.
FIELD_REGIONS_REF: dict[str, tuple[float, float, float, float]] = {
    "surnames":   (385, 185, 700, 257),
    "given_name": (385, 259, 700, 311),
    "sex":        (385, 326, 470, 362),
}

_SURNAME_LABEL_ALIASES = frozenset({"APTLUIDOS", "APELLDOS", "APELLIDDS", "APEILIDOS"})

# Por etiqueta: (etiqueta, alias, dx0, dy0, dx1, dy1), la zona respecto a la esquina
# izquierda inferior de la etiqueta. NOMBRE no sale ni en el OCR del espécimen, así que
# el nombre de pila también se sitúa con APELLIDOS.
LABEL_RULES: dict[str, tuple[str, frozenset[str], float, float, float, float]] = {
    "surnames":   ("APELLIDOS", _SURNAME_LABEL_ALIASES, -16, -5, 299, 67),
    "given_name": ("APELLIDOS", _SURNAME_LABEL_ALIASES, -16, 69, 299, 121),
    "sex":        ("SEXO", frozenset({"SEYO", "SEXE"}), -13, -5, 72, 31),
}
LABEL_REF = {"APELLIDOS": (401, 190), "SEXO": (398, 331)}  # (x_min, y_max) en el espécimen

# Por posición: anclas del 4.0 en el espécimen, (x_min, y del centro). La x de SOPORTE no
# es fiable porque a veces se lee en dos cajas.
POSITION_ANCHORS_REF: dict[str, tuple[float | None, float]] = {
    "SEXO": (398, 321.5),
    "NACIONALIDAD": (521, 320.5),
    "ESP": (522, 343.5),
    "EMISION": (402, 374.5),
    "VALIDEZ": (586, 377.0),
    "SOPORTE": (None, 428.0),
    "NIF_LATERAL": (41, 145.5),
}
_ANCHOR_ALIASES = {"SEXO": frozenset({"SEYO", "SEXE"}), "SOPORTE": frozenset({"SOPOATE"})}

# Desplazamiento máximo creíble respecto al espécimen, en fracción de la imagen. Más es
# una coincidencia difusa equivocada (NACIONAL, del título, frente a NACIONALIDAD da 80).
MAX_SHIFT = 0.08

_LETTERS = re.compile(r"[A-ZÁÉÍÓÚÜÑ]+")
_GIVEN_STOP = frozenset(FieldExtractor.BLACKLIST_TOKENS) | {"ESPECIMEN"}
# En los apellidos no vale la lista negra entera: lleva ESPANOLA, que es un apellido.
_SURNAME_STOP = (
    (frozenset(FieldExtractor.BLACKLIST_TOKENS) - {"ESPANOLA", "ESPANOL", "ESPAÑOLA", "ESPAÑOL"})
    | frozenset(FieldExtractor.SURNAME_NOISE_TOKENS) | {"ESPECIMEN"}
)
_SAME_LINE_IOU = 0.5  # dos detecciones así de solapadas son la misma línea leída dos veces

# Altura mínima de un valor en el recorte (px del espécimen): las etiquetas miden 14-19 y
# los valores 27-35. Sin esto, el nombre del espécimen se relee como "SRE CARMEN".
MIN_VALUE_HEIGHT_REF = 18

# Elegidos con el barrido de scripts/component_evaluation/evaluate_reread.py: nombre y
# apellidos, el recorte tal cual, porque ampliar solo añade lecturas erróneas; el sexo,
# ampliado x3.
FIELD_PARAMS: dict[str, RereadParams] = {
    "given_name": RereadParams(upscale=1.0),
    "surnames": RereadParams(upscale=1.0),
    "sex": RereadParams(upscale=3.0),
}

Box = tuple[float, float, float, float]
OcrFn = Callable[[np.ndarray, RereadParams], list[tuple[str, Box]]]

_ENGINE = None  # motor PaddleOCR compartido, se carga una sola vez


@dataclass(frozen=True)
class Localization:
    strategy: str                             # etiqueta | posicion
    anchors: tuple[str, ...]
    region: tuple[int, int, int, int]         # x0, y0, x1, y1 en px de la imagen


@dataclass(frozen=True)
class RereadAttempt:
    """Una relectura sin las reglas: dónde se recortó, qué leyó el OCR y qué lecturas salen."""

    localization: Localization | None
    texts: tuple[str, ...] = ()
    readings: tuple[str, ...] = ()


def reread_field(
    field: str,
    image_path: str | Path,
    words: list[dict],
    *,
    previous_value: str | None = None,
    params: RereadParams | None = None,
    ocr_fn: OcrFn | None = None,
    strict: bool | None = None,
) -> StepResult:
    """Relectura de un campo no leído del anverso, como StepResult. Nunca FAILED.

    `words` son las palabras de la primera lectura, con las que se buscan etiquetas y anclas.
    """
    if field not in FIELD_REGIONS_REF:
        raise ValueError(f"campo sin región definida: {field}")
    if previous_value:  # regla 1
        raise ValueError(f"{field} ya se leyó ({previous_value!r}): la relectura no lo toca")
    return run_step(StepId.FIELD_REREAD, _assess, field, image_path, words,
                    params or FIELD_PARAMS[field], ocr_fn or paddle_ocr_fn(), strict=strict)


def _assess(field: str, image_path: str | Path, words: list[dict],
            params: RereadParams, ocr_fn: OcrFn) -> StepOutcome:
    """Relee el campo y aplica las reglas al resultado."""
    image = cv2.imread(str(image_path))
    if image is None:
        return StepOutcome(status=StepStatus.NOT_EVALUABLE,
                           reason_code=CauseCode.INPUT_NOT_PROVIDED,
                           provenance=Provenance(image=ImageSide.FRONT),
                           detail=f"no hay imagen: {image_path}")
    attempt = read_field(field, image, words, params, ocr_fn)
    loc = attempt.localization
    if loc is None:
        return StepOutcome(status=StepStatus.NOT_EVALUABLE,
                           reason_code=CauseCode.REGION_NOT_FOUND,
                           provenance=Provenance(image=ImageSide.FRONT, attempt=1),
                           detail="No se localiza la región: ni la etiqueta ni anclas del layout.")

    region = BBox(x_min=loc.region[0], y_min=loc.region[1],
                  x_max=loc.region[2], y_max=loc.region[3])
    method = f"relectura_{loc.strategy}"
    obtained = attempt.readings[0] if len(attempt.readings) == 1 else None
    evidence = FieldRereadEvidence(
        field=field, strategy=loc.strategy, anchors=loc.anchors, region=region,
        params=params, ocr_lines=attempt.texts, readings=attempt.readings,
        obtained_text=obtained)
    provenance = Provenance(
        image=ImageSide.FRONT, attempt=1, region=region, method=method,
        fields=(FieldOrigin(field=field, source=FieldSource.FRONT_OCR, engine="paddleocr",
                            fallback=False, method=method),))

    if len(attempt.readings) > 1:
        return StepOutcome(status=StepStatus.NOT_EVALUABLE,
                           reason_code=CauseCode.AMBIGUOUS_READING,
                           evidence=evidence, provenance=provenance,
                           detail="Lecturas distintas del mismo campo: " +
                                  " / ".join(attempt.readings) + ". No se elige ninguna.")
    if obtained is None:
        return StepOutcome(status=StepStatus.NOT_EVALUABLE,
                           reason_code=CauseCode.FIELD_NOT_FOUND,
                           evidence=evidence, provenance=provenance,
                           detail="El OCR del recorte no devuelve un valor para el campo.")
    return StepOutcome(status=StepStatus.PASSED, evidence=evidence, provenance=provenance,
                       detail=f"Recuperado por {loc.strategy}: {obtained}.")


def read_field(field: str, image_bgr: np.ndarray, words: list[dict],
               params: RereadParams, ocr_fn: OcrFn) -> RereadAttempt:
    """Localiza el campo, pasa el OCR por el recorte y saca las lecturas."""
    loc = locate_region(field, image_bgr, words)
    if loc is None:
        return RereadAttempt(None)
    lines = ocr_fn(prepare_crop(image_bgr, loc.region, params), params)
    # Solo las detecciones con altura de valor, en px de la imagen.
    min_height = MIN_VALUE_HEIGHT_REF * image_bgr.shape[0] / REF_H * params.upscale
    values = [(t, b) for t, b in lines if b[3] - b[1] >= min_height]
    _, readings = parse_readings(field, values)
    texts = [t for t, _ in sorted(lines, key=reading_order)]
    return RereadAttempt(loc, tuple(texts), tuple(readings))


def locate_region(field: str, image_bgr: np.ndarray, words: list[dict]) -> Localization | None:
    """Zona de la imagen donde debería estar el campo: por su etiqueta y, si no, por posición."""
    h, w = image_bgr.shape[:2]
    sx, sy = w / REF_W, h / REF_H

    canonical, aliases, dx0, dy0, dx1, dy1 = LABEL_RULES[field]
    ref_x, ref_ymax = LABEL_REF[canonical]

    def credible(b: dict) -> bool:
        return _plausible(b["x_min"] - ref_x * sx, b["y_max"] - ref_ymax * sy, w, h)

    label = _find_label(words, canonical, aliases, credible)
    if label is not None:
        region = _clip((label["x_min"] + dx0 * sx, label["y_max"] + dy0 * sy,
                        label["x_min"] + dx1 * sx, label["y_max"] + dy1 * sy), w, h)
        if region:
            return Localization("etiqueta", (canonical,), region)
    return locate_by_position(FIELD_REGIONS_REF[field], image_bgr, words)


def locate_by_position(
    region_ref: tuple[float, float, float, float],
    image_bgr: np.ndarray,
    words: list[dict],
) -> Localization | None:
    """Zona del espécimen desplazada con las anclas leídas o, sin ninguna, con la bandera UE."""
    h, w = image_bgr.shape[:2]
    sx, sy = w / REF_W, h / REF_H
    anchors = _position_anchors(words, w, h)
    names = [a[0] for a in anchors]
    dxs = [a[1] for a in anchors if a[1] is not None]
    dys = [a[2] for a in anchors]
    if not anchors:
        if not eu_flag_present(image_bgr):
            return None
        names, dxs, dys = ["BANDERA_UE"], [0.0], [0.0]

    dx = statistics.median(dxs) if dxs else 0.0
    dy = statistics.median(dys)
    x0, y0, x1, y1 = region_ref
    region = _clip((x0 * sx + dx, y0 * sy + dy, x1 * sx + dx, y1 * sy + dy), w, h)
    return Localization("posicion", tuple(names), region) if region else None


def _position_anchors(words: list[dict], w: int, h: int) -> list[tuple[str, float | None, float]]:
    """(ancla, dx, dy) de cada ancla leída: su desplazamiento respecto al espécimen."""
    found = []
    for name, ref in POSITION_ANCHORS_REF.items():
        bbox = _find_anchor(name, ref, words, w, h)
        if bbox is not None:
            found.append((name, *_anchor_shift(bbox, ref, w, h)))
    return found


def _find_anchor(name: str, ref: tuple[float | None, float], words: list[dict],
                 w: int, h: int) -> dict | None:
    """Caja del ancla entre las palabras, solo si está en un sitio creíble."""
    def credible(b: dict) -> bool:
        return _plausible(*_anchor_shift(b, ref, w, h), w, h)

    if name == "NIF_LATERAL":
        candidates = [x["bbox"] for x in words if x.get("bbox")
                      and re.fullmatch(r"\d{8}[A-Z]", (x.get("value") or "").upper())
                      and x["bbox"]["x_max"] < 0.25 * w and credible(x["bbox"])]
        return candidates[0] if len(candidates) == 1 else None
    if name == "ESP":
        candidates = [x["bbox"] for x in words if x.get("bbox")
                      and (x.get("value") or "").upper() == "ESP" and credible(x["bbox"])]
        return candidates[0] if len(candidates) == 1 else None
    return _find_label(words, name, _ANCHOR_ALIASES.get(name, frozenset()), credible)


def _anchor_shift(bbox: dict, ref: tuple[float | None, float], w: int, h: int
                  ) -> tuple[float | None, float]:
    """Desplazamiento de un ancla respecto a su sitio en el espécimen."""
    ref_x, ref_y = ref
    sx, sy = w / REF_W, h / REF_H
    dx = None if ref_x is None else bbox["x_min"] - ref_x * sx
    return dx, _center_y(bbox) - ref_y * sy


def _find_label(words: list[dict], canonical: str, aliases: frozenset[str],
                accept: Callable[[dict], bool] = lambda b: True) -> dict | None:
    """Caja de la palabra que mejor encaja con la etiqueta, entre las que `accept` da por buenas."""
    best, best_score = None, -1.0
    for word in words:
        text = (word.get("value") or "").upper().strip()
        if not word.get("bbox") or not FieldExtractor.matches_label(text, canonical, aliases):
            continue
        if not accept(word["bbox"]):
            continue
        exact = text == canonical or text in aliases
        score = 100.0 if exact else fuzz.ratio(text, canonical)
        if score > best_score:
            best, best_score = word["bbox"], score
    return best


def _plausible(dx: float | None, dy: float, w: int, h: int) -> bool:
    """Si un desplazamiento respecto al espécimen es creíble."""
    return abs(dy) <= MAX_SHIFT * h and (dx is None or abs(dx) <= MAX_SHIFT * w)


def _center_y(b: dict) -> float:
    """Centro vertical de una caja."""
    return (b["y_min"] + b["y_max"]) / 2


def _clip(region: Box, w: int, h: int) -> tuple[int, int, int, int] | None:
    """Zona redondeada y recortada a la imagen; None si queda demasiado pequeña."""
    x0, y0, x1, y1 = (int(round(v)) for v in region)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    return (x0, y0, x1, y1) if x1 - x0 > 4 and y1 - y0 > 4 else None


def eu_flag_present(image_bgr: np.ndarray) -> bool:
    """Si la bandera UE del 4.0 está en su sitio (con el detector de versión)."""
    normalized, _ = locate_card(image_bgr)
    return eu_flag_blue_ratio(normalized) >= EU_FLAG_MIN_RATIO


def prepare_crop(image_bgr: np.ndarray, region: tuple[int, int, int, int],
                 params: RereadParams) -> np.ndarray:
    """Recorte de la zona, con el canal de más contraste o ampliado si los parámetros lo piden."""
    x0, y0, x1, y1 = region
    crop = image_bgr[y0:y1, x0:x1]
    if params.best_channel:
        spreads = [np.percentile(crop[:, :, c], 95) - np.percentile(crop[:, :, c], 5)
                   for c in range(3)]
        channel = crop[:, :, int(np.argmax(spreads))]
        crop = cv2.merge([channel, channel, channel])
    if params.upscale != 1.0:
        crop = cv2.resize(crop, None, fx=params.upscale, fy=params.upscale,
                          interpolation=cv2.INTER_CUBIC)
    return np.ascontiguousarray(crop)


def reading_order(line: tuple[str, Box]) -> tuple[float, float]:
    """Clave para ordenar detecciones de arriba abajo y de izquierda a derecha."""
    box = line[1]
    return (box[1] + box[3]) / 2, box[0]


def parse_readings(field: str, lines: list[tuple[str, Box]]) -> tuple[list[str], list[str]]:
    """(textos del OCR en orden, lecturas candidatas del campo).

    Dos detecciones casi en el mismo sitio con textos distintos son dos lecturas de la
    misma línea: salen las dos.
    """
    lines = sorted(lines, key=reading_order)
    texts = [t for t, _ in lines]

    variants: list[list[str]] = [[]]
    for group in _same_line_groups(lines):
        options = sorted({" ".join(_reading_tokens(field, t)) for t, _ in group} - {""})
        if not options:
            continue
        variants = [v + [o] for v in variants for o in options]

    readings = []
    for variant in variants:
        tokens = " ".join(variant).split()
        if field == "surnames":
            tokens = tokens[:2]  # como el extractor: primer y segundo apellido
        value = " ".join(tokens)
        if value and value not in readings:
            readings.append(value)
    return texts, readings


def _same_line_groups(lines: list[tuple[str, Box]]) -> list[list[tuple[str, Box]]]:
    """Junta las detecciones que son la misma línea leída dos veces."""
    groups: list[list[tuple[str, Box]]] = []
    for text, box in lines:
        for group in groups:
            if _iou(group[0][1], box) >= _SAME_LINE_IOU:
                group.append((text, box))
                break
        else:
            groups.append([(text, box)])
    return groups


def _reading_tokens(field: str, text: str) -> list[str]:
    """Palabras de una detección que pueden ser el valor del campo."""
    stop = _SURNAME_STOP if field == "surnames" else _GIVEN_STOP
    tokens = []
    for token in text.upper().split():
        if not _LETTERS.fullmatch(token):
            continue
        if field == "sex":
            if token in ("F", "M"):
                tokens.append(token)
        elif len(token) >= 2 and token not in stop:
            tokens.append(token)
    return tokens


def _iou(a: Box, b: Box) -> float:
    """Intersección entre unión de dos cajas (x0, y0, x1, y1)."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def paddle_ocr_fn(engine=None) -> OcrFn:
    """OCR del recorte con el PaddleOCR del sistema, sin filtrar por confianza.

    Los umbrales se pasan en cada llamada, así que la configuración del motor no cambia.
    """
    global _ENGINE
    if engine is None:
        if _ENGINE is None:
            from src.ocr.paddleocr_engine import PaddleOCREngine
            _ENGINE = PaddleOCREngine()
        engine = _ENGINE
    ocr = engine._ocr  # el motor no ofrece parámetros por llamada

    def fn(crop: np.ndarray, params: RereadParams) -> list[tuple[str, Box]]:
        kwargs = {"text_rec_score_thresh": 0.0}
        if params.det_thresh is not None:
            kwargs["text_det_thresh"] = params.det_thresh
        if params.box_thresh is not None:
            kwargs["text_det_box_thresh"] = params.box_thresh
        lines = []
        for page in ocr.predict(crop, **kwargs) or []:
            for text, poly in zip(page.get("rec_texts") or [], page.get("rec_polys") or []):
                xs = [float(p[0]) for p in poly]
                ys = [float(p[1]) for p in poly]
                lines.append((text, (min(xs), min(ys), max(xs), max(ys))))
        return lines
    return fn
