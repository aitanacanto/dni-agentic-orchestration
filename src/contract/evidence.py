"""Evidencia de cada paso del contrato, un modelo por paso.

El campo literal `step_id` hace de discriminador: al leer un JSON, Pydantic elige el
modelo por él. Todos son congelados y usan tuplas para que nada se pueda modificar.
Un paso nuevo necesita su modelo con `step_id: Literal["<ID>"]` y entrar en StepEvidence.
"""
from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field


class FrozenModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class BBox(FrozenModel):
    x_min: float
    y_min: float
    x_max: float
    y_max: float


class Occurrence(FrozenModel):
    """Una aparición de un valor leída por el OCR, con su posición."""

    value: str
    confidence: float
    bbox: BBox | None = None


class ComparisonSources(FrozenModel):
    """Origen real y exigido de cada lado de una comparación (None: el lado no tiene dato).

    `valid` es False si los dos lados tienen dato y alguno no tiene el origen exigido.
    """

    origin_a: str | None
    origin_b: str | None
    required_a: tuple[str, ...]
    required_b: tuple[str, ...]
    valid: bool


class NameComponent(FrozenModel):
    """Comparación de un componente del nombre con la MRZ."""

    component: str               # nombre | apellidos
    front_value: str | None
    mrz_value: str | None
    status: str                  # match | fuzzy_match | weak_match | mismatch | not_comparable
    score: float
    truncated: bool = False      # coincide como prefijo de un nombre cortado en la MRZ


class MrzCheckDigits(FrozenModel):
    """Los cuatro dígitos de control de la MRZ."""

    document_number: bool | None = None
    birth_date: bool | None = None
    expiry_date: bool | None = None
    composite: bool | None = None


class NifMod23Evidence(FrozenModel):
    step_id: Literal["NIF_MOD23"] = "NIF_MOD23"
    nif_value: str | None
    format_ok: bool | None       # None si no hay NIF
    checksum_ok: bool | None


class CrossNifEvidence(FrozenModel):
    step_id: Literal["CROSS_NIF"] = "CROSS_NIF"
    sources: ComparisonSources | None = None
    # Estado de compare_document_number: match, mismatch, front_preferred_back_invalid
    # o not_comparable.
    cross_status: str
    front_value: str | None
    back_value: str | None
    back_value_method: str | None = None  # estrategia del NIF del reverso (mrz_linea1...)
    # Dígito de control del soporte. No interviene en CROSS_NIF: cubre el soporte, no el NIF.
    mrz_document_check_ok: bool | None
    # NIF de la línea 1 de la MRZ y el dígito compuesto, el único que lo cubre.
    mrz_nif_value: str | None = None
    mrz_composite_ok: bool | None = None
    # Rama del rescate: sin_mrz, compuesto_ko, coincide o difiere; None fuera del rescate.
    rescue_branch: str | None = None
    mrz_line1_source: str | None = None


class MrzIcaoEvidence(FrozenModel):
    step_id: Literal["MRZ_ICAO"] = "MRZ_ICAO"
    mrz_parsed: bool
    valid_score: int | None
    check_digits: MrzCheckDigits | None  # un dígito excluido figura como None
    line1_source: str | None             # ocr | reconstructed; None sin MRZ
    excluded_check_digits: tuple[str, ...] = ()


class DatesEvidence(FrozenModel):
    step_id: Literal["DATES"] = "DATES"
    birth_date: str | None
    issue_date: str | None
    expiry_date: str | None
    expiry_notes: tuple[str, ...] = ()


class CrossNameEvidence(FrozenModel):
    step_id: Literal["CROSS_NAME"] = "CROSS_NAME"
    sources: ComparisonSources | None = None
    cross_status: str            # estado de compare_name_with_mrz
    score: float | None
    front_value: str | None
    mrz_value: str | None
    partial_comparison: bool | None
    components: tuple[NameComponent, ...] = ()


class CrossSupportEvidence(FrozenModel):
    step_id: Literal["CROSS_SUPPORT"] = "CROSS_SUPPORT"
    sources: ComparisonSources | None = None
    front_value: str | None
    front_value_origin: str | None = None  # cara de la que lo tomó merge_fields
    mrz_value: str | None
    # El soporte de la MRZ está en la línea 1: "reconstructed" = copiado del anverso.
    mrz_line1_source: str | None = None


class CrossSexEvidence(FrozenModel):
    step_id: Literal["CROSS_SEX"] = "CROSS_SEX"
    sources: ComparisonSources | None = None
    front_value: str | None
    mrz_value: str | None
    # El carácter tal cual en la línea 2, antes de normalizarlo: deja ver si la X es de relleno.
    mrz_raw_char: str | None


class CrossBirthdateEvidence(FrozenModel):
    step_id: Literal["CROSS_BIRTHDATE"] = "CROSS_BIRTHDATE"
    sources: ComparisonSources | None = None
    mrz_value: str | None              # ISO
    front_dates: tuple[str, ...] = ()  # ISO, fechas impresas del anverso


class FrontNifConsistencyEvidence(FrozenModel):
    step_id: Literal["FRONT_NIF_CONSISTENCY"] = "FRONT_NIF_CONSISTENCY"
    sources: ComparisonSources | None = None
    occurrences: tuple[Occurrence, ...] = ()
    distinct_values: tuple[str, ...] = ()


class FrontExpiryConsistencyEvidence(FrozenModel):
    step_id: Literal["FRONT_EXPIRY_CONSISTENCY"] = "FRONT_EXPIRY_CONSISTENCY"
    sources: ComparisonSources | None = None
    labeled_value: str | None    # DDMMYY de la etiqueta VALIDEZ
    compact_value: str | None    # DDMMYY compacto, si hay uno solo
    compact_candidates: tuple[str, ...] = ()


class FrontSupportConsistencyEvidence(FrozenModel):
    step_id: Literal["FRONT_SUPPORT_CONSISTENCY"] = "FRONT_SUPPORT_CONSISTENCY"
    sources: ComparisonSources | None = None
    occurrences: tuple[Occurrence, ...] = ()
    min_confidence: float
    accepted_values: tuple[str, ...] = ()  # las que superan min_confidence


class ImageQualityEvidence(FrozenModel):
    """Métricas de calidad de una cara, medidas antes de leerla."""

    step_id: Literal["IMAGE_QUALITY"] = "IMAGE_QUALITY"
    side: str                                # front | back
    original_size: tuple[int, int]           # (ancho, alto) recibido
    canonical_size: tuple[int, int]          # tamaño al que se miden las métricas
    # Varianza del laplaciano en las teselas con más detalle, como aproximación al texto.
    focus: float
    focus_threshold: float
    focus_below: bool
    focus_full_image: float                  # la misma varianza en toda la imagen (sin umbral)
    is_jpeg: bool
    jpeg_quality: int | None                 # estimada con las tablas de cuantización
    # Error medio frente a la tabla IJG de esa calidad (0 = tabla estándar exacta).
    jpeg_quality_fit_error: float | None
    jpeg_quality_threshold: float
    jpeg_quality_below: bool | None          # None = métrica no disponible
    # Exposición en niveles de gris 0-255 (sin umbral).
    exposure_mean: float
    exposure_p5: float
    exposure_p95: float
    dark_clipped: float                      # fracción de píxeles <= 5
    bright_clipped: float                    # fracción de píxeles >= 250


class RereadParams(FrozenModel):
    """Parámetros de la segunda lectura, aplicados solo al recorte."""

    upscale: float = 1.0                     # ampliación del recorte
    det_thresh: float | None = None          # text_det_thresh de PaddleOCR (None = el suyo)
    box_thresh: float | None = None          # text_det_box_thresh de PaddleOCR
    best_channel: bool = False               # usar solo el canal con más contraste
    # Desenfoque gaussiano del recorte en px; solo lo usa la relectura de redundancias.
    blur_sigma: float | None = None


class FieldRereadEvidence(FrozenModel):
    """Relectura dirigida de un campo del anverso."""

    step_id: Literal["FIELD_REREAD"] = "FIELD_REREAD"
    # given_name, surnames, sex, expiry_date o document_number_principal
    field: str
    strategy: str                            # etiqueta | posicion (anclas del layout 4.0)
    anchors: tuple[str, ...] = ()            # etiqueta o anclas usadas
    region: BBox                             # píxeles de la imagen original
    params: RereadParams
    ocr_lines: tuple[str, ...] = ()          # lo que leyó el OCR en el recorte, en orden
    # Más de una lectura es una discrepancia: se guardan todas y no se elige.
    readings: tuple[str, ...] = ()
    obtained_text: str | None = None         # valor recuperado (una sola lectura)
    obtained_bbox: BBox | None = None        # su caja; solo en la relectura de redundancias
    # Siempre None: la relectura solo se aplica a campos sin leer.
    previous_text: str | None = None


StepEvidence = Annotated[
    (
        NifMod23Evidence
        | CrossNifEvidence
        | MrzIcaoEvidence
        | DatesEvidence
        | CrossNameEvidence
        | CrossSupportEvidence
        | CrossSexEvidence
        | CrossBirthdateEvidence
        | FrontNifConsistencyEvidence
        | FrontExpiryConsistencyEvidence
        | FrontSupportConsistencyEvidence
        | ImageQualityEvidence
        | FieldRereadEvidence
    ),
    Field(discriminator="step_id"),
]
