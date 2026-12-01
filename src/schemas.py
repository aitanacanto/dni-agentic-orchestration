"""Modelos de datos del sistema: campos leídos, MRZ, verificaciones y veredicto."""
from __future__ import annotations

from datetime import date
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class Sex(str, Enum):
    M = "M"
    F = "F"
    X = "X"


FieldSourceName = Literal["anverso_ocr", "reverso_ocr", "mrz"]


class FieldEvidence(BaseModel):
    """Un campo leído del documento y de dónde sale."""

    value: str | None = None
    # Fuentes disponibles para el campo, no la que se usó.
    sources: list[FieldSourceName] = []
    ocr_confidence: float = Field(ge=0.0, le=1.0, default=0.0)
    checksum_ok: bool | None = None
    notes: list[str] = []
    # Fuente de la que sale `value` y cómo se obtuvo.
    origin: FieldSourceName | None = None
    origin_method: str | None = None


class MRZTD1(BaseModel):
    """La MRZ del reverso (formato TD1 de ICAO 9303) separada en campos."""

    raw_lines: list[str] = Field(min_length=3, max_length=3)
    document_type: str        # "ID"
    issuing_country: str      # "ESP"
    document_number: str      # nº soporte
    document_number_check: str
    optional_data_1: str      # NIF y relleno
    birth_date: str           # AAMMDD
    birth_date_check: str
    sex: Sex
    expiry_date: str          # AAMMDD
    expiry_date_check: str
    nationality: str
    composite_check: str
    surname: str
    given_names: str
    valid_check_digits: dict[str, bool]
    check_digits_detail: dict[str, dict] = {}
    valid_score: int = Field(ge=0, le=100)
    # "ocr": línea 1 leída del reverso; "reconstructed": rehecha con el NIF y el soporte del anverso.
    line1_source: Literal["ocr", "reconstructed"] = "ocr"


class DocumentEvidence(BaseModel):
    """Los campos del documento, reunidos de las dos caras."""

    document_number: FieldEvidence
    surname_1: FieldEvidence
    surname_2: FieldEvidence
    given_names: FieldEvidence
    birth_date: FieldEvidence
    issue_date: FieldEvidence | None = None
    expiry_date: FieldEvidence
    sex: FieldEvidence
    nationality: FieldEvidence
    mrz: MRZTD1 | None = None

    @model_validator(mode="after")
    def _check_dates_order(self) -> DocumentEvidence:
        """Anota si la caducidad no es posterior al nacimiento."""
        if not (self.birth_date.value and self.expiry_date.value):
            return self
        try:
            birth = date.fromisoformat(self.birth_date.value)
            expiry = date.fromisoformat(self.expiry_date.value)
        except ValueError:
            return self
        if birth >= expiry:
            # El módulo de decisión lee esta nota al comprobar las fechas.
            self.expiry_date.notes.append("expiry_date <= birth_date: incoherencia temporal")
        return self


class Decision(str, Enum):
    VALIDO = "valido"
    INVALIDO = "invalido"
    REVISION_MANUAL = "revision_manual"


class Reason(BaseModel):
    code: str
    field: str | None = None
    severity: Literal["info", "warning", "error"]
    message: str


class Verification(BaseModel):
    """Una verificación con su peso y su resultado.

    Si falla, `is_hard_rule` fuerza INVALIDO y `caps_at_review` limita el veredicto a
    REVISION_MANUAL; si no es ninguna de las dos, solo resta score. `passed` es None
    cuando no se pudo evaluar, y entonces no cuenta ni a favor ni en contra.
    """

    code: str
    name: str
    weight: float
    is_hard_rule: bool
    caps_at_review: bool = False
    passed: bool | None
    message: str


class ValidationResult(BaseModel):
    """El veredicto, con las verificaciones y los motivos que lo explican."""

    decision: Decision
    score_documental: float = Field(ge=0.0, le=1.0, default=0.0)
    decision_mode: str = "weighted_score"
    verifications: list[Verification] = []
    evidence: DocumentEvidence
    reasons: list[Reason]
    # Resumen de una línea; el texto para personas lo genera src/explanation.
    explanation: str
    pipeline_version: str
    model_versions: dict[str, str]  # ocr, mrz y llm
