"""Contrato de salida común de los pasos: verificaciones (`check`) y apoyo (`support`).

Reglas que hace cumplir la validación del modelo:
- FAILED es un resultado negativo concluyente; "no he podido determinarlo" es NOT_EVALUABLE.
- NOT_APPLICABLE es que la comprobación no procede, y solo admite causas de no aplicabilidad.
- Todo estado distinto de PASSED lleva motivo; PASSED no lleva ninguno.
- Los fallos heredados que en realidad son "no he podido" llevan conclusive=False.
"""
from __future__ import annotations

from enum import Enum
from typing import Any, NamedTuple

from pydantic import Field, model_validator

from src.contract.evidence import BBox, FrozenModel, StepEvidence

CONTRACT_VERSION = "1.7.0"


class StepStatus(str, Enum):
    PASSED = "passed"
    FAILED = "failed"
    NOT_EVALUABLE = "not_evaluable"
    NOT_APPLICABLE = "not_applicable"


class StepKind(str, Enum):
    CHECK = "check"      # comprobación documental que entra en la decisión
    SUPPORT = "support"  # función de apoyo que no puntúa por sí misma


class StepId(str, Enum):
    """Identificadores estables. Los `check` usan el mismo código que Verification."""

    NIF_MOD23 = "NIF_MOD23"
    CROSS_NIF = "CROSS_NIF"
    MRZ_ICAO = "MRZ_ICAO"
    DATES = "DATES"
    CROSS_NAME = "CROSS_NAME"
    CROSS_SUPPORT = "CROSS_SUPPORT"
    CROSS_SEX = "CROSS_SEX"
    CROSS_BIRTHDATE = "CROSS_BIRTHDATE"
    FRONT_NIF_CONSISTENCY = "FRONT_NIF_CONSISTENCY"
    FRONT_EXPIRY_CONSISTENCY = "FRONT_EXPIRY_CONSISTENCY"
    FRONT_SUPPORT_CONSISTENCY = "FRONT_SUPPORT_CONSISTENCY"
    # Funciones de apoyo
    IMAGE_QUALITY = "IMAGE_QUALITY"  # filtro de calidad, uno por cara
    FIELD_REREAD = "FIELD_REREAD"    # relectura de un campo, uno por campo


_SUPPORT_STEPS = {StepId.IMAGE_QUALITY, StepId.FIELD_REREAD}
STEP_KINDS: dict[StepId, StepKind] = {
    sid: StepKind.SUPPORT if sid in _SUPPORT_STEPS else StepKind.CHECK for sid in StepId
}


class FailureCode(str, Enum):
    """Motivos de un FAILED. FAILURE_CODES dice de qué paso es cada uno y si es concluyente."""

    # Los que emite el modelo de decisión en sus motivos
    NIF_FORMAT_INVALID = "NIF_FORMAT_INVALID"
    NIF_CHECKSUM_FAIL = "NIF_CHECKSUM_FAIL"
    CROSS_DOCNUM_MISMATCH = "CROSS_DOCNUM_MISMATCH"
    MRZ_PARTIAL_CHECKDIGIT_FAIL = "MRZ_PARTIAL_CHECKDIGIT_FAIL"
    MRZ_MULTIPLE_CHECKDIGIT_FAIL = "MRZ_MULTIPLE_CHECKDIGIT_FAIL"
    NO_MRZ_PARSED = "NO_MRZ_PARSED"
    MRZ_NAME_MISMATCH = "MRZ_NAME_MISMATCH"
    MRZ_NAME_WEAK_MATCH = "MRZ_NAME_WEAK_MATCH"
    CROSS_SUPPORT_MISMATCH = "CROSS_SUPPORT_MISMATCH"
    FRONT_NIF_INCONSISTENT = "FRONT_NIF_INCONSISTENT"
    FRONT_EXPIRY_INCONSISTENT = "FRONT_EXPIRY_INCONSISTENT"
    FRONT_SUPPORT_INCONSISTENT = "FRONT_SUPPORT_INCONSISTENT"
    # Solo del contrato: fallos que el modelo de decisión marca sin motivo propio
    NIF_MISSING = "NIF_MISSING"  # el adaptador lo usa cuando no hay NIF
    CROSS_NIF_NOT_COMPARABLE = "CROSS_NIF_NOT_COMPARABLE"
    DATES_MISSING = "DATES_MISSING"
    DATES_INCONSISTENT = "DATES_INCONSISTENT"
    CROSS_SEX_MISMATCH = "CROSS_SEX_MISMATCH"
    CROSS_SEX_UNREADABLE = "CROSS_SEX_UNREADABLE"
    CROSS_BIRTHDATE_MISMATCH = "CROSS_BIRTHDATE_MISMATCH"
    FRONT_SUPPORT_CONFUSABLE = "FRONT_SUPPORT_CONFUSABLE"
    # Funciones de apoyo; la evidencia dice qué métrica queda por debajo
    IMAGE_QUALITY_BELOW_THRESHOLD = "IMAGE_QUALITY_BELOW_THRESHOLD"


class FailureCodeInfo(NamedTuple):
    step_id: StepId
    # False: fallo heredado que en realidad es "no he podido determinarlo".
    conclusive: bool
    emitted_by_agent: bool  # si el modelo de decisión lo emite en sus motivos


_F = FailureCodeInfo
FAILURE_CODES: dict[FailureCode, FailureCodeInfo] = {
    FailureCode.NIF_FORMAT_INVALID:           _F(StepId.NIF_MOD23, True, True),
    FailureCode.NIF_CHECKSUM_FAIL:            _F(StepId.NIF_MOD23, True, True),
    FailureCode.NIF_MISSING:                  _F(StepId.NIF_MOD23, False, False),
    FailureCode.CROSS_DOCNUM_MISMATCH:        _F(StepId.CROSS_NIF, True, True),
    FailureCode.CROSS_NIF_NOT_COMPARABLE:     _F(StepId.CROSS_NIF, False, False),
    FailureCode.MRZ_PARTIAL_CHECKDIGIT_FAIL:  _F(StepId.MRZ_ICAO, True, True),
    FailureCode.MRZ_MULTIPLE_CHECKDIGIT_FAIL: _F(StepId.MRZ_ICAO, True, True),
    FailureCode.NO_MRZ_PARSED:                _F(StepId.MRZ_ICAO, False, True),
    FailureCode.DATES_MISSING:                _F(StepId.DATES, False, False),
    FailureCode.DATES_INCONSISTENT:           _F(StepId.DATES, True, False),
    FailureCode.MRZ_NAME_MISMATCH:            _F(StepId.CROSS_NAME, True, True),
    # Todo se parece pero algo no coincide (tildes, OCR): no prueba una manipulación,
    # aunque en el modelo de decisión sigue siendo regla dura.
    FailureCode.MRZ_NAME_WEAK_MATCH:          _F(StepId.CROSS_NAME, False, True),
    FailureCode.CROSS_SUPPORT_MISMATCH:       _F(StepId.CROSS_SUPPORT, True, True),
    FailureCode.CROSS_SEX_MISMATCH:           _F(StepId.CROSS_SEX, True, False),
    FailureCode.CROSS_SEX_UNREADABLE:         _F(StepId.CROSS_SEX, False, False),
    FailureCode.CROSS_BIRTHDATE_MISMATCH:     _F(StepId.CROSS_BIRTHDATE, True, False),
    FailureCode.FRONT_NIF_INCONSISTENT:       _F(StepId.FRONT_NIF_CONSISTENCY, True, True),
    FailureCode.FRONT_EXPIRY_INCONSISTENT:    _F(StepId.FRONT_EXPIRY_CONSISTENCY, True, True),
    FailureCode.FRONT_SUPPORT_INCONSISTENT:   _F(StepId.FRONT_SUPPORT_CONSISTENCY, True, True),
    FailureCode.FRONT_SUPPORT_CONFUSABLE:     _F(StepId.FRONT_SUPPORT_CONSISTENCY, False, False),
    # La métrica se ha medido y queda bajo el umbral; no dice nada del documento.
    FailureCode.IMAGE_QUALITY_BELOW_THRESHOLD: _F(StepId.IMAGE_QUALITY, True, False),
}


class CauseCode(str, Enum):
    """Causas de NOT_EVALUABLE y NOT_APPLICABLE (conjunto cerrado)."""

    # NOT_EVALUABLE
    FIELD_NOT_FOUND = "FIELD_NOT_FOUND"
    AMBIGUOUS_READING = "AMBIGUOUS_READING"
    LOW_OCR_CONFIDENCE = "LOW_OCR_CONFIDENCE"
    INSUFFICIENT_IMAGE_QUALITY = "INSUFFICIENT_IMAGE_QUALITY"
    DEPENDENCY_NOT_EVALUABLE = "DEPENDENCY_NOT_EVALUABLE"
    # Un lado de la comparación no sale de la fuente exigida (p. ej. comparación circular).
    INVALID_COMPARISON_SOURCE = "INVALID_COMPARISON_SOURCE"
    # Hay lectura, pero no cuadra el dígito de control que la cubre.
    UNVERIFIED_READING = "UNVERIFIED_READING"
    INPUT_NOT_PROVIDED = "INPUT_NOT_PROVIDED"
    # La métrica no se puede calcular (p. ej. la calidad JPEG de un PNG).
    METRIC_NOT_AVAILABLE = "METRIC_NOT_AVAILABLE"
    # No se encuentra la zona de la imagen donde debería estar el dato.
    REGION_NOT_FOUND = "REGION_NOT_FOUND"
    INTERNAL_ERROR = "INTERNAL_ERROR"
    # NOT_APPLICABLE
    VERSION_NOT_APPLICABLE = "VERSION_NOT_APPLICABLE"


NOT_APPLICABLE_CAUSES: frozenset[CauseCode] = frozenset({CauseCode.VERSION_NOT_APPLICABLE})
NOT_EVALUABLE_CAUSES: frozenset[CauseCode] = frozenset(CauseCode) - NOT_APPLICABLE_CAUSES

ReasonCode = FailureCode | CauseCode


class ImageSide(str, Enum):
    FRONT = "front"
    BACK = "back"
    BOTH = "both"
    UNKNOWN = "unknown"


class FieldSource(str, Enum):
    """De dónde sale un dato de entrada de un paso."""

    FRONT_OCR = "front_ocr"
    BACK_OCR = "back_ocr"
    MRZ = "mrz"
    # Línea 1 de la MRZ rehecha con el NIF y el soporte del anverso: el dato es del anverso.
    MRZ_LINE1_RECONSTRUCTED = "mrz_line1_reconstructed"
    UNKNOWN = "unknown"


UNKNOWN_ENGINE = "unknown"


class FieldOrigin(FrozenModel):
    """Procedencia de un dato de entrada del paso."""

    field: str
    source: FieldSource
    engine: str = UNKNOWN_ENGINE
    # True: valor de respaldo; False: lectura directa; None: no se puede saber.
    fallback: bool | None
    method: str | None = None  # estrategia de extracción (etiqueta, cronologica, mrz_linea1...)
    note: str | None = None


class Provenance(FrozenModel):
    image: ImageSide
    attempt: int = Field(default=0, ge=0)  # 0 = lectura normal
    region: BBox | None = None             # región recortada, si la hay
    method: str | None = None              # método del recorte o la relectura
    fields: tuple[FieldOrigin, ...] = ()

    @model_validator(mode="after")
    def _region_needs_method(self) -> Provenance:
        """Una región recortada tiene que decir con qué método."""
        if self.region is not None and not self.method:
            raise ValueError("una región recortada debe indicar el método")
        return self


class StepOutcome(FrozenModel):
    """Lo que devuelve un paso. No lleva duración: la mide el envoltorio."""

    status: StepStatus
    reason_code: ReasonCode | None = None
    evidence: StepEvidence | None = None
    provenance: Provenance
    detail: str | None = None


def conclusive_for(status: StepStatus, reason_code: ReasonCode | None) -> bool | None:
    """Valor de `StepResult.conclusive`: solo tiene sentido en un FAILED."""
    if status is StepStatus.FAILED and isinstance(reason_code, FailureCode):
        return FAILURE_CODES[reason_code].conclusive
    return None


class StepResult(FrozenModel):
    step_id: StepId
    kind: StepKind
    status: StepStatus
    reason_code: ReasonCode | None = None
    # Solo en FAILED; sale de FAILURE_CODES y se guarda para que se vea en el JSON.
    conclusive: bool | None = None
    evidence: StepEvidence | None = None
    provenance: Provenance
    detail: str | None = None
    duration_ms: float | None = Field(default=None, ge=0)  # None = no medida
    contract_version: str = CONTRACT_VERSION

    @model_validator(mode="before")
    @classmethod
    def _fill_conclusive(cls, data: Any) -> Any:
        """Rellena `conclusive` a partir del estado y el motivo si no viene."""
        if isinstance(data, dict) and "conclusive" not in data:
            try:
                status = StepStatus(data.get("status"))
                code = data.get("reason_code")
                code = FailureCode(code) if code in FailureCode._value2member_map_ else code
            except ValueError:
                return data  # el validador de campos dará el error
            data = {**data, "conclusive": conclusive_for(status, code)}
        return data

    @model_validator(mode="after")
    def _check_invariants(self) -> StepResult:
        """Las reglas del contrato: tipo, motivo y evidencia."""
        self._check_kind()
        self._check_reason()
        self._check_evidence()
        return self

    def _check_kind(self) -> None:
        """El tipo es el registrado para el paso."""
        expected_kind = STEP_KINDS.get(self.step_id)
        if self.kind is not expected_kind:
            raise ValueError(f"{self.step_id.value} es de tipo {expected_kind}, no {self.kind}")

    def _check_reason(self) -> None:
        """El motivo encaja con el estado, y `conclusive` con el registro."""
        status, code = self.status, self.reason_code
        if status is StepStatus.PASSED:
            if code is not None:
                raise ValueError("un paso PASSED no lleva motivo")
        elif code is None:
            raise ValueError(f"el motivo es obligatorio cuando el estado es {status.value}")
        elif status is StepStatus.FAILED:
            if not isinstance(code, FailureCode):
                raise ValueError(
                    f"FAILED exige un código de fallo, no la causa {code.value}: "
                    "'no he podido determinarlo' es NOT_EVALUABLE"
                )
            owner = FAILURE_CODES[code].step_id
            if owner is not self.step_id:
                raise ValueError(
                    f"{code.value} pertenece a {owner.value}, no a {self.step_id.value}")
        elif status is StepStatus.NOT_EVALUABLE:
            if code not in NOT_EVALUABLE_CAUSES:
                causes = sorted(c.value for c in NOT_EVALUABLE_CAUSES)
                raise ValueError(f"NOT_EVALUABLE exige una causa de {causes}")
        elif status is StepStatus.NOT_APPLICABLE:
            if code not in NOT_APPLICABLE_CAUSES:
                causes = sorted(c.value for c in NOT_APPLICABLE_CAUSES)
                raise ValueError(f"NOT_APPLICABLE exige una causa de {causes}")

        if self.conclusive != conclusive_for(status, code):
            raise ValueError("`conclusive` no coincide con el registro FAILURE_CODES")

    def _check_evidence(self) -> None:
        """PASSED y FAILED llevan evidencia, y la evidencia es de este paso."""
        if self.status in (StepStatus.PASSED, StepStatus.FAILED) and self.evidence is None:
            raise ValueError("un resultado PASSED o FAILED debe llevar evidencia")
        if self.evidence is not None and self.evidence.step_id != self.step_id.value:
            raise ValueError(
                f"la evidencia es de {self.evidence.step_id}, no de {self.step_id.value}"
            )


def status_from_passed(passed: bool | None) -> StepStatus:
    """Estado del contrato a partir de Verification.passed."""
    if passed is True:
        return StepStatus.PASSED
    if passed is False:
        return StepStatus.FAILED
    return StepStatus.NOT_EVALUABLE


def passed_from_status(status: StepStatus) -> bool | None:
    """Verification.passed a partir del estado; NOT_APPLICABLE queda como None."""
    if status is StepStatus.PASSED:
        return True
    if status is StepStatus.FAILED:
        return False
    return None
