"""Contrato de salida común de los pasos del sistema."""

from src.contract.envelope import STRICT_ENV_VAR, is_strict, run_step
from src.contract.step_result import (
    CONTRACT_VERSION,
    FAILURE_CODES,
    NOT_APPLICABLE_CAUSES,
    NOT_EVALUABLE_CAUSES,
    STEP_KINDS,
    CauseCode,
    FailureCode,
    FieldOrigin,
    FieldSource,
    ImageSide,
    Provenance,
    StepId,
    StepKind,
    StepOutcome,
    StepResult,
    StepStatus,
    passed_from_status,
    status_from_passed,
)

__all__ = [
    "CONTRACT_VERSION", "FAILURE_CODES", "NOT_APPLICABLE_CAUSES", "NOT_EVALUABLE_CAUSES",
    "STEP_KINDS", "STRICT_ENV_VAR", "CauseCode", "FailureCode", "FieldOrigin", "FieldSource",
    "ImageSide", "Provenance", "StepId", "StepKind", "StepOutcome", "StepResult", "StepStatus",
    "is_strict", "passed_from_status", "run_step", "status_from_passed",
]
