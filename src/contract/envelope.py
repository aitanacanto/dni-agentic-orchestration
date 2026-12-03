"""Envoltorio de los pasos: mide la duración y recoge los errores inesperados.

Un error del código nunca sale como FAILED: queda NOT_EVALUABLE con INTERNAL_ERROR y el
traceback en `detail`. En modo estricto (strict=True o STEP_CONTRACT_STRICT=1, como en
los tests) se relanza.
"""

from __future__ import annotations

import os
import time
import traceback
from collections.abc import Callable
from typing import Any

from src.contract.step_result import (
    STEP_KINDS,
    CauseCode,
    ImageSide,
    Provenance,
    StepId,
    StepOutcome,
    StepResult,
    StepStatus,
)

STRICT_ENV_VAR = "STEP_CONTRACT_STRICT"


def is_strict(strict: bool | None = None) -> bool:
    """Si los errores se relanzan: lo dice `strict` o, si no se pasa, la variable de entorno."""
    if strict is not None:
        return strict
    return os.environ.get(STRICT_ENV_VAR, "").strip().lower() in {"1", "true", "yes"}


def run_step(
    step_id: StepId,
    fn: Callable[..., StepOutcome],
    /,
    *args: Any,
    strict: bool | None = None,
    timed: bool = True,
    **kwargs: Any,
) -> StepResult:
    """Ejecuta el paso y devuelve su StepResult.

    Con `timed=False` no se mide: el adaptador solo traduce un resultado ya calculado y su
    duración engañaría.
    """
    kind = STEP_KINDS[step_id]
    t0 = time.perf_counter()
    try:
        outcome = fn(*args, **kwargs)
        duration = _elapsed_ms(t0) if timed else None
        if not isinstance(outcome, StepOutcome):
            raise TypeError(f"el paso {step_id.value} debe devolver StepOutcome, "
                            f"no {type(outcome).__name__}")
        return StepResult(
            step_id=step_id,
            kind=kind,
            status=outcome.status,
            reason_code=outcome.reason_code,
            evidence=outcome.evidence,
            provenance=outcome.provenance,
            detail=outcome.detail,
            duration_ms=duration,
        )
    except Exception:
        if is_strict(strict):
            raise
        return StepResult(
            step_id=step_id,
            kind=kind,
            status=StepStatus.NOT_EVALUABLE,
            reason_code=CauseCode.INTERNAL_ERROR,
            evidence=None,
            provenance=Provenance(image=ImageSide.UNKNOWN),
            detail=traceback.format_exc(),
            duration_ms=_elapsed_ms(t0) if timed else None,
        )


def _elapsed_ms(t0: float) -> float:
    """Milisegundos desde t0."""
    return round((time.perf_counter() - t0) * 1000, 3)
