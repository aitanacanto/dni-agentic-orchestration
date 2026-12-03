"""Adaptador: verificaciones del modelo de decisión -> StepResult del contrato.

Solo lee el resultado del pipeline (o el que arma el nodo `contract` del grafo). El
estado es el de la verificación; el motivo se elige con reglas excluyentes por paso, y
si no encaja exactamente una lanza AdapterMappingError en lugar de adivinar. La
evidencia sale de la del resultado y de los métodos del propio DecisionModel.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from src.contract.envelope import run_step
from src.contract.evidence import (
    BBox,
    ComparisonSources,
    CrossBirthdateEvidence,
    CrossNameEvidence,
    CrossNifEvidence,
    CrossSexEvidence,
    CrossSupportEvidence,
    DatesEvidence,
    FrontExpiryConsistencyEvidence,
    FrontNifConsistencyEvidence,
    FrontSupportConsistencyEvidence,
    MrzCheckDigits,
    MrzIcaoEvidence,
    NameComponent,
    NifMod23Evidence,
    Occurrence,
)
from src.contract.step_result import (
    FAILURE_CODES,
    UNKNOWN_ENGINE,
    CauseCode,
    FailureCode,
    FieldOrigin,
    FieldSource,
    ImageSide,
    Provenance,
    ReasonCode,
    StepId,
    StepOutcome,
    StepResult,
    StepStatus,
    status_from_passed,
)
from src.decision.decision_model import DecisionModel
from src.schemas import MRZTD1, DocumentEvidence, Verification
from src.validation.dni_rules import is_dni_format

# Caracteres válidos en la posición del sexo de la MRZ ('<' = sin especificar).
_MRZ_SEX_CHARS = frozenset("MFX<")

# Origen anotado por el pipeline -> fuente del contrato.
_SOURCE_OF_ORIGIN = {
    "anverso_ocr": FieldSource.FRONT_OCR,
    "reverso_ocr": FieldSource.BACK_OCR,
    "mrz": FieldSource.MRZ,
}
# Métodos de la MRZ ya parseada; los demás orígenes "mrz" son un patrón leído en el texto.
_PARSED_MRZ_METHODS = frozenset({"ancla_mrz", "respaldo_mrz"})

_SIDE_OF_SOURCE = {
    FieldSource.FRONT_OCR: ImageSide.FRONT,
    FieldSource.MRZ_LINE1_RECONSTRUCTED: ImageSide.FRONT,
    FieldSource.BACK_OCR: ImageSide.BACK,
    FieldSource.MRZ: ImageSide.BACK,
}


class AdapterMappingError(ValueError):
    """El resultado no se puede traducir al contrato sin adivinar."""


Rule = tuple[ReasonCode, bool]


@dataclass(frozen=True)
class _Ctx:
    """Vista de solo lectura sobre el resultado del pipeline."""

    evidence: DocumentEvidence
    mrz: MRZTD1 | None
    front_fields: dict
    back_fields: dict
    merged_fields: dict
    cross: dict
    back_provided: bool
    ocr_engine: str
    agent_reason_codes: frozenset[str]
    origins: dict  # origen real (lado A, lado B) de cada comparación

    @classmethod
    def from_result(cls, result: dict) -> _Ctx:
        """Contexto a partir del dict que devuelve el pipeline."""
        vr = result["validation_result"]
        front = result.get("front") or {}
        back = result.get("back") or {}
        front_fields = front.get("fields") or {}
        merged_fields = result.get("merged_fields") or {}
        validation = result.get("validation") or {}
        return cls(
            evidence=vr.evidence,
            mrz=vr.evidence.mrz,
            front_fields=front_fields,
            back_fields=back.get("fields") or {},
            merged_fields=merged_fields,
            cross=validation.get("cross_validation") or {},
            back_provided=bool(back.get("image_path")),
            ocr_engine=(vr.model_versions or {}).get("ocr") or UNKNOWN_ENGINE,
            agent_reason_codes=frozenset(r.code for r in vr.reasons),
            origins=DecisionModel.comparison_origins(
                merged_fields, validation, vr.evidence.mrz, vr.evidence, front_fields
            ),
        )

    def origin_invalid(self, code: str) -> bool:
        """Si algún lado de la comparación no tiene el origen exigido."""
        return not DecisionModel.origins_valid(code, self.origins[code])

    def sources(self, code: str) -> ComparisonSources:
        """Orígenes real y exigido de los dos lados de una comparación."""
        a, b = self.origins[code]
        required_a, required_b = DecisionModel.REQUIRED_ORIGINS[code]
        return ComparisonSources(
            origin_a=a, origin_b=b, required_a=tuple(sorted(required_a)),
            required_b=tuple(sorted(required_b)), valid=not self.origin_invalid(code),
        )

    def mrz_line1_origin(self, field: str, note: str | None = None) -> FieldOrigin:
        """Procedencia de un dato de la línea 1 de la MRZ."""
        assert self.mrz is not None
        if self.mrz.line1_source == "reconstructed":
            return FieldOrigin(
                field=field,
                source=FieldSource.MRZ_LINE1_RECONSTRUCTED,
                engine=self.ocr_engine,
                fallback=True,
                note=note or "línea 1 de la MRZ reconstruida con el NIF y el soporte del anverso",
            )
        return FieldOrigin(field=field, source=FieldSource.MRZ, engine=self.ocr_engine,
                           fallback=False)

    def mrz_origin(self, field: str) -> FieldOrigin:
        """Procedencia de un dato de las líneas 2 o 3 de la MRZ."""
        return FieldOrigin(field=field, source=FieldSource.MRZ, engine=self.ocr_engine,
                           fallback=False)

    def front_origin(self, field: str, note: str | None = None,
                     method: str | None = None) -> FieldOrigin:
        """Procedencia de una lectura directa del anverso."""
        return FieldOrigin(field=field, source=FieldSource.FRONT_OCR, engine=self.ocr_engine,
                           fallback=False, method=method, note=note)

    def declared_origin(self, field: str, origin: str | None) -> FieldOrigin:
        """Procedencia de un dato con origen anotado; si no sale del anverso, es un sustituto."""
        if origin is None or origin == "anverso_ocr":
            return self.front_origin(field)
        return FieldOrigin(field=field, source=_SOURCE_OF_ORIGIN[origin], engine=self.ocr_engine,
                           fallback=True, note="dato del anverso con otro origen declarado")

    def front_field(self, field: str, key: str) -> FieldOrigin:
        """Procedencia de un campo del anverso según su origen anotado."""
        return self.declared_origin(field, DecisionModel.front_field_origin(self.front_fields, key))

    def merged_origin(self, field: str, key: str, method: str | None = None) -> FieldOrigin:
        """Procedencia de un campo juntado: el anverso manda y el reverso rellena."""
        side = (self.merged_fields.get("field_sources") or {}).get(key)
        if side == "reverso_ocr":
            return FieldOrigin(
                field=field, source=FieldSource.BACK_OCR, engine=self.ocr_engine, fallback=True,
                method=method,
                note=f"el anverso no aportó '{key}'; merge_fields usa el del reverso",
            )
        if side == "anverso_ocr":
            return self.front_origin(field, method=method)
        return self.front_origin(field, note="sin valor en anverso ni reverso")

    def date_origin(self, field: str, fe) -> FieldOrigin:
        """Procedencia de una fecha de la evidencia."""
        if fe is None or fe.origin is None:
            return FieldOrigin(field=field, source=FieldSource.UNKNOWN, fallback=None,
                               note="sin valor o sin procedencia registrada")
        # La etiqueta es la lectura normal; el orden cronológico y la MRZ, respaldos.
        return FieldOrigin(field=field, source=_SOURCE_OF_ORIGIN[fe.origin],
                           engine=self.ocr_engine, fallback=fe.origin_method != "etiqueta",
                           method=fe.origin_method)

    def mrz_dependency_causes(self, code: str) -> list[Rule]:
        """Causas de no evaluación de un paso que compara contra la MRZ."""
        invalid = self.origin_invalid(code)
        return [
            (CauseCode.INVALID_COMPARISON_SOURCE, invalid),
            (CauseCode.INPUT_NOT_PROVIDED, not invalid and not self.back_provided),
            (CauseCode.DEPENDENCY_NOT_EVALUABLE,
             not invalid and self.back_provided and self.mrz is None),
            (CauseCode.FIELD_NOT_FOUND, not invalid and self.mrz is not None),
        ]


@dataclass(frozen=True)
class _Mapped:
    """Lo que sale de una verificación: evidencia, campos de origen y reglas de motivo."""

    evidence: object
    fields: tuple[FieldOrigin, ...]
    failure_rules: list[Rule]
    cause_rules: list[Rule]


def _nif_mod23(ctx: _Ctx) -> _Mapped:
    """Formato y letra del NIF."""
    nif = ctx.evidence.document_number.value
    format_ok = is_dni_format(nif) if nif else None
    return _Mapped(
        evidence=NifMod23Evidence(
            nif_value=nif, format_ok=format_ok,
            checksum_ok=ctx.evidence.document_number.checksum_ok,
        ),
        fields=(ctx.merged_origin("document_number", "document_number",
                                  method=ctx.evidence.document_number.origin_method),),
        failure_rules=[
            (FailureCode.NIF_MISSING, not nif),
            (FailureCode.NIF_FORMAT_INVALID, bool(nif) and not format_ok),
            (FailureCode.NIF_CHECKSUM_FAIL, bool(nif) and bool(format_ok)),
        ],
        cause_rules=[],
    )


def _cross_nif(ctx: _Ctx) -> _Mapped:
    """NIF del anverso frente al del reverso o, en el rescate, al de la MRZ."""
    doc = ctx.cross.get("document_number") or {}
    status = doc.get("status", "not_comparable")
    check_digits = (ctx.mrz.valid_check_digits or {}) if ctx.mrz else {}
    back_method = ctx.back_fields.get("document_number_method")
    fields = [
        ctx.front_origin("front.document_number",
                         method=ctx.front_fields.get("document_number_method")),
        # En el reverso la lectura normal es la línea 1 de la MRZ en el texto OCR.
        FieldOrigin(
            field="back.document_number",
            source=FieldSource.MRZ if back_method == "mrz_linea1" else FieldSource.BACK_OCR,
            engine=ctx.ocr_engine,
            fallback=(back_method != "mrz_linea1") if back_method else False,
            method=back_method,
            note=None if back_method else "sin NIF en el reverso",
        ),
    ]
    rescue = None
    if status == "front_preferred_back_invalid":
        rescue = DecisionModel.cross_nif_rescue(doc.get("front_value"), ctx.mrz)
        if ctx.mrz is not None:
            # En el rescate, el lado del reverso es el NIF de la línea 1 de la MRZ.
            fields.append(ctx.mrz_line1_origin(
                "mrz.nif_linea1",
                note=("circular: la línea 1 se reconstruyó con el NIF del anverso, así que "
                      "coincide con él por construcción"),
            ))
    invalid = ctx.origin_invalid("CROSS_NIF")
    return _Mapped(
        evidence=CrossNifEvidence(
            sources=ctx.sources("CROSS_NIF"),
            cross_status=status, front_value=doc.get("front_value"),
            back_value=doc.get("back_value"), back_value_method=back_method,
            mrz_document_check_ok=check_digits.get("document_number") if ctx.mrz else None,
            mrz_nif_value=DecisionModel.mrz_nif(ctx.mrz),
            mrz_composite_ok=check_digits.get("composite") if ctx.mrz else None,
            rescue_branch=rescue,
            mrz_line1_source=ctx.mrz.line1_source if ctx.mrz else None,
        ),
        fields=tuple(fields),
        # El rescate nunca deja CROSS_NIF fallida: si lo hiciera, ninguna regla casaría.
        failure_rules=[
            (FailureCode.CROSS_DOCNUM_MISMATCH, status == "mismatch"),
            (FailureCode.CROSS_NIF_NOT_COMPARABLE, status == "not_comparable"),
        ],
        cause_rules=[
            (CauseCode.INVALID_COMPARISON_SOURCE, invalid),
            (CauseCode.DEPENDENCY_NOT_EVALUABLE, not invalid and rescue == "sin_mrz"),
            (CauseCode.UNVERIFIED_READING, not invalid and rescue == "compuesto_ko"),
        ],
    )


def _mrz_icao(ctx: _Ctx) -> _Mapped:
    """Dígitos de control de la MRZ."""
    mrz = ctx.mrz
    if mrz is None:
        return _Mapped(
            evidence=MrzIcaoEvidence(mrz_parsed=False, valid_score=None, check_digits=None,
                                     line1_source=None),
            fields=(FieldOrigin(
                field="mrz", source=FieldSource.MRZ, engine=UNKNOWN_ENGINE, fallback=False,
                note="no se pudo parsear con el texto OCR del reverso",
            ),),
            failure_rules=[(FailureCode.NO_MRZ_PARSED, True)],
            cause_rules=[],
        )

    excluded = DecisionModel.mrz_excluded_check_digits(mrz)
    # Un dígito excluido no se ha verificado: figura como None y no cuenta.
    checks = {k: (None if k in excluded else v) for k, v in (mrz.valid_check_digits or {}).items()}
    failed_count = len(DecisionModel.mrz_failed_check_digits(mrz))
    line2 = ctx.mrz_origin("mrz.line2").model_copy(update={
        "fallback": None,
        "note": ("td1_parser rellena con '<' el tramo opcional si el OCR lo omitió, "
                 "y no registra si lo hizo"),
    })
    return _Mapped(
        evidence=MrzIcaoEvidence(
            mrz_parsed=True, valid_score=mrz.valid_score,
            check_digits=MrzCheckDigits(**checks), line1_source=mrz.line1_source,
            excluded_check_digits=tuple(excluded),
        ),
        fields=(ctx.mrz_line1_origin("mrz.line1"), line2, ctx.mrz_origin("mrz.line3")),
        failure_rules=[
            (FailureCode.MRZ_MULTIPLE_CHECKDIGIT_FAIL, failed_count >= 2),
            (FailureCode.MRZ_PARTIAL_CHECKDIGIT_FAIL, failed_count == 1),
        ],
        cause_rules=[],
    )


def _dates(ctx: _Ctx) -> _Mapped:
    """Coherencia entre nacimiento y caducidad."""
    ev = ctx.evidence
    birth = DecisionModel.evidence_value(ev, "birth_date")
    expiry = DecisionModel.evidence_value(ev, "expiry_date")
    issue = DecisionModel.evidence_value(ev, "issue_date")
    missing = not birth or not expiry
    fields = [
        ctx.date_origin("evidence.birth_date", ev.birth_date),
        ctx.date_origin("evidence.expiry_date", ev.expiry_date),
    ]
    if issue:
        fields.append(ctx.date_origin("evidence.issue_date", ev.issue_date))
    return _Mapped(
        evidence=DatesEvidence(
            birth_date=birth, issue_date=issue, expiry_date=expiry,
            expiry_notes=tuple(ev.expiry_date.notes if ev.expiry_date else ()),
        ),
        fields=tuple(fields),
        failure_rules=[
            (FailureCode.DATES_MISSING, missing),
            (FailureCode.DATES_INCONSISTENT, not missing),
        ],
        cause_rules=[],
    )


def _cross_name(ctx: _Ctx) -> _Mapped:
    """Nombre del anverso frente al de la MRZ."""
    comparison = ctx.cross.get("name_mrz") or {}
    status = comparison.get("status", "not_comparable")
    fields = [ctx.front_field("front.name", "name"),
              ctx.front_field("front.surnames", "surnames")]
    if ctx.mrz is not None:
        fields.append(ctx.mrz_origin("mrz.surname_given_names"))
    component_keys = ("component", "front_value", "mrz_value", "status", "score", "truncated")
    return _Mapped(
        evidence=CrossNameEvidence(
            sources=ctx.sources("CROSS_NAME"),
            cross_status=status, score=comparison.get("score"),
            front_value=comparison.get("front_value"), mrz_value=comparison.get("back_value"),
            partial_comparison=comparison.get("partial_comparison"),
            components=tuple(
                NameComponent(**{k: c.get(k) for k in component_keys})
                for c in comparison.get("components") or []
            ),
        ),
        fields=tuple(fields),
        failure_rules=[
            (FailureCode.MRZ_NAME_MISMATCH, status == "mismatch"),
            (FailureCode.MRZ_NAME_WEAK_MATCH, status == "weak_match"),
        ],
        cause_rules=ctx.mrz_dependency_causes("CROSS_NAME"),
    )


def _cross_support(ctx: _Ctx) -> _Mapped:
    """Soporte del anverso frente al de la MRZ."""
    front = ctx.merged_fields.get("support_number")
    from_mrz = ctx.mrz.document_number if ctx.mrz else None
    fields = [ctx.merged_origin("support_number", "support_number")]
    if ctx.mrz is not None:
        fields.append(ctx.mrz_line1_origin(
            "mrz.document_number",
            note=("circular: la línea 1 se reconstruyó con el soporte del anverso, así que "
                  "se compara el soporte del anverso consigo mismo"),
        ))
    return _Mapped(
        evidence=CrossSupportEvidence(
            sources=ctx.sources("CROSS_SUPPORT"),
            front_value=front,
            front_value_origin=(ctx.merged_fields.get("field_sources") or {}).get("support_number"),
            mrz_value=from_mrz,
            mrz_line1_source=ctx.mrz.line1_source if ctx.mrz else None,
        ),
        fields=tuple(fields),
        failure_rules=[(FailureCode.CROSS_SUPPORT_MISMATCH,
                        bool(front and from_mrz and front != from_mrz))],
        cause_rules=ctx.mrz_dependency_causes("CROSS_SUPPORT"),
    )


def _mrz_raw_sex(mrz: MRZTD1 | None) -> str | None:
    """Carácter del sexo tal cual en la línea 2 de la MRZ."""
    if mrz is None or len(mrz.raw_lines) < 2 or len(mrz.raw_lines[1]) <= 7:
        return None
    return mrz.raw_lines[1][7]


def _cross_sex(ctx: _Ctx) -> _Mapped:
    """Sexo del anverso frente al de la MRZ."""
    front = ctx.evidence.sex.value if ctx.evidence.sex else None
    from_mrz = ctx.mrz.sex.value if ctx.mrz and ctx.mrz.sex else None
    raw = _mrz_raw_sex(ctx.mrz)
    unreadable = ctx.mrz is not None and raw not in _MRZ_SEX_CHARS
    front_sex_origin = ctx.evidence.sex.origin if ctx.evidence.sex else None
    fields = [ctx.declared_origin("front.sex", front_sex_origin)]
    if ctx.mrz is not None:
        origin = ctx.mrz_origin("mrz.sex")
        if unreadable:
            origin = origin.model_copy(update={
                "fallback": True,
                "note": f"carácter ilegible ({raw!r}); td1_parser lo sustituye por 'X'",
            })
        fields.append(origin)
    return _Mapped(
        evidence=CrossSexEvidence(sources=ctx.sources("CROSS_SEX"), front_value=front,
                                  mrz_value=from_mrz, mrz_raw_char=raw),
        fields=tuple(fields),
        failure_rules=[
            (FailureCode.CROSS_SEX_UNREADABLE, unreadable),
            (FailureCode.CROSS_SEX_MISMATCH, not unreadable),
        ],
        cause_rules=ctx.mrz_dependency_causes("CROSS_SEX"),
    )


def _cross_birthdate(ctx: _Ctx) -> _Mapped:
    """Nacimiento de la MRZ entre las fechas impresas en el anverso."""
    mrz_iso = DecisionModel.mrz_birth_to_iso(ctx.mrz.birth_date) if ctx.mrz else None
    # Solo las impresas: las deducidas de un patrón MRZ en el anverso son de la MRZ.
    front_iso = DecisionModel.front_dates_to_iso(ctx.front_fields)
    from_mrz_pattern = ctx.front_fields.get("dates_from_mrz_pattern") or []
    front_origin = ctx.front_field("front.dates", "dates")
    if from_mrz_pattern:
        front_origin = front_origin.model_copy(update={
            "note": f"excluidas por venir de un patrón MRZ en el anverso: {from_mrz_pattern}",
        })
    fields = [front_origin]
    if ctx.mrz is not None:
        fields.insert(0, ctx.mrz_origin("mrz.birth_date"))
    return _Mapped(
        evidence=CrossBirthdateEvidence(sources=ctx.sources("CROSS_BIRTHDATE"),
                                        mrz_value=mrz_iso, front_dates=tuple(front_iso)),
        fields=tuple(fields),
        failure_rules=[(FailureCode.CROSS_BIRTHDATE_MISMATCH,
                        bool(mrz_iso and front_iso and mrz_iso not in front_iso))],
        cause_rules=ctx.mrz_dependency_causes("CROSS_BIRTHDATE"),
    )


def _occurrences(raw: object) -> tuple[Occurrence, ...]:
    """Apariciones del anverso en el formato del contrato."""
    occurrences = []
    for o in raw or []:
        if isinstance(o, dict) and o.get("value"):
            bbox = o.get("bbox")
            occurrences.append(Occurrence(
                value=o["value"],
                confidence=float(o.get("confidence") or 0.0),
                bbox=BBox(**bbox) if bbox else None,
            ))
    return tuple(occurrences)


def _front_nif(ctx: _Ctx) -> _Mapped:
    """Las apariciones del NIF en el anverso dicen lo mismo."""
    distinct = list(dict.fromkeys(DecisionModel.front_nif_occurrences(ctx.front_fields)))
    invalid = ctx.origin_invalid("FRONT_NIF_CONSISTENCY")
    return _Mapped(
        evidence=FrontNifConsistencyEvidence(
            sources=ctx.sources("FRONT_NIF_CONSISTENCY"),
            occurrences=_occurrences(ctx.front_fields.get("document_number_occurrences")),
            distinct_values=tuple(distinct),
        ),
        fields=(ctx.front_field("front.document_number_occurrences",
                                "document_number_occurrences"),),
        failure_rules=[(FailureCode.FRONT_NIF_INCONSISTENT, len(distinct) >= 2)],
        cause_rules=[
            (CauseCode.INVALID_COMPARISON_SOURCE, invalid),
            (CauseCode.FIELD_NOT_FOUND, not invalid),
        ],
    )


def _front_expiry(ctx: _Ctx) -> _Mapped:
    """La validez junto a su etiqueta coincide con el número compacto."""
    labeled, compact = DecisionModel.front_expiry_pair(ctx.front_fields)
    candidates = tuple(
        c.get("value") for c in (ctx.front_fields.get("compact_dates") or [])
        if isinstance(c, dict) and c.get("value")
    )
    ambiguous = bool(labeled) and len(candidates) > 1
    invalid = ctx.origin_invalid("FRONT_EXPIRY_CONSISTENCY")
    return _Mapped(
        evidence=FrontExpiryConsistencyEvidence(
            sources=ctx.sources("FRONT_EXPIRY_CONSISTENCY"),
            labeled_value=labeled, compact_value=compact, compact_candidates=candidates,
        ),
        fields=(ctx.front_field("front.dates_by_label.expiry_date", "dates_by_label"),
                ctx.front_field("front.compact_dates", "compact_dates")),
        failure_rules=[(FailureCode.FRONT_EXPIRY_INCONSISTENT,
                        bool(labeled and compact and labeled != compact))],
        cause_rules=[
            (CauseCode.INVALID_COMPARISON_SOURCE, invalid),
            (CauseCode.AMBIGUOUS_READING, not invalid and ambiguous),
            (CauseCode.FIELD_NOT_FOUND, not invalid and not ambiguous),
        ],
    )


def _front_support(ctx: _Ctx) -> _Mapped:
    """Las lecturas del soporte en el anverso dicen lo mismo."""
    occurrences = _occurrences(ctx.front_fields.get("support_number_occurrences"))
    accepted = DecisionModel.front_support_values(ctx.front_fields)
    distinct = list(dict.fromkeys(accepted))
    confusable = len(distinct) == 2 and DecisionModel.is_confusable_variation(*distinct)
    # Hay dos lecturas o más, pero el umbral de confianza deja menos de dos.
    discarded_by_confidence = len(occurrences) >= 2 and len(accepted) < 2
    invalid = ctx.origin_invalid("FRONT_SUPPORT_CONSISTENCY")
    return _Mapped(
        evidence=FrontSupportConsistencyEvidence(
            sources=ctx.sources("FRONT_SUPPORT_CONSISTENCY"),
            occurrences=occurrences, min_confidence=DecisionModel.SUPPORT_MIN_CONFIDENCE,
            accepted_values=tuple(accepted),
        ),
        fields=(ctx.front_field("front.support_number_occurrences",
                                "support_number_occurrences"),),
        failure_rules=[
            (FailureCode.FRONT_SUPPORT_CONFUSABLE, confusable),
            (FailureCode.FRONT_SUPPORT_INCONSISTENT, len(distinct) >= 2 and not confusable),
        ],
        cause_rules=[
            (CauseCode.INVALID_COMPARISON_SOURCE, invalid),
            (CauseCode.LOW_OCR_CONFIDENCE, not invalid and discarded_by_confidence),
            (CauseCode.FIELD_NOT_FOUND, not invalid and not discarded_by_confidence),
        ],
    )


_BUILDERS: dict[StepId, Callable[[_Ctx], _Mapped]] = {
    StepId.NIF_MOD23: _nif_mod23,
    StepId.CROSS_NIF: _cross_nif,
    StepId.MRZ_ICAO: _mrz_icao,
    StepId.DATES: _dates,
    StepId.CROSS_NAME: _cross_name,
    StepId.CROSS_SUPPORT: _cross_support,
    StepId.CROSS_SEX: _cross_sex,
    StepId.CROSS_BIRTHDATE: _cross_birthdate,
    StepId.FRONT_NIF_CONSISTENCY: _front_nif,
    StepId.FRONT_EXPIRY_CONSISTENCY: _front_expiry,
    StepId.FRONT_SUPPORT_CONSISTENCY: _front_support,
}


def adapt_verifications(
    result: dict,
    *,
    strict: bool | None = None,
    quality_marks: dict[str, ImageSide] | None = None,
) -> tuple[StepResult, ...]:
    """Las verificaciones de un resultado del pipeline como StepResult.

    `quality_marks` ({código: cara}) lo pasa el grafo cuando el filtro de calidad dejó
    verificaciones sin evaluar: salen con INSUFFICIENT_IMAGE_QUALITY.
    """
    ctx = _Ctx.from_result(result)
    marks = quality_marks or {}
    steps = []
    for v in result["validation_result"].verifications:
        try:
            step_id = StepId(v.code)
        except ValueError as exc:  # verificación nueva sin registrar en el contrato
            raise AdapterMappingError(
                f"verificación sin registrar en el contrato: {v.code}") from exc
        steps.append(run_step(step_id, _adapt_one, v, ctx, marks.get(v.code),
                              strict=strict, timed=False))
    return tuple(steps)


def _adapt_one(
    v: Verification,
    ctx: _Ctx,
    quality_side: ImageSide | None = None,
) -> StepOutcome:
    """Traduce una verificación: su estado, el motivo que casa con sus reglas y la evidencia."""
    step_id = StepId(v.code)
    mapped = _BUILDERS[step_id](ctx)
    if quality_side is not None:
        # La dejó sin evaluar el filtro de calidad, no el modelo de decisión: la causa viene dada.
        if v.passed is not None:
            raise AdapterMappingError(
                f"{step_id.value}: marcada por calidad pero passed={v.passed}")
        return StepOutcome(
            status=StepStatus.NOT_EVALUABLE,
            reason_code=CauseCode.INSUFFICIENT_IMAGE_QUALITY,
            evidence=mapped.evidence,
            provenance=Provenance(image=quality_side, fields=mapped.fields),
            detail=v.message,
        )

    status = status_from_passed(v.passed)
    code: ReasonCode | None = None
    if status is StepStatus.FAILED:
        code = _pick(step_id, "el fallo", mapped.failure_rules)
        if FAILURE_CODES[code].emitted_by_agent and code.value not in ctx.agent_reason_codes:
            raise AdapterMappingError(
                f"{step_id.value}: el código {code.value} es del módulo de decisión pero "
                f"este no lo ha emitido (reasons={sorted(ctx.agent_reason_codes)})"
            )
    elif status is StepStatus.NOT_EVALUABLE:
        code = _pick(step_id, "la no evaluación", mapped.cause_rules)

    return StepOutcome(
        status=status,
        reason_code=code,
        evidence=mapped.evidence,
        provenance=Provenance(image=_image_of(mapped.fields), fields=mapped.fields),
        detail=v.message,
    )


def _pick(step_id: StepId, what: str, rules: list[Rule]) -> ReasonCode:
    """El único motivo cuya regla se cumple; si no hay exactamente uno, error."""
    matches = [code for code, applies in rules if applies]
    if len(matches) != 1:
        raise AdapterMappingError(
            f"{step_id.value}: {what} casa con {len(matches)} reglas "
            f"({[m.value for m in matches]}); se exige exactamente una"
        )
    return matches[0]


def _image_of(fields: tuple[FieldOrigin, ...]) -> ImageSide:
    """Cara de la que salen los datos del paso."""
    sides = {_SIDE_OF_SOURCE.get(f.source) for f in fields}
    known = sides - {None}
    if known == {ImageSide.FRONT, ImageSide.BACK}:
        return ImageSide.BOTH
    if None in sides or not known:
        return ImageSide.UNKNOWN
    return known.pop()
