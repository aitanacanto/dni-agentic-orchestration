"""Tests del contrato de salida común (src/contract). Sin OCR ni imágenes."""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.contract import (
    FAILURE_CODES,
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
    run_step,
    status_from_passed,
)
from src.contract.evidence import (
    BBox,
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
    NifMod23Evidence,
    Occurrence,
)
from src.contract.legacy_adapter import AdapterMappingError, adapt_verifications
from src.decision.decision_model import DecisionModel
from src.schemas import Decision, DocumentEvidence, FieldEvidence, ValidationResult, Verification

REPO = Path(__file__).resolve().parents[3]


def agent_reason_codes() -> set[str]:
    """Reason codes que el módulo de decisión puede emitir: las constantes de texto del
    código de cada `Reason(...)` y `_reason(...)` de decision_model.py, escritas ahí o en
    la variable `code` de una función `*_reasons` (incluidas las que se eligen con una
    expresión condicional)."""
    import ast

    def results(node) -> set[str]:
        """Valores de texto que puede tomar una expresión."""
        # Solo los valores que puede tomar la expresión (no las de la condición).
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return {node.value}
        if isinstance(node, ast.IfExp):
            return results(node.body) | results(node.orelse)
        return set()

    tree = ast.parse((REPO / "src/decision/decision_model.py").read_text(encoding="utf-8"))
    codes = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = getattr(node.func, "id", None)
        if name == "Reason":
            for kw in node.keywords:
                if kw.arg == "code":
                    codes |= results(kw.value)
        elif name == "_reason" and node.args:
            codes |= results(node.args[0])
    reason_builders = [n for n in ast.walk(tree)
                       if isinstance(n, ast.FunctionDef) and n.name.endswith("_reasons")]
    for function in reason_builders:
        for node in ast.walk(function):
            if (isinstance(node, ast.Assign) and len(node.targets) == 1
                    and getattr(node.targets[0], "id", None) == "code"):
                codes |= results(node.value)
    return codes

PROV = Provenance(
    image=ImageSide.FRONT,
    fields=(FieldOrigin(field="document_number", source=FieldSource.FRONT_OCR,
                        engine="paddleocr", fallback=False),),
)
NIF_EV = NifMod23Evidence(nif_value="99999999R", format_ok=True, checksum_ok=True)


def _result(**overrides) -> StepResult:
    """StepResult válido de NIF_MOD23 con los cambios indicados."""
    data = dict(step_id=StepId.NIF_MOD23, kind=StepKind.CHECK, status=StepStatus.PASSED,
                evidence=NIF_EV, provenance=PROV)
    data.update(overrides)
    return StepResult(**data)


# Invariantes del modelo

class TestInvariants:
    @pytest.mark.parametrize("status", [StepStatus.FAILED, StepStatus.NOT_EVALUABLE,
                                        StepStatus.NOT_APPLICABLE])
    def test_reason_required_when_not_passed(self, status) -> None:
        with pytest.raises(ValidationError, match="motivo es obligatorio"):
            _result(status=status, reason_code=None)

    def test_passed_has_no_reason(self) -> None:
        with pytest.raises(ValidationError, match="PASSED no lleva motivo"):
            _result(reason_code=FailureCode.NIF_CHECKSUM_FAIL)

    def test_failed_rejects_cause_code(self) -> None:
        """'No he podido determinarlo' nunca puede expresarse como FAILED."""
        with pytest.raises(ValidationError, match="NOT_EVALUABLE"):
            _result(status=StepStatus.FAILED, reason_code=CauseCode.FIELD_NOT_FOUND)

    def test_failed_code_must_belong_to_step(self) -> None:
        with pytest.raises(ValidationError, match="pertenece a CROSS_SEX"):
            _result(status=StepStatus.FAILED, reason_code=FailureCode.CROSS_SEX_MISMATCH)

    def test_not_evaluable_rejects_failure_code_and_na_cause(self) -> None:
        for code in (FailureCode.NIF_MISSING, CauseCode.VERSION_NOT_APPLICABLE):
            with pytest.raises(ValidationError, match="NOT_EVALUABLE exige"):
                _result(status=StepStatus.NOT_EVALUABLE, reason_code=code)

    def test_not_applicable_only_accepts_na_causes(self) -> None:
        with pytest.raises(ValidationError, match="NOT_APPLICABLE exige"):
            _result(status=StepStatus.NOT_APPLICABLE, reason_code=CauseCode.FIELD_NOT_FOUND)
        r = _result(status=StepStatus.NOT_APPLICABLE, reason_code=CauseCode.VERSION_NOT_APPLICABLE)
        assert r.conclusive is None

    def test_conclusive_is_derived_from_registry(self) -> None:
        assert _result(status=StepStatus.FAILED,
                       reason_code=FailureCode.NIF_CHECKSUM_FAIL).conclusive is True
        assert _result(status=StepStatus.FAILED,
                       reason_code=FailureCode.NIF_MISSING).conclusive is False
        assert _result().conclusive is None

    def test_conclusive_cannot_be_forged(self) -> None:
        with pytest.raises(ValidationError, match="conclusive"):
            _result(status=StepStatus.FAILED, reason_code=FailureCode.NIF_MISSING, conclusive=True)

    @pytest.mark.parametrize("status,code", [(StepStatus.PASSED, None),
                                             (StepStatus.FAILED, FailureCode.NIF_CHECKSUM_FAIL)])
    def test_conclusive_results_need_evidence(self, status, code) -> None:
        with pytest.raises(ValidationError, match="debe llevar evidencia"):
            _result(status=status, reason_code=code, evidence=None)

    def test_not_evaluable_may_omit_evidence(self) -> None:
        r = _result(status=StepStatus.NOT_EVALUABLE, reason_code=CauseCode.INTERNAL_ERROR,
                    evidence=None)
        assert r.evidence is None

    def test_evidence_step_id_must_match(self) -> None:
        with pytest.raises(ValidationError, match="la evidencia es de CROSS_SEX"):
            _result(evidence=CrossSexEvidence(front_value="F", mrz_value="F", mrz_raw_char="F"))

    def test_kind_must_match_registry(self) -> None:
        with pytest.raises(ValidationError, match="es de tipo"):
            _result(kind=StepKind.SUPPORT)

    def test_region_requires_method(self) -> None:
        with pytest.raises(ValidationError, match="método"):
            Provenance(image=ImageSide.FRONT, region=BBox(x_min=0, y_min=0, x_max=1, y_max=1))

    def test_unknown_step_id_rejected(self) -> None:
        with pytest.raises(ValidationError):
            _result(step_id="DOCUMENT_TYPE")

    def test_only_quality_and_reread_are_support_steps(self) -> None:
        from src.contract import STEP_KINDS
        assert {s for s, k in STEP_KINDS.items() if k is StepKind.SUPPORT} == {
            StepId.IMAGE_QUALITY, StepId.FIELD_REREAD}

    def test_inconclusive_failure_codes_are_fixed(self) -> None:
        """Lista cerrada de fallos heredados que en realidad son 'no he podido'.

        Si esta lista cambia, el cambio tiene que ser deliberado: añadir aquí un
        código es aceptar otro FAILED que no es un negativo concluyente.
        """
        inconclusive = {c for c, info in FAILURE_CODES.items() if not info.conclusive}
        assert inconclusive == {
            FailureCode.NIF_MISSING,
            FailureCode.CROSS_NIF_NOT_COMPARABLE,
            # BACK_DNI_OCR_DEGRADATION no está: el rescate de CROSS_NIF no puede dejarla
            # fallida.
            FailureCode.NO_MRZ_PARSED,
            FailureCode.DATES_MISSING,
            FailureCode.CROSS_SEX_UNREADABLE,
            FailureCode.FRONT_SUPPORT_CONFUSABLE,
            # Coincidencia débil del nombre: determinante en el módulo de decisión, pero
            # no prueba una manipulación.
            FailureCode.MRZ_NAME_WEAK_MATCH,
        }
        # Filtro de calidad: quedar bajo el umbral es un resultado medido, no un
        # "no he podido". Si falta la métrica, el paso es NOT_EVALUABLE.
        assert FAILURE_CODES[FailureCode.IMAGE_QUALITY_BELOW_THRESHOLD].conclusive
        # Relectura: nunca FAILED (no encontrar nada no es un negativo
        # concluyente), así que no tiene códigos de fallo.
        assert not [c for c, i in FAILURE_CODES.items() if i.step_id is StepId.FIELD_REREAD]

    def test_every_failure_code_is_registered(self) -> None:
        assert set(FAILURE_CODES) == set(FailureCode)

    def test_agent_codes_exist_in_source(self) -> None:
        """Los códigos marcados como emitidos por el módulo de decisión existen tal cual en
        decision_model.py; NIF_MISSING lo emite el adaptador cuando no hay NIF."""
        emitted = agent_reason_codes()
        for code, info in FAILURE_CODES.items():
            assert (code.value in emitted) == info.emitted_by_agent, code
        adapter_src = (REPO / "src/contract/legacy_adapter.py").read_text(encoding="utf-8")
        assert "FailureCode.NIF_MISSING" in adapter_src


# Inmutabilidad y JSON

_ALL_EVIDENCE = [
    (StepId.NIF_MOD23, NIF_EV),
    (StepId.CROSS_NIF, CrossNifEvidence(cross_status="match", front_value="99999999R",
                                        back_value="99999999R", mrz_document_check_ok=True)),
    (StepId.MRZ_ICAO, MrzIcaoEvidence(
        mrz_parsed=True, valid_score=75, line1_source="reconstructed",
        check_digits=MrzCheckDigits(document_number=True, birth_date=False,
                                    expiry_date=True, composite=True))),
    (StepId.DATES, DatesEvidence(birth_date="1980-01-01", issue_date="2021-06-02",
                                 expiry_date="2031-06-02", expiry_notes=("nota",))),
    (StepId.CROSS_NAME, CrossNameEvidence(cross_status="fuzzy_match", score=0.9312,
                                          front_value="CARMEN", mrz_value="CARMEN",
                                          partial_comparison=True)),
    (StepId.CROSS_SUPPORT, CrossSupportEvidence(front_value="CAA000000", mrz_value="CAA000000")),
    (StepId.CROSS_SEX, CrossSexEvidence(front_value="F", mrz_value="F", mrz_raw_char="F")),
    (StepId.CROSS_BIRTHDATE, CrossBirthdateEvidence(mrz_value="1980-01-01",
                                                    front_dates=("1980-01-01", "2031-06-02"))),
    (StepId.FRONT_NIF_CONSISTENCY, FrontNifConsistencyEvidence(
        occurrences=(Occurrence(value="99999999R", confidence=0.99871234,
                                bbox=BBox(x_min=10.5, y_min=20.25, x_max=30.125, y_max=40.0)),
                     Occurrence(value="99999999R", confidence=1.0, bbox=None)),
        distinct_values=("99999999R",))),
    (StepId.FRONT_EXPIRY_CONSISTENCY, FrontExpiryConsistencyEvidence(
        labeled_value="020631", compact_value="020631", compact_candidates=("020631",))),
    (StepId.FRONT_SUPPORT_CONSISTENCY, FrontSupportConsistencyEvidence(
        occurrences=(Occurrence(value="CAA000000", confidence=0.97),), min_confidence=0.85,
        accepted_values=("CAA000000",))),
]


class TestImmutabilityAndJson:
    def test_assignment_is_rejected(self) -> None:
        r = _result()
        with pytest.raises(ValidationError):
            r.status = StepStatus.FAILED  # type: ignore[misc]
        with pytest.raises(ValidationError):
            r.evidence.nif_value = "X"  # type: ignore[union-attr,misc]
        with pytest.raises(ValidationError):
            r.provenance.attempt = 3  # type: ignore[misc]

    def test_nested_containers_are_immutable(self) -> None:
        r = _result()
        assert isinstance(r.provenance.fields, tuple)
        with pytest.raises(AttributeError):
            r.provenance.fields.append(None)  # type: ignore[attr-defined]

    def test_rereading_produces_a_new_result(self) -> None:
        r = _result()
        r2 = r.model_copy(update={"provenance": PROV.model_copy(update={"attempt": 1})})
        assert r.provenance.attempt == 0 and r2.provenance.attempt == 1

    @pytest.mark.parametrize("step_id,evidence", _ALL_EVIDENCE,
                             ids=lambda x: getattr(x, "value", ""))
    def test_json_round_trip_per_evidence_type(self, step_id, evidence) -> None:
        r = StepResult(step_id=step_id, kind=StepKind.CHECK, status=StepStatus.PASSED,
                       evidence=evidence, provenance=PROV, detail="ok", duration_ms=12.345)
        back = StepResult.model_validate_json(r.model_dump_json())
        assert back == r
        assert type(back.evidence) is type(evidence)
        assert back.model_dump_json() == r.model_dump_json()

    def test_json_round_trip_failed_and_not_evaluable(self) -> None:
        for r in (
            _result(status=StepStatus.FAILED, reason_code=FailureCode.NIF_MISSING),
            _result(status=StepStatus.NOT_EVALUABLE, reason_code=CauseCode.LOW_OCR_CONFIDENCE,
                    evidence=None, detail="traceback..."),
            _result(status=StepStatus.NOT_APPLICABLE,
                    reason_code=CauseCode.VERSION_NOT_APPLICABLE, evidence=None),
        ):
            back = StepResult.model_validate_json(r.model_dump_json())
            assert back == r
            assert type(back.reason_code) is type(r.reason_code)


# Envoltorio

def _ok_step(delay: float = 0.0) -> StepOutcome:
    """Paso que se supera, opcionalmente después de una espera."""
    if delay:
        time.sleep(delay)
    return StepOutcome(status=StepStatus.PASSED, evidence=NIF_EV, provenance=PROV)


def _boom() -> StepOutcome:
    """Paso que lanza una excepción inesperada."""
    raise RuntimeError("fallo inesperado del paso")


class TestEnvelope:
    def test_measures_duration(self) -> None:
        r = run_step(StepId.NIF_MOD23, _ok_step, 0.05)
        assert r.status is StepStatus.PASSED
        assert r.duration_ms is not None and r.duration_ms >= 45.0

    def test_untimed_leaves_duration_empty(self) -> None:
        assert run_step(StepId.NIF_MOD23, _ok_step, timed=False).duration_ms is None

    def test_kind_comes_from_registry(self) -> None:
        assert run_step(StepId.NIF_MOD23, _ok_step).kind is StepKind.CHECK

    def test_exception_becomes_not_evaluable_in_normal_mode(self) -> None:
        r = run_step(StepId.NIF_MOD23, _boom, strict=False)
        assert r.status is StepStatus.NOT_EVALUABLE
        assert r.reason_code is CauseCode.INTERNAL_ERROR
        assert r.evidence is None
        assert "Traceback" in r.detail and "fallo inesperado del paso" in r.detail
        assert r.duration_ms is not None

    def test_strict_mode_reraises(self) -> None:
        with pytest.raises(RuntimeError, match="fallo inesperado"):
            run_step(StepId.NIF_MOD23, _boom, strict=True)

    def test_strict_mode_from_env(self, monkeypatch) -> None:
        monkeypatch.setenv("STEP_CONTRACT_STRICT", "1")
        with pytest.raises(RuntimeError):
            run_step(StepId.NIF_MOD23, _boom)
        monkeypatch.setenv("STEP_CONTRACT_STRICT", "0")
        assert run_step(StepId.NIF_MOD23, _boom).reason_code is CauseCode.INTERNAL_ERROR

    def test_contract_violation_by_step_is_captured(self) -> None:
        """Un paso que devuelve evidencia de otro paso es un error interno."""
        def wrong_evidence() -> StepOutcome:
            """Paso de NIF que devuelve la evidencia de otro paso."""
            return StepOutcome(status=StepStatus.PASSED, provenance=PROV,
                               evidence=CrossSexEvidence(front_value="F", mrz_value="F",
                                                         mrz_raw_char="F"))
        with pytest.raises(ValidationError):
            run_step(StepId.NIF_MOD23, wrong_evidence, strict=True)
        r = run_step(StepId.NIF_MOD23, wrong_evidence, strict=False)
        assert r.reason_code is CauseCode.INTERNAL_ERROR

    def test_non_outcome_return_is_captured(self) -> None:
        r = run_step(StepId.NIF_MOD23, lambda: {"status": "passed"}, strict=False)
        assert r.reason_code is CauseCode.INTERNAL_ERROR


# Correspondencia con el módulo de decisión (sin cambiar su lógica)

def _agent_verifications(**passed: bool | None) -> list[Verification]:
    """Las 11 verificaciones reales del módulo de decisión (pesos y flags de verdad), todas
    NO EVALUABLES salvo las indicadas."""
    base = DecisionModel().build_verifications({}, {}, None, None, None)
    return [v.model_copy(update={"passed": passed.get(v.code)}) for v in base]


class TestVerificationStatusMapping:
    def test_status_mapping_round_trip(self) -> None:
        for p in (True, False, None):
            assert passed_from_status(status_from_passed(p)) is p
        assert passed_from_status(StepStatus.NOT_APPLICABLE) is None

    def test_not_applicable_counts_as_not_evaluable_in_score(self) -> None:
        agent = DecisionModel()
        base = {"NIF_MOD23": True, "CROSS_NIF": True, "MRZ_ICAO": True, "DATES": True,
                "CROSS_NAME": True}
        results = {}
        for status in (StepStatus.NOT_APPLICABLE, StepStatus.NOT_EVALUABLE, StepStatus.FAILED):
            vs = _agent_verifications(**base, CROSS_SEX=passed_from_status(status))
            results[status] = agent.decide_from_verifications(vs)
        assert results[StepStatus.NOT_APPLICABLE] == results[StepStatus.NOT_EVALUABLE]
        assert results[StepStatus.NOT_APPLICABLE] != results[StepStatus.FAILED]


class TestLowCoverage:
    """Cobertura mínima.

    Las verificaciones NO EVALUABLES salen del numerador y del denominador del score,
    así que el score solo mide lo comprobado. Sin la regla de cobertura, los escenarios
    siguientes darían VALIDO con score 1,0; con ella quedan en REVISION_MANUAL.
    """

    CORE_TRUE = {c: True for c in DecisionModel.CORE_VERIFICATIONS}

    def test_only_mrz_icao_checked_is_not_valido(self) -> None:
        decision, score, mode = DecisionModel().decide_from_verifications(
            _agent_verifications(MRZ_ICAO=True))
        assert (decision, score, mode) == (
            Decision.REVISION_MANUAL, 1.0, "insufficient_coverage")

    def test_two_checks_is_not_valido(self) -> None:
        decision, _, mode = DecisionModel().decide_from_verifications(
            _agent_verifications(NIF_MOD23=True, MRZ_ICAO=True))
        assert (decision, mode) == (Decision.REVISION_MANUAL, "insufficient_coverage")

    def test_the_four_never_none_checks_is_not_valido(self) -> None:
        """Antes, el mínimo alcanzable: NIF_MOD23, CROSS_NIF, MRZ_ICAO y DATES
        superadas y las otras 7 sin evaluar daban VALIDO."""
        decision, _, mode = DecisionModel().decide_from_verifications(
            _agent_verifications(NIF_MOD23=True, CROSS_NIF=True, MRZ_ICAO=True, DATES=True))
        assert (decision, mode) == (Decision.REVISION_MANUAL, "insufficient_coverage")

    @pytest.mark.parametrize("missing", DecisionModel.CORE_VERIFICATIONS)
    def test_any_single_missing_core_blocks_valido(self, missing) -> None:
        passed = {**self.CORE_TRUE, missing: None}
        decision, _, mode = DecisionModel().decide_from_verifications(
            _agent_verifications(**passed))
        assert (decision, mode) == (Decision.REVISION_MANUAL, "insufficient_coverage")

    def test_all_core_evaluated_without_front_redundancies_is_valido(self) -> None:
        # Las tres redundancias del anverso quedan fuera de la regla (paso 4).
        decision, score, mode = DecisionModel().decide_from_verifications(
            _agent_verifications(**self.CORE_TRUE))
        assert (decision, score, mode) == (Decision.VALIDO, 1.0, "weighted_score")

    def test_hard_failure_still_wins(self) -> None:
        decision, _, mode = DecisionModel().decide_from_verifications(
            _agent_verifications(NIF_MOD23=False, MRZ_ICAO=True))
        assert (decision, mode) == (Decision.INVALIDO, "hard_rule_failure")

    def test_no_verification_evaluated(self) -> None:
        """Sin ninguna verificación evaluada: revisión manual, no INVALIDO. La ausencia
        total de evidencia no es evidencia en contra."""
        decision, score, mode = DecisionModel().decide_from_verifications(
            _agent_verifications())
        assert (decision, score, mode) == (Decision.REVISION_MANUAL, 0.0, "insufficient_coverage")


# Adaptador: mapeo estricto (sin OCR)

def _fake_result(verifications: list[Verification], *, cross_doc: dict,
                 reasons: tuple[str, ...] = ()) -> dict:
    """Resultado del pipeline con las verificaciones indicadas y lo mínimo alrededor."""
    from src.schemas import Reason
    ev = DocumentEvidence(
        document_number=FieldEvidence(value="99999999R", checksum_ok=True),
        surname_1=FieldEvidence(), surname_2=FieldEvidence(), given_names=FieldEvidence(),
        birth_date=FieldEvidence(), expiry_date=FieldEvidence(), sex=FieldEvidence(),
        nationality=FieldEvidence(),
    )
    vr = ValidationResult(
        decision=Decision.INVALIDO, confidence=0.0, evidence=ev, verifications=verifications,
        reasons=[Reason(code=c, severity="error", message="") for c in reasons],
        explanation="", model_versions={"ocr": "fake"},
    )
    return {
        "front": {"fields": {"document_number": "99999999R"}, "clean_text": ""},
        "back": {"image_path": "back.jpg", "fields": {}},
        "merged_fields": {"document_number": "99999999R"},
        "validation": {"cross_validation": {"document_number": cross_doc}},
        "validation_result": vr,
    }


def _cross_nif_verification(passed: bool | None) -> Verification:
    """Verificación CROSS_NIF con el resultado indicado."""
    return Verification(code="CROSS_NIF", name="x", weight=0.25, is_hard_rule=True,
                        passed=passed, message="m")


class TestAdapterStrictMapping:
    def test_unmappable_failure_raises_in_strict_mode(self) -> None:
        # CROSS_NIF fallida con estado "match": ninguna regla la explica.
        result = _fake_result([_cross_nif_verification(False)], cross_doc={"status": "match"})
        with pytest.raises(AdapterMappingError, match="exactamente una"):
            adapt_verifications(result, strict=True)

    def test_unmappable_failure_is_internal_error_in_normal_mode(self) -> None:
        result = _fake_result([_cross_nif_verification(False)], cross_doc={"status": "match"})
        (r,) = adapt_verifications(result, strict=False)
        assert r.status is StepStatus.NOT_EVALUABLE
        assert r.reason_code is CauseCode.INTERNAL_ERROR
        assert "AdapterMappingError" in r.detail

    def test_agent_code_not_emitted_by_agent_raises(self) -> None:
        # Estado "mismatch" -> CROSS_DOCNUM_MISMATCH, pero el módulo de decisión no lo emitió.
        result = _fake_result([_cross_nif_verification(False)], cross_doc={"status": "mismatch"})
        with pytest.raises(AdapterMappingError, match="no lo ha emitido"):
            adapt_verifications(result, strict=True)

    def test_agent_code_emitted_maps(self) -> None:
        result = _fake_result([_cross_nif_verification(False)], cross_doc={"status": "mismatch"},
                              reasons=("CROSS_DOCNUM_MISMATCH",))
        (r,) = adapt_verifications(result, strict=True)
        assert (r.status, r.reason_code, r.conclusive) == (
            StepStatus.FAILED, FailureCode.CROSS_DOCNUM_MISMATCH, True)
        assert r.duration_ms is None

    def test_unregistered_verification_always_raises(self) -> None:
        v = Verification(code="NEW_CHECK", name="x", weight=0.1, is_hard_rule=False,
                         passed=True, message="m")
        result = _fake_result([v], cross_doc={"status": "match"})
        with pytest.raises(AdapterMappingError, match="sin registrar"):
            adapt_verifications(result, strict=False)
