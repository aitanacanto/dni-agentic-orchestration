"""Funciones de apoyo en el grafo: efecto del filtro, causa "calidad" en el contrato y
política de B y C. Sin OCR."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.agentic.policy import DISCARD, RECOVER, plan_reread
from src.agentic.quality_gate import VERIFICATIONS_BY_FACE, QualityMarkingModel, quality_marks
from src.contract import (
    CauseCode,
    ImageSide,
    StepId,
    StepStatus,
)
from src.contract.legacy_adapter import AdapterMappingError, adapt_verifications
from src.decision.decision_model import DecisionModel
from tests.helpers import SexEvidence
from tests.unit.pipeline.test_step_contract import _cross_nif_verification, _fake_result

ALL_CHECKS = {v.code for v in DecisionModel().build_verifications({}, {}, None, None, None)}


class TestQualityGate:
    def test_faces_cover_the_approved_rule(self) -> None:
        assert VERIFICATIONS_BY_FACE["front"] == ALL_CHECKS - {"MRZ_ICAO"}
        assert VERIFICATIONS_BY_FACE["back"] == {
            "MRZ_ICAO", "CROSS_NIF", "CROSS_NAME", "CROSS_SUPPORT", "CROSS_SEX", "CROSS_BIRTHDATE"}

    def test_marks_carry_the_face(self) -> None:
        marks = quality_marks({"front", "back"})
        assert marks["MRZ_ICAO"] is ImageSide.BACK
        assert marks["DATES"] is ImageSide.FRONT
        assert marks["CROSS_NAME"] is ImageSide.BOTH
        assert quality_marks(set()) == {}

    def test_agent_marks_only_the_face_below(self, monkeypatch) -> None:
        original = DecisionModel.build_verifications

        def all_passed(self, *a, **k):
            """Las verificaciones de siempre, todas superadas."""
            return [v.model_copy(update={"passed": True}) for v in original(self, *a, **k)]
        monkeypatch.setattr(DecisionModel, "build_verifications", all_passed)
        agent = QualityMarkingModel()
        agent.below = frozenset({"back"})
        got = {v.code: v for v in agent.build_verifications({}, {}, None, None, None)}
        for code, v in got.items():
            expected = None if code in VERIFICATIONS_BY_FACE["back"] else True
            assert v.passed is expected, code
        assert "por debajo del umbral" in got["MRZ_ICAO"].message

    def test_decision_function_is_the_same(self) -> None:
        decide = DecisionModel.decide_from_verifications
        assert QualityMarkingModel.decide_from_verifications is decide
        assert QualityMarkingModel.decide_full is DecisionModel.decide_full


class TestContractQualityCause:
    def test_marked_verification_is_not_evaluable_by_quality(self) -> None:
        result = _fake_result([_cross_nif_verification(None)], cross_doc={"status": "match"})
        (r,) = adapt_verifications(result, strict=True,
                                   quality_marks={"CROSS_NIF": ImageSide.FRONT})
        assert (r.status, r.reason_code) == (StepStatus.NOT_EVALUABLE,
                                             CauseCode.INSUFFICIENT_IMAGE_QUALITY)
        assert r.provenance.image is ImageSide.FRONT

    def test_a_mark_on_an_evaluated_verification_is_an_error(self) -> None:
        result = _fake_result([_cross_nif_verification(True)], cross_doc={"status": "match"})
        with pytest.raises(AdapterMappingError, match="marcada por calidad"):
            adapt_verifications(result, strict=True, quality_marks={"CROSS_NIF": ImageSide.BACK})


def _step(step_id: str, status: StepStatus, cause=None):
    """Lo que la política lee de un StepResult: paso, estado y causa."""
    return SimpleNamespace(step_id=StepId(step_id), status=status, reason_code=cause)


def _state(*, name=None, surnames=None, sex=None, below=(), name_step=None, sex_step=None,
           done=False):
    """Estado del grafo con lo que leen la política de B y C y el filtro de calidad."""
    ne_field = (StepStatus.NOT_EVALUABLE, CauseCode.FIELD_NOT_FOUND)
    return {
        "front": {"fields": {"name": name, "surnames": surnames}},
        "evidence": SexEvidence(sex),
        "quality_below": frozenset(below),
        "verification_steps": [_step("CROSS_NAME", *(name_step or ne_field)),
                               _step("CROSS_SEX", *(sex_step or ne_field))],
        "reread_done": done,
    }


class TestPolicy:
    def test_b_always_rereads_the_three_fields(self) -> None:
        plan, _ = plan_reread("always", _state(name="CARMEN", below={"front"}))
        assert plan == [("given_name", DISCARD), ("surnames", RECOVER), ("sex", RECOVER)]

    def test_c_rereads_only_fields_whose_check_lacks_the_field(self) -> None:
        plan, why = plan_reread("conditional", _state(
            sex_step=(StepStatus.PASSED, None), sex="F"))
        assert plan == [("given_name", RECOVER), ("surnames", RECOVER)]
        assert "CROSS_NAME" in why

    def test_c_never_rereads_when_the_front_is_below_quality(self) -> None:
        plan, why = plan_reread("conditional", _state(below={"front"}))
        assert plan == [] and "umbral" in why

    def test_c_quality_condition_is_about_the_front(self) -> None:
        plan, _ = plan_reread("conditional", _state(below={"back"}))
        assert [f for f, _ in plan] == ["given_name", "surnames", "sex"]

    def test_c_never_acts_on_a_failed_check(self) -> None:
        plan, _ = plan_reread("conditional", _state(
            name_step=(StepStatus.FAILED, None), sex_step=(StepStatus.PASSED, None), sex="F"))
        assert plan == []

    def test_c_ignores_other_not_evaluable_causes(self) -> None:
        dep = (StepStatus.NOT_EVALUABLE, CauseCode.DEPENDENCY_NOT_EVALUABLE)
        plan, _ = plan_reread("conditional", _state(name_step=dep, sex_step=dep))
        assert plan == []

    def test_one_attempt_per_field(self) -> None:
        for mode in ("always", "conditional"):
            assert plan_reread(mode, _state(done=True))[0] == []
