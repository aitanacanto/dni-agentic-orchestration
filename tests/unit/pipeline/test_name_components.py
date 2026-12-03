"""Nombre de pila y apellidos comparados por separado con la MRZ."""
from __future__ import annotations

import pytest

from src.contract import FailureCode, StepStatus
from src.mrz.td1_parser import _parse_td1_lines
from src.schemas import Decision
from src.validation.name_similarity import compare_name_component, compare_name_components
from tests.unit.pipeline.test_comparison_sources import _back, _front, _run
from tests.unit.pipeline.test_specimen_rules import MRZ_LINE1, MRZ_LINE2


class TestComponent:
    def test_accents_and_enye_match(self) -> None:
        result = compare_name_component("ESPAÑOLA ESPAÑOLA", "ESPANOLA ESPANOLA")
        assert result["status"] == "match"

    @pytest.mark.parametrize("front,mrz,status", [
        ("CARMEN", "CARMEN", "match"),
        ("ESPANOLA ESPANOLA", "ESPANOLA ESPANDLA", "fuzzy_match"),   # 1 carácter en 17
        ("CARMFN", "CARMEN", "weak_match"),                         # 1 carácter en 6
        ("JUAN", "CARMEN", "mismatch"),
        ("GARCIA LOPEZ", "ESPANOLA ESPANOLA", "mismatch"),
        (None, "CARMEN", "not_comparable"),
    ])
    def test_status_by_similarity(self, front, mrz, status) -> None:
        assert compare_name_component(front, mrz)["status"] == status

    def test_truncated_mrz_prefix_matches_only_when_line_is_full(self) -> None:
        assert compare_name_component("CARMENCITAMARIA", "CARMENCITAM",
                                      mrz_truncated=True)["status"] == "match"
        assert compare_name_component("CARMENCITAMARIA", "CARMENCITAM",
                                      mrz_truncated=False)["status"] != "match"


class TestComponents:
    def test_case_13_given_name_change_is_not_diluted(self) -> None:
        # Comparando el nombre completo daba 0,87 (coincidencia débil).
        r = compare_name_components("JUAN", "ESPAÑOLA ESPAÑOLA", "CARMEN", "ESPANOLA ESPANOLA")
        assert r["status"] == "mismatch"
        by = {c["component"]: c["status"] for c in r["components"]}
        assert by == {"nombre": "mismatch", "apellidos": "match"}

    def test_weak_when_all_similar_but_one_not_exact(self) -> None:
        r = compare_name_components("CARMFN", "ESPANOLA ESPANOLA", "CARMEN", "ESPANOLA ESPANOLA")
        assert r["status"] == "weak_match"

    def test_only_components_with_both_sides_are_compared(self) -> None:
        # La MRZ no trae nombre de pila: se contrastan solo los apellidos.
        r = compare_name_components("CARMEN", "ESPANOLA ESPANOLA", "", "ESPANOLA ESPANOLA")
        assert r["status"] == "match"

    def test_nothing_to_compare(self) -> None:
        result = compare_name_components(None, None, "CARMEN", "ESPANOLA")
        assert result["status"] == "not_comparable"


class TestEndToEnd:
    def test_given_name_change_is_mismatch(self) -> None:
        front = _front()
        front["name"] = "JUAN"
        vr, verifs, steps = _run(front, _back())
        assert verifs["CROSS_NAME"].passed is False and verifs["CROSS_NAME"].is_hard_rule
        assert vr.decision is Decision.INVALIDO
        codes = [r.code for r in vr.reasons]
        assert "MRZ_NAME_MISMATCH" in codes and "MRZ_NAME_WEAK_MATCH" not in codes
        assert steps["CROSS_NAME"].reason_code is FailureCode.MRZ_NAME_MISMATCH
        assert steps["CROSS_NAME"].conclusive is True
        assert "nombre de pila no coincide" in verifs["CROSS_NAME"].message

    def test_weak_match_keeps_the_hard_rule_but_is_inconclusive(self) -> None:
        front = _front()
        front["name"] = "CARMFN"
        vr, verifs, steps = _run(front, _back())
        # La regla de decisión no cambia: sigue siendo determinante.
        assert verifs["CROSS_NAME"].passed is False and verifs["CROSS_NAME"].is_hard_rule
        assert vr.decision is Decision.INVALIDO
        codes = [r.code for r in vr.reasons]
        assert "MRZ_NAME_WEAK_MATCH" in codes and "MRZ_NAME_MISMATCH" not in codes
        assert next(r.severity for r in vr.reasons if r.code == "MRZ_NAME_WEAK_MATCH") == "error"
        assert steps["CROSS_NAME"].status is StepStatus.FAILED
        assert steps["CROSS_NAME"].reason_code is FailureCode.MRZ_NAME_WEAK_MATCH
        assert steps["CROSS_NAME"].conclusive is False

    def test_truncated_mrz_name_passes(self) -> None:
        front = _front()
        front["name"] = "CARMENCITAMARIA"
        line3 = "ESPANOLA<ESPANOLA<<CARMENCITAM"
        assert len(line3) == 30
        vr, verifs, steps = _run(front, _back(), mrz=_parse_td1_lines(MRZ_LINE1, MRZ_LINE2, line3))
        assert verifs["CROSS_NAME"].passed is True
        comp = {c.component: c for c in steps["CROSS_NAME"].evidence.components}
        assert comp["nombre"].truncated is True
        assert "la MRZ lo trunca" in verifs["CROSS_NAME"].message

    def test_verification_and_reason_use_the_same_comparison(self) -> None:
        """El motivo sale de la misma comparación que la verificación, no de los campos
        fusionados, así que no pueden contradecirse."""
        for name in ("CARMEN", "CARMFN", "JUAN"):
            front = _front()
            front["name"] = name
            vr, verifs, _ = _run(front, _back())
            failed = verifs["CROSS_NAME"].passed is False
            has_reason = any(r.code in ("MRZ_NAME_MISMATCH", "MRZ_NAME_WEAK_MATCH")
                             for r in vr.reasons)
            assert failed == has_reason, name
