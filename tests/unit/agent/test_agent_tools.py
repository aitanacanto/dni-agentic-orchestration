"""Catálogo de herramientas del agente (src/agentic/tools.py). Sin PaddleOCR: el
OCR del recorte es un doble."""
from __future__ import annotations

import pytest

from src.agentic import tools
from src.agentic.policy import RECOVER
from src.agentic.tools import ORDEN_FIJO, catalogo
from src.contract import CauseCode, StepId, StepStatus
from tests.helpers import SexEvidence, word

TALL = 60  # altura de un valor en el recorte: por encima del mínimo de valor


ESP = word("ESP", 522, 330, 575, 357)  # ancla de posición del layout 4.0


def _ocr_por_campo(crop, params):
    """Recorte del sexo (ampliado x3), de los apellidos (banda alta) o del nombre."""
    if params.upscale == 3.0:
        return [("F", (10, 10, 60, 10 + 3 * TALL))]
    if crop.shape[0] > 60:
        return [("GARCIA LOPEZ", (5, 5, 300, 5 + TALL))]
    return [("CARMEN", (5, 0, 200, TALL))]


def _state(path, *, name=None, surnames=None, sex=None, below=(), intentos=()):
    """Estado del grafo con lo que leen las herramientas del anverso."""
    return {
        "front_path": path,
        "front": {"fields": {"name": name, "surnames": surnames,
                             "field_origins": {"document_number": "anverso_ocr"}},
                  "words": [ESP]},
        "evidence": SexEvidence(sex),
        "quality_below": frozenset(below),
        "intentos": list(intentos),
    }


@pytest.fixture
def cat():
    """El catálogo de herramientas con el OCR simulado por campo."""
    return catalogo(_ocr_por_campo)


class TestCatalogo:
    def test_registered_in_fixed_order(self, cat) -> None:
        assert tuple(cat) == ORDEN_FIJO == ("releer_nombre", "releer_sexo", "releer_validez",
                                            "releer_nif")

    def test_each_tool_declares_what_it_covers_and_its_measured_cost(self, cat) -> None:
        assert cat["releer_nombre"].verificaciones == ("CROSS_NAME",)
        assert cat["releer_sexo"].verificaciones == ("CROSS_SEX",)
        assert cat["releer_validez"].verificaciones == ("FRONT_EXPIRY_CONSISTENCY",)
        assert cat["releer_nif"].verificaciones == ("FRONT_NIF_CONSISTENCY",)
        for h in cat.values():
            assert h.cara == "front"
            assert h.descripcion and "\n" not in h.descripcion
            # Una cifra solo si dice de qué medición sale; si no, sin medir.
            if h.coste_ms is None:
                assert h.coste_origen == tools.PENDIENTE_DE_MEDIR
            else:
                assert h.coste_ms > 0 and h.coste_origen
                assert h.coste_origen != tools.PENDIENTE_DE_MEDIR

    def test_every_covered_verification_is_mapped_from_its_fields(self, cat) -> None:
        cubiertas = {v for h in cat.values() for v in h.verificaciones}
        assert cubiertas <= set(tools.CAMPO_VERIFICACION.values())


class TestPrecondicion:
    def test_applicable_with_front_above_threshold_empty_field_and_no_attempt(self, cat, blank):
        assert cat["releer_nombre"].aplicable(_state(blank))
        assert cat["releer_sexo"].aplicable(_state(blank))

    def test_front_below_threshold_blocks_every_tool(self, cat, blank) -> None:
        assert not any(h.aplicable(_state(blank, below={"front"})) for h in cat.values())

    def test_back_below_threshold_does_not_block_front_tools(self, cat, blank) -> None:
        s = _state(blank, below={"back"})
        assert cat["releer_nombre"].aplicable(s) and cat["releer_sexo"].aplicable(s)

    def test_one_attempt_per_tool(self, cat, blank) -> None:
        s = _state(blank, intentos=["releer_sexo"])
        assert not cat["releer_sexo"].aplicable(s) and cat["releer_nombre"].aplicable(s)

    def test_field_already_read_is_not_reread(self, cat, blank) -> None:
        assert not cat["releer_sexo"].aplicable(_state(blank, sex="F"))
        assert not cat["releer_nombre"].aplicable(
            _state(blank, name="CARMEN", surnames="ESPAÑOLA ESPAÑOLA"))
        # Falta un componente: la herramienta es aplicable y solo relee ese.
        assert cat["releer_nombre"].aplicable(_state(blank, name="CARMEN"))

    def test_executing_a_non_applicable_tool_is_an_error(self, cat, blank) -> None:
        with pytest.raises(ValueError, match="no es aplicable"):
            cat["releer_sexo"].ejecutar(_state(blank, sex="F"))


class TestEjecucion:
    def test_name_tool_recovers_both_components_with_declared_origin(self, cat, blank):
        e = cat["releer_nombre"].ejecutar(_state(blank))
        assert [p.step_id for p in e.pasos] == [StepId.FIELD_REREAD] * 2
        assert [p.evidence.field for p in e.pasos] == ["given_name", "surnames"]
        assert e.incorporado == {"given_name": ("CARMEN", "relectura_posicion"),
                                 "surnames": ("GARCIA LOPEZ", "relectura_posicion")}
        assert e.campos_anverso["name"] == "CARMEN"
        assert e.campos_anverso["surnames"] == "GARCIA LOPEZ"
        assert e.campos_anverso["field_origins"] == {
            "document_number": "anverso_ocr", "name": "anverso_ocr", "surnames": "anverso_ocr"}
        assert [r["target"] for r in e.registro] == ["given_name", "surnames"]

    def test_only_the_missing_component_is_reread(self, cat, blank) -> None:
        e = cat["releer_nombre"].ejecutar(_state(blank, name="CARMEN"))
        assert [p.evidence.field for p in e.pasos] == ["surnames"]
        assert e.campos_anverso["name"] == "CARMEN"

    def test_sex_goes_to_the_evidence_not_to_the_front_fields(self, cat, blank) -> None:
        e = cat["releer_sexo"].ejecutar(_state(blank))
        assert e.incorporado == {"sex": ("F", "relectura_posicion")}
        assert e.campos_anverso is None

    def test_nothing_read_is_not_evaluable_and_incorporates_nothing(self, blank) -> None:
        e = catalogo(lambda crop, params: [])["releer_sexo"].ejecutar(_state(blank))
        (p,) = e.pasos
        assert (p.status, p.reason_code) == (StepStatus.NOT_EVALUABLE, CauseCode.FIELD_NOT_FOUND)
        assert e.incorporado == {} and e.campos_anverso is None
        assert e.registro[0]["incorporated"] is False

    def test_two_readings_are_not_incorporated(self, blank) -> None:
        ambiguo = catalogo(lambda crop, params: [("CARMEN", (5, 0, 200, TALL)),
                                                 ("CARMEM", (6, 1, 201, TALL + 1))])
        e = ambiguo["releer_nombre"].ejecutar(_state(blank, surnames="GARCIA LOPEZ"))
        (p,) = e.pasos
        assert p.reason_code is CauseCode.AMBIGUOUS_READING
        assert e.incorporado == {} and e.campos_anverso is None


def test_same_result_as_the_recover_branch_of_c(monkeypatch, cat, blank) -> None:
    """La herramienta duplica la rama "recuperar" del nodo reread de B y C: con el
    mismo OCR, mismos pasos, mismo registro y misma incorporación."""
    from src.agentic.nodes import support_nodes
    monkeypatch.setattr(support_nodes, "paddle_ocr_fn", lambda engine=None: _ocr_por_campo)
    reread = support_nodes.make_support_nodes(pipeline=type("P", (), {"ocr": None})(),
                                              mode="conditional")["reread"]
    state = {**_state(blank), "reread_plan": [(f, RECOVER) for f in ("given_name", "surnames",
                                                                     "sex")]}
    c = reread(state)[0]
    n, s = cat["releer_nombre"].ejecutar(state), cat["releer_sexo"].ejecutar(state)

    def sin_tiempo(x):
        """El paso o la entrada del registro sin su tiempo."""
        return x.model_dump(exclude={"duration_ms"}) if hasattr(x, "model_dump") else \
            {k: v for k, v in x.items() if k != "duration_ms"}

    assert [sin_tiempo(p) for p in c["support_steps"]] == \
        [sin_tiempo(p) for p in n.pasos + s.pasos]
    assert [sin_tiempo(r) for r in c["support_log"]] == \
        [sin_tiempo(r) for r in n.registro + s.registro]
    assert c["reread_injected"] == {**n.incorporado, **s.incorporado}
    assert c["front"]["fields"] == n.campos_anverso
