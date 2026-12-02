"""Planificador de reglas del agente (src/agentic/planner.py). Sin OCR: el estado es
lo mínimo que leen las funciones (pasos, veredicto, campos y herramientas)."""
from __future__ import annotations

import itertools
import json
from types import SimpleNamespace

import pytest

from src.agentic import planner as P
from src.agentic.planner import (
    COMPLETAR_COBERTURA,
    D_MIN,
    NINGUNO,
    TERMINAR,
    VERIFICAR_ACEPTACION,
    Accion,
    Candidata,
    D,
    Hueco,
    Observacion,
    Perfil,
)
from src.agentic.policy import current_values, plan_reread
from src.agentic.tools import Ejecucion, Herramienta, catalogo
from src.contract import CauseCode, StepId, StepStatus

NE_CAMPO = (StepStatus.NOT_EVALUABLE, CauseCode.FIELD_NOT_FOUND)
OK = (StepStatus.PASSED, None)
ALL = ("NIF_MOD23", "MRZ_ICAO", "DATES", "CROSS_NIF", "CROSS_NAME", "CROSS_SUPPORT",
       "CROSS_SEX", "CROSS_BIRTHDATE", "FRONT_NIF_CONSISTENCY", "FRONT_EXPIRY_CONSISTENCY",
       "FRONT_SUPPORT_CONSISTENCY")
CON_ACEPTACION = Perfil("prueba", frozenset({COMPLETAR_COBERTURA, VERIFICAR_ACEPTACION}),
                        segun_veredicto=True,
                        herramientas=("releer_nombre", "releer_sexo", "releer_validez"))
SOLO_COBERTURA = Perfil("solo_cobertura", frozenset({COMPLETAR_COBERTURA}),
                        segun_veredicto=True, herramientas=("releer_nombre", "releer_sexo"))


def _step(step_id, status, cause=None):
    """Paso mínimo con lo que lee el planificador: verificación, estado y causa."""
    return SimpleNamespace(step_id=StepId(step_id), status=status, reason_code=cause)


def _state(decision="revision_manual", mode="insufficient_coverage", below=(), intentos=(),
           presupuesto=4, **overrides):
    """Estado del grafo con todas las verificaciones superadas salvo las indicadas."""
    statuses = {code: OK for code in ALL}
    statuses.update(overrides)
    return {
        "validation_result": SimpleNamespace(decision=SimpleNamespace(value=decision),
                                             decision_mode=mode),
        "verification_steps": [_step(c, *s) for c, s in statuses.items()],
        "quality_below": frozenset(below),
        "intentos": list(intentos),
        "presupuesto": presupuesto,
        # Datos personales que la observación nunca debe llevar.
        "front": {"fields": {"name": "CARMEN", "surnames": "ESPAÑOLA ESPAÑOLA",
                             "document_number": "99999999R",
                             "dates_by_label": {"expiry_date": "02/06/2031"}}},
    }


def _tool(nombre, verificaciones, coste):
    """Herramienta de prueba que cubre unas verificaciones con un coste dado."""
    return Herramienta(nombre=nombre, descripcion=f"herramienta {nombre}",
                       verificaciones=verificaciones, cara="front", coste_ms=coste,
                       coste_origen="results/prueba", dato_vacio=lambda s: True,
                       leer=lambda s: Ejecucion())


CATALOGO = {
    "releer_nombre": _tool("releer_nombre", ("CROSS_NAME",), 595.3),
    "releer_sexo": _tool("releer_sexo", ("CROSS_SEX",), 150.9),
    "releer_validez": _tool("releer_validez", ("FRONT_EXPIRY_CONSISTENCY",), 100.0),
}


class TestObjetivo:
    def test_invalid_by_hard_rule_has_no_objective(self) -> None:
        s = _state("invalido", "hard_rule_failure", CROSS_NAME=NE_CAMPO)
        assert P.objetivo(s, D) == NINGUNO

    def test_review_by_coverage_completes_coverage(self) -> None:
        assert P.objetivo(_state(CROSS_NAME=NE_CAMPO), D) == COMPLETAR_COBERTURA

    def test_valid_verifies_acceptance_only_if_the_profile_has_it(self) -> None:
        s = _state("valido", "weighted_score")
        assert P.objetivo(s, CON_ACEPTACION) == VERIFICAR_ACEPTACION
        assert P.objetivo(s, D) == VERIFICAR_ACEPTACION
        assert P.objetivo(s, SOLO_COBERTURA) == NINGUNO

    @pytest.mark.parametrize("decision,mode", [("revision_manual", "weighted_score"),
                                               ("revision_manual", "capped_at_review"),
                                               ("revision_manual", "missing_required_fields"),
                                               ("invalido", "weighted_score")])
    def test_any_other_case_has_no_objective(self, decision, mode) -> None:
        assert P.objetivo(_state(decision, mode, CROSS_NAME=NE_CAMPO), D) == NINGUNO

    def test_control_profile_uses_the_rule_of_c_whatever_the_verdict(self) -> None:
        s = _state("invalido", "hard_rule_failure", CROSS_NAME=NE_CAMPO)
        assert P.objetivo(s, D_MIN) == COMPLETAR_COBERTURA
        assert P.objetivo(_state("invalido", "hard_rule_failure"), D_MIN) == NINGUNO


class TestHuecos:
    def test_coverage_gaps_are_core_checks_without_field(self) -> None:
        s = _state(CROSS_NAME=NE_CAMPO, CROSS_SEX=NE_CAMPO, FRONT_EXPIRY_CONSISTENCY=NE_CAMPO)
        assert [h.verificacion for h in P.huecos(s, COMPLETAR_COBERTURA)] == \
            ["CROSS_NAME", "CROSS_SEX"]
        assert all(h.central for h in P.huecos(s, COMPLETAR_COBERTURA))

    def test_acceptance_gaps_are_front_redundancies(self) -> None:
        s = _state("valido", "weighted_score", FRONT_EXPIRY_CONSISTENCY=NE_CAMPO,
                   FRONT_NIF_CONSISTENCY=NE_CAMPO)
        hs = P.huecos(s, VERIFICAR_ACEPTACION)
        assert [h.verificacion for h in hs] == ["FRONT_NIF_CONSISTENCY",
                                                "FRONT_EXPIRY_CONSISTENCY"]
        assert not any(h.central for h in hs)

    def test_other_causes_and_failed_checks_are_not_gaps(self) -> None:
        s = _state(CROSS_NAME=(StepStatus.NOT_EVALUABLE, CauseCode.INSUFFICIENT_IMAGE_QUALITY),
                   CROSS_SEX=(StepStatus.NOT_EVALUABLE, CauseCode.DEPENDENCY_NOT_EVALUABLE),
                   CROSS_NIF=(StepStatus.FAILED, None))
        assert P.huecos(s, COMPLETAR_COBERTURA) == ()

    def test_no_objective_no_gaps(self) -> None:
        assert P.huecos(_state(CROSS_NAME=NE_CAMPO), NINGUNO) == ()


class TestCandidatas:
    def test_applicable_tools_that_cover_a_gap(self) -> None:
        s = _state(CROSS_SEX=NE_CAMPO)
        cs = P.candidatas(s, P.huecos(s, COMPLETAR_COBERTURA), CATALOGO, CON_ACEPTACION)
        assert [(c.nombre, c.cubre) for c in cs] == [("releer_sexo", ("CROSS_SEX",))]

    def test_tools_outside_the_profile_are_not_candidates(self) -> None:
        s = _state("valido", "weighted_score", FRONT_EXPIRY_CONSISTENCY=NE_CAMPO)
        assert P.candidatas(s, P.huecos(s, VERIFICAR_ACEPTACION), CATALOGO,
                            SOLO_COBERTURA) == ()

    def test_attempted_tools_and_faces_below_threshold_are_excluded(self) -> None:
        s = _state(CROSS_NAME=NE_CAMPO, CROSS_SEX=NE_CAMPO, intentos=["releer_sexo"])
        hs = P.huecos(s, COMPLETAR_COBERTURA)
        assert [c.nombre for c in P.candidatas(s, hs, CATALOGO, D)] == ["releer_nombre"]
        s = _state(CROSS_NAME=NE_CAMPO, below={"front"})
        assert P.candidatas(s, P.huecos(s, COMPLETAR_COBERTURA), CATALOGO, D) == ()


def _obs(huecos=(), candidatas=(), objetivo=COMPLETAR_COBERTURA, presupuesto=4):
    """Observación del agente con los huecos y las candidatas indicados."""
    return Observacion(iteracion=1, veredicto="revision_manual",
                       modo_decision="insufficient_coverage", objetivo=objetivo,
                       huecos=tuple(huecos), caras_bajo_umbral=(), candidatas=tuple(candidatas),
                       historial=(), presupuesto=presupuesto)


def _h(v, central=True):
    """Hueco por campo no encontrado."""
    return Hueco(v, "not_evaluable", "FIELD_NOT_FOUND", central)


def _c(nombre, cubre, coste):
    """Candidata que cubre unos huecos con un coste dado."""
    return Candidata(nombre, "", tuple(cubre), coste)


class TestSiguienteAccion:
    def test_core_gaps_before_redundancies_even_if_dearer(self) -> None:
        a = P.siguiente_accion(_obs(
            [_h("CROSS_NAME"), _h("FRONT_EXPIRY_CONSISTENCY", central=False)],
            [_c("releer_nombre", ["CROSS_NAME"], 595.3),
             _c("releer_validez", ["FRONT_EXPIRY_CONSISTENCY"], 10.0)]))
        assert (a.accion, a.objetivo_hueco) == ("releer_nombre", "CROSS_NAME")

    def test_then_the_cheapest(self) -> None:
        a = P.siguiente_accion(_obs([_h("CROSS_NAME"), _h("CROSS_SEX")],
                                    [_c("releer_nombre", ["CROSS_NAME"], 595.3),
                                     _c("releer_sexo", ["CROSS_SEX"], 150.9)]))
        assert (a.accion, a.objetivo_hueco, a.decidido_por) == ("releer_sexo", "CROSS_SEX",
                                                                P.REGLAS)

    def test_then_the_fixed_order(self) -> None:
        a = P.siguiente_accion(_obs([_h("CROSS_NAME"), _h("CROSS_SEX")],
                                    [_c("releer_nombre", ["CROSS_NAME"], 100.0),
                                     _c("releer_sexo", ["CROSS_SEX"], 100.0)]))
        assert a.accion == "releer_nombre"

    def test_unmeasured_cost_goes_after_measured_ones(self) -> None:
        a = P.siguiente_accion(_obs(
            [_h("FRONT_NIF_CONSISTENCY", central=False),
             _h("FRONT_EXPIRY_CONSISTENCY", central=False)],
            [_c("releer_validez", ["FRONT_EXPIRY_CONSISTENCY"], None),
             _c("releer_nif", ["FRONT_NIF_CONSISTENCY"], 900.0)]))
        assert a.accion == "releer_nif" and a.objetivo_hueco == "FRONT_NIF_CONSISTENCY"
        a = P.siguiente_accion(_obs([_h("FRONT_EXPIRY_CONSISTENCY", central=False)],
                                    [_c("releer_validez", ["FRONT_EXPIRY_CONSISTENCY"], None)]))
        assert "coste sin medir" in a.motivo

    def test_same_observation_same_action(self) -> None:
        obs = _obs([_h("CROSS_NAME"), _h("CROSS_SEX")],
                   [_c("releer_nombre", ["CROSS_NAME"], 595.3),
                    _c("releer_sexo", ["CROSS_SEX"], 150.9)])
        assert len({P.siguiente_accion(obs) for _ in range(20)}) == 1

    @pytest.mark.parametrize("obs,motivo", [
        (_obs([_h("CROSS_SEX")], [_c("releer_sexo", ["CROSS_SEX"], 1.0)], presupuesto=0),
         "presupuesto"),
        (_obs(objetivo=NINGUNO), "sin objetivo"),
        (_obs(), "no quedan huecos"),
        (_obs([_h("CROSS_SEX")]), "ninguna herramienta"),
    ])
    def test_terminates_with_its_reason(self, obs, motivo) -> None:
        a = P.siguiente_accion(obs)
        assert a.accion == TERMINAR and a.objetivo_hueco is None and motivo in a.motivo


class TestObservacion:
    def test_carries_codes_states_and_causes_never_personal_data(self) -> None:
        s = _state(CROSS_NAME=NE_CAMPO, CROSS_SEX=NE_CAMPO)
        obs = P.observar(s, CATALOGO, D)
        texto = json.dumps(P.como_dict(obs), ensure_ascii=False)
        for dato in ("CARMEN", "ESPAÑOLA", "99999999R", "02/06/2031", "2031"):
            assert dato not in texto
        assert obs.objetivo == COMPLETAR_COBERTURA and obs.presupuesto == 4
        assert [c.nombre for c in obs.candidatas] == ["releer_nombre", "releer_sexo"]

    def test_history_lists_what_each_action_gave(self) -> None:
        s = {**_state(CROSS_NAME=NE_CAMPO),
             "agent_log": [{"iteracion": 1, "accion": "releer_sexo"},
                           {"iteracion": 2, "accion": TERMINAR}],
             "support_log": [{"function": "IMAGE_QUALITY", "target": "front"},
                             {"target": "sex", "status": "passed", "cause": None,
                              "iteration": 1, "value": "F"}]}
        obs = P.observar(s, CATALOGO, D)
        assert obs.iteracion == 3
        assert obs.historial == (P.Intento(1, "releer_sexo", (("sex", "passed", None),)),)
        assert "\"F\"" not in json.dumps(P.como_dict(obs))


def test_log_entry_has_every_field_of_a_decision() -> None:
    obs = _obs([_h("CROSS_SEX")], [_c("releer_sexo", ["CROSS_SEX"], 150.9)])
    e = P.entrada_registro(obs, Accion("releer_sexo", "CROSS_SEX", "motivo"), 1.23456)
    assert set(e) >= {"iteracion", "veredicto_provisional", "objetivo", "huecos", "candidatas",
                      "accion", "decidido_por", "motivo", "duracion_ms"}
    assert e["candidatas"] == ["releer_sexo"] and e["duracion_ms"] == 1.235
    assert json.loads(json.dumps(e)) == e


class TestControlReproducesC:
    """D_min relee exactamente los campos que relee la política de C, en
    cualquier combinación de estados, campos y caras bajo el umbral. Es la parte
    lógica del criterio de aceptación; la otra es ejecutar los dos sistemas."""

    STATES = [NE_CAMPO, OK, (StepStatus.FAILED, None),
              (StepStatus.NOT_EVALUABLE, CauseCode.DEPENDENCY_NOT_EVALUABLE),
              (StepStatus.NOT_EVALUABLE, CauseCode.INSUFFICIENT_IMAGE_QUALITY)]

    @staticmethod
    def _campos_d_min(state) -> list[str]:
        """Campos que relee D_min, en orden, hasta terminar."""
        cat = catalogo(lambda crop, params: [])
        campos = {"releer_nombre": ("given_name", "surnames"), "releer_sexo": ("sex",)}
        state = {**state, "intentos": [], "agent_log": [], "support_log": []}
        leidos = []
        while True:
            a = P.siguiente_accion(P.observar(state, cat, D_MIN))
            if a.accion == TERMINAR:
                return leidos
            valores = current_values(state)
            leidos += [c for c in campos[a.accion] if not valores[c]]
            state = {**state, "intentos": state["intentos"] + [a.accion],
                     "presupuesto": state["presupuesto"] - 1,
                     "agent_log": state["agent_log"] + [{"iteracion": len(state["agent_log"]) + 1,
                                                         "accion": a.accion}]}

    def test_same_fields_as_the_policy_of_c(self) -> None:
        casos = 0
        for name_st, sex_st, name, surnames, sex, below, verdict in itertools.product(
                self.STATES, self.STATES, (None, "CARMEN"), (None, "GARCIA"), (None, "F"),
                ((), ("front",), ("back",)),
                (("revision_manual", "insufficient_coverage"), ("invalido", "hard_rule_failure"),
                 ("revision_manual", "weighted_score"))):
            s = _state(*verdict, below=below, CROSS_NAME=name_st, CROSS_SEX=sex_st)
            s["front"] = {"fields": {"name": name, "surnames": surnames}}
            s["evidence"] = SimpleNamespace(sex=SimpleNamespace(value=sex) if sex else None)
            esperado = [f for f, _ in plan_reread("conditional", s)[0]]
            assert sorted(self._campos_d_min(s)) == sorted(esperado), (name_st, sex_st, name,
                                                                       surnames, sex, below)
            casos += 1
        assert casos == 5 * 5 * 2 * 2 * 2 * 3 * 3


class TestAvisos:
    def _obs(self, s, perfil=D):
        """Observación del perfil indicado sobre ese estado."""
        return P.observar(s, CATALOGO, perfil)

    def test_acceptance_with_an_unchecked_redundancy_is_warned_with_its_cause(self) -> None:
        s = _state("valido", "weighted_score", FRONT_EXPIRY_CONSISTENCY=NE_CAMPO,
                   FRONT_SUPPORT_CONSISTENCY=(StepStatus.NOT_EVALUABLE,
                                              CauseCode.LOW_OCR_CONFIDENCE))
        avisos = P.avisos(s, self._obs(s))
        assert [(a["codigo"], a["verificacion"], a["causa"]) for a in avisos] == [
            (P.ACEPTADO_SIN_COMPROBAR, "FRONT_EXPIRY_CONSISTENCY", "FIELD_NOT_FOUND"),
            (P.ACEPTADO_SIN_COMPROBAR, "FRONT_SUPPORT_CONSISTENCY", "LOW_OCR_CONFIDENCE")]
        assert avisos[0]["texto"] == \
            "aceptado sin comprobar FRONT_EXPIRY_CONSISTENCY (FIELD_NOT_FOUND)"

    def test_nothing_to_warn_when_every_redundancy_was_checked(self) -> None:
        s = _state("valido", "weighted_score")
        assert P.avisos(s, self._obs(s)) == []

    def test_acceptance_warnings_need_the_acceptance_objective(self) -> None:
        s = _state("valido", "weighted_score", FRONT_EXPIRY_CONSISTENCY=NE_CAMPO)
        assert P.avisos(s, self._obs(s, SOLO_COBERTURA)) == []

    def test_face_below_threshold_asks_for_a_new_capture(self) -> None:
        q = (StepStatus.NOT_EVALUABLE, CauseCode.INSUFFICIENT_IMAGE_QUALITY)
        s = _state(below={"front"}, DATES=q, CROSS_NAME=q, FRONT_EXPIRY_CONSISTENCY=q)
        (a,) = P.avisos(s, self._obs(s))
        assert (a["codigo"], a["cara"], a["verificaciones"]) == (
            P.NUEVA_CAPTURA, "front", ["DATES", "CROSS_NAME"])
        assert a["texto"].startswith("nueva captura del anverso")

    def test_each_face_below_names_its_own_checks(self) -> None:
        q = (StepStatus.NOT_EVALUABLE, CauseCode.INSUFFICIENT_IMAGE_QUALITY)
        s = _state(below={"front", "back"}, MRZ_ICAO=q, DATES=q, CROSS_NAME=q)
        avisos = {a["cara"]: a["verificaciones"] for a in P.avisos(s, self._obs(s))}
        assert avisos == {"back": ["MRZ_ICAO", "CROSS_NAME"], "front": ["DATES", "CROSS_NAME"]}

    def test_no_new_capture_without_an_objective(self) -> None:
        q = (StepStatus.NOT_EVALUABLE, CauseCode.INSUFFICIENT_IMAGE_QUALITY)
        s = _state("invalido", "hard_rule_failure", below={"back"}, MRZ_ICAO=q)
        assert P.avisos(s, self._obs(s)) == []

    def test_warnings_never_carry_personal_data(self) -> None:
        q = (StepStatus.NOT_EVALUABLE, CauseCode.INSUFFICIENT_IMAGE_QUALITY)
        s = _state(below={"front"}, DATES=q)
        texto = json.dumps(P.avisos(s, self._obs(s)), ensure_ascii=False)
        assert "CARMEN" not in texto and "99999999R" not in texto
