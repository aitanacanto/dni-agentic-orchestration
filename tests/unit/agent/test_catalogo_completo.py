"""Planificador con el catálogo completo (E_libre): ve todas las herramientas, elige
cualquiera y, si la elegida no se puede usar, no se ejecuta y gasta una acción. Sin OCR."""
from __future__ import annotations

from src.agentic import llm_planner as L
from src.agentic import planner as P
from src.agentic.graph import RECURSION_LIMIT, agent_topology
from src.agentic.nodes.agent_nodes import make_agent_nodes
from src.agentic.planner import COMPLETAR_COBERTURA, D_LIBRE, TERMINAR, Accion, Perfil
from tests.unit.agent.test_agent_graph import _catalogo, _pipeline_nodes
from tests.unit.agent.test_agent_planner import CATALOGO, NE_CAMPO, _state

LIBRE = Perfil("libre", frozenset({COMPLETAR_COBERTURA}), segun_veredicto=True,
               herramientas=("releer_nombre", "releer_sexo"), catalogo_completo=True)


def _obs_libre(**estado):
    """Observación con el catálogo completo; faltan el nombre y el sexo salvo que se diga."""
    overrides = {"CROSS_NAME": NE_CAMPO, "CROSS_SEX": NE_CAMPO, **estado}
    return P.observar(_state(**overrides), CATALOGO, LIBRE)


def test_d_libre_is_d_with_the_whole_catalog() -> None:
    assert D_LIBRE.objetivos == P.D.objetivos and D_LIBRE.herramientas == P.D.herramientas
    assert D_LIBRE.catalogo_completo and not P.D.catalogo_completo


def test_sees_every_tool_with_its_coverage_and_whether_it_can_be_used() -> None:
    obs = _obs_libre(intentos=("releer_sexo",))
    assert [(c.nombre, c.cubre, c.utilizable) for c in obs.candidatas] == [
        ("releer_nombre", ("CROSS_NAME",), True),
        ("releer_sexo", ("CROSS_SEX",), False),   # ya se intentó
    ]
    assert P.es_catalogo_completo(obs)


def test_without_an_objective_the_catalog_is_still_offered() -> None:
    obs = P.observar(_state(decision="invalido", mode="hard_rule_failure"), CATALOGO, LIBRE)
    assert obs.objetivo == P.NINGUNO and obs.huecos == ()
    assert [c.nombre for c in obs.candidatas] == ["releer_nombre", "releer_sexo"]
    assert all(c.cubre == () for c in obs.candidatas)


def test_any_tool_of_the_catalog_is_admissible_but_only_with_a_gap_of_the_turn() -> None:
    obs = _obs_libre(intentos=("releer_sexo",))
    assert P.validar(Accion("releer_sexo", "CROSS_SEX", "m"), obs) is None
    assert P.validar(Accion("releer_nombre", None, "m"), obs) is None
    assert "no está entre" in P.validar(Accion("releer_nombre", "DATES", "m"), obs)
    assert "fuera de las candidatas" in P.validar(Accion("releer_nif", None, "m"), obs)


def test_the_rules_only_pick_tools_that_can_be_used_and_cover_a_gap() -> None:
    accion = P.siguiente_accion(_obs_libre(intentos=("releer_sexo",)))
    assert (accion.accion, accion.objetivo_hueco) == ("releer_nombre", "CROSS_NAME")
    nada = P.siguiente_accion(_obs_libre(intentos=("releer_sexo", "releer_nombre")))
    assert nada.accion == TERMINAR


def test_the_model_sees_utilizable_only_with_the_whole_catalog() -> None:
    libre = L.entrada_llm(_obs_libre())
    normal = L.entrada_llm(P.observar(
        _state(CROSS_NAME=NE_CAMPO, CROSS_SEX=NE_CAMPO), CATALOGO, P.D))
    assert all("utilizable" in c for c in libre["candidatas"])
    assert not any("utilizable" in c for c in normal["candidatas"])


def test_the_schema_accepts_any_gap_of_the_turn() -> None:
    esq = L.esquema(_obs_libre(intentos=("releer_sexo",)))
    huecos = esq["properties"]["objetivo_hueco"]["anyOf"][0]["enum"]
    assert huecos == ["CROSS_NAME", "CROSS_SEX"]


def test_the_log_keeps_utilizable_only_with_the_whole_catalog() -> None:
    libre = P.como_dict(_obs_libre())
    normal = P.como_dict(P.observar(_state(CROSS_NAME=NE_CAMPO), CATALOGO, P.D))
    assert all("utilizable" in c for c in libre["candidatas"])
    assert not any("utilizable" in c for c in normal["candidatas"])
    assert P.observacion_desde_dict(libre) == _obs_libre()


def test_a_tool_that_cannot_be_used_is_not_run_and_spends_an_action() -> None:
    catalogo = _catalogo()
    perfil = Perfil("libre", frozenset({COMPLETAR_COBERTURA}), True, tuple(catalogo),
                    catalogo_completo=True)
    # Pide siempre t0 con un hueco que cubre: la primera vez se ejecuta y después,
    # ya intentada, no se puede usar y solo gasta presupuesto.
    nodes = {**_pipeline_nodes(), **make_agent_nodes(
        catalogo, perfil, lambda obs: Accion("t0", "NIF_MOD23", "otra vez", P.LLM))}
    final = agent_topology(nodes).compile().invoke(
        {"front_path": "x", "steps": [], "support_steps": [], "support_log": [], "trace": [],
         "presupuesto": 4, "intentos": [], "agent_log": [], "avisos": []},
        config={"recursion_limit": RECURSION_LIMIT})
    assert final["intentos"] == ["t0"]
    assert [e["accion"] for e in final["agent_log"]] == ["t0"] * 4 + [TERMINAR]
    assert len(final["support_log"]) == 1
