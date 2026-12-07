"""La web con D y E (web/traced_graph.py y web/server.py), sin OCR: registro de
sistemas, títulos y resúmenes de los nodos del agente, y E sin modelo local."""
from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.agentic import planner as P
from src.agentic.graph import AGENT_CHAIN, GRAPH_SYSTEMS
from src.agentic.tools import ORDEN_FIJO
from web import traced_graph as T

STATIC = Path("web/static")


class TestRegistro:
    def test_system_modes_come_from_the_single_registry(self) -> None:
        assert set(T.SYSTEM_MODES) == {"A", "B", "C", "D", "E"}
        for web, system in T.WEB_SYSTEMS.items():
            assert T.SYSTEM_MODES[web] == GRAPH_SYSTEMS[system][0], web
        # El control y el instrumento de atribución se quedan en los scripts.
        assert "D_min" not in T.WEB_SYSTEMS.values() and "B4" not in T.WEB_SYSTEMS.values()

    def test_expected_nodes_of_the_agent_are_the_shortest_path(self) -> None:
        # Primera pasada hasta la primera decisión y, si termina, el cierre.
        assert T.EXPECTED_NODES["D"] == T.EXPECTED_NODES["E"] == len(AGENT_CHAIN) + 2
        assert set(T.EXPECTED_NODES) == set(T.SYSTEM_MODES)

    def test_every_agent_node_and_tool_has_a_title(self) -> None:
        for name in (*AGENT_CHAIN, "actuar", "refresh_fields", "document_version", "assemble",
                     *ORDEN_FIJO):
            assert name in T.NODE_TITLES, name

    def test_frontend_titles_are_the_same(self) -> None:
        js = (STATIC / "js" / "app.js").read_text(encoding="utf-8")
        for node, title in T.NODE_TITLES.items():
            assert re.search(rf'\b{node}: "{re.escape(title)}"', js), node

    def test_frontend_offers_the_five_systems_and_e_starts_disabled(self) -> None:
        html = (STATIC / "index.html").read_text(encoding="utf-8")
        for s in T.SYSTEM_MODES:
            assert f'name="sistema" value="{s}"' in html, s
        assert 'value="E" disabled' in html and "Necesita el modelo local" in html
        js = (STATIC / "js" / "app.js").read_text(encoding="utf-8")
        assert all(re.search(rf"^\s+{s}: {{\s+nombre:", js, re.M) for s in T.SYSTEM_MODES)


class TestTopologia:
    """El grafo que dibuja la web es el que compila el servidor para cada sistema."""

    @staticmethod
    def _edges(system: str) -> set[tuple[str, str, bool]]:
        """Flechas del grafo de un sistema, con si son condicionales."""
        topo = T.graph_topology(system)
        return {(e["source"], e["target"], e["conditional"]) for e in topo["edges"]}

    def test_a_is_a_straight_line_without_tools(self) -> None:
        nodes = {n["id"] for n in T.graph_topology("A")["nodes"]}
        assert not nodes & {"quality", "policy", "reread", "observar", "actuar"}
        assert not any(cond for _, _, cond in self._edges("A"))

    def test_b_and_c_reread_after_the_policy_and_go_back_to_validate(self) -> None:
        for system in "BC":
            edges = self._edges(system)
            assert ("policy", "reread", True) in edges
            assert ("reread", "refresh_fields", True) in edges
            assert ("refresh_fields", "validate", False) in edges

    def test_d_and_e_loop_through_the_planner(self) -> None:
        for system in "DE":
            edges = self._edges(system)
            assert ("observar", "planificar", False) in edges
            assert ("planificar", "actuar", True) in edges
            assert ("actuar", "observar", True) in edges

    def test_every_node_has_its_title(self) -> None:
        for system in T.SYSTEM_MODES:
            for node in T.graph_topology(system)["nodes"]:
                assert node["title"] == T.NODE_TITLES[node["id"]], node


def _obs():
    """Observación con un hueco de CROSS_SEX y releer_sexo como candidata."""
    return P.Observacion(1, "revision_manual", "insufficient_coverage", "completar_cobertura",
                         (P.Hueco("CROSS_SEX", "not_evaluable", "FIELD_NOT_FOUND", True),), (),
                         (P.Candidata("releer_sexo", "", ("CROSS_SEX",), 150.9),), (), 4)


class TestResumen:
    def test_observar_lists_goal_gaps_and_candidates(self) -> None:
        text = T._summary("observar", "", {"observacion": _obs()})
        assert text == ("Veredicto provisional: revisión manual. Objetivo: completar las "
                        "comprobaciones centrales. Falta: CROSS_SEX. Puede releer el sexo")

    def test_planificar_says_who_decided(self) -> None:
        entry = P.entrada_registro(_obs(), P.Accion("releer_sexo", "CROSS_SEX", "m", "llm"), 1.0)
        assert T._summary("planificar", "", {"agent_log": [entry]}) == \
            "Modelo de lenguaje: releer el sexo para evaluar CROSS_SEX"
        fin = P.entrada_registro(_obs(), P.Accion("terminar", None, "m"), 1.0)
        assert T._summary("planificar", "", {"agent_log": [fin]}) == \
            "Planificador de reglas: terminar"

    def test_actuar_lists_what_each_field_gave_and_takes_the_tool_title(self) -> None:
        entry = P.entrada_registro(_obs(), P.Accion("releer_validez", "X", "m"), 1.0)
        state = {"agent_log": [entry], "support_log": [
            {"target": "expiry_date", "status": "passed", "cause": None, "iteration": 1},
            {"target": "document_number_principal", "status": "not_evaluable",
             "cause": "AMBIGUOUS_READING", "iteration": 1},
            {"target": "sex", "status": "passed", "cause": None, "iteration": 0}]}
        assert T._summary("actuar", "", state) == \
            "Validez: recuperado; NIF principal: lectura ambigua, no se elige"
        assert T._event_title("actuar", state) == "Releer la validez"
        assert T._event_title("decide", state) == "Decidir"


class TestModeloLocal:
    def test_without_a_configured_server_e_is_not_offered(self, monkeypatch) -> None:
        monkeypatch.delenv("DVA_LLM_URL", raising=False)
        e = T.estado_llm()
        assert e["disponible"] is False and e["nota"] == "necesita el modelo local"

    def test_replay_mode_is_not_offered_from_the_web(self, monkeypatch) -> None:
        monkeypatch.setenv("DVA_LLM_URL", "http://127.0.0.1:1")
        monkeypatch.setenv("DVA_LLM_MODO", "repetir")
        assert "repetir" in T.estado_llm()["motivo"]

    def test_a_server_that_does_not_answer_is_not_offered(self, monkeypatch) -> None:
        monkeypatch.setenv("DVA_LLM_URL", "http://127.0.0.1:1")
        monkeypatch.delenv("DVA_LLM_MODO", raising=False)
        assert "no responde" in T.estado_llm(timeout_s=0.2)["motivo"]

    def test_a_server_that_answers_is_offered(self, monkeypatch) -> None:
        class Ok:
            """Respuesta HTTP 200 que se puede usar con with."""
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False
        monkeypatch.setenv("DVA_LLM_URL", "http://127.0.0.1:8080")
        monkeypatch.delenv("DVA_LLM_MODO", raising=False)
        monkeypatch.setattr(T.urllib.request, "urlopen", lambda url, timeout: Ok())
        assert T.estado_llm()["disponible"] is True


@pytest.fixture
def client(monkeypatch):
    """Cliente de la API de la web, sin servidor del modelo configurado."""
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from web import server
    monkeypatch.delenv("DVA_LLM_URL", raising=False)
    return TestClient(server.app)


def test_server_lists_the_systems_and_e_needs_the_model(client) -> None:
    data = client.get("/api/sistemas").json()
    assert set(data) == {"A", "B", "C", "D", "E"}
    assert all(data[s]["disponible"] for s in "ABCD")
    assert data["E"] == {"disponible": False, "nota": "necesita el modelo local",
                         "motivo": "no hay servidor del modelo configurado (DVA_LLM_URL)"}


def test_server_gives_the_graph_of_each_system(client) -> None:
    assert client.get("/api/grafo/B").json() == T.graph_topology("B")
    assert client.get("/api/grafo/X").status_code == 404


def test_server_rejects_e_without_the_model_with_a_clear_message(client) -> None:
    files = {"anverso": ("a.jpg", b"x", "image/jpeg"), "reverso": ("r.jpg", b"x", "image/jpeg")}
    r = client.post("/api/verificar", files=files, data={"sistema": "E"})
    assert r.status_code == 503
    assert r.json()["detail"].startswith("La configuración E necesita el modelo local")


def test_agent_part_goes_to_the_report(monkeypatch) -> None:
    """El informe de la web lleva las decisiones y los avisos del agente, que la
    explicación (explain) ya redacta."""
    pytest.importorskip("fastapi")
    from web import server
    captured = {}
    monkeypatch.setattr(server, "explain", lambda result: captured.setdefault("r", result) and "")
    evidence = SimpleNamespace(**{k: None for k in (
        "document_number", "given_names", "surname_1", "surname_2", "birth_date", "issue_date",
        "expiry_date", "sex", "nationality")}, mrz=None)
    vr = SimpleNamespace(evidence=evidence, decision=server.Decision.VALIDO, score_documental=1.0,
                         decision_mode="weighted_score", verifications=[], reasons=[],
                         explanation="", model_versions={})
    result = {"validation_result": vr, "merged_fields": {}, "agent_profile": "D",
              "agent_log": [{"iteracion": 1, "accion": "terminar"}],
              "avisos": [{"codigo": "ACEPTADO_SIN_COMPROBAR"}]}
    informe = server._build_report(result)
    assert informe["agente"] == {"perfil": "D", "decisiones": result["agent_log"],
                                 "avisos": result["avisos"]}
    assert captured["r"] is result
    sin_agente = server._build_report({k: v for k, v in result.items()
                                               if not k.startswith("a")})
    assert sin_agente["agente"] is None
