"""Planificador LLM (src/agentic/llm_planner.py) con un modelo simulado. Ningún test
depende del modelo real ni de la red."""
from __future__ import annotations

import io
import json

import pytest

from src.agentic import llm_planner as L
from src.agentic import planner
from src.agentic.planner import (
    LLM,
    REGLAS,
    RESPALDO,
    TERMINAR,
    Candidata,
    Hueco,
    Intento,
    Observacion,
)

OBS = Observacion(
    iteracion=2, veredicto="revision_manual", modo_decision="insufficient_coverage",
    objetivo="completar_cobertura",
    huecos=(Hueco("CROSS_NAME", "not_evaluable", "FIELD_NOT_FOUND", True),),
    caras_bajo_umbral=("back",),
    candidatas=(Candidata("releer_nombre", "Relee nombre y apellidos.", ("CROSS_NAME",), 595.3),),
    historial=(Intento(1, "releer_sexo", (("sex", "passed", None),)),),
    presupuesto=3)
BUENA = json.dumps({"accion": "releer_nombre", "objetivo_hueco": "CROSS_NAME",
                    "motivo": "falta CROSS_NAME"})


class Simulado:
    """Modelo simulado: devuelve las salidas en orden; una excepción se lanza."""
    modelo = "simulado"

    def __init__(self, *salidas):
        self.salidas = list(salidas)
        self.peticiones = []

    def completar(self, msgs, esq):
        """Siguiente salida de la lista; si es una excepción, la lanza."""
        self.peticiones.append((msgs, esq))
        s = self.salidas.pop(0)
        if isinstance(s, Exception):
            raise s
        return s


class TestEntrada:
    def test_only_the_fields_of_the_specification(self) -> None:
        assert set(L.entrada_llm(OBS)) == {"veredicto_provisional", "modo_decision", "objetivo",
                                          "huecos", "caras_bajo_umbral", "candidatas",
                                          "historial", "presupuesto"}

    def test_codes_states_and_causes_only(self) -> None:
        e = L.entrada_llm(OBS)
        assert e["huecos"] == [{"verificacion": "CROSS_NAME", "estado": "not_evaluable",
                                "causa": "FIELD_NOT_FOUND", "central": True}]
        assert e["historial"][0]["resultados"] == [{"campo": "sex", "estado": "passed",
                                                    "causa": None}]

    def test_schema_limits_the_action_to_the_candidates_or_terminate(self) -> None:
        esq = L.esquema(OBS)
        assert esq["properties"]["accion"]["enum"] == ["releer_nombre", TERMINAR]
        assert esq["properties"]["objetivo_hueco"]["anyOf"][0]["enum"] == ["CROSS_NAME"]
        assert esq["additionalProperties"] is False

    def test_one_system_message_first_and_the_observation_last(self) -> None:
        prompt = L.Prompt("t", "sistema", ({"entrada": {"a": 1}, "salida": {"b": 2}},))
        msgs = L.mensajes(prompt, L.entrada_llm(OBS))
        assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
        assert json.loads(msgs[-1]["content"]) == L.entrada_llm(OBS)

    def test_prompt_is_versioned_and_hashed(self) -> None:
        p = L.cargar_prompt("v1")
        assert p.version == "v1" and len(p.hash) == 64
        assert p.hash == L.cargar_prompt("v1").hash
        assert L.Prompt("v1", p.sistema + " ", p.ejemplos).hash != p.hash


class TestSalvaguardas:
    def test_valid_output_is_decided_by_the_llm(self) -> None:
        a = L.PlanificadorLLM(Simulado(BUENA))(OBS)
        assert (a.accion, a.objetivo_hueco, a.decidido_por) == ("releer_nombre", "CROSS_NAME", LLM)
        assert a.detalle["salidas_invalidas"] == 0 and a.detalle["modelo"] == "simulado"
        assert a.detalle["prompt_hash"] == L.cargar_prompt().hash

    @pytest.mark.parametrize("mala,error", [
        ("no es json", "no es JSON"),
        (json.dumps({"accion": "borrar_documento", "objetivo_hueco": None, "motivo": "x"}),
         "fuera de las candidatas"),
        (json.dumps({"accion": "releer_nombre", "objetivo_hueco": "CROSS_SEX", "motivo": "x"}),
         "no cubre el hueco"),
        (json.dumps({"accion": TERMINAR, "objetivo_hueco": "CROSS_NAME", "motivo": "x"}),
         "terminar no lleva hueco"),
        (json.dumps({"accion": "releer_nombre", "objetivo_hueco": "CROSS_NAME"}),
         "exactamente"),
    ])
    def test_invalid_output_gets_one_retry(self, mala, error) -> None:
        a = L.PlanificadorLLM(Simulado(mala, BUENA))(OBS)
        assert a.decidido_por == LLM and a.detalle["salidas_invalidas"] == 1
        assert error in a.detalle["intentos"][0]["error"]

    def test_two_invalid_outputs_fall_back_to_the_rules(self) -> None:
        a = L.PlanificadorLLM(Simulado("x", "y"))(OBS)
        regla = planner.siguiente_accion(OBS)
        assert (a.accion, a.objetivo_hueco) == (regla.accion, regla.objetivo_hueco)
        assert a.decidido_por == RESPALDO and "respaldo" in a.motivo
        assert a.detalle["salidas_invalidas"] == 2

    def test_timeout_and_crash_are_retried_then_fall_back(self) -> None:
        a = L.PlanificadorLLM(Simulado(L.ErrorLLM("timed out"), RuntimeError("caída")))(OBS)
        assert a.decidido_por == RESPALDO
        assert "no respondió" in a.detalle["intentos"][0]["error"]
        assert "RuntimeError" in a.detalle["intentos"][1]["error"]

    def test_long_reason_is_truncated(self) -> None:
        salida = json.dumps({"accion": TERMINAR, "objetivo_hueco": None, "motivo": "m" * 999})
        assert len(L.PlanificadorLLM(Simulado(salida))(OBS).motivo) == L.MOTIVO_MAX


class TestGrabarRepetir:
    def _doc(self, tmp_path):
        """Dos imágenes falsas, para que la grabación tenga hash de documento."""
        front, back = tmp_path / "f.jpg", tmp_path / "b.jpg"
        front.write_bytes(b"anverso")
        back.write_bytes(b"reverso")
        return str(front), str(back)

    def test_replay_reproduces_the_recording_without_the_model(self, tmp_path) -> None:
        front, back = self._doc(tmp_path)
        grabar = L.PlanificadorLLM(Simulado("mal", BUENA), modo="grabar",
                                   grabacion=L.Grabacion(tmp_path / "g"))
        grabar.empezar_documento(front, back)
        original = grabar(OBS)
        (fichero,) = (tmp_path / "g").glob("*.json")
        datos = json.loads(fichero.read_text(encoding="utf-8"))
        assert len(datos["decisiones"]) == 1 and len(next(iter(datos["decisiones"].values()))) == 2

        repetir = L.PlanificadorLLM(modo="repetir", grabacion=L.Grabacion(tmp_path / "g"))
        repetir.empezar_documento(front, back)
        copia = repetir(OBS)
        assert copia == original and copia.decidido_por == original.decidido_por
        assert copia.detalle["intentos"] == original.detalle["intentos"]

    def test_a_missing_recording_fails_instead_of_guessing(self, tmp_path) -> None:
        front, back = self._doc(tmp_path)
        repetir = L.PlanificadorLLM(modo="repetir", grabacion=L.Grabacion(tmp_path / "vacia"))
        repetir.empezar_documento(front, back)
        with pytest.raises(L.SinGrabacion):
            repetir(OBS)

    def test_modes_need_what_they_use(self, tmp_path) -> None:
        with pytest.raises(ValueError):
            L.PlanificadorLLM(modo="repetir")
        with pytest.raises(ValueError):
            L.PlanificadorLLM(modo="grabar", grabacion=L.Grabacion(tmp_path))
        with pytest.raises(ValueError):
            L.PlanificadorLLM(Simulado(), modo="inventado")


def test_request_to_llama_server(monkeypatch) -> None:
    enviado = {}

    class Respuesta(io.BytesIO):
        """Respuesta HTTP en memoria que se puede usar con with."""
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def urlopen(req, timeout):
        """Guarda la petición y responde con una salida válida."""
        enviado.update(url=req.full_url, timeout=timeout, cuerpo=json.loads(req.data))
        return Respuesta(json.dumps({"choices": [{"message": {
            "content": BUENA, "reasoning_content": "no se guarda"}}]}).encode())

    monkeypatch.setattr(L.urllib.request, "urlopen", urlopen)
    cliente = L.ClienteLlamaServer("http://127.0.0.1:8080/", modelo="bonsai", timeout_s=5)
    a = L.PlanificadorLLM(cliente)(OBS)
    c = enviado["cuerpo"]
    assert enviado["url"] == "http://127.0.0.1:8080/v1/chat/completions"
    assert (c["temperature"], c["seed"], c["reasoning_effort"]) == (0, L.SEMILLA, "none")
    assert c["response_format"]["json_schema"]["schema"] == L.esquema(OBS)
    assert [m["role"] for m in c["messages"]].count("system") == 1
    assert a.decidido_por == LLM and "no se guarda" not in json.dumps(a.detalle)


def test_rules_planner_is_still_the_default_decider() -> None:
    assert planner.siguiente_accion(OBS).decidido_por == REGLAS


def test_a_model_stuck_on_one_tool_inside_the_loop() -> None:
    from tests.unit.agent.test_agent_graph import _catalogo, _run

    class Tozudo:
        """Modelo que pide siempre la misma herramienta."""
        modelo = "simulado"

        def completar(self, msgs, esq):
            return json.dumps({"accion": "t0", "objetivo_hueco": "NIF_MOD23", "motivo": "otra vez"})

    final = _run(_catalogo(), planificador=L.PlanificadorLLM(Tozudo()))
    log = final["agent_log"]
    assert [e["decidido_por"] for e in log[:4]] == [LLM, RESPALDO, RESPALDO, RESPALDO]
    assert [e["accion"] for e in log] == ["t0", "t1", "t2", "t3", TERMINAR]
    assert log[1]["detalle"]["salidas_invalidas"] == 2
    # El presupuesto lo corta el código: la última vuelta no consulta al modelo.
    assert log[-1]["decidido_por"] == REGLAS and "detalle" not in log[-1]


def test_planner_from_environment(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("DVA_LLM_MODO", "repetir")
    monkeypatch.setenv("DVA_LLM_GRABACION", str(tmp_path))
    monkeypatch.setenv("DVA_LLM_PROMPT", "v1")
    p = L.desde_entorno()
    assert (p.modo, p.cliente, p.prompt.version) == ("repetir", None, "v1")
    # Fuera del repositorio solo queda el nombre de la carpeta, sin rutas de la máquina.
    assert p.descripcion()["grabacion"] == tmp_path.name


def test_recording_path_in_the_header_is_relative_to_the_repo() -> None:
    carpeta = L.REPO / "results" / "grabaciones" / "E_54"
    assert L._ruta_relativa(carpeta) == "results/grabaciones/E_54"
