"""Lector LLM (D_lector): el modelo lee el recorte en lugar de PaddleOCR."""
import numpy as np
import pytest

from src.agentic.graph import GRAPH_SYSTEMS, LECTOR_LLM
from src.agentic.llm_planner import ErrorLLM
from src.agentic.llm_reader import (
    ClienteVision,
    GrabacionLecturas,
    LectorLLM,
    SinLectura,
    limpiar,
)
from src.contract.evidence import RereadParams
from src.reread.field_reread import parse_readings
from src.reread.redundancy_reread import parse_date_readings, parse_nif_readings

CROP = np.full((40, 120, 3), 255, dtype=np.uint8)
PARAMS = RereadParams(upscale=1.0)


class ClienteFijo:
    """Responde siempre lo mismo y cuenta las consultas."""

    modelo = "falso"
    url = "http://falso"

    def __init__(self, salida: str | None = None, error: bool = False) -> None:
        self.salida, self.error, self.llamadas = salida, error, 0

    def leer(self, prompt: str, imagen_b64: str) -> str:
        self.llamadas += 1
        if self.error:
            raise ErrorLLM("sin conexión")
        return self.salida


def test_el_sistema_con_lector_es_d_con_el_perfil_de_d():
    assert LECTOR_LLM == {"D_lector"}
    assert GRAPH_SYSTEMS["D_lector"] == ("agent_rules", "D")


@pytest.mark.parametrize("salida, texto", [
    ("CARMEN", "CARMEN"), ('"F"', "F"), ("  02 06  2031 ", "02 06 2031"),
    ("VACIO", ""), ("Vacio.", ""), ("", ""), (None, "")])
def test_limpiar(salida, texto):
    assert limpiar(salida) == texto


def test_una_lectura_es_una_deteccion_que_ocupa_el_recorte():
    lector = LectorLLM(ClienteFijo("CARMEN"))
    assert lector(CROP, PARAMS) == [("CARMEN", (0.0, 0.0, 120.0, 40.0))]
    assert lector.lecturas[0]["salida"] == "CARMEN"


def test_si_no_lee_o_falla_no_devuelve_nada():
    assert LectorLLM(ClienteFijo("VACIO"))(CROP, PARAMS) == []
    lector = LectorLLM(ClienteFijo(error=True))
    assert lector(CROP, PARAMS) == []
    assert "no respondió" in lector.lecturas[0]["error"]


def test_grabar_y_repetir_dan_lo_mismo_sin_el_modelo(tmp_path):
    cliente = ClienteFijo("99999999R")
    grabado = LectorLLM(cliente, modo="grabar", grabacion=GrabacionLecturas(tmp_path))(CROP, PARAMS)
    repetido = LectorLLM(None, modo="repetir",
                         grabacion=GrabacionLecturas(tmp_path))(CROP, PARAMS)
    assert repetido == grabado and cliente.llamadas == 1


def test_repetir_sin_lectura_grabada_falla(tmp_path):
    lector = LectorLLM(None, modo="repetir", grabacion=GrabacionLecturas(tmp_path))
    with pytest.raises(SinLectura):
        lector(CROP, PARAMS)


def test_la_peticion_lleva_la_imagen_y_temperatura_cero():
    cuerpo = ClienteVision().cuerpo("lee", "AAAA")
    imagen, texto = cuerpo["messages"][0]["content"]
    assert imagen["image_url"]["url"] == "data:image/png;base64,AAAA"
    assert texto == {"type": "text", "text": "lee"}
    assert cuerpo["temperature"] == 0


def test_los_parsers_aceptan_la_deteccion_del_lector():
    caja = (0.0, 0.0, 120.0, 40.0)
    assert parse_readings("sex", [("F", caja)])[1] == ["F"]
    assert parse_readings("given_name", [("CARMEN", caja)])[1] == ["CARMEN"]
    assert parse_nif_readings([("DNI 99999999R", caja)]) == ["99999999R"]
    assert parse_date_readings([("02 06 2031", caja)]) == ["02/06/2031"]
