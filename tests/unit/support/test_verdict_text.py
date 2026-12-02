"""La plantilla de explicación del veredicto (src/explanation).

Los pasos y el resultado se construyen con objetos de juguete, como en
test_graph_support: aquí se comprueba la redacción, no el pipeline.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.contract import CauseCode, FailureCode, StepId, StepStatus
from src.contract.step_result import ImageSide, StepKind
from src.explanation import explain, explain_parts
from src.explanation.verdict_text import _texto_causa, _texto_fallo


class _EvidenciaVacia:
    """Evidencia con todos los campos vacíos. Sirve para comprobar que cada
    código tiene frase, no para comprobar qué dice la frase."""

    _TUPLAS = frozenset({"distinct_values", "accepted_values", "front_dates", "components",
                         "compact_candidates", "occurrences", "readings", "ocr_lines",
                         "excluded_check_digits", "anchors", "expiry_notes"})

    def __getattr__(self, name: str):
        return () if name in self._TUPLAS else None


def _paso(step_id: str, status: StepStatus, code=None, evidence=None,
          image=ImageSide.FRONT, conclusive=None):
    """Paso del contrato con lo que lee la plantilla."""
    return SimpleNamespace(
        step_id=StepId(step_id), kind=StepKind.CHECK, status=status, reason_code=code,
        conclusive=conclusive, evidence=evidence if evidence is not None else _EvidenciaVacia(),
        provenance=SimpleNamespace(image=image), detail=None)


def _resultado(pasos, *, decision="valido", modo="weighted_score", score=1.0, motivos=()):
    """Resultado del pipeline con esos pasos y el veredicto indicado."""
    vr = SimpleNamespace(
        decision=SimpleNamespace(value=decision),
        decision_mode=modo,
        score_documental=score,
        # Las verificaciones como las deja el modelo de decisión: fallida y determinante
        # si el paso falló de forma concluyente.
        verifications=[SimpleNamespace(code=p.step_id.value, name=f"Nombre de {p.step_id.value}",
                                       passed=False if p.status is StepStatus.FAILED else None,
                                       is_hard_rule=bool(p.conclusive))
                       for p in pasos],
        reasons=[SimpleNamespace(code=m, field=None) for m in motivos],
    )
    return {"validation_result": vr, "steps": pasos}


# Catálogo cerrado: ningún código se queda sin frase

@pytest.mark.parametrize("code", list(FailureCode))
def test_todos_los_codigos_de_fallo_tienen_frase(code) -> None:
    texto = _texto_fallo(code, _EvidenciaVacia())
    assert isinstance(texto, str) and texto.endswith(".")


@pytest.mark.parametrize("code", list(CauseCode))
def test_todas_las_causas_tienen_frase(code) -> None:
    paso = _paso("CROSS_SEX", StepStatus.NOT_EVALUABLE, code)
    texto = _texto_causa(paso)
    assert isinstance(texto, str) and texto.endswith(".")


def test_un_codigo_sin_frase_se_dice_no_se_calla() -> None:
    paso = _paso("CROSS_SEX", StepStatus.FAILED, code=None)
    exp = explain_parts(_resultado([paso], decision="invalido", modo="hard_rule_failure"))
    assert "no tiene frase" in exp.fallos[0].texto


# El veredicto sale del decision_mode

def test_valido_por_score() -> None:
    texto = explain(_resultado([_paso("NIF_MOD23", StepStatus.PASSED)]))
    assert texto.startswith("VEREDICTO: VÁLIDO.")
    assert "No ha fallado ninguna comprobación." in texto


def test_invalido_por_regla_determinante_nombra_la_comprobacion() -> None:
    ev = SimpleNamespace(front_value="F", mrz_value="M", mrz_raw_char="M")
    paso = _paso("CROSS_SEX", StepStatus.FAILED, FailureCode.CROSS_SEX_MISMATCH, ev,
                 conclusive=True)
    exp = explain_parts(_resultado([paso], decision="invalido", modo="hard_rule_failure"))
    assert "INVÁLIDO" in exp.veredicto.texto
    assert "Nombre de CROSS_SEX" in exp.veredicto.texto
    assert "el sexo del anverso (F) no coincide con el de la MRZ (M)" in exp.fallos[0].texto


def test_revision_por_cobertura_enumera_las_centrales_sin_evaluar() -> None:
    pasos = [_paso("CROSS_NAME", StepStatus.NOT_EVALUABLE, CauseCode.FIELD_NOT_FOUND),
             _paso("NIF_MOD23", StepStatus.PASSED)]
    exp = explain_parts(_resultado(pasos, decision="revision_manual",
                                   modo="insufficient_coverage", score=1.0))
    assert "Nombre de CROSS_NAME" in exp.veredicto.texto
    assert "No puede afirmarse que el documento sea correcto" in exp.veredicto.texto


def test_sin_ninguna_verificacion_evaluada() -> None:
    pasos = [_paso("CROSS_NAME", StepStatus.NOT_EVALUABLE,
                   CauseCode.INSUFFICIENT_IMAGE_QUALITY)]
    exp = explain_parts(_resultado(pasos, decision="revision_manual",
                                   modo="insufficient_coverage", score=0.0))
    assert "no hay evidencia ni a favor ni en contra" in exp.veredicto.texto


# Qué no se ha podido comprobar

def test_la_causa_de_calidad_dice_que_cara() -> None:
    paso = _paso("CROSS_NAME", StepStatus.NOT_EVALUABLE,
                 CauseCode.INSUFFICIENT_IMAGE_QUALITY, image=ImageSide.BACK)
    exp = explain_parts(_resultado([paso]))
    assert "la imagen del reverso está por debajo del umbral" in exp.sin_comprobar[0].texto


def test_campo_no_encontrado_dice_que_lado_falta() -> None:
    ev = SimpleNamespace(labeled_value=None, compact_value="020631", sources=None)
    paso = _paso("FRONT_EXPIRY_CONSISTENCY", StepStatus.NOT_EVALUABLE,
                 CauseCode.FIELD_NOT_FOUND, ev)
    exp = explain_parts(_resultado([paso]))
    assert "solo se leyó la fecha del margen" in exp.sin_comprobar[0].texto


# La regla que no se puede romper: no repetir motivos sobre no evaluables

def test_no_repite_motivos_sobre_verificaciones_no_evaluables() -> None:
    paso = _paso("FRONT_EXPIRY_CONSISTENCY", StepStatus.NOT_EVALUABLE,
                 CauseCode.INSUFFICIENT_IMAGE_QUALITY)
    exp = explain_parts(_resultado([paso], motivos=("FRONT_EXPIRY_INCONSISTENT",)))
    assert exp.motivos_filtrados == [
        ("FRONT_EXPIRY_INCONSISTENT", "FRONT_EXPIRY_CONSISTENCY",
         "not_evaluable:INSUFFICIENT_IMAGE_QUALITY")]
    assert "no coinciden" not in exp.texto()
    assert not exp.fallos


def test_un_motivo_de_una_verificacion_fallida_no_se_filtra() -> None:
    ev = SimpleNamespace(labeled_value="020631", compact_value="020632", sources=None)
    paso = _paso("FRONT_EXPIRY_CONSISTENCY", StepStatus.FAILED,
                 FailureCode.FRONT_EXPIRY_INCONSISTENT, ev, conclusive=True)
    exp = explain_parts(_resultado([paso], decision="invalido", modo="hard_rule_failure",
                                   motivos=("FRONT_EXPIRY_INCONSISTENT",)))
    assert exp.motivos_filtrados == []
    assert "020631 junto a la etiqueta y 020632 en el margen" in exp.fallos[0].texto


# Cobertura y fidelidad

def test_cada_fallida_y_cada_no_evaluable_tiene_su_frase() -> None:
    pasos = [
        _paso("NIF_MOD23", StepStatus.PASSED),
        _paso("CROSS_SEX", StepStatus.FAILED, FailureCode.CROSS_SEX_MISMATCH, conclusive=True),
        _paso("CROSS_NAME", StepStatus.NOT_EVALUABLE, CauseCode.FIELD_NOT_FOUND),
        _paso("CROSS_SUPPORT", StepStatus.NOT_EVALUABLE, CauseCode.DEPENDENCY_NOT_EVALUABLE),
    ]
    exp = explain_parts(_resultado(pasos, decision="invalido", modo="hard_rule_failure"))
    assert len(exp.fallos) == 1 and len(exp.sin_comprobar) == 2
    # Fidelidad: toda frase lleva detrás un código o un estado del informe.
    assert all(f.origen.startswith(("decision_mode:", "STEP:", "SUPPORT_LOG:"))
               for f in exp.frases)


def test_un_fallo_no_concluyente_lo_dice() -> None:
    paso = _paso("CROSS_NIF", StepStatus.FAILED, FailureCode.CROSS_NIF_NOT_COMPARABLE,
                 conclusive=False)
    exp = explain_parts(_resultado([paso], decision="revision_manual", modo="capped_at_review"))
    assert "No es concluyente" in exp.fallos[0].texto


# Funciones de apoyo

def test_relectura_recuperada_y_calidad() -> None:
    calidad = SimpleNamespace(
        step_id=StepId.IMAGE_QUALITY, kind=StepKind.SUPPORT, status=StepStatus.PASSED,
        reason_code=None, conclusive=None, evidence=_EvidenciaVacia(),
        provenance=SimpleNamespace(image=ImageSide.FRONT), detail=None)
    relectura = SimpleNamespace(
        step_id=StepId.FIELD_REREAD, kind=StepKind.SUPPORT, status=StepStatus.PASSED,
        reason_code=None, conclusive=None,
        evidence=SimpleNamespace(field="given_name", obtained_text="CARMEN",
                                 strategy="posicion", readings=("CARMEN",)),
        provenance=SimpleNamespace(image=ImageSide.FRONT), detail=None)
    exp = explain_parts(_resultado([_paso("NIF_MOD23", StepStatus.PASSED), calidad, relectura]))
    textos = [f.texto for f in exp.apoyo]
    assert "Calidad de imagen: anverso por encima del umbral." in textos
    assert any("se recuperó el nombre («CARMEN»), localizándolo por su posición" in t
               for t in textos)


def test_relectura_descartada_del_sistema_b() -> None:
    resultado = _resultado([_paso("NIF_MOD23", StepStatus.PASSED)])
    resultado["support_log"] = [{"function": "FIELD_REREAD", "target": "sex",
                                 "action": "descartar", "discarded": True,
                                 "discrepancy": False, "previous": "F", "readings": ["F"]}]
    exp = explain_parts(resultado)
    assert "el resultado se descartó" in exp.apoyo[0].texto
    assert "Coincide con la lectura anterior" in exp.apoyo[0].texto


def _relectura(campo, valor):
    """Relectura de un campo que recupera ese valor."""
    return SimpleNamespace(
        step_id=StepId.FIELD_REREAD, kind=StepKind.SUPPORT, status=StepStatus.PASSED,
        reason_code=None, conclusive=None,
        evidence=SimpleNamespace(field=campo, obtained_text=valor, strategy="posicion",
                                 readings=(valor,)),
        provenance=SimpleNamespace(image=ImageSide.FRONT), detail=None)


def test_relectura_de_las_redundancias_del_anverso() -> None:
    exp = explain_parts(_resultado([_paso("NIF_MOD23", StepStatus.PASSED),
                                    _relectura("expiry_date", "02/06/2031"),
                                    _relectura("document_number_principal", "99999999R")]))
    textos = [f.texto for f in exp.apoyo]
    assert ("Relectura del anverso: se recuperó la fecha de validez junto a su etiqueta "
            "(«02/06/2031»), localizándola por su posición en el documento.") in textos
    assert ("Relectura del anverso: se recuperó el NIF principal («99999999R»), "
            "localizándolo por su posición en el documento.") in textos


# Qué hizo el agente y sus avisos (D y E)

def _decision(it, accion, hueco, por, motivo, *, objetivo="completar_cobertura", huecos=(),
              candidatas=(), presupuesto=4):
    """Entrada del registro del agente con su observación."""
    from src.agentic import planner as P
    obs = P.Observacion(it, "revision_manual", "insufficient_coverage", objetivo,
                        tuple(P.Hueco(h, "not_evaluable", "FIELD_NOT_FOUND", True)
                              for h in huecos), (),
                        tuple(P.Candidata(c, "", (hueco,), 1.0) for c in candidatas), (),
                        presupuesto)
    return P.entrada_registro(obs, P.Accion(accion, hueco, motivo, por), 1.0)


def test_sin_agente_no_hay_partes_nuevas() -> None:
    texto = explain(_resultado([_paso("NIF_MOD23", StepStatus.PASSED)]))
    assert "Qué hizo el agente" not in texto and "Avisos" not in texto


def test_que_hizo_el_agente_y_quien_lo_decidio() -> None:
    resultado = _resultado([_paso("NIF_MOD23", StepStatus.PASSED),
                            _paso("CROSS_SEX", StepStatus.PASSED)])
    resultado["agent_log"] = [
        _decision(1, "releer_sexo", "CROSS_SEX", "reglas", "m", huecos=["CROSS_SEX"],
                  candidatas=["releer_sexo"]),
        _decision(2, "releer_nombre", "CROSS_SEX", "llm", "falta el sexo",
                  huecos=["CROSS_SEX"], candidatas=["releer_nombre"]),
        _decision(3, "terminar", None, "respaldo", "x"),
    ]
    exp = explain_parts(resultado)
    textos = [f.texto for f in exp.agente]
    assert textos[0] == ("Vuelta 1 (objetivo: completar las comprobaciones centrales): releer "
                         "el sexo para poder evaluar Nombre de CROSS_SEX. Lo decidió el "
                         "planificador de reglas.")
    assert "Opinión del modelo, no evidencia: «falta el sexo»" in textos[1]
    assert "No quedaba ninguna comprobación por recuperar" in textos[2]
    assert "no dio una respuesta válida" in textos[2]
    assert [f.origen for f in exp.agente] == ["AGENT_LOG:1:reglas", "AGENT_LOG:2:llm",
                                              "AGENT_LOG:3:respaldo"]
    assert "Qué hizo el agente:" in exp.texto()


def test_por_que_termina_sale_de_los_datos_no_del_motivo() -> None:
    resultado = _resultado([_paso("NIF_MOD23", StepStatus.PASSED)])
    resultado["agent_log"] = [
        _decision(1, "terminar", None, "reglas", "texto técnico", presupuesto=0),
        _decision(2, "terminar", None, "reglas", "texto técnico", objetivo="ninguno"),
        _decision(3, "terminar", None, "reglas", "texto técnico", huecos=["CROSS_NAME"]),
    ]
    textos = [f.texto for f in explain_parts(resultado).agente]
    assert "Se agotó el presupuesto" in textos[0]
    assert "veredicto provisional (revisión manual) no había nada que perseguir" in textos[1]
    assert "Ninguna herramienta podía recuperar lo que faltaba (CROSS_NAME)" in textos[2]
    assert not any("texto técnico" in t for t in textos)


def test_avisos_del_agente() -> None:
    resultado = _resultado([_paso("FRONT_EXPIRY_CONSISTENCY", StepStatus.NOT_EVALUABLE,
                                  CauseCode.FIELD_NOT_FOUND)])
    resultado["avisos"] = [
        {"codigo": "ACEPTADO_SIN_COMPROBAR", "verificacion": "FRONT_EXPIRY_CONSISTENCY",
         "causa": "FIELD_NOT_FOUND", "texto": "t"},
        {"codigo": "NUEVA_CAPTURA", "cara": "front", "verificaciones": ["DATES"], "texto": "t"},
    ]
    exp = explain_parts(resultado)
    assert [f.texto for f in exp.avisos] == [
        "El documento se acepta sin haber comprobado Nombre de FRONT_EXPIRY_CONSISTENCY: "
        "falta una de las dos apariciones.",
        "Conviene una nueva captura del anverso: su imagen está por debajo del umbral de "
        "calidad y deja sin comprobar DATES."]
    assert exp.texto().rstrip().endswith("DATES.") and "Avisos:" in exp.texto()
