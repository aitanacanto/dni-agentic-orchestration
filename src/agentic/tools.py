"""Herramientas del agente (D y E): las relecturas que el planificador puede elegir.

Cada una dice qué verificaciones puede dejar evaluables, de qué cara lee, cuánto cuesta y
cuándo es aplicable; no decide nada. Siguen las reglas de la relectura: solo recuperan lo
que falta, nunca sobrescriben, un intento por documento y nunca sobre una cara por debajo
del umbral. En las redundancias, «falta el dato» exige además que la otra aparición sí se
haya leído: si no, recuperar una no deja la verificación evaluable. El coste es el medido
en una ejecución versionada y solo sirve para ordenar candidatas.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from PIL import Image

from src.agentic.nodes.support_nodes import (
    NAME_FIELDS,
    recover_field,
    recover_log_entry,
    with_recovered_names,
)
from src.agentic.policy import current_values
from src.contract import StepResult, StepStatus
from src.reread.field_reread import OcrFn
from src.reread.redundancy_reread import reread_redundancy

# Verificación que usa cada campo que se puede recuperar; la evaluación la usa para saber
# si una ejecución fue útil.
CAMPO_VERIFICACION: dict[str, str] = {
    "given_name": "CROSS_NAME",
    "surnames": "CROSS_NAME",
    "sex": "CROSS_SEX",
    "expiry_date": "FRONT_EXPIRY_CONSISTENCY",
    "document_number_principal": "FRONT_NIF_CONSISTENCY",
}

# Orden fijo del catálogo: último desempate del planificador de reglas.
ORDEN_FIJO: tuple[str, ...] = ("releer_nombre", "releer_sexo", "releer_validez", "releer_nif")

PENDIENTE_DE_MEDIR = "sin medir: scripts/component_evaluation/probe_front_redundancies.py"


@dataclass(frozen=True)
class Ejecucion:
    """Lo que devuelve una herramienta. No toca el estado: lo incorpora el nodo actuar."""

    pasos: tuple[StepResult, ...] = ()
    registro: tuple[dict, ...] = ()  # una entrada de support_log por campo intentado
    # {campo: (valor, método)} recuperado: la declaración de origen de cada dato añadido.
    incorporado: dict[str, tuple[str, str]] = field(default_factory=dict)
    campos_anverso: dict | None = None  # los campos del anverso tras incorporar, si cambian


@dataclass(frozen=True)
class Herramienta:
    nombre: str
    descripcion: str                  # una línea; es lo que ve el planificador LLM
    verificaciones: tuple[str, ...]   # huecos que puede cubrir
    cara: str                         # front | back: de qué imagen lee
    coste_ms: float | None            # None: sin medir
    coste_origen: str                 # medición de la que sale la cifra
    dato_vacio: Callable[[dict], bool]
    leer: Callable[[dict], Ejecucion]

    def aplicable(self, estado: dict) -> bool:
        """Su cara pasa el filtro, el dato falta y no se ha intentado antes."""
        return (self.cara not in (estado.get("quality_below") or ())
                and self.nombre not in (estado.get("intentos") or ())
                and self.dato_vacio(estado))

    def ejecutar(self, estado: dict) -> Ejecucion:
        """Ejecuta la herramienta; elegir una que no es aplicable es un error de programación."""
        if not self.aplicable(estado):
            raise ValueError(f"{self.nombre} no es aplicable en este estado")
        return self.leer(estado)


def catalogo(ocr_fn: OcrFn) -> dict[str, Herramienta]:
    """Las herramientas del agente, ligadas al OCR del recorte, en ORDEN_FIJO."""
    herramientas = [
        # Nombre y apellidos juntos: recuperar solo uno deja una comparación parcial.
        Herramienta(
            nombre="releer_nombre",
            descripcion="Relee nombre y apellidos del anverso en su banda recortada, "
                        "solo los que no se leyeron.",
            verificaciones=("CROSS_NAME",),
            cara="front",
            coste_ms=595.3,  # given_name (226,8 ms) más surnames (368,5 ms)
            coste_origen="sistema C en los 54 degradados: media de las relecturas "
                         "'recuperar' de given_name y surnames (17 cada una)",
            dato_vacio=_nombre_vacio,
            leer=lambda estado: _recuperar(estado, ("given_name", "surnames"), ocr_fn),
        ),
        Herramienta(
            nombre="releer_sexo",
            descripcion="Relee el sexo del anverso en su recorte ampliado, si no se leyó.",
            verificaciones=("CROSS_SEX",),
            cara="front",
            coste_ms=150.9,
            coste_origen="sistema C en los 54 degradados: media de las 13 relecturas "
                         "'recuperar' de sex",
            dato_vacio=_sexo_vacio,
            leer=lambda estado: _recuperar(estado, ("sex",), ocr_fn),
        ),
        Herramienta(
            nombre="releer_validez",
            descripcion="Relee la fecha de validez junto a su etiqueta, si no se leyó y "
                        "hay una fecha compacta con la que compararla.",
            verificaciones=("FRONT_EXPIRY_CONSISTENCY",),
            cara="front",
            coste_ms=246.6,
            coste_origen="probe_front_redundancies.py en los 81 documentos: media de las "
                         "relecturas de expiry_date (coste_ms_media)",
            dato_vacio=_validez_vacia,
            leer=lambda estado: releer_validez(estado, ocr_fn),
        ),
        Herramienta(
            nombre="releer_nif",
            descripcion="Relee el NIF principal junto a la etiqueta DNI, si solo se leyó "
                        "la repetición lateral.",
            verificaciones=("FRONT_NIF_CONSISTENCY",),
            cara="front",
            coste_ms=199.3,
            coste_origen="probe_front_redundancies.py en los 81 documentos: media de las "
                         "relecturas de document_number_principal (coste_ms_media)",
            dato_vacio=_nif_vacio,
            leer=lambda estado: releer_nif(estado, ocr_fn),
        ),
    ]
    out = {h.nombre: h for h in herramientas}
    assert tuple(out) == ORDEN_FIJO
    return out


def releer_validez(estado: dict, ocr_fn: OcrFn) -> Ejecucion:
    """Relee la validez junto a su etiqueta y, si sale, la añade a las fechas por etiqueta."""
    r, value, registro = _releer_aparicion("expiry_date", estado, ocr_fn)
    if not value:
        return Ejecucion((r,), (registro,))
    fields = dict(estado["front"]["fields"])
    # Solo se añade la aparición que faltaba; build_evidence no lee dates_by_label, así que
    # las fechas de la evidencia no cambian.
    fields["dates_by_label"] = {**(fields.get("dates_by_label") or {}), "expiry_date": value}
    fields["field_origins"] = {**(fields.get("field_origins") or {}),
                               "dates_by_label": "anverso_ocr"}
    return Ejecucion((r,), (registro,), {"expiry_date": (value, r.provenance.method)}, fields)


def releer_nif(estado: dict, ocr_fn: OcrFn) -> Ejecucion:
    """Relee el NIF principal y, si sale, lo añade como segunda aparición."""
    r, value, registro = _releer_aparicion("document_number_principal", estado, ocr_fn)
    if not value:
        return Ejecucion((r,), (registro,))
    fields = dict(estado["front"]["fields"])
    if len(apariciones_nif(fields)) >= 2:  # la precondición lo impide: nunca una tercera
        return Ejecucion((r,), ({**registro, "incorporated": False},))
    box = r.evidence.obtained_bbox
    # Con su posición y confianza 0, porque la relectura no usa la confianza del OCR. El
    # NIF del documento (el de NIF_MOD23 y CROSS_NIF) no se toca.
    fields["document_number_occurrences"] = [
        *(fields.get("document_number_occurrences") or []),
        {"value": value, "bbox": box.model_dump() if box else None, "confidence": 0.0}]
    fields["field_origins"] = {**(fields.get("field_origins") or {}),
                               "document_number_occurrences": "anverso_ocr"}
    return Ejecucion((r,), (registro,),
                     {"document_number_principal": (value, r.provenance.method)}, fields)


def apariciones_nif(fields: dict) -> list[dict]:
    """Las apariciones del NIF leídas en el anverso."""
    return [o for o in fields.get("document_number_occurrences") or []
            if isinstance(o, dict) and o.get("value")]


def es_lateral(occ: dict, ancho: int) -> bool:
    """Si una aparición del NIF es la repetición lateral, en el cuarto izquierdo del anverso."""
    bbox = occ.get("bbox")
    return bool(bbox) and bbox["x_max"] < 0.25 * ancho


def _recuperar(estado: dict, campos: tuple[str, ...], ocr_fn: OcrFn) -> Ejecucion:
    """Relee los campos vacíos, igual que la rama «recuperar» de B y C."""
    front = estado["front"]
    words = front.get("words") or []
    values = current_values(estado)
    pasos, registro, incorporado = [], [], {}
    for campo in campos:
        if values[campo]:
            continue  # solo lo que falta
        paso, entrada = recover_field(campo, estado["front_path"], words, values[campo], ocr_fn)
        if entrada["value"]:
            incorporado[campo] = (entrada["value"], paso.provenance.method)
        pasos.append(paso)
        registro.append(entrada)

    campos_anverso = None
    if any(c in incorporado for c in NAME_FIELDS):
        campos_anverso = with_recovered_names(front, incorporado)["fields"]
    return Ejecucion(tuple(pasos), tuple(registro), incorporado, campos_anverso)


def _releer_aparicion(campo: str, estado: dict, ocr_fn: OcrFn
                      ) -> tuple[StepResult, str | None, dict]:
    """Relee una aparición de una redundancia: (paso, valor recuperado, entrada del registro)."""
    front = estado["front"]
    r = reread_redundancy(campo, estado["front_path"], front.get("words") or [], ocr_fn=ocr_fn)
    value = r.evidence.obtained_text if r.status is StepStatus.PASSED else None
    return r, value, recover_log_entry(campo, r, value)


def _nombre_vacio(estado: dict) -> bool:
    """Falta el nombre o los apellidos."""
    values = current_values(estado)
    return not values["given_name"] or not values["surnames"]


def _sexo_vacio(estado: dict) -> bool:
    """Falta el sexo."""
    return not current_values(estado)["sex"]


def _validez_vacia(estado: dict) -> bool:
    """Falta la validez etiquetada y hay un único compacto con el que compararla."""
    fields = estado["front"]["fields"]
    etiquetada = (fields.get("dates_by_label") or {}).get("expiry_date")
    return not etiquetada and len(_compactos(fields)) == 1


def _compactos(fields: dict) -> list[str]:
    """Las fechas compactas DDMMYY leídas en el anverso."""
    return [c.get("value") for c in fields.get("compact_dates") or []
            if isinstance(c, dict) and c.get("value")]


def _nif_vacio(estado: dict) -> bool:
    """Solo se leyó una aparición del NIF y es la lateral: falta la principal.

    Si la leída fuera la principal, releerla sería comparar un dato consigo mismo.
    """
    occ = apariciones_nif(estado["front"]["fields"])
    if len(occ) != 1:
        return False
    with Image.open(estado["front_path"]) as im:
        ancho = im.size[0]
    return es_lateral(occ[0], ancho)
