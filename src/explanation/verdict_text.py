"""Plantilla de explicación del veredicto: el resultado del sistema en un texto en español.

Son frases fijas rellenadas con los datos, sin modelo de lenguaje: no puede decir nada que
no esté en el resultado, y tampoco decide nada. Cada frase sale de los StepResult del
contrato y guarda su origen, para poder auditarla. Seis partes: el veredicto, qué ha
fallado, qué no se ha podido comprobar, el apoyo, el agente y sus avisos.
- No repite motivos de verificaciones que no han fallado (se cuentan aparte).
- No usa la confianza del OCR como argumento.
- No da por comprobado lo que no se ha comprobado.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from src.contract import CauseCode, FailureCode, StepId, StepResult, StepStatus
from src.contract.legacy_adapter import adapt_verifications
from src.contract.step_result import ImageSide, StepKind
from src.decision.decision_model import DecisionModel

SIN_DATO = "sin dato"

_DECISION = {
    "valido": "VÁLIDO",
    "revision_manual": "REVISIÓN MANUAL",
    "invalido": "INVÁLIDO",
}
_CARA = {
    ImageSide.FRONT: "anverso",
    ImageSide.BACK: "reverso",
    ImageSide.BOTH: "las dos caras",
    ImageSide.UNKNOWN: "el documento",
}
# campo -> (cómo se nombra, si es plural para concordar el verbo)
_CAMPO_RELECTURA = {
    "given_name": ("el nombre", False),
    "surnames": ("los apellidos", True),
    "sex": ("el sexo", False),
    "expiry_date": ("la fecha de validez junto a su etiqueta", False),
    "document_number_principal": ("el NIF principal", False),
}
_CAMPO_FEMENINO = {"expiry_date"}  # para concordar el pronombre: localizándola
_ESTRATEGIA = {"etiqueta": "por su etiqueta", "posicion": "por su posición en el documento"}
_DIGITO_MRZ = {
    "document_number": "el del número de documento",
    "birth_date": "el de la fecha de nacimiento",
    "expiry_date": "el de la fecha de validez",
    "composite": "el compuesto",
}
# Para cada comparación con la MRZ: (dato del anverso en la evidencia, qué falta si no está
# en el anverso, qué falta si no está en la MRZ).
_LADO_FALTANTE = {
    StepId.CROSS_NAME: ("front_value", "no se leyó el nombre en el anverso",
                        "la MRZ no aporta el nombre"),
    StepId.CROSS_SEX: ("front_value", "no se leyó el sexo en el anverso",
                       "la MRZ no aporta el sexo"),
    StepId.CROSS_SUPPORT: ("front_value", "no se leyó el número de soporte en el anverso",
                           "la MRZ no aporta el número de documento"),
    StepId.CROSS_BIRTHDATE: ("front_dates", "no se leyó ninguna fecha impresa en el anverso",
                             "la MRZ no aporta la fecha de nacimiento"),
}
_OBJETIVO = {
    "completar_cobertura": "completar las comprobaciones centrales",
    "verificar_aceptacion": "comprobar las redundancias del anverso antes de aceptar",
    "ninguno": "ninguno",
}
_HERRAMIENTA = {
    "releer_nombre": "releer nombre y apellidos",
    "releer_sexo": "releer el sexo",
    "releer_validez": "releer la fecha de validez junto a su etiqueta",
    "releer_nif": "releer el NIF principal",
}
_VEREDICTO_PROVISIONAL = {
    "valido": "válido",
    "revision_manual": "revisión manual",
    "invalido": "inválido",
}
_CAUSA_CORTA = {
    "FIELD_NOT_FOUND": "falta una de las dos apariciones",
    "AMBIGUOUS_READING": "hay más de una lectura candidata",
    "LOW_OCR_CONFIDENCE": "una lectura no alcanza la confianza mínima",
    "INVALID_COMPARISON_SOURCE": "los dos lados no tienen el origen exigido",
    "INSUFFICIENT_IMAGE_QUALITY": "la imagen está por debajo del umbral de calidad",
}


@dataclass(frozen=True)
class Frase:
    """Una frase del texto y el dato del que sale."""

    texto: str
    origen: str


@dataclass(frozen=True)
class Explicacion:
    """Las seis partes por separado, más lo que se ha dejado fuera."""

    veredicto: Frase
    fallos: list[Frase] = field(default_factory=list)
    sin_comprobar: list[Frase] = field(default_factory=list)
    apoyo: list[Frase] = field(default_factory=list)
    agente: list[Frase] = field(default_factory=list)
    avisos: list[Frase] = field(default_factory=list)
    # (motivo, verificación a la que apunta, su estado real): motivos que no se repiten.
    motivos_filtrados: list[tuple[str, str, str]] = field(default_factory=list)
    # Ninguna verificación llegó a evaluarse, que no es lo mismo que no fallar ninguna.
    nada_evaluado: bool = False

    @property
    def frases(self) -> list[Frase]:
        return [self.veredicto, *self.fallos, *self.sin_comprobar, *self.apoyo,
                *self.agente, *self.avisos]

    def texto(self) -> str:
        """El texto completo, por bloques."""
        bloques = [self.veredicto.texto]
        if self.fallos:
            titulo = f"Ha fallado {_plural(len(self.fallos), 'comprobación', 'comprobaciones')}:"
            bloques.append(_bloque(titulo, self.fallos))
        elif self.nada_evaluado:
            bloques.append("Ninguna comprobación llegó a evaluarse.")
        else:
            bloques.append("No ha fallado ninguna comprobación.")
        if self.sin_comprobar:
            bloques.append(_bloque(f"Sin comprobar ({len(self.sin_comprobar)}):",
                                   self.sin_comprobar))
        else:
            bloques.append("Todas las comprobaciones se han podido evaluar.")
        if self.apoyo:
            bloques.append(_bloque("Funciones de apoyo:", self.apoyo))
        if self.agente:
            bloques.append(_bloque("Qué hizo el agente:", self.agente))
        if self.avisos:
            bloques.append(_bloque("Avisos:", self.avisos))
        return "\n\n".join(bloques) + "\n"


def explain(result: dict) -> str:
    """El texto completo de la explicación del veredicto."""
    return explain_parts(result).texto()


def explain_parts(result: dict) -> Explicacion:
    """Las seis partes de la explicación, cada frase con su origen."""
    vr = result["validation_result"]
    pasos = result.get("steps") or adapt_verifications(result)
    checks = {p.step_id.value: p for p in pasos if p.kind is StepKind.CHECK}
    nombres = {v.code: v.name for v in vr.verifications}

    return Explicacion(
        veredicto=_veredicto(vr, checks, nombres),
        fallos=[_fallo(p, nombres) for p in checks.values() if p.status is StepStatus.FAILED],
        sin_comprobar=[_sin_comprobar(p, nombres) for p in checks.values()
                       if p.status is StepStatus.NOT_EVALUABLE],
        apoyo=_apoyo(result, pasos),
        agente=_agente(result, nombres),
        avisos=_avisos(result, nombres),
        motivos_filtrados=_motivos_filtrados(vr, checks),
        nada_evaluado=not any(p.status in (StepStatus.PASSED, StepStatus.FAILED)
                              for p in checks.values()),
    )


def _plural(n: int, singular: str, plural: str) -> str:
    """«1 comprobación» o «n comprobaciones»."""
    return f"1 {singular}" if n == 1 else f"{n} {plural}"


def _bloque(titulo: str, frases: list[Frase]) -> str:
    """Un título y sus frases en viñetas."""
    return "\n".join([titulo, *(f"· {f.texto}" for f in frases)])


def _nombres_de(codigos, nombres: dict[str, str]) -> str:
    """Nombres legibles de unas verificaciones, separados por comas."""
    return ", ".join(nombres.get(c, c) for c in codigos)


def _valor(v) -> str:
    """El valor como texto, o «sin dato»."""
    return str(v) if v not in (None, "") else SIN_DATO


def _origen(paso: StepResult) -> str:
    """Origen de la frase de una verificación: STEP:código:motivo."""
    motivo = paso.reason_code.value if paso.reason_code else ""
    return f"STEP:{paso.step_id.value}:{motivo}"


def _veredicto(vr, checks: dict[str, StepResult], nombres: dict[str, str]) -> Frase:
    """La frase del veredicto y de la regla que lo produjo."""
    decision = _DECISION.get(vr.decision.value, vr.decision.value.upper())
    modo = vr.decision_mode
    score = round(vr.score_documental * 100)
    origen = f"decision_mode:{modo}"

    if modo == "hard_rule_failure":
        duras = [v.code for v in vr.verifications if v.passed is False and v.is_hard_rule]
        encabezado = ("Ha fallado una comprobación determinante" if len(duras) == 1
                      else "Han fallado comprobaciones determinantes")
        return Frase(
            f"VEREDICTO: {decision}. {encabezado}: {_nombres_de(duras, nombres)}. "
            f"Una sola basta para rechazar el documento.",
            origen)
    if modo == "capped_at_review":
        return Frase(
            f"VEREDICTO: {decision}. Hay comprobaciones no superadas que no prueban "
            f"manipulación, pero impiden aceptar el documento automáticamente. "
            f"Puntuación de lo comprobado: {score}/100.",
            origen)
    if modo == "insufficient_coverage":
        evaluadas = [p for p in checks.values()
                     if p.status in (StepStatus.PASSED, StepStatus.FAILED)]
        if not evaluadas:
            return Frase(
                f"VEREDICTO: {decision}. No se ha podido evaluar ninguna comprobación, "
                f"así que no hay evidencia ni a favor ni en contra del documento.",
                origen)
        faltan = [c for c in DecisionModel.CORE_VERIFICATIONS
                  if c in checks and checks[c].status is StepStatus.NOT_EVALUABLE]
        return Frase(
            f"VEREDICTO: {decision}. Quedan comprobaciones centrales sin evaluar: "
            f"{_nombres_de(faltan, nombres)}. No puede afirmarse que el documento sea "
            f"correcto. Puntuación de lo comprobado: {score}/100.",
            origen)
    if modo == "missing_required_fields":
        campos = [r.field for r in vr.reasons if r.code == "MISSING_REQUIRED_FIELDS" and r.field]
        detalle = f" ({', '.join(campos)})" if campos else ""
        return Frase(
            f"VEREDICTO: {decision}. Faltan campos obligatorios del documento{detalle}, "
            f"así que no puede aceptarse automáticamente.",
            origen)

    # Por score ponderado
    if vr.decision.value == "valido":
        return Frase(
            f"VEREDICTO: {decision}. Se han superado todas las comprobaciones evaluadas y "
            f"las centrales están todas evaluadas. Puntuación de lo comprobado: {score}/100.",
            origen)
    if vr.decision.value == "revision_manual":
        return Frase(
            f"VEREDICTO: {decision}. La puntuación de lo comprobado, {score}/100, no alcanza "
            f"el mínimo para aceptar el documento automáticamente.",
            origen)
    return Frase(
        f"VEREDICTO: {decision}. La puntuación de lo comprobado, {score}/100, queda por debajo "
        f"del mínimo exigido.",
        origen)


def _fallo(paso: StepResult, nombres: dict[str, str]) -> Frase:
    """La frase de una verificación fallida."""
    nombre = nombres.get(paso.step_id.value, paso.step_id.value)
    texto = _texto_fallo(paso.reason_code, paso.evidence)
    if texto is None:  # un código sin frase se dice, no se calla
        codigo = paso.reason_code.value if paso.reason_code else "?"
        texto = f"no superada, con el código {codigo}, para el que esta plantilla no tiene frase."
    if paso.conclusive is False:
        texto += " No es concluyente: no prueba una manipulación."
    return Frase(f"{nombre}: {texto}", _origen(paso))


def _texto_fallo(code, ev) -> str | None:
    """Frase de cada código de fallo; None si no tiene."""
    match code:
        case FailureCode.NIF_MISSING:
            return "no se ha leído ningún NIF en el documento."
        case FailureCode.NIF_FORMAT_INVALID:
            return f"el NIF leído ({_valor(ev.nif_value)}) no tiene el formato de un DNI español."
        case FailureCode.NIF_CHECKSUM_FAIL:
            return (f"la letra de control del NIF {_valor(ev.nif_value)} no corresponde a "
                    f"sus dígitos.")
        case FailureCode.CROSS_DOCNUM_MISMATCH:
            return (f"el NIF del anverso ({_valor(ev.front_value)}) y el del reverso "
                    f"({_valor(ev.back_value)}) no coinciden.")
        case FailureCode.CROSS_NIF_NOT_COMPARABLE:
            return (f"no hay NIF utilizable en una de las dos caras para contrastar: anverso "
                    f"{_valor(ev.front_value)}, reverso {_valor(ev.back_value)}. No se ha podido "
                    f"contrastar.")
        case FailureCode.NO_MRZ_PARSED:
            return "no se ha podido interpretar la MRZ del reverso."
        case FailureCode.MRZ_PARTIAL_CHECKDIGIT_FAIL:
            return f"un dígito de control de la MRZ no cuadra ({_digitos_fallidos(ev)})."
        case FailureCode.MRZ_MULTIPLE_CHECKDIGIT_FAIL:
            return f"varios dígitos de control de la MRZ no cuadran ({_digitos_fallidos(ev)})."
        case FailureCode.DATES_MISSING:
            return (f"faltan fechas para comprobar su coherencia: nacimiento "
                    f"{_valor(ev.birth_date)}, validez {_valor(ev.expiry_date)}.")
        case FailureCode.DATES_INCONSISTENT:
            return (f"las fechas del documento no son coherentes entre sí: nacimiento "
                    f"{_valor(ev.birth_date)}, emisión {_valor(ev.issue_date)}, validez "
                    f"{_valor(ev.expiry_date)}.")
        case FailureCode.MRZ_NAME_MISMATCH:
            return (f"el nombre del anverso ({_valor(ev.front_value)}) y el de la MRZ "
                    f"({_valor(ev.mrz_value)}) no coinciden{_detalle_componentes(ev)}.")
        case FailureCode.MRZ_NAME_WEAK_MATCH:
            return (f"el nombre del anverso ({_valor(ev.front_value)}) y el de la MRZ "
                    f"({_valor(ev.mrz_value)}) se parecen pero no llegan a coincidir"
                    f"{_detalle_componentes(ev)}.")
        case FailureCode.CROSS_SUPPORT_MISMATCH:
            return (f"el número de soporte del anverso ({_valor(ev.front_value)}) no coincide "
                    f"con el de la MRZ ({_valor(ev.mrz_value)}).")
        case FailureCode.CROSS_SEX_MISMATCH:
            return (f"el sexo del anverso ({_valor(ev.front_value)}) no coincide con el de la "
                    f"MRZ ({_valor(ev.mrz_value)}).")
        case FailureCode.CROSS_SEX_UNREADABLE:
            return (f"el carácter de sexo de la MRZ no es legible ({_valor(ev.mrz_raw_char)}), "
                    f"así que no se ha podido contrastar con el del anverso "
                    f"({_valor(ev.front_value)}).")
        case FailureCode.CROSS_BIRTHDATE_MISMATCH:
            impresas = ", ".join(ev.front_dates) or SIN_DATO
            return (f"la fecha de nacimiento de la MRZ ({_valor(ev.mrz_value)}) no figura entre "
                    f"las fechas impresas en el anverso ({impresas}).")
        case FailureCode.FRONT_NIF_INCONSISTENT:
            return (f"las dos apariciones del NIF en el anverso no coinciden entre sí: "
                    f"{', '.join(ev.distinct_values)}.")
        case FailureCode.FRONT_EXPIRY_INCONSISTENT:
            return (f"las dos apariciones de la fecha de validez del anverso no coinciden: "
                    f"{_valor(ev.labeled_value)} junto a la etiqueta y "
                    f"{_valor(ev.compact_value)} en el margen.")
        case FailureCode.FRONT_SUPPORT_INCONSISTENT:
            return (f"las apariciones del número de soporte en el anverso no coinciden entre "
                    f"sí: {', '.join(ev.accepted_values)}.")
        case FailureCode.FRONT_SUPPORT_CONFUSABLE:
            return (f"las apariciones del número de soporte en el anverso difieren en un "
                    f"carácter confundible: {', '.join(ev.accepted_values)}. No se da por "
                    f"probada una manipulación.")
        case FailureCode.IMAGE_QUALITY_BELOW_THRESHOLD:
            return _texto_calidad(ev)
    return None


def _digitos_fallidos(ev) -> str:
    """Qué dígitos de control de la MRZ no cuadran, en palabras."""
    digitos = ev.check_digits.model_dump() if ev and ev.check_digits else {}
    fallidos = [_DIGITO_MRZ.get(k, k) for k, ok in digitos.items() if ok is False]
    return ", ".join(fallidos) if fallidos else "alguno"


def _texto_calidad(ev) -> str:
    """Qué métrica de calidad queda por debajo y su mínimo."""
    motivos = []
    if ev.focus_below:
        motivos.append(f"enfoque {ev.focus:.1f} (mínimo {ev.focus_threshold:.1f})")
    if ev.jpeg_quality_below:
        motivos.append(f"calidad JPEG {ev.jpeg_quality} (mínimo {ev.jpeg_quality_threshold:.2f})")
    detalle = f": {', '.join(motivos)}" if motivos else ""
    return f"la imagen está por debajo del umbral de calidad{detalle}."


def _detalle_componentes(ev) -> str:
    """Qué componente del nombre discrepa, cuando la evidencia lo separa."""
    malos = [c for c in ev.components if c.status in ("mismatch", "weak_match")]
    if not malos:
        return ""
    partes = [f"{c.component}: {_valor(c.front_value)} frente a {_valor(c.mrz_value)}"
              for c in malos]
    return " (" + "; ".join(partes) + ")"


def _sin_comprobar(paso: StepResult, nombres: dict[str, str]) -> Frase:
    """La frase de una verificación que no se ha podido evaluar."""
    nombre = nombres.get(paso.step_id.value, paso.step_id.value)
    texto = _texto_causa(paso)
    if texto is None:
        causa = paso.reason_code.value if paso.reason_code else "?"
        texto = f"sin evaluar, con la causa {causa}, para la que esta plantilla no tiene frase."
    return Frase(f"{nombre}: {texto}", _origen(paso))


def _texto_causa(paso: StepResult) -> str | None:
    """Frase de cada causa de no evaluación; None si no tiene."""
    ev = paso.evidence
    cara = _CARA.get(paso.provenance.image, "el documento")
    match paso.reason_code:
        case CauseCode.INSUFFICIENT_IMAGE_QUALITY:
            if paso.provenance.image is ImageSide.BOTH:
                sujeto = "las imágenes de las dos caras están"
            else:
                sujeto = f"la imagen del {cara} está"
            return f"{sujeto} por debajo del umbral de calidad, así que no se ha comprobado."
        case CauseCode.FIELD_NOT_FOUND:
            detalle = _falta_el_lado(paso)
            if detalle:
                return f"{detalle}, así que no hay con qué contrastar."
            return "falta alguno de los datos que compara, así que no se ha comprobado."
        case CauseCode.DEPENDENCY_NOT_EVALUABLE:
            return "depende de la MRZ del reverso, que no se ha podido interpretar."
        case CauseCode.INVALID_COMPARISON_SOURCE:
            origenes = ""
            if ev is not None and ev.sources is not None:
                origenes = (f" (los dos lados vienen de {_valor(ev.sources.origin_a)} y "
                            f"{_valor(ev.sources.origin_b)})")
            return (f"los dos lados de la comparación no proceden de fuentes independientes"
                    f"{origenes}, así que compararlos no probaría nada.")
        case CauseCode.AMBIGUOUS_READING:
            candidatas = ""
            if ev is not None and getattr(ev, "compact_candidates", ()):
                candidatas = f" ({', '.join(ev.compact_candidates)})"
            return f"hay más de una lectura candidata{candidatas} y no se elige ninguna."
        case CauseCode.LOW_OCR_CONFIDENCE:
            return ("el sistema descartó una de las lecturas por no alcanzar la confianza "
                    "mínima que exige para contarla, así que no quedan dos valores que comparar.")
        case CauseCode.UNVERIFIED_READING:
            return ("hay lectura, pero el dígito de control que la cubre no cuadra, así que no "
                    "se da por verificada.")
        case CauseCode.INPUT_NOT_PROVIDED:
            return f"no se ha aportado la imagen necesaria ({cara})."
        case CauseCode.METRIC_NOT_AVAILABLE:
            return "no se ha podido calcular la métrica que necesita."
        case CauseCode.REGION_NOT_FOUND:
            return "no se ha localizado en la imagen la zona donde debería estar el dato."
        case CauseCode.INTERNAL_ERROR:
            return "se interrumpió por un error interno del sistema."
        case CauseCode.VERSION_NOT_APPLICABLE:
            return "no aplica a esta versión del documento."
    return None


def _falta_el_lado(paso: StepResult) -> str | None:
    """Si falta un dato, qué lado de la comparación es, cuando la evidencia lo dice."""
    ev = paso.evidence
    if paso.step_id is StepId.FRONT_EXPIRY_CONSISTENCY and ev is not None:
        if ev.labeled_value and not ev.compact_value:
            return "solo se leyó la fecha junto a la etiqueta, no la del margen"
        if ev.compact_value and not ev.labeled_value:
            return "solo se leyó la fecha del margen, no la que va junto a la etiqueta"
        return "no se leyó ninguna de las dos apariciones de la fecha de validez"
    if paso.step_id in (StepId.FRONT_NIF_CONSISTENCY, StepId.FRONT_SUPPORT_CONSISTENCY):
        n = len(ev.occurrences) if ev is not None else 0
        if n == 1:
            return "solo se leyó una de las dos apariciones"
        return "no se leyó ninguna de las dos apariciones"

    lados = _LADO_FALTANTE.get(paso.step_id)
    if lados is None or ev is None:
        return None
    dato_anverso, falta_anverso, falta_mrz = lados
    if not getattr(ev, dato_anverso):
        return falta_anverso
    if not ev.mrz_value:
        return falta_mrz
    return None


def _apoyo(result: dict, pasos: list[StepResult]) -> list[Frase]:
    """Lo que hicieron el filtro de calidad y las relecturas."""
    frases: list[Frase] = []
    calidad = [p for p in pasos if p.step_id is StepId.IMAGE_QUALITY]
    if calidad:
        frases.append(_frase_calidad(calidad))
    frases += [_frase_relectura(p) for p in pasos if p.step_id is StepId.FIELD_REREAD]
    # Las relecturas de comprobación de B van sobre campos ya leídos y se descartan:
    # no son un StepResult, solo un coste.
    frases += [_frase_descartada(e) for e in result.get("support_log") or [] if e.get("discarded")]
    return frases


def _frase_calidad(calidad: list[StepResult]) -> Frase:
    """Qué caras quedaron por encima y por debajo del umbral."""
    grupos: dict[str, list[str]] = {}
    for paso in calidad:
        cara = _CARA.get(paso.provenance.image, "imagen")
        grupos.setdefault(_estado_calidad(paso.status), []).append(cara)
    partes = [f"{' y '.join(caras)} {estado}" for estado, caras in grupos.items()]
    return Frase("Calidad de imagen: " + ", ".join(partes) + ".",
                 f"STEP:{StepId.IMAGE_QUALITY.value}")


def _estado_calidad(status: StepStatus) -> str:
    """El estado del filtro en palabras."""
    if status is StepStatus.FAILED:
        return "por debajo del umbral"
    if status is StepStatus.PASSED:
        return "por encima del umbral"
    return "sin medir"


def _frase_relectura(paso: StepResult) -> Frase:
    """Qué dio la relectura de un campo."""
    ev = paso.evidence
    campo, plural = _CAMPO_RELECTURA.get(ev.field if ev else "", ("un campo", False))
    if paso.status is StepStatus.PASSED:
        verbo = "se recuperaron" if plural else "se recuperó"
        como = _ESTRATEGIA.get(ev.strategy, f"por {ev.strategy}")
        texto = (f"Relectura del anverso: {verbo} {campo} («{ev.obtained_text}»), "
                 f"{_localizando(ev.field, plural)} {como}.")
    elif paso.reason_code is CauseCode.AMBIGUOUS_READING:
        texto = (f"Relectura del anverso: {campo} dio más de una lectura "
                 f"({', '.join(ev.readings)}) y no se eligió ninguna.")
    elif paso.reason_code is CauseCode.REGION_NOT_FOUND:
        texto = f"Relectura del anverso: no se localizó la zona donde debería estar {campo}."
    else:
        texto = f"Relectura del anverso: el recorte no devolvió ningún valor para {campo}."
    motivo = paso.reason_code.value if paso.reason_code else "PASSED"
    return Frase(texto, f"STEP:{StepId.FIELD_REREAD.value}:{motivo}")


def _localizando(campo: str, plural: bool) -> str:
    """«localizándolo» concordado con el campo."""
    if plural:
        return "localizándolos"
    return "localizándola" if campo in _CAMPO_FEMENINO else "localizándolo"


def _frase_descartada(entrada: dict) -> Frase:
    """Una relectura de comprobación de B, cuyo resultado se descarta."""
    campo = _CAMPO_RELECTURA.get(entrada["target"], (entrada["target"], False))[0]
    if entrada.get("discrepancy"):
        lecturas = ", ".join(entrada.get("readings") or [])
        resultado = (f" La relectura leyó {lecturas}, que no coincide con el valor leído antes "
                     f"({entrada.get('previous')}).")
    else:
        resultado = " Coincide con la lectura anterior."
    return Frase(f"Relectura de comprobación: se volvió a leer {campo} y el resultado se "
                 f"descartó.{resultado}", "SUPPORT_LOG:FIELD_REREAD:descartar")


def _agente(result: dict, nombres: dict[str, str]) -> list[Frase]:
    """Una frase por decisión del agente (D y E)."""
    frases = []
    for e in result.get("agent_log") or []:
        objetivo = _OBJETIVO.get(e["objetivo"], e["objetivo"])
        if e["accion"] == "terminar":
            texto = f"Vuelta {e['iteracion']} (objetivo: {objetivo}): terminó."
            por_que = _por_que_termina(e, nombres)
            texto += f" {por_que}" if por_que else ""
        else:
            hueco = nombres.get(e["objetivo_hueco"], e["objetivo_hueco"])
            herramienta = _HERRAMIENTA.get(e["accion"], e["accion"])
            texto = (f"Vuelta {e['iteracion']} (objetivo: {objetivo}): "
                     f"{herramienta} para poder evaluar {hueco}.")
        texto += _quien_decidio(e)
        frases.append(Frase(texto, f"AGENT_LOG:{e['iteracion']}:{e['decidido_por']}"))
    return frases


def _quien_decidio(e: dict) -> str:
    """Quién eligió la acción; del modelo de lenguaje, su motivo como opinión, no evidencia."""
    if e["decidido_por"] == "llm":
        return (f" Lo eligió el modelo de lenguaje. Opinión del modelo, no evidencia: "
                f"«{e['motivo']}».")
    if e["decidido_por"] == "respaldo":
        return (" El modelo de lenguaje no dio una respuesta válida y decidió el planificador "
                "de reglas.")
    return " Lo decidió el planificador de reglas."


def _por_que_termina(e: dict, nombres: dict[str, str]) -> str:
    """Por qué terminó el agente, con los datos de la decisión y no con su motivo."""
    if e["presupuesto"] <= 0:
        return "Se agotó el presupuesto de acciones."
    if e["objetivo"] == "ninguno":
        veredicto = _VEREDICTO_PROVISIONAL.get(e["veredicto_provisional"],
                                               e["veredicto_provisional"])
        return f"Con el veredicto provisional ({veredicto}) no había nada que perseguir."
    if not e["huecos"]:
        return "No quedaba ninguna comprobación por recuperar."
    if not e["candidatas"]:
        faltan = _nombres_de([h["verificacion"] for h in e["huecos"]], nombres)
        return f"Ninguna herramienta podía recuperar lo que faltaba ({faltan})."
    return ""


def _avisos(result: dict, nombres: dict[str, str]) -> list[Frase]:
    """Los avisos del agente: lo que no pudo comprobar, sin cambiar el veredicto."""
    frases = []
    for a in result.get("avisos") or []:
        if a["codigo"] == "ACEPTADO_SIN_COMPROBAR":
            causa = _CAUSA_CORTA.get(a["causa"], a["causa"])
            texto = (f"El documento se acepta sin haber comprobado "
                     f"{nombres.get(a['verificacion'], a['verificacion'])}: {causa}.")
        elif a["codigo"] == "NUEVA_CAPTURA":
            cara = {"front": "anverso", "back": "reverso"}.get(a["cara"], a["cara"])
            texto = (f"Conviene una nueva captura del {cara}: su imagen está por debajo del "
                     f"umbral de calidad y deja sin comprobar "
                     f"{_nombres_de(a['verificaciones'], nombres)}.")
        else:
            texto = f"{a.get('texto', a['codigo'])}."
        frases.append(Frase(texto, f"AVISO:{a['codigo']}"))
    return frases


def _motivos_filtrados(vr, checks: dict[str, StepResult]) -> list[tuple[str, str, str]]:
    """Motivos del modelo de decisión sobre verificaciones que no están fallidas.

    El texto se construye desde las verificaciones, así que no llegan a él: solo se cuentan.
    """
    fuera = []
    for r in vr.reasons:
        codigo = DecisionModel.REASON_TO_VERIF.get(r.code)
        paso = checks.get(codigo) if codigo else None
        if paso is not None and paso.status is not StepStatus.FAILED:
            estado = paso.status.value + (f":{paso.reason_code.value}" if paso.reason_code else "")
            fuera.append((r.code, codigo, estado))
    return fuera
