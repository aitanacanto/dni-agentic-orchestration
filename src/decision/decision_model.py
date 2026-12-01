"""Modelo de decisión determinista: verificaciones, veredicto y motivos.

Construye las 11 verificaciones con los campos, la MRZ y la evidencia, decide el
veredicto (score ponderado, reglas determinantes, topes a revisión manual y cobertura
mínima) y redacta los motivos. No usa ningún modelo de lenguaje.
"""
from __future__ import annotations

from src.mrz.td1_parser import mrz_full_year
from src.schemas import (
    MRZTD1,
    Decision,
    DocumentEvidence,
    FieldEvidence,
    Reason,
    ValidationResult,
    Verification,
)
from src.validation.dni_rules import is_dni_format, is_valid_spanish_dni

Origins = tuple[str | None, str | None]


class DecisionModel:
    """Del resultado de la lectura y la validación cruzada al veredicto."""

    # Nombre interno antiguo; figura en todos los resultados versionados.
    PIPELINE_VERSION = "0.2.0-fase2"

    VALID_SCORE = 0.85
    REVIEW_SCORE = 0.50

    # Nombre y peso de cada verificación, en el orden en que se informan.
    VERIFICATION_SPECS: dict[str, tuple[str, float]] = {
        "NIF_MOD23": ("Formato NIF/NIE (módulo 23)", 0.20),
        "CROSS_NIF": ("Coherencia anverso ↔ MRZ", 0.25),
        "MRZ_ICAO": ("MRZ TD1 (ICAO 9303)", 0.17),
        "DATES": ("Coherencia temporal de fechas", 0.13),
        "CROSS_NAME": ("Coherencia nombre ↔ MRZ", 0.15),
        "CROSS_SUPPORT": ("Coherencia soporte ↔ MRZ", 0.05),
        "CROSS_SEX": ("Coherencia sexo ↔ MRZ", 0.05),
        "CROSS_BIRTHDATE": ("Coherencia nacimiento ↔ MRZ", 0.05),
        "FRONT_NIF_CONSISTENCY": ("Coherencia interna del NIF (anverso)", 0.05),
        "FRONT_EXPIRY_CONSISTENCY": ("Coherencia interna de la validez (anverso)", 0.05),
        "FRONT_SUPPORT_CONSISTENCY": ("Coherencia interna del soporte (anverso)", 0.05),
    }

    # Si alguna queda sin evaluar, el documento no puede salir válido. Las redundancias del
    # anverso no están: ni en el espécimen se lee el NIF principal.
    CORE_VERIFICATIONS: tuple[str, ...] = (
        "NIF_MOD23", "MRZ_ICAO", "DATES", "CROSS_NIF",
        "CROSS_NAME", "CROSS_SUPPORT", "CROSS_SEX", "CROSS_BIRTHDATE",
    )

    # Origen exigido a cada lado de una comparación. Las cruzadas enfrentan el anverso al
    # reverso o la MRZ; las redundancias, dos apariciones del anverso. Con otro origen la
    # comparación sería circular. Una línea 1 reconstruida cuenta como anverso.
    _CROSS_SIDES = (frozenset({"anverso_ocr"}), frozenset({"reverso_ocr", "mrz"}))
    _FRONT_SIDES = (frozenset({"anverso_ocr"}), frozenset({"anverso_ocr"}))
    REQUIRED_ORIGINS: dict[str, tuple[frozenset, frozenset]] = {
        "CROSS_NIF": _CROSS_SIDES,
        "CROSS_SUPPORT": _CROSS_SIDES,
        "CROSS_NAME": _CROSS_SIDES,
        "CROSS_SEX": _CROSS_SIDES,
        "CROSS_BIRTHDATE": _CROSS_SIDES,
        "FRONT_NIF_CONSISTENCY": _FRONT_SIDES,
        "FRONT_EXPIRY_CONSISTENCY": _FRONT_SIDES,
        "FRONT_SUPPORT_CONSISTENCY": _FRONT_SIDES,
    }
    _ORIGIN_LABEL = {
        "anverso_ocr": "OCR del anverso",
        "reverso_ocr": "OCR del reverso",
        "mrz": "MRZ",
    }

    # Pares que el OCR confunde, sobre todo en el holograma. Un solo carácter de estos no
    # es fraude: nadie cambia un soporte por otro que difiere en una letra ambigua.
    _CONFUSABLE_PAIRS: frozenset = frozenset({
        frozenset("0O"), frozenset("5S"), frozenset("1I"),
        frozenset("8B"), frozenset("2Z"),
    })

    # El holograma se lee mal: una lectura dudosa se trata como no leída.
    SUPPORT_MIN_CONFIDENCE = 0.85

    # Gravedad de los motivos (un test comprueba que no falta ninguno). Los ligados a una
    # verificación son "error" si esa verificación falla como regla dura y "warning" si no.
    REASON_TO_VERIF: dict[str, str] = {
        "NIF_FORMAT_INVALID": "NIF_MOD23",
        "NIF_CHECKSUM_FAIL": "NIF_MOD23",
        "CROSS_DOCNUM_MISMATCH": "CROSS_NIF",
        "BACK_DNI_OCR_DEGRADATION": "CROSS_NIF",
        "CROSS_NIF_MRZ_MISMATCH_PENDING": "CROSS_NIF",
        "MRZ_PARTIAL_CHECKDIGIT_FAIL": "MRZ_ICAO",
        "MRZ_MULTIPLE_CHECKDIGIT_FAIL": "MRZ_ICAO",
        "NO_MRZ_PARSED": "MRZ_ICAO",
        "MRZ_NAME_MISMATCH": "CROSS_NAME",
        "MRZ_NAME_WEAK_MATCH": "CROSS_NAME",
        "CROSS_SUPPORT_MISMATCH": "CROSS_SUPPORT",
        "FRONT_NIF_INCONSISTENT": "FRONT_NIF_CONSISTENCY",
        "FRONT_EXPIRY_INCONSISTENT": "FRONT_EXPIRY_CONSISTENCY",
        "FRONT_SUPPORT_INCONSISTENT": "FRONT_SUPPORT_CONSISTENCY",
    }
    _UNLINKED_SEVERITY: dict[str, str] = {
        "ALL_CHECKS_PASSED": "info",
        "INSUFFICIENT_COVERAGE": "warning",
        "MISSING_REQUIRED_FIELDS": "warning",
        "INSUFFICIENT_DATA": "warning",
    }
    # Motivos que afirman una discrepancia: se retiran si su comparación no es evaluable
    # por el origen de los datos.
    _DISCREPANCY_CODES: frozenset[str] = frozenset({
        "CROSS_DOCNUM_MISMATCH", "CROSS_NIF_MRZ_MISMATCH_PENDING", "CROSS_SUPPORT_MISMATCH",
        "MRZ_NAME_MISMATCH", "MRZ_NAME_WEAK_MATCH", "FRONT_NIF_INCONSISTENT",
        "FRONT_EXPIRY_INCONSISTENT", "FRONT_SUPPORT_INCONSISTENT",
    })

    _NAME_PREFIX = {
        "match": "Nombre coherente con la MRZ",
        "fuzzy_match": "Nombre coherente con la MRZ",
        "weak_match": "Coincidencia débil con la MRZ",
        "mismatch": "Discrepancia con la MRZ",
    }
    _DATE_ORIGIN_PHRASE = {
        "respaldo_mrz": "tomada de la MRZ porque no se localizó en el anverso",
        "ancla_mrz": "tomada de la MRZ (asignación sin etiquetas)",
        "cronologica": "asignada por orden cronológico, sin etiqueta",
    }

    def decide_full(
        self,
        merged_fields: dict,
        validation: dict,
        mrz: MRZTD1 | None,
        evidence: DocumentEvidence | None,
        *,
        ocr_engine_name: str = "unknown",
        ocr_engine_version: str = "unknown",
        front_fields: dict | None = None,
    ) -> ValidationResult:
        """Veredicto del documento con sus verificaciones, motivos y explicación."""
        inputs = (merged_fields, validation, mrz, evidence, front_fields)
        missing_required = self._missing_required_fields(merged_fields, evidence)
        reasons = self._diagnostic_reasons(*inputs, missing_required)

        verifications = self.build_verifications(*inputs)
        decision, score, decision_mode = self.decide_from_verifications(verifications)
        reasons = self._drop_unevaluable_discrepancies(reasons, self._invalid_origin_codes(*inputs))

        # Faltan campos obligatorios: tope, como la cobertura, que no cubre el tipo de
        # documento ni una sola parte del nombre.
        if decision is Decision.VALIDO and missing_required:
            decision, decision_mode = Decision.REVISION_MANUAL, "missing_required_fields"

        missing_core = self.missing_core(verifications)
        reasons += self._coverage_reasons(verifications, missing_core, missing_required)
        reasons = self._assign_severity(reasons, verifications)

        explanation = self._explanation(
            decision, decision_mode, score, verifications, missing_core, missing_required
        )
        return ValidationResult(
            decision=decision,
            score_documental=score,
            decision_mode=decision_mode,
            verifications=verifications,
            evidence=evidence if evidence is not None else _empty_evidence(mrz),
            reasons=reasons,
            explanation=explanation,
            pipeline_version=self.PIPELINE_VERSION,
            model_versions={
                "ocr": _ocr_label(ocr_engine_name, ocr_engine_version),
                "mrz": "icao9303",
                "llm": "none",  # el veredicto no usa ningún modelo de lenguaje
            },
        )

    def decide_from_verifications(
        self,
        verifications: list[Verification],
    ) -> tuple[Decision, float, str]:
        """(veredicto, score, modo) a partir de las verificaciones."""
        # Las no evaluables no cuentan ni a favor ni en contra.
        evaluated = [v for v in verifications if v.passed is not None]
        # Sin nada evaluado no hay evidencia en contra: revisión manual, no un score 0.
        if not evaluated:
            return Decision.REVISION_MANUAL, 0.0, "insufficient_coverage"

        total_weight = sum(v.weight for v in evaluated)
        passed_weight = sum(v.weight for v in evaluated if v.passed)
        score = passed_weight / total_weight if total_weight else 0.0

        hard_fail = any(v.passed is False and v.is_hard_rule for v in verifications)
        capped = any(v.passed is False and v.caps_at_review for v in verifications)

        if hard_fail:
            return Decision.INVALIDO, score, "hard_rule_failure"
        if score >= self.VALID_SCORE:
            if capped:
                return Decision.REVISION_MANUAL, score, "capped_at_review"
            # El score solo mide lo comprobado: con centrales sin evaluar no basta.
            if self.missing_core(verifications):
                return Decision.REVISION_MANUAL, score, "insufficient_coverage"
            return Decision.VALIDO, score, "weighted_score"
        if score >= self.REVIEW_SCORE:
            return Decision.REVISION_MANUAL, score, "weighted_score"
        return Decision.INVALIDO, score, "weighted_score"

    @classmethod
    def missing_core(cls, verifications: list[Verification]) -> list[str]:
        """Verificaciones centrales sin evaluar, en el orden de CORE_VERIFICATIONS."""
        not_evaluated = {v.code for v in verifications if v.passed is None}
        return [code for code in cls.CORE_VERIFICATIONS if code in not_evaluated]

    # --- motivos ---------------------------------------------------------------

    def _diagnostic_reasons(
        self,
        merged_fields: dict,
        validation: dict,
        mrz: MRZTD1 | None,
        evidence: DocumentEvidence | None,
        front_fields: dict | None,
        missing_required: list[str],
    ) -> list[Reason]:
        """Motivos del diagnóstico, en el orden en que se informan."""
        cross = validation.get("cross_validation", {})
        reasons: list[Reason] = []
        reasons += self._nif_format_reasons(merged_fields.get("document_number"))
        if cross.get("document_number", {}).get("status") == "mismatch":
            reasons.append(_reason(
                "CROSS_DOCNUM_MISMATCH", "document_number",
                "El número de documento del anverso y reverso no coinciden.", "error",
            ))
        reasons += self._front_redundancy_reasons(front_fields)
        reasons += self._missing_data_reasons(merged_fields, mrz, missing_required)
        reasons += self._back_nif_reasons(cross, mrz)
        reasons += self._mrz_check_digit_reasons(mrz)
        reasons += self._mrz_name_reasons(cross)
        reasons += self._cross_support_reasons(merged_fields, mrz)
        if mrz is None:
            reasons.append(_reason(
                "NO_MRZ_PARSED", "mrz",
                "No se pudo parsear una MRZ TD1 verificable; no se acepta automáticamente.",
            ))
        return reasons

    def _nif_format_reasons(self, nif: str | None) -> list[Reason]:
        """Motivo de NIF mal formado o con la letra mal."""
        if not nif or is_valid_spanish_dni(nif):
            return []
        if not is_dni_format(nif):
            return [_reason(
                "NIF_FORMAT_INVALID", "document_number",
                f"NIF '{nif}' no tiene el formato esperado (8 dígitos + 1 letra). "
                f"Longitud detectada: {len(nif)} caracteres.",
                "error",
            )]
        return [_reason(
            "NIF_CHECKSUM_FAIL", "document_number",
            f"El NIF '{nif}' no supera la verificación módulo 23.", "error",
        )]

    def _front_redundancy_reasons(self, front_fields: dict | None) -> list[Reason]:
        """Motivos de NIF, validez o soporte que no coinciden dentro del anverso."""
        reasons = []
        nif_values = self._front_nif_distinct(front_fields)
        if len(nif_values) >= 2:
            reasons.append(_reason(
                "FRONT_NIF_INCONSISTENT", "document_number",
                "El NIF impreso en el anverso no coincide entre sus apariciones: "
                + " y ".join(f"'{v}'" for v in nif_values)
                + ". Un documento auténtico repite el mismo NIF.",
                "error",
            ))

        labeled, compact = self.front_expiry_pair(front_fields)
        if labeled and compact and labeled != compact:
            reasons.append(_reason(
                "FRONT_EXPIRY_INCONSISTENT", "expiry_date",
                f"La fecha de validez impresa no coincide con el número compacto del "
                f"anverso: etiqueta '{labeled}' vs compacto '{compact}'.",
                "error",
            ))

        support_values = self._front_support_distinct(front_fields)
        if self._support_values_contradict(support_values):
            reasons.append(_reason(
                "FRONT_SUPPORT_INCONSISTENT", "support_number",
                "El número de soporte no coincide entre sus apariciones del anverso: "
                + " y ".join(f"'{v}'" for v in support_values) + ".",
                "error",
            ))
        return reasons

    def _missing_data_reasons(
        self,
        merged_fields: dict,
        mrz: MRZTD1 | None,
        missing_required: list[str],
    ) -> list[Reason]:
        """Motivos de campos obligatorios que faltan o de datos insuficientes."""
        reasons = []
        if missing_required:
            reasons.append(_reason(
                "MISSING_REQUIRED_FIELDS", None,
                "Faltan campos obligatorios para aceptar automáticamente el documento: "
                + ", ".join(missing_required) + ".",
            ))

        critical_fields = ("document_number", "name", "surnames")
        missing_count = sum(1 for f in critical_fields if not merged_fields.get(f))
        no_mrz = not merged_fields.get("mrz_detected", False) and mrz is None
        if no_mrz and missing_count >= 2:
            reasons.append(_reason(
                "INSUFFICIENT_DATA", None,
                "Sin MRZ detectado y faltan múltiples campos críticos.",
            ))
        return reasons

    def _back_nif_reasons(self, cross: dict, mrz: MRZTD1 | None) -> list[Reason]:
        """Motivos de NIF del reverso inválido y, si toca, de NIF de la MRZ distinto."""
        doc = cross.get("document_number", {})
        if doc.get("status") != "front_preferred_back_invalid":
            return []

        reasons = [_reason(
            "BACK_DNI_OCR_DEGRADATION", "document_number",
            "El NIF del reverso no es válido, pero el del anverso sí. "
            "Posible degradación OCR en la zona MRZ.",
        )]
        front_nif = doc.get("front_value")
        if self.cross_nif_rescue(front_nif, mrz) == "difiere":
            # Regla pendiente: la MRZ cuadra y dice otro NIF, pero aún no hay un caso
            # adversarial que la ejerza, así que no es determinante.
            reasons.append(_reason(
                "CROSS_NIF_MRZ_MISMATCH_PENDING", "document_number",
                f"El NIF de la línea 1 de la MRZ ('{self.mrz_nif(mrz)}') no coincide con el "
                f"del anverso ('{front_nif}') y el dígito compuesto cuadra. Discrepancia "
                f"señalada, todavía no aplicada como regla determinante.",
            ))
        return reasons

    def _mrz_check_digit_reasons(self, mrz: MRZTD1 | None) -> list[Reason]:
        """Un solo motivo para los dígitos de control que fallan: uno o varios."""
        failed = self.mrz_failed_check_digits(mrz)
        if not failed:
            return []
        code = "MRZ_PARTIAL_CHECKDIGIT_FAIL" if len(failed) == 1 else "MRZ_MULTIPLE_CHECKDIGIT_FAIL"
        return [_reason(code, "mrz", f"Dígitos de control MRZ fallidos: {', '.join(failed)}.")]

    def _mrz_name_reasons(self, cross: dict) -> list[Reason]:
        """Motivo de nombre distinto o solo parecido al de la MRZ."""
        name_mrz = cross.get("name_mrz", {})
        status = name_mrz.get("status", "not_comparable")
        if status not in ("mismatch", "weak_match"):
            return []
        code = "MRZ_NAME_MISMATCH" if status == "mismatch" else "MRZ_NAME_WEAK_MATCH"
        return [_reason(code, "name", self._name_components_summary(name_mrz))]

    def _cross_support_reasons(self, merged_fields: dict, mrz: MRZTD1 | None) -> list[Reason]:
        """Motivo de soporte del anverso distinto del de la MRZ."""
        front, from_mrz = self._support_pair(merged_fields, mrz)
        if not (front and from_mrz and front != from_mrz):
            return []
        return [_reason(
            "CROSS_SUPPORT_MISMATCH", "support_number",
            f"Soporte anverso '{front}' no coincide con el soporte de la MRZ '{from_mrz}'.",
        )]

    def _drop_unevaluable_discrepancies(
        self,
        reasons: list[Reason],
        invalid_origin: dict[str, Origins],
    ) -> list[Reason]:
        """Quita los motivos de discrepancia cuya comparación no es evaluable por origen."""
        return [
            r for r in reasons
            if not (r.code in self._DISCREPANCY_CODES
                    and self.REASON_TO_VERIF.get(r.code) in invalid_origin)
        ]

    def _coverage_reasons(
        self,
        verifications: list[Verification],
        missing_core: list[str],
        missing_required: list[str],
    ) -> list[Reason]:
        """ALL_CHECKS_PASSED si todo está bien, o INSUFFICIENT_COVERAGE si falta una central."""
        # INSUFFICIENT_COVERAGE sale siempre que falte una central, aunque el veredicto ya
        # sea peor: es parte del diagnóstico, no solo la causa del tope.
        if missing_core:
            return [_reason(
                "INSUFFICIENT_COVERAGE", None,
                "Verificaciones centrales sin evaluar: " + ", ".join(missing_core)
                + ". Sin ellas no se puede aceptar automáticamente el documento.",
            )]

        failed_any = any(v.passed is False for v in verifications)
        if failed_any or missing_required:
            return []
        pending = [v.code for v in verifications if v.passed is None]
        pending_note = f" Sin evaluar (no centrales): {', '.join(pending)}." if pending else ""
        return [_reason(
            "ALL_CHECKS_PASSED", None,
            "Se superan todas las verificaciones evaluadas y las centrales están todas "
            "evaluadas." + pending_note,
            "info",
        )]

    @classmethod
    def reason_severity(cls, code: str, verifications: list[Verification]) -> str | None:
        """Gravedad de un motivo según la regla aplicada; None si no está en la tabla."""
        if code in cls._UNLINKED_SEVERITY:
            return cls._UNLINKED_SEVERITY[code]
        verification_code = cls.REASON_TO_VERIF.get(code)
        if verification_code is None:
            return None
        hard_failed = any(
            v.code == verification_code and v.passed is False and v.is_hard_rule
            for v in verifications
        )
        return "error" if hard_failed else "warning"

    def _assign_severity(
        self,
        reasons: list[Reason],
        verifications: list[Verification],
    ) -> list[Reason]:
        """Pone a cada motivo la gravedad de la tabla; uno sin registrar conserva la suya."""
        out = []
        for reason in reasons:
            severity = self.reason_severity(reason.code, verifications)
            out.append(reason.model_copy(update={"severity": severity}) if severity else reason)
        return out

    def _explanation(
        self,
        decision: Decision,
        decision_mode: str,
        score: float,
        verifications: list[Verification],
        missing_core: list[str],
        missing_required: list[str],
    ) -> str:
        """Resumen de una línea del veredicto y de su causa."""
        pct = round(score * 100)
        if decision_mode == "hard_rule_failure":
            hard = [v.code for v in verifications if v.passed is False and v.is_hard_rule]
            return (
                f"{decision.name}: falla la regla determinante ({', '.join(hard)}). "
                f"Score documental: {pct}/100."
            )
        if decision_mode == "capped_at_review":
            capping = [v.code for v in verifications if v.passed is False and v.caps_at_review]
            return (
                f"{decision.name}: {', '.join(capping)} impide aceptar automáticamente "
                f"el documento. Score documental: {pct}/100."
            )
        if decision_mode == "insufficient_coverage":
            return (
                f"{decision.name}: cobertura insuficiente (sin evaluar: "
                f"{', '.join(missing_core)}). Score de lo evaluado: {pct}/100."
            )
        if decision_mode == "missing_required_fields":
            return (
                f"{decision.name}: faltan campos obligatorios "
                f"({', '.join(missing_required)}). Score documental: {pct}/100."
            )
        return f"{decision.name} por score ponderado: {pct}/100."

    # --- verificaciones --------------------------------------------------------

    def build_verifications(
        self,
        merged_fields: dict,
        validation: dict,
        mrz: MRZTD1 | None,
        evidence: DocumentEvidence | None,
        front_fields: dict | None = None,
    ) -> list[Verification]:
        """Las 11 verificaciones, con la regla de origen ya aplicada."""
        cross = validation.get("cross_validation", {})
        verifications = [
            self._nif_mod23(merged_fields, evidence),
            self._cross_nif(cross, mrz),
            self._mrz_icao(mrz),
            self._dates(evidence),
            self._cross_name(cross, mrz, front_fields),
            self._cross_support(merged_fields, mrz),
            self._cross_sex(evidence, mrz),
            self._cross_birthdate(mrz, front_fields),
            self._front_nif_consistency(front_fields),
            self._front_expiry_consistency(front_fields),
            self._front_support_consistency(front_fields),
        ]
        invalid = self._invalid_origin_codes(merged_fields, validation, mrz, evidence, front_fields)
        return [
            self._unevaluable_by_origin(v, invalid[v.code]) if v.code in invalid else v
            for v in verifications
        ]

    def _verification(
        self,
        code: str,
        passed: bool | None,
        message: str,
        *,
        hard: bool = False,
        caps: bool = False,
    ) -> Verification:
        """Verification con el nombre y el peso de su tabla."""
        name, weight = self.VERIFICATION_SPECS[code]
        return Verification(
            code=code,
            name=name,
            weight=weight,
            is_hard_rule=hard,
            caps_at_review=caps,
            passed=passed,
            message=message,
        )

    def _nif_mod23(self, merged_fields: dict, evidence: DocumentEvidence | None) -> Verification:
        """Formato y letra del NIF."""
        nif = evidence.document_number.value if evidence else merged_fields.get("document_number")
        passed = evidence is not None and evidence.document_number.checksum_ok is True
        if passed:
            message = f"NIF '{nif}' supera la verificación módulo 23"
        elif nif and not is_dni_format(nif):
            message = (
                f"NIF '{nif}' no tiene formato válido "
                f"(longitud incorrecta: {len(nif)} caracteres, se esperan 9)"
            )
        elif nif:
            message = f"NIF '{nif}' no supera la verificación módulo 23"
        else:
            message = "No se detectó NIF/NIE en el documento"
        return self._verification("NIF_MOD23", passed, message, hard=True)

    def _cross_nif(self, cross: dict, mrz: MRZTD1 | None) -> Verification:
        """NIF del anverso frente al del reverso o, si este no vale, al de la MRZ."""
        doc = cross.get("document_number", {})
        status = doc.get("status", "not_comparable")
        # Si el NIF del reverso es inválido se rescata con la MRZ, solo si cuadra el
        # dígito compuesto, el único que cubre el NIF; si no, queda sin evaluar.
        rescue = None
        if status == "front_preferred_back_invalid":
            rescue = self.cross_nif_rescue(doc.get("front_value"), mrz)

        if status == "match":
            passed = True
        elif rescue in ("coincide", "difiere"):
            passed = True  # "difiere" sigue como superada hasta tener un caso adversarial
        elif rescue is not None:
            passed = None
        else:
            passed = False

        # Sin NIF utilizable en un lado no hay contradicción probada: topa, no invalida.
        not_comparable = status == "not_comparable"
        message = self._cross_nif_message(doc, status, rescue, mrz)
        return self._verification(
            "CROSS_NIF", passed, message, hard=not not_comparable, caps=not_comparable
        )

    def _cross_nif_message(
        self,
        doc: dict,
        status: str,
        rescue: str | None,
        mrz: MRZTD1 | None,
    ) -> str:
        """Mensaje de CROSS_NIF según el estado de la comparación y el rescate."""
        front_v = doc.get("front_value") or "—"
        back_v = doc.get("back_value") or "—"
        if doc.get("back_origin") == "mrz":
            back_label = "el NIF de la línea 1 de la MRZ"
        else:
            back_label = "el NIF leído en el texto del reverso"

        if status == "match":
            return f"NIF anverso '{front_v}' coincide con {back_label} ('{back_v}')"
        if rescue == "coincide":
            return (
                f"NIF anverso '{front_v}' verificado con la MRZ: coincide con el NIF de la "
                f"línea 1 y el dígito compuesto, que lo cubre, cuadra (el NIF leído en el "
                f"texto del reverso, '{back_v}', no es válido)"
            )
        if rescue == "difiere":
            return (
                f"El NIF de la línea 1 de la MRZ ('{self.mrz_nif(mrz)}') no coincide con el "
                f"del anverso ('{front_v}') aunque el dígito compuesto cuadra; se mantiene "
                f"como superada hasta validar esta regla con un caso adversarial"
            )
        if rescue == "compuesto_ko":
            return (
                f"No evaluable: el NIF leído en el reverso ('{back_v}') no es válido y el "
                f"dígito compuesto de la MRZ, el único que cubre el NIF, no cuadra; "
                f"probable mala lectura"
            )
        if rescue == "sin_mrz":
            return (
                f"No evaluable: el NIF leído en el reverso ('{back_v}') no es válido y no "
                f"hay MRZ con la que contrastar el del anverso"
            )
        if status == "mismatch":
            return (
                f"Discrepancia: el NIF del anverso ('{front_v}') no coincide con "
                f"{back_label} ('{back_v}')"
            )
        return (
            f"No comparable: {_why_nifs_not_comparable(front_v, back_v)}. Cuenta como no "
            f"superada y limita el veredicto a revisión manual"
        )

    def _mrz_icao(self, mrz: MRZTD1 | None) -> Verification:
        """Dígitos de control de la MRZ.

        Un dígito que no cuadra no prueba fraude, pero la MRZ deja de ser fiable: topa.
        """
        excluded = self.mrz_excluded_check_digits(mrz)
        passed = _counted_check_digits_ok(mrz, excluded)

        if passed:
            message = f"MRZ TD1 válido — score {mrz.valid_score}/100"
        elif mrz is not None:
            failed = [name for name, ok in (mrz.valid_check_digits or {}).items() if not ok]
            if failed:
                message = (
                    f"MRZ con dígitos fallidos: {', '.join(failed)} — score {mrz.valid_score}/100"
                )
            else:
                message = f"MRZ score insuficiente: {mrz.valid_score}/100"
        else:
            message = "MRZ no detectado o no legible"

        if excluded:
            message += (
                f" (no verificado: {', '.join(excluded)}; la línea 1 se reconstruyó "
                f"desde el anverso y ese dígito lo calcula el propio sistema)"
            )
        return self._verification("MRZ_ICAO", passed, message, caps=True)

    def _dates(self, evidence: DocumentEvidence | None) -> Verification:
        """Coherencia entre nacimiento y caducidad.

        Si falta una fecha no se ha podido comprobar (topa); si están las dos y no
        cuadran, la contradicción está probada (regla dura).
        """
        passed = self._check_dates_consistency(evidence)
        dates_missing = (
            evidence is None
            or not self.evidence_value(evidence, "birth_date")
            or not self.evidence_value(evidence, "expiry_date")
        )
        message = self._dates_message(evidence, passed)
        return self._verification(
            "DATES", passed, message, hard=not dates_missing, caps=dates_missing
        )

    def _dates_message(self, evidence: DocumentEvidence | None, passed: bool) -> str:
        """Mensaje de DATES con el origen de las fechas cuando no es el anverso."""
        origin_note = self._dates_origin_note(evidence)
        if passed:
            return "Fechas de nacimiento y caducidad coherentes" + origin_note
        if evidence is None:
            return "No se pudo comprobar la coherencia temporal: no hay evidencia de fechas"
        if not evidence.birth_date.value:
            return "No se pudo comprobar la coherencia temporal: fecha de nacimiento no detectada"
        if not evidence.expiry_date.value:
            return "No se pudo comprobar la coherencia temporal: fecha de caducidad no detectada"

        detail = "; ".join(evidence.expiry_date.notes)
        prefix = "incoherencia temporal:"
        if detail.lower().startswith(prefix):  # para no repetirlo en el mensaje
            detail = detail[len(prefix):].strip()
        if detail:
            return f"Incoherencia temporal probada: {detail}" + origin_note
        return "Incoherencia temporal probada entre las fechas del documento" + origin_note

    def _cross_name(
        self,
        cross: dict,
        mrz: MRZTD1 | None,
        front_fields: dict | None,
    ) -> Verification:
        """Nombre de pila y apellidos del anverso frente a los de la MRZ."""
        comparison = cross.get("name_mrz", {})
        status = comparison.get("status", "not_comparable")
        if status == "not_comparable":
            message = f"No comparable: {_why_names_not_comparable(mrz, front_fields)}"
            return self._verification("CROSS_NAME", None, message)

        # Con datos en los dos lados, todo lo que no sea coincidencia es regla dura.
        passed = status in ("match", "fuzzy_match")
        message = self._name_components_summary(comparison)
        return self._verification("CROSS_NAME", passed, message, hard=not passed)

    def _cross_support(self, merged_fields: dict, mrz: MRZTD1 | None) -> Verification:
        """Soporte del anverso frente al de la MRZ."""
        front, from_mrz = self._support_pair(merged_fields, mrz)
        if not (front and from_mrz):
            missing = self._missing_side(front, mrz, from_mrz, "el soporte")
            return self._verification("CROSS_SUPPORT", None, f"Soporte no comparable: {missing}")

        if front == from_mrz:
            message = f"Soporte anverso '{front}' coincide con la MRZ"
            return self._verification("CROSS_SUPPORT", True, message)
        message = f"Discrepancia: soporte anverso='{front}' · MRZ='{from_mrz}'"
        return self._verification("CROSS_SUPPORT", False, message, hard=True)

    def _cross_sex(self, evidence: DocumentEvidence | None, mrz: MRZTD1 | None) -> Verification:
        """Sexo del anverso frente al de la MRZ."""
        front = evidence.sex.value if evidence and evidence.sex else None
        from_mrz = mrz.sex.value if mrz and mrz.sex else None
        if not (front and from_mrz):
            missing = self._missing_side(front, mrz, from_mrz, "el sexo")
            return self._verification("CROSS_SEX", None, f"Sexo no comparable: {missing}")

        if front == from_mrz:
            message = f"Sexo anverso='{front}' coincide con la MRZ"
            return self._verification("CROSS_SEX", True, message)
        message = f"Discrepancia: sexo anverso='{front}' · MRZ='{from_mrz}'"
        return self._verification("CROSS_SEX", False, message, hard=True)

    def _cross_birthdate(self, mrz: MRZTD1 | None, front_fields: dict | None) -> Verification:
        """Que la fecha de nacimiento de la MRZ esté entre las impresas en el anverso.

        Se compara con las fechas impresas y no con evidence.birth_date, que puede venir
        de la MRZ y haría la comparación circular (como el bug de apellidos de case_14).
        """
        birth_mrz = self.mrz_birth_to_iso(mrz.birth_date) if mrz else None
        front_dates = self.front_dates_to_iso(front_fields)
        if not (birth_mrz and front_dates):
            missing = self._missing_side(
                front_dates, mrz, birth_mrz, "fechas impresas", plural=True
            )
            return self._verification(
                "CROSS_BIRTHDATE", None, f"Fecha de nacimiento no comparable: {missing}"
            )

        if birth_mrz in front_dates:
            message = (
                f"La fecha de nacimiento de la MRZ ('{birth_mrz}') figura entre las "
                f"fechas impresas en el anverso {front_dates} (se comprueba que "
                f"esté impresa, no se contrasta con la fecha etiquetada como nacimiento)"
            )
            return self._verification("CROSS_BIRTHDATE", True, message)
        message = (
            f"Discrepancia: la fecha de nacimiento de la MRZ ('{birth_mrz}') no "
            f"figura entre las fechas impresas en el anverso {front_dates}"
        )
        return self._verification("CROSS_BIRTHDATE", False, message, hard=True)

    def _front_nif_consistency(self, front_fields: dict | None) -> Verification:
        """Las apariciones del NIF en el anverso dicen lo mismo.

        Que el OCR lea solo una (la lateral es pequeña y está girada) no se penaliza.
        """
        values = self.front_nif_occurrences(front_fields)
        distinct = list(dict.fromkeys(values))
        code = "FRONT_NIF_CONSISTENCY"

        if len(distinct) >= 2:
            message = "Incoherencia interna del anverso: el NIF aparece como " + " y ".join(
                f"'{v}'" for v in distinct
            )
            return self._verification(code, False, message, hard=True)
        if len(values) >= 2:
            message = (
                f"El NIF aparece {len(values)} veces en el anverso y "
                f"todas coinciden ('{distinct[0]}')"
            )
            return self._verification(code, True, message)
        if len(values) == 1:
            message = (
                "Solo se detectó una aparición del NIF; no se puede verificar la "
                "redundancia interna"
            )
            return self._verification(code, None, message)
        message = "No se detectó ninguna aparición del NIF en el anverso"
        return self._verification(code, None, message)

    def _front_expiry_consistency(self, front_fields: dict | None) -> Verification:
        """La validez junto a su etiqueta coincide con el número compacto DDMMYY."""
        labeled, compact = self.front_expiry_pair(front_fields)
        code = "FRONT_EXPIRY_CONSISTENCY"
        if labeled and compact:
            if labeled == compact:
                message = f"Validez '{labeled}' coincide con el número compacto '{compact}'"
                return self._verification(code, True, message)
            message = (
                f"Incoherencia interna: validez '{labeled}' no coincide con el "
                f"número compacto '{compact}'"
            )
            return self._verification(code, False, message, hard=True)

        compacts = [
            c for c in ((front_fields or {}).get("compact_dates") or [])
            if isinstance(c, dict) and c.get("value")
        ]
        missing = _missing_expiry_text(labeled, compact, len(compacts))
        message = f"No se detectó {missing}; no se puede verificar la redundancia interna"
        return self._verification(code, None, message)

    def _front_support_consistency(self, front_fields: dict | None) -> Verification:
        """Las lecturas del soporte (etiqueta y holograma) dicen lo mismo."""
        values = self.front_support_values(front_fields)
        distinct = list(dict.fromkeys(values))
        code = "FRONT_SUPPORT_CONSISTENCY"

        if len(distinct) == 2 and self.is_confusable_variation(*distinct):
            message = (
                f"Lecturas del soporte discrepantes en un carácter confundible "
                f"({' vs '.join(distinct)}); compatible con degradación óptica "
                f"del holograma: no es regla determinante, pero cuenta como no "
                f"superada y resta score"
            )
            return self._verification(code, False, message)
        if len(distinct) >= 2:
            message = "Incoherencia interna del anverso: el soporte aparece como " + " y ".join(
                f"'{v}'" for v in distinct
            )
            return self._verification(code, False, message, hard=True)
        if len(values) >= 2:
            message = (
                f"El soporte aparece {len(values)} veces en el anverso y todas "
                f"coinciden ('{distinct[0]}')"
            )
            return self._verification(code, True, message)
        if len(values) == 1:
            all_read = [
                o for o in ((front_fields or {}).get("support_number_occurrences") or [])
                if isinstance(o, dict) and o.get("value")
            ]
            discarded = len(all_read) - len(values)
            discarded_note = ""
            if discarded:
                plural = "s" if discarded > 1 else ""
                discarded_note = f" ({discarded} descartada{plural} por debajo del umbral)"
            message = (
                "Solo una lectura del soporte supera el umbral de confianza"
                + discarded_note
                + "; no se puede verificar la redundancia interna"
            )
            return self._verification(code, None, message)
        message = "No se detectó ninguna aparición legible del soporte en el anverso"
        return self._verification(code, None, message)

    def _unevaluable_by_origin(self, verification: Verification, origins: Origins) -> Verification:
        """La verificación pasa a no evaluable porque un lado no tiene el origen exigido."""
        return verification.model_copy(update={
            "passed": None,
            "is_hard_rule": False,
            "caps_at_review": False,
            "message": self._invalid_origin_message(verification.code, origins),
        })

    # --- origen de los datos ---------------------------------------------------

    @classmethod
    def comparison_origins(
        cls,
        merged_fields: dict,
        validation: dict,
        mrz: MRZTD1 | None,
        evidence: DocumentEvidence | None,
        front_fields: dict | None,
    ) -> dict[str, Origins]:
        """Origen real (lado A, lado B) de cada comparación; None si a un lado le falta el dato."""
        ff = front_fields or {}
        cross = (validation or {}).get("cross_validation", {})
        doc = cross.get("document_number", {})
        line1 = cls._mrz_line1_origin(mrz)

        nif_a = cls.front_field_origin(ff, "document_number") if doc.get("front_value") else None
        if doc.get("status") == "front_preferred_back_invalid":
            nif_b = line1  # el rescate se apoya en la línea 1 de la MRZ
        elif doc.get("back_value"):
            nif_b = doc.get("back_origin") or "reverso_ocr"
        else:
            nif_b = None

        support_a = None
        if merged_fields.get("support_number"):
            field_sources = merged_fields.get("field_sources") or {}
            support_a = field_sources.get("support_number") or "anverso_ocr"
        support_b = line1 if mrz is not None and mrz.document_number else None

        name_b = "mrz" if mrz is not None and (mrz.given_names or mrz.surname) else None

        sex = evidence.sex if evidence is not None else None
        sex_a = (sex.origin or "anverso_ocr") if sex is not None and sex.value else None
        sex_b = "mrz" if mrz is not None and mrz.sex else None

        birth_b = "mrz" if mrz is not None and cls.mrz_birth_to_iso(mrz.birth_date) else None

        nif_values = cls.front_nif_occurrences(ff)
        nif_origin = cls.front_field_origin(ff, "document_number_occurrences")
        labeled, compact = cls.front_expiry_pair(ff)
        support_values = cls.front_support_values(ff)
        support_origin = cls.front_field_origin(ff, "support_number_occurrences")

        return {
            "CROSS_NIF": (nif_a, nif_b),
            "CROSS_SUPPORT": (support_a, support_b),
            "CROSS_NAME": (cls._front_name_origin(ff), name_b),
            "CROSS_SEX": (sex_a, sex_b),
            "CROSS_BIRTHDATE": (cls._front_dates_origin(ff), birth_b),
            "FRONT_NIF_CONSISTENCY": (
                nif_origin if len(nif_values) >= 1 else None,
                nif_origin if len(nif_values) >= 2 else None,
            ),
            "FRONT_EXPIRY_CONSISTENCY": (
                cls.front_field_origin(ff, "dates_by_label") if labeled else None,
                cls.front_field_origin(ff, "compact_dates") if compact else None,
            ),
            "FRONT_SUPPORT_CONSISTENCY": (
                support_origin if len(support_values) >= 1 else None,
                support_origin if len(support_values) >= 2 else None,
            ),
        }

    @classmethod
    def _front_name_origin(cls, front_fields: dict) -> str | None:
        """Origen del nombre del anverso: si una parte no salió de su OCR, manda esa."""
        origins = [
            cls.front_field_origin(front_fields, key)
            for key in ("name", "surnames") if front_fields.get(key)
        ]
        if not origins:
            return None
        return next((o for o in origins if o != "anverso_ocr"), "anverso_ocr")

    @classmethod
    def _front_dates_origin(cls, front_fields: dict) -> str | None:
        """Origen de las fechas del anverso; las deducidas de un patrón MRZ son de la MRZ."""
        if cls.front_dates_to_iso(front_fields):
            return cls.front_field_origin(front_fields, "dates")
        if front_fields.get("dates"):
            return "mrz"
        return None

    @classmethod
    def origins_valid(cls, code: str, origins: Origins) -> bool:
        """False si los dos lados tienen dato y alguno no tiene el origen exigido.

        Si falta un lado no se juzga el origen: la comparación ya no se puede hacer.
        """
        a, b = origins
        if a is None or b is None:
            return True
        required_a, required_b = cls.REQUIRED_ORIGINS[code]
        return a in required_a and b in required_b

    @classmethod
    def _invalid_origin_codes(
        cls,
        merged_fields: dict,
        validation: dict,
        mrz: MRZTD1 | None,
        evidence: DocumentEvidence | None,
        front_fields: dict | None,
    ) -> dict[str, Origins]:
        """Comparaciones cuyos lados no tienen el origen exigido, con sus orígenes."""
        origins = cls.comparison_origins(merged_fields, validation, mrz, evidence, front_fields)
        return {code: o for code, o in origins.items() if not cls.origins_valid(code, o)}

    @classmethod
    def _invalid_origin_message(cls, code: str, origins: Origins) -> str:
        """Mensaje de una comparación no evaluable por el origen de sus lados."""
        a, b = origins
        required_a, required_b = cls.REQUIRED_ORIGINS[code]
        label = cls._ORIGIN_LABEL
        same = ""
        if a == b and required_a != required_b:
            same = " (los dos lados salen de la misma fuente)"
        return (
            f"No evaluable por origen: lado A de {label.get(a, a)} y lado B de "
            f"{label.get(b, b)}{same}; esta comparación exige lado A de "
            f"{' o '.join(label[o] for o in sorted(required_a))} y lado B de "
            f"{' o '.join(label[o] for o in sorted(required_b))}"
        )

    @staticmethod
    def _mrz_line1_origin(mrz: MRZTD1 | None) -> str | None:
        """Origen de un dato de la línea 1 de la MRZ (soporte y su dígito de control)."""
        if mrz is None:
            return None
        return "anverso_ocr" if mrz.line1_source == "reconstructed" else "mrz"

    @staticmethod
    def front_field_origin(front_fields: dict | None, key: str) -> str:
        """Origen declarado de un campo del anverso; si no consta, su OCR."""
        return ((front_fields or {}).get("field_origins") or {}).get(key, "anverso_ocr")

    # --- MRZ -------------------------------------------------------------------

    @staticmethod
    def mrz_nif(mrz: MRZTD1 | None) -> str | None:
        """NIF de la MRZ: los 9 primeros caracteres del campo opcional de la línea 1."""
        if mrz is None:
            return None
        return (mrz.optional_data_1 or "")[:9] or None

    @classmethod
    def cross_nif_rescue(cls, front_nif: str | None, mrz: MRZTD1 | None) -> str:
        """Rama del rescate de CROSS_NIF cuando el NIF del anverso vale y el del reverso no.

        sin_mrz y compuesto_ko quedan sin evaluar; coincide y difiere, superadas (difiere
        con el aviso CROSS_NIF_MRZ_MISMATCH_PENDING).
        """
        if mrz is None:
            return "sin_mrz"
        if (mrz.valid_check_digits or {}).get("composite") is not True:
            return "compuesto_ko"
        return "coincide" if cls.mrz_nif(mrz) == front_nif else "difiere"

    @staticmethod
    def mrz_excluded_check_digits(mrz: MRZTD1 | None) -> list[str]:
        """Dígitos que no cuentan: con la línea 1 reconstruida, el del soporte es del sistema."""
        if mrz is not None and mrz.line1_source == "reconstructed":
            return ["document_number"]
        return []

    @classmethod
    def mrz_failed_check_digits(cls, mrz: MRZTD1 | None) -> list[str]:
        """Dígitos de control que fallan, sin contar los que no se pueden verificar."""
        if mrz is None:
            return []
        excluded = cls.mrz_excluded_check_digits(mrz)
        return [
            name for name, ok in (mrz.valid_check_digits or {}).items()
            if ok is False and name not in excluded
        ]

    @staticmethod
    def mrz_birth_to_iso(aammdd: str | None) -> str | None:
        """Nacimiento de la MRZ (AAMMDD) en ISO, o None si no son 6 dígitos."""
        if not aammdd or len(aammdd) != 6 or not aammdd.isdigit():
            return None
        year = mrz_full_year(int(aammdd[0:2]), is_expiry=False)
        return f"{year}-{aammdd[2:4]}-{aammdd[4:6]}"

    # --- anverso ---------------------------------------------------------------

    @staticmethod
    def front_nif_occurrences(front_fields: dict | None) -> list[str]:
        """Valores de las apariciones del NIF en el anverso, en orden de lectura."""
        occurrences = (front_fields or {}).get("document_number_occurrences") or []
        return [o.get("value") for o in occurrences if isinstance(o, dict) and o.get("value")]

    @classmethod
    def _front_nif_distinct(cls, front_fields: dict | None) -> list[str]:
        """Valores distintos del NIF en el anverso, en orden de lectura."""
        return list(dict.fromkeys(cls.front_nif_occurrences(front_fields)))

    @staticmethod
    def front_support_values(
        front_fields: dict | None,
        min_conf: float = SUPPORT_MIN_CONFIDENCE,
    ) -> list[str]:
        """Lecturas del soporte en el anverso con confianza suficiente, sin quitar repetidas."""
        occurrences = (front_fields or {}).get("support_number_occurrences") or []
        return [
            o.get("value") for o in occurrences
            if isinstance(o, dict) and o.get("value")
            and float(o.get("confidence") or 0.0) >= min_conf
        ]

    @classmethod
    def _front_support_distinct(cls, front_fields: dict | None) -> list[str]:
        """Valores distintos del soporte en el anverso, en orden de lectura."""
        return list(dict.fromkeys(cls.front_support_values(front_fields)))

    @classmethod
    def _support_values_contradict(cls, distinct: list[str]) -> bool:
        """Dos o más soportes distintos que no se explican por un carácter confundible."""
        if len(distinct) < 2:
            return False
        return not (len(distinct) == 2 and cls.is_confusable_variation(*distinct))

    @classmethod
    def is_confusable_variation(cls, a: str, b: str) -> bool:
        """Si a y b difieren en un solo carácter y ese par es confundible."""
        if len(a) != len(b):
            return False
        differences = [(x, y) for x, y in zip(a, b) if x != y]
        return len(differences) == 1 and frozenset(differences[0]) in cls._CONFUSABLE_PAIRS

    @staticmethod
    def front_expiry_pair(front_fields: dict | None) -> tuple[str | None, str | None]:
        """(validez junto a su etiqueta, número compacto), los dos en DDMMYY y del anverso.

        Con más de un compacto posible se devuelve None: una regla dura no debe adivinar.
        """
        fields = front_fields or {}
        labeled = (fields.get("dates_by_label") or {}).get("expiry_date")
        labeled_ddmmyy = None
        parts = _split_ddmmyyyy(labeled) if labeled else None
        if parts:
            dd, mm, yyyy = parts
            labeled_ddmmyy = f"{dd}{mm}{yyyy[2:]}"

        compacts = [
            c.get("value") for c in (fields.get("compact_dates") or [])
            if isinstance(c, dict) and c.get("value")
        ]
        compact = compacts[0] if len(compacts) == 1 else None
        return labeled_ddmmyy, compact

    @staticmethod
    def front_dates_to_iso(front_fields: dict | None) -> list[str]:
        """Fechas impresas en el anverso en ISO, sin las deducidas de un patrón MRZ."""
        if not front_fields:
            return []
        from_mrz = set(front_fields.get("dates_from_mrz_pattern") or [])
        dates = []
        for date in front_fields.get("dates", []) or []:
            parts = _split_ddmmyyyy(date) if date not in from_mrz else None
            if parts:
                dd, mm, yyyy = parts
                dates.append(f"{yyyy}-{mm}-{dd}")
        return dates

    # --- campos ----------------------------------------------------------------

    @staticmethod
    def _support_pair(merged_fields: dict, mrz: MRZTD1 | None) -> tuple[str | None, str | None]:
        """(soporte del anverso, soporte de la MRZ)."""
        from_mrz = mrz.document_number if mrz else None
        return merged_fields.get("support_number"), from_mrz

    @staticmethod
    def evidence_value(evidence: DocumentEvidence | None, field_name: str) -> str | None:
        """Valor de un campo de la evidencia sin espacios, o None si no hay."""
        if evidence is None:
            return None
        field = getattr(evidence, field_name, None)
        if field is None or field.value is None:
            return None
        return str(field.value).strip() or None

    def _check_dates_consistency(self, evidence: DocumentEvidence | None) -> bool:
        """Están las dos fechas y no hay nota de incoherencia (la deja schemas.py)."""
        if evidence is None:
            return False
        birth = self.evidence_value(evidence, "birth_date")
        expiry = self.evidence_value(evidence, "expiry_date")
        notes = evidence.expiry_date.notes if evidence.expiry_date else []
        incoherent = any("incoherencia" in note.lower() for note in notes)
        return bool(birth) and bool(expiry) and not incoherent

    def _missing_required_fields(
        self,
        merged_fields: dict,
        evidence: DocumentEvidence | None,
    ) -> list[str]:
        """Campos obligatorios que faltan para aceptar el documento automáticamente."""
        missing: list[str] = []
        if merged_fields.get("document_type") != "DNI":
            missing.append("document_type")
        if not merged_fields.get("document_number"):
            missing.append("document_number")
        if not (self.evidence_value(evidence, "given_names") or merged_fields.get("name")):
            missing.append("name")

        surname_present = (
            self.evidence_value(evidence, "surname_1")
            or self.evidence_value(evidence, "surname_2")
            or merged_fields.get("surname_1")
            or merged_fields.get("surname_2")
            or merged_fields.get("surnames")
        )
        if not surname_present:
            missing.append("surnames")

        # Sin la fecha en la evidencia, vale la primera (nacimiento) o la última (caducidad).
        dates = merged_fields.get("dates") or []
        birth = self.evidence_value(evidence, "birth_date") or (dates[0] if dates else None)
        expiry = self.evidence_value(evidence, "expiry_date") or (
            dates[-1] if len(dates) >= 2 else None
        )
        if not birth:
            missing.append("birth_date")
        if not expiry:
            missing.append("expiry_date")
        return missing

    # --- textos ----------------------------------------------------------------

    @classmethod
    def _name_components_summary(cls, comparison: dict) -> str:
        """La comparación del nombre con la MRZ, componente a componente."""
        parts = [_name_component_text(c) for c in comparison.get("components") or []]
        prefix = cls._NAME_PREFIX.get(comparison.get("status"), "Nombre")
        return f"{prefix}: " + "; ".join(parts)

    @staticmethod
    def _missing_side(
        front_value,
        mrz: MRZTD1 | None,
        mrz_value,
        what: str,
        plural: bool = False,
    ) -> str:
        """Qué lado de una comparación anverso-MRZ falta, en palabras."""
        read = "se leyeron" if plural else "se leyó"
        if mrz is None:
            return "no hay MRZ" + ("" if front_value else f" y no {read} {what} del anverso")
        if not front_value and not mrz_value:
            return f"no {read} {what} ni en el anverso ni en la MRZ"
        if not front_value:
            return f"no {read} {what} en el anverso"
        return f"la MRZ no contiene {what}"

    @classmethod
    def _dates_origin_note(cls, evidence: DocumentEvidence | None) -> str:
        """Nota con el origen de las fechas que no salen de su etiqueta en el anverso."""
        if evidence is None:
            return ""
        parts = []
        dates = (("nacimiento", evidence.birth_date), ("caducidad", evidence.expiry_date))
        for label, field in dates:
            if not (field and field.value):
                continue
            phrase = cls._DATE_ORIGIN_PHRASE.get(field.origin_method)
            if phrase:
                parts.append(f"{label} {phrase}")
        return f" ({'; '.join(parts)})" if parts else ""


def _reason(code: str, field: str | None, message: str, severity: str = "warning") -> Reason:
    """Reason con la gravedad provisional; la definitiva la pone la tabla."""
    return Reason(code=code, field=field, severity=severity, message=message)


def _counted_check_digits_ok(mrz: MRZTD1 | None, excluded: list[str]) -> bool:
    """Todos los dígitos de control que cuentan cuadran."""
    if mrz is None:
        return False
    counted = [ok for name, ok in (mrz.valid_check_digits or {}).items() if name not in excluded]
    return bool(counted) and all(counted)


def _split_ddmmyyyy(text: str) -> tuple[str, str, str] | None:
    """(DD, MM, AAAA) de una fecha DD/MM/AAAA, o None si no tiene esa forma."""
    parts = text.split("/")
    if len(parts) == 3 and all(p.isdigit() for p in parts):
        return parts[0], parts[1], parts[2]
    return None


def _why_nifs_not_comparable(front_v: str, back_v: str) -> str:
    """Por qué no se pueden comparar los NIF de las dos caras."""
    if front_v == "—":
        return "no se leyó NIF en el anverso"
    if back_v == "—":
        return "no se leyó NIF en el reverso"
    if not is_valid_spanish_dni(front_v):
        return f"el NIF del anverso ('{front_v}') no es válido"
    return f"falta un par de NIF válidos (anverso '{front_v}', reverso '{back_v}')"


def _why_names_not_comparable(mrz: MRZTD1 | None, front_fields: dict | None) -> str:
    """Por qué no se puede comparar el nombre con la MRZ."""
    ff = front_fields or {}
    if mrz is None:
        return "no hay MRZ"
    if not (ff.get("name") or ff.get("surnames")):
        return "no se leyó ni el nombre ni los apellidos en el anverso"
    return "ningún componente del nombre tiene dato en el anverso y en la MRZ"


def _name_component_text(component: dict) -> str:
    """Una parte del resumen del nombre: nombre de pila o apellidos."""
    plural = component["component"] == "apellidos"
    label = "apellidos" if plural else "nombre de pila"
    front = component.get("front_value")
    mrz_value = component.get("mrz_value")
    status = component["status"]

    if status == "not_comparable":
        if not front:
            side = "sin dato en el anverso"
        elif not mrz_value:
            side = "sin dato en la MRZ"
        else:
            side = "sin dato"
        return f"{label}: no se compara ({side})"

    if status == "match":
        verb = "coinciden" if plural else "coincide"
        note = "; la MRZ lo trunca" if component.get("truncated") else ""
        return f"{label} {verb} ('{front}'{note})"

    verbs = {
        "fuzzy_match": ("coinciden" if plural else "coincide") + " con diferencias menores",
        "weak_match": "se parecen pero no coinciden" if plural else "se parece pero no coincide",
        "mismatch": "no coinciden" if plural else "no coincide",
    }
    score = component.get("score", 0.0)
    return (
        f"{label} {verbs[status]} (anverso '{front}' · MRZ '{mrz_value}', "
        f"similitud {score:.2f})"
    )


def _missing_expiry_text(labeled: str | None, compact: str | None, n_compacts: int) -> str:
    """Qué falta para comparar la validez con el número compacto."""
    if not labeled and not compact and n_compacts <= 1:
        missing = "ni la fecha de validez junto a su etiqueta ni el número compacto"
    elif not labeled:
        missing = "la fecha de validez junto a su etiqueta"
    elif n_compacts > 1:
        missing = (
            f"un único número compacto ({n_compacts} candidatos plausibles; "
            f"no se sabe cuál es la validez)"
        )
    else:
        missing = "el número compacto de validez"
    if not labeled and n_compacts > 1:
        missing += f" (además hay {n_compacts} compactos candidatos)"
    return missing


def _ocr_label(engine_name: str, engine_version: str) -> str:
    """Nombre del motor OCR con su versión, si se conoce."""
    if engine_version in {"unknown", ""}:
        return engine_name
    return f"{engine_name} ({engine_version})"


def _empty_evidence(mrz: MRZTD1 | None) -> DocumentEvidence:
    """Evidencia sin ningún campo, para cuando no llega ninguna."""
    return DocumentEvidence(
        document_number=FieldEvidence(),
        surname_1=FieldEvidence(),
        surname_2=FieldEvidence(),
        given_names=FieldEvidence(),
        birth_date=FieldEvidence(),
        expiry_date=FieldEvidence(),
        sex=FieldEvidence(),
        nationality=FieldEvidence(),
        mrz=mrz,
    )
