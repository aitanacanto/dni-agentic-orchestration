"""Cadena del sistema base (A): de las imágenes del DNI al veredicto."""
from __future__ import annotations

from datetime import datetime

from src.decision.decision_model import DecisionModel
from src.extraction.field_extractor import FieldExtractor
from src.extraction.version_detector import detect_version
from src.mrz.td1_parser import mrz_full_year, parse_mrz_from_back
from src.normalization.text_cleaner import clean_ocr_text
from src.ocr import get_ocr_engine
from src.schemas import MRZTD1, DocumentEvidence, FieldEvidence, ValidationResult
from src.validation.cross_validation import cross_validate
from src.validation.dni_rules import is_valid_spanish_dni

MERGED_KEYS = ("document_type", "document_number", "support_number", "name", "surnames")

# Campos que no son lectura directa del OCR de la cara, o cuyo origen se anota aparte.
NOT_OCR_FIELDS = ("mrz_detected", "document_number_method", "dates_from_mrz_pattern")

NO_DATE: tuple = (None, None, None)  # (iso, origen, método)


class DocumentPipeline:
    def __init__(self, ocr_engine: str = "paddleocr") -> None:
        self.ocr = get_ocr_engine(ocr_engine)
        self.extractor = FieldExtractor()
        self.decision_model = DecisionModel()

    def run(self, front_image_path: str, back_image_path: str | None = None) -> dict:
        """Veredicto del documento a partir del anverso y, si lo hay, del reverso."""
        front_result = self.process_single(front_image_path, side="front")
        if back_image_path:
            back_result = self.process_single(back_image_path, side="back")
        else:
            back_result = empty_back_result()
        front_fields, back_fields = front_result["fields"], back_result["fields"]
        merged_fields = self.merge_fields(front_fields, back_fields)

        # La MRZ va antes de la validación cruzada, que compara con ella el nombre.
        mrz = None
        if back_image_path:
            mrz = parse_mrz_from_back(
                back_result.get("clean_text") or "",
                nif=front_fields.get("document_number"),
                support_number=front_fields.get("support_number"),
            )
        if mrz is not None:
            merged_fields["mrz_detected"] = True

        validation = {"cross_validation": cross_validate(front_fields, back_fields, mrz)}
        front_words = front_result.get("words", [])
        evidence = self.build_evidence(
            front_fields,
            back_fields,
            merged_fields,
            mrz,
            front_result.get("clean_text", ""),
            front_ocr_confidence=mean_confidence(front_words),
            front_words=front_words,
        )
        validation_result: ValidationResult = self.decision_model.decide_full(
            merged_fields,
            validation,
            mrz,
            evidence,
            ocr_engine_name=self.ocr.name,
            ocr_engine_version=self.ocr.engine_version(),
            front_fields=front_fields,
        )
        # Después de decidir, para que quede claro que no influye en el veredicto.
        document_version = self.detect_document_version(front_image_path, front_words, front_fields)

        return {
            "front": front_result,
            "back": back_result,
            "merged_fields": merged_fields,
            "validation": validation,
            "document_version": document_version,
            "validation_result": validation_result,
        }

    def process_single(self, image_path: str, side: str = "front") -> dict:
        """OCR de una cara y los campos que salen de ella."""
        words = self.ocr.extract_words(image_path)
        raw_text = " ".join(w["value"] for w in words)
        clean_text = clean_ocr_text(raw_text)
        fields = self.extractor.extract(clean_text)
        if side == "front":
            self._add_front_layout_fields(fields, words)

        # Todo lo de aquí sale del OCR de esta cara; quien cambie un campo después (una
        # relectura, por ejemplo) tiene que anotar su origen.
        side_origin = "anverso_ocr" if side == "front" else "reverso_ocr"
        fields["field_origins"] = {key: side_origin for key in fields if key not in NOT_OCR_FIELDS}

        return {
            "image_path": image_path,
            "raw_text": raw_text,
            "clean_text": clean_text,
            "fields": fields,
            "words": words,
        }

    def _add_front_layout_fields(self, fields: dict, words: list[dict]) -> None:
        """Añade los campos del anverso que salen de las posiciones de las palabras."""
        names = self.extractor.extract_names_by_proximity(words)
        if names.get("surname_1"):
            fields["surnames"] = " ".join(
                filter(None, [names["surname_1"], names.get("surname_2")]))
        if names.get("given_name") and not fields.get("name"):
            fields["name"] = names["given_name"]

        # Redundancias del anverso: el NIF dos veces, el soporte en su etiqueta y en el
        # holograma, y la validez repetida en compacto.
        fields["document_number_occurrences"] = self.extractor.extract_all_document_numbers(words)
        fields["support_number_occurrences"] = self.extractor.extract_all_support_numbers(words)
        fields["compact_dates"] = self.extractor.extract_compact_dates(words)
        # Fechas por etiqueta, para comparar la validez con el compacto sin pasar por la
        # evidencia, que puede venir de la MRZ y haría la comparación circular.
        dates = self.extractor.reconstruct_dates_from_words(words)
        fields["dates_by_label"] = self.extractor.assign_dates_by_proximity(words, dates)

    def merge_fields(self, front_fields: dict, back_fields: dict) -> dict:
        """Campos de las dos caras juntos: manda el anverso y el reverso rellena lo que falta."""
        merged: dict = {}
        field_sources: dict[str, str | None] = {}
        for key in MERGED_KEYS:
            merged[key] = front_fields.get(key) or back_fields.get(key)
            field_sources[key] = _field_source(front_fields.get(key), back_fields.get(key))
        merged["field_sources"] = field_sources
        merged["mrz_detected"] = back_fields.get("mrz_detected", False)
        all_dates = front_fields.get("dates", []) + back_fields.get("dates", [])
        merged["dates"] = list(dict.fromkeys(all_dates))
        return merged

    def build_evidence(
        self,
        front_fields: dict,
        back_fields: dict,
        merged_fields: dict,
        mrz: MRZTD1 | None,
        front_clean_text: str,
        front_ocr_confidence: float = 0.0,
        front_words: list | None = None,
    ) -> DocumentEvidence:
        """Evidencia del documento: cada campo con su valor, su origen y su confianza."""
        (surname_1, surname_2, given), from_front = self._evidence_names(
            front_fields, front_words, front_clean_text, mrz
        )
        birth, issue, expiry = self._evidence_dates(
            front_words, merged_fields, mrz, front_fields, back_fields
        )
        conf = front_ocr_confidence  # se aplica a los campos que salen del anverso
        has_ocr_dates = bool(merged_fields.get("dates"))
        mrz_surname = bool(mrz and mrz.surname)

        sex_front = self.extractor.extract_sex(front_clean_text)
        sex_mrz = mrz.sex.value if mrz else None  # la MRZ queda para CROSS_SEX
        nationality = (mrz.nationality if mrz else None) or "ESP"

        expiry_notes = []
        if issue[0] and expiry[0] and expiry[0] < issue[0]:
            expiry_notes.append("incoherencia temporal: validez anterior a emisión")

        return DocumentEvidence(
            document_number=self._nif_evidence(merged_fields, front_fields, back_fields, mrz, conf),
            surname_1=_name_evidence(surname_1, from_front[0], mrz_surname, conf),
            surname_2=_name_evidence(surname_2, from_front[1], mrz_surname, conf),
            given_names=_name_evidence(given, from_front[2], bool(mrz and mrz.given_names), conf),
            birth_date=FieldEvidence(
                value=birth[0],
                sources=_sources(has_ocr_dates, bool(mrz)),
                checksum_ok=mrz.valid_check_digits.get("birth_date") if mrz else None,
                ocr_confidence=conf if has_ocr_dates else 0.0,
                origin=birth[1],
                origin_method=birth[2],
            ),
            issue_date=FieldEvidence(
                value=issue[0],
                sources=["anverso_ocr"],
                checksum_ok=None,
                ocr_confidence=conf,
                origin=issue[1],
                origin_method=issue[2],
            ) if issue[0] else None,
            expiry_date=FieldEvidence(
                value=expiry[0],
                sources=_sources(has_ocr_dates, bool(mrz)),
                checksum_ok=mrz.valid_check_digits.get("expiry_date") if mrz else None,
                ocr_confidence=conf if has_ocr_dates else 0.0,
                notes=expiry_notes,
                origin=expiry[1],
                origin_method=expiry[2],
            ),
            sex=FieldEvidence(
                value=sex_front,
                origin="anverso_ocr" if sex_front else None,
                sources=_sources(bool(sex_front), bool(sex_mrz)),
                checksum_ok=None,
            ),
            nationality=FieldEvidence(
                value=nationality,
                sources=["mrz"] if mrz else ["anverso_ocr"],
                checksum_ok=None,
            ),
            mrz=mrz,
        )

    def _evidence_names(
        self,
        front_fields: dict,
        front_words: list | None,
        front_clean_text: str,
        mrz: MRZTD1 | None,
    ) -> tuple[tuple, tuple]:
        """(apellido 1, apellido 2, nombre) finales y los que dio el anverso.

        Primero por posición, luego por el texto y, solo si el anverso no da nada, la MRZ.
        """
        if front_words:
            by_position = self.extractor.extract_names_by_proximity(front_words)
        else:
            by_position = {"surname_1": None, "surname_2": None, "given_name": None}
        surname_1_text, surname_2_text = self.extractor.extract_surname_parts(front_clean_text)
        from_front = (
            by_position.get("surname_1") or surname_1_text,
            by_position.get("surname_2") or surname_2_text,
            by_position.get("given_name") or front_fields.get("name"),
        )

        surname_1, surname_2, given = from_front
        if mrz and mrz.given_names and not given:
            given = mrz.given_names
        if mrz and mrz.surname and not surname_1:
            parts = mrz.surname.replace("<", " ").split()
            surname_1 = parts[0] if parts else None
            surname_2 = parts[1] if len(parts) > 1 else None
        return (surname_1, surname_2, given), from_front

    def _evidence_dates(
        self,
        front_words: list | None,
        merged_fields: dict,
        mrz: MRZTD1 | None,
        front_fields: dict,
        back_fields: dict,
    ) -> tuple[tuple, tuple, tuple]:
        """(iso, origen, método) de nacimiento, emisión y caducidad.

        Por etiqueta si hay cajas; si así no sale ninguna, por orden cronológico; y el
        nacimiento o la caducidad que falten, de la MRZ.
        """
        birth = issue = expiry = NO_DATE
        if front_words:
            birth, issue, expiry = self._dates_by_label(front_words)
        if not (birth[0] or issue[0] or expiry[0]):
            birth, issue, expiry = self._assign_dates_with_origin(
                merged_fields.get("dates", []), mrz, front_fields, back_fields
            )

        if mrz and not birth[0]:
            birth_iso = _mrz_date_to_iso(mrz.birth_date, is_expiry=False)
            if birth_iso:
                birth = (birth_iso, "mrz", "respaldo_mrz")
        if mrz and not expiry[0]:
            expiry_iso = _mrz_date_to_iso(mrz.expiry_date, is_expiry=True)
            if expiry_iso:
                expiry = (expiry_iso, "mrz", "respaldo_mrz")
        return birth, issue, expiry

    def _dates_by_label(self, front_words: list) -> tuple[tuple, tuple, tuple]:
        """Fechas asignadas por cercanía a su etiqueta en el anverso."""
        reconstructed = self.extractor.reconstruct_dates_from_words(front_words)
        by_label = self.extractor.assign_dates_by_proximity(front_words, reconstructed)
        if not any(by_label.values()):
            return NO_DATE, NO_DATE, NO_DATE

        dates = []
        for field in ("birth_date", "issue_date", "expiry_date"):
            iso = self.date_to_iso(by_label.get(field))
            dates.append((iso, "anverso_ocr", "etiqueta") if iso else NO_DATE)
        return tuple(dates)

    def _nif_evidence(
        self,
        merged_fields: dict,
        front_fields: dict,
        back_fields: dict,
        mrz: MRZTD1 | None,
        conf: float,
    ) -> FieldEvidence:
        """Evidencia del NIF, con la cara de la que sale y la estrategia que lo encontró."""
        nif = merged_fields.get("document_number")
        from_front = bool(front_fields.get("document_number"))
        in_mrz = bool(mrz and mrz.optional_data_1 and mrz.optional_data_1.startswith(nif or ""))
        origin = (merged_fields.get("field_sources") or {}).get("document_number")
        side_fields = back_fields if origin == "reverso_ocr" else front_fields
        method = side_fields.get("document_number_method") if origin else None
        return FieldEvidence(
            value=nif,
            sources=_sources(from_front, in_mrz),
            checksum_ok=is_valid_spanish_dni(nif),
            ocr_confidence=conf if from_front else 0.0,
            origin=origin,
            origin_method=method,
        )

    def _assign_dates_with_origin(
        self,
        dates: list[str],
        mrz: MRZTD1 | None,
        front_fields: dict | None = None,
        back_fields: dict | None = None,
    ) -> tuple[tuple, tuple, tuple]:
        """Reparto de las fechas sin etiquetas: (iso, origen, método) de cada una.

        Nacimiento y caducidad salen de la MRZ si la hay (ancla_mrz); si no, la fecha más
        antigua y la más reciente (cronologica). La emisión es la primera que queda.
        """
        iso_dates = []
        raw_by_iso: dict[str, str] = {}
        for raw in dates:
            iso = self._split_date_to_iso(raw)
            if iso:
                iso_dates.append(iso)
                raw_by_iso.setdefault(iso, raw)
        iso_dates.sort()

        birth = _mrz_anchor(mrz.birth_date if mrz else None, is_expiry=False)
        expiry = _mrz_anchor(mrz.expiry_date if mrz else None, is_expiry=True)
        issue = NO_DATE
        if not iso_dates:
            return birth, issue, expiry

        if not birth[0]:
            birth = _date_origin(iso_dates[0], raw_by_iso, front_fields, back_fields)
        if not expiry[0]:
            expiry = _date_origin(iso_dates[-1], raw_by_iso, front_fields, back_fields)
        remaining = [d for d in iso_dates if d != birth[0] and d != expiry[0]]
        if remaining:
            issue = _date_origin(remaining[0], raw_by_iso, front_fields, back_fields)
        return birth, issue, expiry

    def detect_document_version(
        self,
        front_image_path: str,
        front_words: list | None = None,
        front_fields: dict | None = None,
    ) -> dict:
        """Generación del DNI (2.0, 3.0 o 4.0). Solo informa: no entra en la decisión."""
        issue_date = None
        if front_fields:
            dates_by_label = front_fields.get("dates_by_label") or {}
            issue_date = self.date_to_iso(dates_by_label.get("issue_date"))
        return detect_version(front_image_path, front_words or [], issue_date)

    @staticmethod
    def date_to_iso(date_str: str | None) -> str | None:
        """DD/MM/AAAA a ISO, comprobando que sea una fecha real; None si no lo es."""
        if not date_str:
            return None
        try:
            return datetime.strptime(date_str, "%d/%m/%Y").strftime("%Y-%m-%d")
        except ValueError:
            return None

    @staticmethod
    def _split_date_to_iso(date_str: str) -> str | None:
        """DD/MM/AAAA a ISO sin comprobar nada más: 1/2/2020 da 2020-2-1."""
        parts = date_str.split("/")
        if len(parts) != 3:
            return None
        dd, mm, yyyy = parts
        return f"{yyyy}-{mm}-{dd}"


def empty_back_result() -> dict:
    """Resultado de un reverso que no se ha subido."""
    return {"image_path": None, "raw_text": None, "clean_text": None, "fields": {}}


def mean_confidence(words: list[dict]) -> float:
    """Confianza media de las palabras del OCR."""
    confidences = [w["confidence"] for w in words if w.get("confidence")]
    return sum(confidences) / len(confidences) if confidences else 0.0


def _field_source(front_value, back_value) -> str | None:
    """Cara de la que sale un campo juntado; el anverso manda."""
    if front_value:
        return "anverso_ocr"
    if back_value:
        return "reverso_ocr"
    return None


def _sources(from_ocr: bool, from_mrz: bool) -> list[str]:
    """Fuentes que aportan el valor; si ninguna, el anverso."""
    sources = []
    if from_ocr:
        sources.append("anverso_ocr")
    if from_mrz:
        sources.append("mrz")
    return sources or ["anverso_ocr"]


def _name_evidence(value: str | None, from_front, in_mrz: bool, conf: float) -> FieldEvidence:
    """Evidencia de un apellido o del nombre."""
    read_in_front = from_front is not None
    return FieldEvidence(
        value=value,
        sources=_sources(read_in_front, in_mrz),
        checksum_ok=None,
        ocr_confidence=conf if read_in_front else 0.0,
    )


def _mrz_date_to_iso(yymmdd: str | None, is_expiry: bool) -> str | None:
    """Fecha AAMMDD de la MRZ en ISO, o None si no tiene 6 caracteres."""
    if not yymmdd or len(yymmdd) != 6:
        return None
    year = mrz_full_year(int(yymmdd[0:2]), is_expiry)
    return f"{year}-{yymmdd[2:4]}-{yymmdd[4:6]}"


def _mrz_anchor(yymmdd: str | None, is_expiry: bool) -> tuple:
    """Fecha de la MRZ como ancla del reparto, o NO_DATE si no hay."""
    iso = _mrz_date_to_iso(yymmdd, is_expiry)
    return (iso, "mrz", "ancla_mrz") if iso else NO_DATE


def _date_origin(
    iso: str,
    raw_by_iso: dict[str, str],
    front_fields: dict | None,
    back_fields: dict | None,
) -> tuple:
    """(iso, origen, "cronologica"): la cara en cuya lista está la fecha, anverso primero."""
    raw = raw_by_iso[iso]
    for side, fields in (("anverso_ocr", front_fields), ("reverso_ocr", back_fields)):
        fields = fields or {}
        if raw not in (fields.get("dates") or []):
            continue
        if raw in (fields.get("dates_from_mrz_pattern") or []):
            return (iso, "mrz", "cronologica")  # deducida del patrón de la MRZ
        return (iso, side, "cronologica")
    return (iso, None, "cronologica")
