"""Extracción de los campos del DNI a partir del texto y de las posiciones del OCR."""
from __future__ import annotations

import re

from rapidfuzz import fuzz

from src.mrz.td1_parser import mrz_full_year
from src.validation.dni_rules import DNI_PATTERN, is_valid_spanish_dni

PRINTED_DATE_RE = re.compile(r"\b\d{2}/\d{2}/\d{4}\b")

# NIF en el texto, de más a menos fiable.
TD1_NIF_RE = re.compile(r"I[D<]?ESP[A-Z0-9<]{8,10}\d(\d{8}[A-Z])")  # tolera fallos en el soporte
DIRECT_NIF_RE = re.compile(r"\b\d{8}[A-Z]\b")
# 7 o 9 dígitos: no 6 o menos, que confundiría números cortos del anverso como 020631.
ANOMALOUS_NIF_RE = re.compile(r"\b(\d{7}[A-Z]|\d{9}[A-Z])\b")
LONG_BLOCK_RE = re.compile(r"[A-Z0-9<]{10,}")

# Apariciones repetidas del anverso. Los lookarounds evitan quedarse con un trozo de un
# número más largo; en el NIF se aceptan 7 y 9 dígitos para ver si solo se manipuló uno.
NIF_OCCURRENCE_RE = re.compile(r"(?<!\d)(\d{7,9}[A-Z])(?![A-Z0-9])")
SUPPORT_OCCURRENCE_RE = re.compile(r"(?<![A-Z0-9])([A-Z]{3}\d{6})(?![A-Z0-9])")
COMPACT_DATE_RE = re.compile(r"(?<!\d)(\d{6})(?!\d)")  # la validez repetida como DDMMYY

# El OCR lee primero las etiquetas de la fila (SEYO NACIONALIDAD NACIMIENTO) y luego los
# valores (F ESP ...), así que el sexo se ancla en la nacionalidad ESP que lo sigue.
SEX_AFTER_LABELS_RE = re.compile(r"\bSE[XY][OE]\b.{1,60}?\b([FM])\b\s+ESP", re.DOTALL)
SEX_NEXT_TO_LABEL_RE = re.compile(r"\bSE[XY][OE]\s+([FM])\b")

NAME_WORD_RE = re.compile(r"[A-ZÁÉÍÓÚÜÑ]+")

APELLIDOS_ALIASES = {"APELLIDOS", "APTLUIDOS", "APELLDOS", "APELLIDDS", "APEILIDOS", "COGNOMS"}
NOMBRE_ALIASES = {"NOMBRE", "NOMRE", "NMBRE", "NOM"}
SEX_CODES = {"F", "M", "X", "C"}

# Etiquetas de la maqueta que no pueden ser ni nombre ni apellido. ESPANOLA no está
# porque es un apellido válido.
STRUCTURE_LABELS = APELLIDOS_ALIASES | NOMBRE_ALIASES | {
    "SEXO", "SEYO", "SEXE", "NACIONALIDAD", "NACIMIENTO",
    "EMISION", "VALIDEZ", "VALIDESA", "SOPORTE", "SOPOATE",
    "CADUCIDAD", "DOMICILIO", "LUGAR", "NUM",
    "DOCUMENTO", "NACIONAL", "IDENTIDAD", "DNI", "REINO",
    "ESPANA", "BENTO", "ACOMIENTO", "ESPECIMEN", "PLVS", "PUS",
    "NATIONAL", "IDENTITY", "CARD",
    "NAIXEMENT", "EMISSIO", "LLOC", "DOMICILI", "FILL", "FILLA",
}

# La primera de cada lista es la etiqueta; el resto, degradaciones vistas en el OCR.
DATE_LABEL_ALIASES = {
    "birth_date": ["NACIMIENTO", "BENTO", "NACMIENTO", "NACIMENTO"],
    "issue_date": ["EMISION", "EMISIÓN", "EMSION"],
    "expiry_date": ["VALIDEZ", "VALIDESA", "VALDEZ"],
}

ROW_TOLERANCE_PX = 15
OVERLAP_IOU = 0.5


class FieldExtractor:
    """Extractor de los campos del DNI español."""

    # Palabras que nunca son nombre ni apellido.
    BLACKLIST_TOKENS = {
        # Etiquetas del documento y artefactos del OCR
        "ESPANOLA", "ESPANOL", "NACIONALIDAD", "DOCUMENTO", "NACIONAL",
        "IDENTIDAD", "DNI", "SEXO", "SEX", "APELLIDOS", "NOMBRE",
        "EMISION", "NACIMIENTO", "CADUCIDAD", "SOPORTE", "DOMICILIO",
        "LUGAR", "MADRID", "HIJO", "HIJA", "DE", "DEL", "LA", "EL",
        "SEYO", "HEN", "NATIONAL", "IDENTITY", "CARD", "NUM", "VAUIOLZ",
        "VALIDEZ", "REINO", "ESPANA", "NOM", "COGNOMS", "SEXE", "NACIONALITAT",
        "NAIXEMENT", "LLOC", "DOMICILI", "FILL", "FILLA", "EMISSIO", "VALIDESA",
        # Códigos de una letra (sexo) que se cuelan en el nombre
        "F", "M", "X", "C",
        # Códigos de país ISO 3166-1 alfa-3
        "ESP", "FRA", "PRT", "ITA", "DEU", "GBR", "USA", "MEX", "ARG",
        "COL", "VEN", "BRA", "MAR", "ROU", "CHN", "RUS", "NLD", "BEL",
        "CHE", "AUT", "POL", "SWE", "NOR", "DNK", "FIN", "GRC", "TUR",
        "UKR", "CZE", "HUN", "SVK", "HRV", "BGR", "SRB", "ALB", "MKD",
        "BIH", "MNE", "SVN", "LTU", "LVA", "EST", "PHL", "IND", "PAK",
        "BGD", "NGA", "GHA", "CMR", "SEN", "CIV", "MLI", "BFA", "GIN",
        "ECU", "PER", "BOL", "CHL", "URY", "PRY", "CUB", "DOM", "GTM",
        "SLV", "HND", "NIC", "CRI", "PAN",
    }

    # Palabras que cierran el campo del nombre.
    NAME_STOP_WORDS = {
        "SEXO", "SEYO", "NACIONALIDAD", "NACIMIENTO", "EMISION",
        "VALIDEZ", "CADUCIDAD", "SOPORTE", "NUM", "DNI", "VAUIOLZ",
    }

    # Ruido que puede salir entre APELLIDOS y NOMBRE sin ser apellido. Lista corta a
    # propósito, para no tirar apellidos reales (ESPANOLA no está).
    SURNAME_NOISE_TOKENS = {
        "HEN",
        "DE", "DEL", "LA", "EL", "LOS", "LAS",
        "NACIMIENTO", "EMISION", "NOMBRE", "APELLIDOS",
        "NAIXEMENT", "EMISSIO", "NOM", "COGNOMS",
    }

    # Medido con etiquetas reales: el acierto más bajo que hay que cubrir (APELL ->
    # APELLIDOS) da 71 y el ruido más alto, 50.
    LABEL_MATCH_THRESHOLD = 70

    @classmethod
    def matches_label(
        cls,
        token: str,
        canonical: str,
        aliases: set[str] | tuple[str, ...] = (),
        substring: bool = False,
    ) -> bool:
        """Indica si un token del OCR es la etiqueta `canonical`, aunque venga degradada.

        Prueba primero la etiqueta y sus alias conocidos y después la distancia de edición.
        Con `substring` también vale que un alias aparezca dentro del token.
        """
        text = (token or "").upper().strip()
        if not text:
            return False
        if text == canonical or text in aliases:
            return True
        if substring and any(alias in text for alias in aliases):
            return True
        return fuzz.ratio(text, canonical) >= cls.LABEL_MATCH_THRESHOLD

    def extract(self, text: str) -> dict:
        """Campos que se pueden sacar del texto limpio de una cara."""
        text = text.upper()
        document_number, document_number_method = self.extract_document_number_with_method(text)
        dates = self.extract_dates(text)
        printed_dates = set(PRINTED_DATE_RE.findall(text))
        return {
            "document_type": self.extract_document_type(text),
            "document_number": document_number,
            "document_number_method": document_number_method,
            "support_number": self.extract_support_number(text),
            "name": self.extract_name(text),
            "surnames": self.extract_surnames(text),
            "dates": dates,
            # Las que no están impresas: salen del patrón de la línea 2 de la MRZ.
            "dates_from_mrz_pattern": [d for d in dates if d not in printed_dates],
            "mrz_detected": self.detect_mrz(text),
        }

    def extract_document_type(self, text: str) -> str | None:
        text = text.upper()
        if "IDESP" in text or "DOCUMENTO NACIONAL DE IDENTIDAD" in text or "DNI" in text:
            return "DNI"
        return None

    def extract_document_number_with_method(self, text: str) -> tuple[str | None, str | None]:
        """NIF del texto y la estrategia que lo encontró, de más a menos fiable.

        mrz_linea1, directo, longitud_anomala (7 o 9 dígitos, para que se vea la
        manipulación), solapado y, sin letra válida, directo_invalido o solapado_invalido.
        """
        text = text.upper()

        nif_in_mrz = self._extract_dni_from_td1(text)
        if nif_in_mrz:
            return nif_in_mrz, "mrz_linea1"

        direct_matches = DIRECT_NIF_RE.findall(text)
        valid_direct = [m for m in direct_matches if is_valid_spanish_dni(m)]
        if valid_direct:
            return valid_direct[0], "directo"

        # Antes que los solapados: si no, un NIF de 9 dígitos taparía el de 8 que lleva dentro.
        anomalous = ANOMALOUS_NIF_RE.search(text)
        if anomalous:
            return anomalous.group(1), "longitud_anomala"

        overlapping = self._find_overlapping_dni_candidates(text)
        valid_overlapping = [c for c in overlapping if is_valid_spanish_dni(c)]
        if valid_overlapping:
            return valid_overlapping[0], "solapado"

        if direct_matches:
            return direct_matches[0], "directo_invalido"
        if overlapping:
            return overlapping[0], "solapado_invalido"
        return None, None

    def _extract_dni_from_td1(self, text: str) -> str | None:
        """NIF de la línea 1 de la MRZ, donde ICAO 9303 fija su posición."""
        match = TD1_NIF_RE.search(text)
        if match is None:
            return None
        candidate = match.group(1)
        return candidate if is_valid_spanish_dni(candidate) else None

    def _find_overlapping_dni_candidates(self, text: str) -> list[str]:
        """NIF de 8 dígitos y letra escondidos dentro de bloques largos del OCR."""
        candidates: list[str] = []
        for block in LONG_BLOCK_RE.findall(text):
            cleaned = block.replace("<", "")
            for start in range(len(cleaned) - 8):
                candidate = cleaned[start:start + 9]
                if DNI_PATTERN.fullmatch(candidate) and candidate not in candidates:
                    candidates.append(candidate)
        return candidates

    def extract_all_document_numbers(self, words: list[dict]) -> list[dict]:
        """Todas las apariciones del NIF en el anverso, con su caja y su confianza.

        El DNI lo imprime dos veces (junto a la etiqueta y en vertical en el margen), así
        que no se quitan repetidos por valor, solo las lecturas solapadas del mismo texto.
        """
        return self._collect_occurrences(words, NIF_OCCURRENCE_RE)

    def extract_all_support_numbers(self, words: list[dict]) -> list[dict]:
        """Todas las apariciones del soporte: bajo su etiqueta y en el holograma."""
        return self._collect_occurrences(words, SUPPORT_OCCURRENCE_RE)

    def extract_compact_dates(self, words: list[dict]) -> list[dict]:
        """Números de 6 dígitos que pueden ser una fecha DDMMYY.

        El anverso lleva otro número de 6 dígitos que no es fecha (987654); se descarta por
        el día y el mes, no por su posición.
        """
        candidates = self._collect_occurrences(words, COMPACT_DATE_RE)
        return [c for c in candidates if _is_plausible_ddmm(c["value"])]

    def _collect_occurrences(self, words: list[dict], pattern: re.Pattern) -> list[dict]:
        """Apariciones del patrón en las palabras, sin lecturas solapadas."""
        occurrences: list[dict] = []
        for word in words or []:
            value = (word.get("value") or "").upper().replace(" ", "")
            if not value:
                continue
            for match in pattern.finditer(value):
                occurrences.append({
                    "value": match.group(1),
                    "bbox": word.get("bbox"),
                    "confidence": float(word.get("confidence") or 0.0),
                })
        return _dedupe_by_position(occurrences)

    def extract_sex(self, text: str) -> str | None:
        if not text:
            return None
        upper = text.upper()
        match = SEX_AFTER_LABELS_RE.search(upper) or SEX_NEXT_TO_LABEL_RE.search(upper)
        return match.group(1) if match else None

    def extract_support_number(self, text: str) -> str | None:
        match = re.search(r"\b[A-Z]{3}\d{6}\b", text.upper())
        return match.group(0) if match else None

    def extract_dates(self, text: str) -> list[str]:
        """Fechas impresas DD/MM/AAAA más las de nacimiento y caducidad de la MRZ."""
        text = text.upper()
        dates = PRINTED_DATE_RE.findall(text)
        mrz_dates = (self.extract_birth_date_from_mrz(text),
                     self.extract_expiry_date_from_mrz(text))
        for date in mrz_dates:
            if date and date not in dates:
                dates.append(date)
        return dates

    def extract_birth_date_from_mrz(self, text: str) -> str | None:
        match = re.search(r"(\d{6})\d[FM]", text)
        if match is None:
            return None
        return self._convert_mrz_date(match.group(1), is_expiry=False)

    def extract_expiry_date_from_mrz(self, text: str) -> str | None:
        match = re.search(r"[FM](\d{6})\dESP", text)
        if match is None:
            return None
        return self._convert_mrz_date(match.group(1), is_expiry=True)

    def _convert_mrz_date(self, yymmdd: str, is_expiry: bool) -> str | None:
        """AAMMDD de la MRZ a DD/MM/AAAA, o None si no es una fecha posible."""
        if len(yymmdd) != 6 or not yymmdd.isdigit():
            return None
        yy, mm, dd = int(yymmdd[0:2]), int(yymmdd[2:4]), int(yymmdd[4:6])
        if not (1 <= mm <= 12 and 1 <= dd <= 31):
            return None
        return f"{dd:02d}/{mm:02d}/{mrz_full_year(yy, is_expiry)}"

    def extract_name(self, text: str) -> str | None:
        text = text.upper()
        name = self._name_after_label(text)
        if name:
            return name

        # Sin la etiqueta NOMBRE, el nombre es la última palabra del bloque de apellidos.
        block = self._apellidos_nombre_block(text)
        if not block:
            return None
        words = block.split()
        if not words:
            return None
        candidate = words[-1]
        if len(candidate) > 1 and candidate not in self.BLACKLIST_TOKENS:
            return candidate
        return None

    def _name_after_label(self, text: str) -> str | None:
        """Nombre que sigue a la etiqueta NOMBRE."""
        match = re.search(r"\bNOMBRE\s+(.+)", text)
        if match is None:
            return None
        tokens = []
        for token in match.group(1).split():
            if token in self.NAME_STOP_WORDS or token in self.BLACKLIST_TOKENS:
                break
            if len(token) > 1:
                tokens.append(token)
        return " ".join(tokens) or None

    def extract_surnames(self, text: str) -> str | None:
        """Los dos apellidos separados por un espacio, sin tildes (ESPANOLA ESPANOLA)."""
        text = text.upper()
        match = re.search(r"\bAPELLIDOS\s+(.+?)\s+NOMBRE\b", text)
        if match:
            surnames = self._surname_tokens(match.group(1).split())
            if surnames:
                return surnames

        # Sin la etiqueta NOMBRE: todo el bloque menos la última palabra, que es el nombre.
        block = self._apellidos_nombre_block(text)
        if block:
            surnames = self._surname_tokens(block.split()[:-1])
            if surnames:
                return surnames
        return None

    def _surname_tokens(self, words: list[str]) -> str | None:
        """Apellidos sin ruido ni palabras cortas."""
        tokens = [t for t in words if t not in self.SURNAME_NOISE_TOKENS and len(t) > 2]
        return " ".join(tokens) or None

    def extract_surname_parts(self, text: str) -> tuple[str | None, str | None]:
        """(primer apellido, segundo apellido)."""
        surnames = self.extract_surnames(text)
        if not surnames:
            return None, None
        parts = surnames.split()
        second = parts[1] if len(parts) >= 2 else None
        return parts[0], second

    def _apellidos_nombre_block(self, text: str) -> str | None:
        """Texto entre APELLIDOS y la siguiente etiqueta, para cuando el OCR no lee NOMBRE."""
        match = re.search(
            r"\bAPELLIDOS\s+(.+?)\s+(?:SEXO|SEYO|NACIONALIDAD|NACIMIENTO)\b",
            text,
            re.IGNORECASE,
        )
        return match.group(1).strip() if match else None

    def extract_names_by_proximity(self, words: list[dict]) -> dict:
        """Apellidos y nombre por posición: las palabras justo debajo de su etiqueta.

        Las etiquetas se buscan con coincidencia difusa porque el OCR las degrada
        (APTLUIDOS en lugar de APELLIDOS).
        """
        window = _proximity_window(words)
        surname_label = self._find_label(words, "APELLIDOS", APELLIDOS_ALIASES)
        given_label = self._find_label(words, "NOMBRE", NOMBRE_ALIASES)

        surname_stop = STRUCTURE_LABELS | self.SURNAME_NOISE_TOKENS
        given_stop = STRUCTURE_LABELS | SEX_CODES
        surnames, names = [], []
        if surname_label:
            surnames = _words_below(words, surname_label, surname_stop, 2, window)
        if given_label:
            names = _words_below(words, given_label, given_stop, 1, window)

        return {
            "surname_1": surnames[0] if len(surnames) >= 1 else None,
            "surname_2": surnames[1] if len(surnames) >= 2 else None,
            "given_name": names[0] if names else None,
        }

    @classmethod
    def _find_label(cls, words: list[dict], canonical: str, aliases: set[str]) -> dict | None:
        """Posición de la palabra que mejor encaja con la etiqueta.

        Se busca la mejor y no la primera porque el orden de lectura del OCR no garantiza
        que la buena salga antes.
        """
        best, best_score = None, -1.0
        for word in words:
            text = word.get("value", "").upper().strip()
            if not text or not word.get("bbox") or not cls.matches_label(text, canonical, aliases):
                continue
            exact = text == canonical or text in aliases
            score = 100.0 if exact else fuzz.ratio(text, canonical)
            if score > best_score:
                best_score = score
                bbox = word["bbox"]
                best = {
                    "x_min": bbox["x_min"],
                    "y_center": (bbox["y_min"] + bbox["y_max"]) / 2,
                    "y_max": bbox["y_max"],
                }
        return best

    def detect_mrz(self, text: str) -> bool:
        text = text.upper()
        if "IDESP" in text:
            return True
        return len(re.findall(r"[A-Z0-9<]{15,}", text)) >= 1

    def reconstruct_dates_from_words(self, words: list[dict]) -> list[dict]:
        """Fechas DD/MM/AAAA rehechas con sus tres trozos (DD, MM y AAAA) de una misma fila.

        PaddleOCR entrega cada fecha partida en tres cajas seguidas.
        """
        dates: list[dict] = []
        for row in _group_rows(_numeric_tokens(words)):
            dates.extend(_dates_in_row(row))
        return dates

    def assign_dates_by_proximity(self, words: list[dict], dates: list[dict]) -> dict:
        """Asigna a nacimiento, emisión y validez la fecha más cercana bajo su etiqueta."""
        assignments: dict[str, str | None] = {
            "birth_date": None,
            "issue_date": None,
            "expiry_date": None,
        }
        used: set[int] = set()
        for field, label in self._locate_date_labels(words).items():
            index = _closest_date_below(label, dates, used)
            if index is not None:
                assignments[field] = dates[index]["value"]
                used.add(index)
        return assignments

    def _locate_date_labels(self, words: list[dict]) -> dict[str, dict]:
        """Posición de las etiquetas de nacimiento, emisión y validez."""
        positions: dict[str, dict] = {}
        for field, aliases in DATE_LABEL_ALIASES.items():
            for word in words:
                text = word.get("value", "").upper().strip()
                bbox = word.get("bbox")
                if bbox and self.matches_label(text, aliases[0], set(aliases), substring=True):
                    positions[field] = {
                        "x_center": (bbox["x_min"] + bbox["x_max"]) / 2,
                        "y_center": (bbox["y_min"] + bbox["y_max"]) / 2,
                        "y_max": bbox["y_max"],
                    }
                    break
        return positions


def _is_plausible_ddmm(value: str) -> bool:
    """Día y mes posibles en un DDMMYY."""
    day, month = int(value[0:2]), int(value[2:4])
    return 1 <= day <= 31 and 1 <= month <= 12


def _bbox_iou(a: dict | None, b: dict | None) -> float:
    """Intersección entre unión de dos cajas; 0 si no se solapan o falta alguna."""
    if not a or not b:
        return 0.0
    try:
        width = min(a["x_max"], b["x_max"]) - max(a["x_min"], b["x_min"])
        height = min(a["y_max"], b["y_max"]) - max(a["y_min"], b["y_min"])
        if width <= 0 or height <= 0:
            return 0.0
        intersection = width * height
        area_a = (a["x_max"] - a["x_min"]) * (a["y_max"] - a["y_min"])
        area_b = (b["x_max"] - b["x_min"]) * (b["y_max"] - b["y_min"])
        union = area_a + area_b - intersection
        return intersection / union if union > 0 else 0.0
    except (KeyError, TypeError):
        return 0.0


def _dedupe_by_position(occurrences: list[dict]) -> list[dict]:
    """Junta las lecturas solapadas del mismo texto físico.

    PaddleOCR puede partir una detección en varios tokens con la misma caja, y un trozo
    ('9999999R') junto a la lectura entera ('99999999R') parecería una segunda aparición.
    """
    kept: list[dict] = []
    for occurrence in occurrences:
        duplicate = _first_overlapping(kept, occurrence)
        if duplicate is None:
            kept.append(occurrence)
        elif _reading_rank(occurrence) > _reading_rank(kept[duplicate]):
            kept[duplicate] = occurrence
    return kept


def _first_overlapping(kept: list[dict], occurrence: dict) -> int | None:
    """Índice de la lectura que se solapa con esta, si la hay."""
    for index, other in enumerate(kept):
        if _bbox_iou(occurrence.get("bbox"), other.get("bbox")) > OVERLAP_IOU:
            return index
    return None


def _reading_rank(occurrence: dict) -> tuple[int, float]:
    """Entre dos lecturas solapadas gana la más larga y, si empatan, la más segura."""
    return len(occurrence["value"]), occurrence["confidence"]


def _proximity_window(words: list[dict]) -> tuple[float, float, float]:
    """(dy máximo, dx mínimo, dx máximo) para buscar bajo una etiqueta.

    PaddleOCR da píxeles y docTR coordenadas en [0, 1]; se distingue por el x más grande.
    """
    x_max_values = [w["bbox"]["x_max"] for w in words if w.get("bbox")]
    normalized = bool(x_max_values) and max(x_max_values) <= 1.5
    if normalized:
        return 0.12, -0.04, 0.30
    return 90, -30, 250


def _words_below(
    words: list[dict],
    label: dict,
    stop_tokens: set[str],
    max_count: int,
    window: tuple[float, float, float],
) -> list[str]:
    """Palabras bajo la etiqueta, de la más cercana a la más lejana.

    No se quitan repetidas: ESPANOLA ESPANOLA son dos apellidos.
    """
    dy_max, dx_min, dx_max = window
    candidates: list[tuple[float, str]] = []
    for word in words:
        text = word.get("value", "").upper().strip()
        bbox = word.get("bbox")
        if not bbox or len(text) < 3 or not NAME_WORD_RE.fullmatch(text) or text in stop_tokens:
            continue
        dy = (bbox["y_min"] + bbox["y_max"]) / 2 - label["y_center"]
        dx = bbox["x_min"] - label["x_min"]
        if 0 < dy < dy_max and dx_min < dx < dx_max:  # debajo y más o menos alineada
            candidates.append((dy + abs(dx) * 0.3, text))
    candidates.sort(key=lambda candidate: candidate[0])
    return [text for _, text in candidates[:max_count]]


def _numeric_tokens(words: list[dict]) -> list[dict]:
    """Tokens de 2 o 4 dígitos con su centro, ordenados por fila y columna."""
    tokens = []
    for word in words:
        text = word.get("value", "").strip()
        bbox = word.get("bbox")
        if not bbox or not text.isdigit() or len(text) not in (2, 4):
            continue
        tokens.append({
            "text": text,
            "bbox": bbox,
            "x_center": (bbox["x_min"] + bbox["x_max"]) / 2,
            "y_center": (bbox["y_min"] + bbox["y_max"]) / 2,
        })
    tokens.sort(key=lambda t: (t["y_center"], t["x_center"]))
    return tokens


def _group_rows(tokens: list[dict]) -> list[list[dict]]:
    """Agrupa los tokens por filas."""
    rows: list[list[dict]] = []
    for token in tokens:
        if rows and abs(token["y_center"] - rows[-1][0]["y_center"]) < ROW_TOLERANCE_PX:
            rows[-1].append(token)
        else:
            rows.append([token])
    return rows


def _dates_in_row(row: list[dict]) -> list[dict]:
    """Fechas de una fila, de izquierda a derecha."""
    row = sorted(row, key=lambda t: t["x_center"])
    dates = []
    i = 0
    while i <= len(row) - 3:
        date = _date_from_tokens(row[i], row[i + 1], row[i + 2])
        if date is None:
            i += 1
            continue
        dates.append(date)
        i += 3
    return dates


def _date_from_tokens(day: dict, month: dict, year: dict) -> dict | None:
    """Fecha a partir de los tokens DD, MM y AAAA, o None."""
    if (len(day["text"]), len(month["text"]), len(year["text"])) != (2, 2, 4):
        return None
    try:
        d, m, y = int(day["text"]), int(month["text"]), int(year["text"])
    except ValueError:  # isdigit() acepta cifras como '²' que int() no convierte
        return None
    if not (1 <= d <= 31 and 1 <= m <= 12 and 1900 <= y <= 2100):
        return None
    return {
        "value": f"{day['text']}/{month['text']}/{year['text']}",
        "bbox": {
            "x_min": min(day["bbox"]["x_min"], year["bbox"]["x_min"]),
            "y_min": min(day["bbox"]["y_min"], year["bbox"]["y_min"]),
            "x_max": max(day["bbox"]["x_max"], year["bbox"]["x_max"]),
            "y_max": max(day["bbox"]["y_max"], year["bbox"]["y_max"]),
        },
        "x_center": (day["x_center"] + year["x_center"]) / 2,
        "y_center": day["y_center"],
    }


def _closest_date_below(label: dict, dates: list[dict], used: set[int]) -> int | None:
    """Índice de la fecha libre más cercana bajo la etiqueta."""
    best_index, best_distance = None, float("inf")
    for index, date in enumerate(dates):
        if index in used or date["y_center"] < label["y_max"] - 5:  # tiene que estar debajo
            continue
        dx = abs(date["x_center"] - label["x_center"])
        dy = abs(date["y_center"] - label["y_center"])
        distance = dx + dy * 2  # la vertical pesa el doble
        if distance < best_distance:
            best_distance = distance
            best_index = index
    return best_index
