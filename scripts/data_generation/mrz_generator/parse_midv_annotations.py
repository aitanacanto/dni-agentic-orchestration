"""Lee las anotaciones VIA de MIDV-2020 (esp_id) y deja los campos de cada documento en el
formato de build_mrz_td1, para generar reversos con una MRZ coherente.

Ojo con los nombres de MIDV, que no son los habituales del DNI:
  - `id_number` es el número de SOPORTE (mrz.document_number, formato AAA000000);
  - `number` es el NIF (mrz.optional_data_1, 8 dígitos y letra).

Lanzado como script, muestra los tres primeros documentos:
    python scripts/data_generation/mrz_generator/parse_midv_annotations.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from scripts.data_generation.mrz_generator.mrz_builder import sanitize_name  # noqa: E402

ANNOTATIONS_PATH = "data/synthetic/MIDV2020/esp_id.json"

RELEVANT_FIELDS = {
    "id_number", "number", "birth_date", "expiry_date",
    "gender", "nationality", "surname", "surname_second", "name",
}


def _date_to_yymmdd(date_str: str) -> str:
    """Convierte 'DD MM YYYY' en 'YYMMDD'.

    Se queda con los dos últimos dígitos del año, sin regla de siglo: la de lectura
    está en el pipeline (mrz_full_year).
    """
    parts = date_str.strip().split()
    if len(parts) != 3:
        raise ValueError(f"Formato de fecha inesperado: {date_str!r}")
    dd, mm, yyyy = parts
    yy = yyyy[2:]
    return f"{yy}{mm}{dd}"


def load_esp_id_annotations(json_path: str = ANNOTATIONS_PATH) -> dict[str, dict]:
    """Devuelve {filename: fields_dict} para cada documento anotado.

    fields_dict tiene claves canónicas:
      support_number, nif, birth_date, expiry_date, sex,
      nationality, surname1, surname2, given_name.

    Documentos con campos inválidos se omiten (se imprimen warnings).
    """
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    metadata = data.get("_via_img_metadata", {})

    results: dict[str, dict] = {}
    warnings: list[str] = []

    for _key, entry in metadata.items():
        filename = entry.get("filename", "")
        if not filename:
            continue

        raw: dict[str, str] = {}
        for region in entry.get("regions", []):
            attrs = region.get("region_attributes", {})
            field = attrs.get("field_name", "")
            value = attrs.get("value", "")
            if field in RELEVANT_FIELDS and value:
                raw[field] = value

        # Validar campos obligatorios
        missing = RELEVANT_FIELDS - {"nationality"} - set(raw.keys())
        if missing:
            warnings.append(f"{filename}: faltan campos {sorted(missing)}, saltando")
            continue

        # id_number = SOPORTE (9 chars alfanuméricos)
        support = raw["id_number"].strip().upper()
        if not re.fullmatch(r"[A-Z0-9]{9}", support):
            warnings.append(f"{filename}: id_number (soporte) inválido: {support!r}")
            continue

        # number = NIF (8 dígitos + 1 letra)
        nif = raw["number"].strip().upper()
        if not re.fullmatch(r"[0-9]{8}[A-Z]", nif):
            warnings.append(f"{filename}: number (NIF) inválido: {nif!r}")
            continue

        # Fechas
        try:
            birth_yymmdd = _date_to_yymmdd(raw["birth_date"])
            expiry_yymmdd = _date_to_yymmdd(raw["expiry_date"])
        except ValueError as e:
            warnings.append(f"{filename}: error en fecha: {e}")
            continue

        sex = raw["gender"].strip().upper()
        if sex not in ("M", "F"):
            warnings.append(f"{filename}: sexo inválido: {sex!r}")
            continue

        nationality = raw.get("nationality", "ESP").strip().upper()
        if not re.fullmatch(r"[A-Z]{3}", nationality):
            nationality = "ESP"

        # Nombres → transliteración ICAO
        surname1 = sanitize_name(raw["surname"].strip())
        surname2 = sanitize_name(raw.get("surname_second", "").strip())
        given_name = sanitize_name(raw["name"].strip())

        results[filename] = {
            "support_number": support,
            "nif": nif,
            "birth_date": birth_yymmdd,
            "expiry_date": expiry_yymmdd,
            "sex": sex,
            "nationality": nationality,
            "surname1": surname1,
            "surname2": surname2,
            "given_name": given_name,
        }

    if warnings:
        print(f"[parse_midv] {len(warnings)} warnings:")
        for w in warnings[:10]:
            print(f"  {w}")
        if len(warnings) > 10:
            print(f"  ... y {len(warnings) - 10} más")

    return results


if __name__ == "__main__":
    annotations = load_esp_id_annotations()
    print(f"Documentos parseados: {len(annotations)}")
    for fn in sorted(annotations)[:3]:
        print(f"  {fn}: {annotations[fn]}")
