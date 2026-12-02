"""Mide la relectura de las redundancias del anverso (src/reread/redundancy_reread.py)
sobre los 81 documentos: los 27 adversariales y los 54 degradados.

No ejecuta ningún sistema: la relectura solo necesita la imagen del anverso y las
palabras de su primera lectura OCR, que se obtienen con
DocumentPipeline.process_single(front) -el mismo código que usa el pipeline- y se
guardan en <out-dir>/front_ocr.json para reutilizarlas.

Para cada documento y aparición (`--fields`):
- Necesaria: falta esa aparición y la otra sí se leyó; es la precondición de la
  herramienta del agente (src/agentic/tools.py). Si además el anverso queda por
  debajo del umbral de calidad, la herramienta no es aplicable (se anota aparte).
- Se relee siempre, también donde ya hay lectura, para medir la corrección sin
  incorporar nada (la relectura real nunca toca una aparición leída).
- Corrección: la lectura frente al valor impreso según el ground truth (tablas
  VALOR_IMPRESO, con el caso del que sale cada valor).
- Consecuencia, solo donde es necesaria y se recupera: qué diría la verificación
  de redundancia (coincide o difiere). Que difiera en un documento cuya
  redundancia es coherente según el ground truth es una falsa alarma; en uno
  manipulado en esa redundancia, una detección.

Escribe en --out-dir:
    probe_front_redundancies.csv   una fila por documento y aparición
    probe_front_redundancies.json  cabecera, resumen por aparición y detalle

El resumen da el coste medio por relectura, que es la cifra que la herramienta
del agente declara como coste medido.

Uso:
    python scripts/component_evaluation/probe_front_redundancies.py --out-dir results/<carpeta nueva>
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import os  # noqa: E402
import warnings  # noqa: E402

warnings.filterwarnings("ignore")
os.environ.setdefault("PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT", "False")

from scripts.system_evaluation.decision_code import (  # noqa: E402
    BASELINE_TAG,
    decision_code_meta,
    git,
)
from scripts.system_evaluation.evaluate_adversarial_cases import iter_cases  # noqa: E402

MANIFEST = Path("data/degraded/manifest.json")
OCR_CACHE = "front_ocr.json"
CSV_NAME = "probe_front_redundancies.csv"
JSON_NAME = "probe_front_redundancies.json"
AUTHENTIC_ROLES = ("autentico", "control_base")

# ---------------------------------------------------------------------------
# Valor impreso de cada aparición según el ground truth (data/synthetic/*/ground_truth.json)
# ---------------------------------------------------------------------------
# Todos los casos derivan del espécimen; solo cambian los que el ground truth dice.
ESPECIMEN = {"expiry_date": "02/06/2031", "expiry_compact": "020631",
             "nif_principal": "99999999R", "nif_lateral": "99999999R"}
VALOR_IMPRESO: dict[str, dict[str, str]] = {
    # case_09: "02 06 2031 -> 02 06 2018" en la etiqueta y "020631 -> 020618" en el compacto.
    "case_09": {"expiry_date": "02/06/2018", "expiry_compact": "020618"},
    # case_19, variantes: front_expiry_labeled / front_expiry_compact.
    "case_19a": {"expiry_date": "02/06/2028", "expiry_compact": "020631"},
    "case_19b": {"expiry_date": "02/06/2031", "expiry_compact": "020628"},
    # NIF cambiado en las dos apariciones del anverso (_attack_model de cada caso).
    "case_01": {"nif_principal": "99999999A", "nif_lateral": "99999999A"},
    "case_02": {"nif_principal": "19999999R", "nif_lateral": "19999999R"},
    "case_03": {"nif_principal": "9999999R", "nif_lateral": "9999999R"},
    "case_12": {"nif_principal": "12345678Z", "nif_lateral": "12345678Z"},
    "case_16": {"nif_principal": "12345678Z", "nif_lateral": "12345678Z"},
    # case_18, variantes: front_nif_principal / front_nif_lateral.
    "case_18a": {"nif_principal": "99999999R", "nif_lateral": "12345678Z"},
    "case_18b": {"nif_principal": "12345678Z", "nif_lateral": "99999999R"},
}


def impreso(label: str, key: str) -> str:
    """Valor impreso de una aparición en un documento."""
    return VALOR_IMPRESO.get(label, {}).get(key, ESPECIMEN[key])


def _ddmmyy(date: str | None) -> str | None:
    """DD/MM/AAAA en DDMMAA, como el compacto."""
    if not date:
        return None
    dd, mm, yyyy = date.split("/")
    return f"{dd}{mm}{yyyy[2:]}"


# ---------------------------------------------------------------------------
# Apariciones que se sondean
# ---------------------------------------------------------------------------

def _expiry_state(fields: dict, front_path: str) -> dict:
    """Lectura actual de la aparición y de su pareja (el compacto)."""
    labeled = (fields.get("dates_by_label") or {}).get("expiry_date")
    compacts = [c.get("value") for c in fields.get("compact_dates") or []
                if isinstance(c, dict) and c.get("value")]
    return {"actual": labeled, "pareja": compacts[0] if len(compacts) == 1 else None,
            "necesaria": not labeled and len(compacts) == 1}


def _expiry_consequence(reading: str, pareja: str) -> str:
    """Qué diría la verificación de la validez con la lectura recuperada."""
    return "coincide" if _ddmmyy(reading) == pareja else "difiere"


def _expiry_consistent(label: str) -> bool:
    """Si las dos validez impresas coinciden según el ground truth."""
    return _ddmmyy(impreso(label, "expiry_date")) == impreso(label, "expiry_compact")


def _nif_state(fields: dict, front_path: str) -> dict:
    """Necesaria = la precondición de releer_nif: solo se leyó la lateral."""
    from PIL import Image
    occ = [o for o in fields.get("document_number_occurrences") or []
           if isinstance(o, dict) and o.get("value")]
    with Image.open(front_path) as im:
        ancho = im.size[0]
    lateral = [o for o in occ if o.get("bbox") and o["bbox"]["x_max"] < 0.25 * ancho]
    principal = [o for o in occ if o not in lateral]
    return {"actual": principal[0]["value"] if len(principal) == 1 else None,
            "pareja": lateral[0]["value"] if len(lateral) == 1 else None,
            "necesaria": len(occ) == 1 and len(lateral) == 1}


def _nif_consequence(reading: str, pareja: str) -> str:
    """Qué diría la verificación del NIF con la lectura recuperada."""
    return "coincide" if reading == pareja else "difiere"


def _nif_consistent(label: str) -> bool:
    """Si los dos NIF impresos coinciden según el ground truth."""
    return impreso(label, "nif_principal") == impreso(label, "nif_lateral")


FIELDS = {
    "expiry_date": {"state": _expiry_state, "expected": lambda lb: impreso(lb, "expiry_date"),
                    "consequence": _expiry_consequence, "consistent": _expiry_consistent,
                    "verification": "FRONT_EXPIRY_CONSISTENCY"},
    "document_number_principal": {
        "state": _nif_state, "expected": lambda lb: impreso(lb, "nif_principal"),
        "consequence": _nif_consequence, "consistent": _nif_consistent,
        "verification": "FRONT_NIF_CONSISTENCY"},
}


# ---------------------------------------------------------------------------
# Documentos
# ---------------------------------------------------------------------------

def documentos() -> list[dict]:
    """Los 81 documentos con su etiqueta de caso (case_XX[variante]) y su rol."""
    docs = []
    for _, label, front, back, gt in iter_cases():
        if not front:
            continue
        intacto = not gt.get("fields_modified")
        role = ("autentico" if intacto and gt.get("expected_decision") == "valido"
                else "limite_por_diseno" if label == "case_16" else "manipulado")
        docs.append({"id": label, "label": label, "set": "adversarial", "front": front,
                     "role": role})
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    for d in manifest["documents"]:
        docs.append({"id": d["id"], "label": d["id"].split("__")[0], "set": "degradado",
                     "front": d["front"], "role": d["expectation"]["role"]})
    return docs


def front_ocr(out_dir: Path, docs: list[dict]) -> dict:
    """Palabras y campos de la primera lectura de cada anverso (con caché)."""
    path = out_dir / OCR_CACHE
    cache = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    missing = [d for d in docs if d["front"] not in cache]
    if missing:
        from src.pipeline.document_pipeline import DocumentPipeline
        pipeline = DocumentPipeline(ocr_engine="paddleocr")
        for i, d in enumerate(missing, 1):
            r = pipeline.process_single(d["front"], side="front")
            cache[d["front"]] = {"words": r["words"], "fields": r["fields"]}
            print(f"  OCR [{i}/{len(missing)}] {d['front']}", flush=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cache, ensure_ascii=False) + "\n", encoding="utf-8")
    return cache


def front_below(docs: list[dict]) -> dict[str, bool]:
    """Si el anverso queda por debajo del umbral de calidad (la herramienta no actúa)."""
    from src.contract import StepStatus
    from src.quality.image_quality import assess_image_quality
    return {d["front"]: assess_image_quality(d["front"], "front").status is StepStatus.FAILED
            for d in docs}


# ---------------------------------------------------------------------------
# Sonda
# ---------------------------------------------------------------------------

def probe(docs: list[dict], ocr: dict, below: dict, fields: list[str]) -> list[dict]:
    """Relee cada aparición de cada documento y anota lo que pasaría."""
    from src.contract import StepStatus
    from src.reread.field_reread import paddle_ocr_fn
    from src.reread.redundancy_reread import reread_redundancy

    ocr_fn = paddle_ocr_fn()
    rows = []
    for i, d in enumerate(docs, 1):
        cached = ocr[d["front"]]
        for field in fields:
            spec = FIELDS[field]
            st = spec["state"](cached["fields"], d["front"])
            r = reread_redundancy(field, d["front"], cached["words"], ocr_fn=ocr_fn)
            reading = r.evidence.obtained_text if r.status is StepStatus.PASSED else None
            expected = spec["expected"](d["label"])
            consequence = (spec["consequence"](reading, st["pareja"])
                           if st["necesaria"] and reading else None)
            consistent = spec["consistent"](d["label"])
            rows.append({
                "id": d["id"], "set": d["set"], "role": d["role"], "field": field,
                "verification": spec["verification"],
                "actual": st["actual"], "pareja": st["pareja"],
                "necesaria": st["necesaria"], "anverso_bajo_umbral": below[d["front"]],
                "aplicable": st["necesaria"] and not below[d["front"]],
                "status": r.status.value,
                "cause": r.reason_code.value if r.reason_code else None,
                "readings": list(r.evidence.readings) if r.evidence else [],
                "reading": reading, "expected": expected,
                "correct": (reading == expected) if reading else None,
                "redundancia_coherente": consistent,
                "consecuencia": consequence,
                "falsa_alarma": consequence == "difiere" and consistent,
                "deteccion": consequence == "difiere" and not consistent,
                # Control: donde ya había lectura, si la relectura la contradice.
                "discrepa_de_la_lectura": (bool(st["actual"]) and reading is not None
                                           and reading != st["actual"]),
                "anchors": list(r.evidence.anchors) if r.evidence else [],
                "duration_ms": r.duration_ms,
            })
        print(f"  [{i:2d}/{len(docs)}] {d['id']:24s} " + "  ".join(
            f"{x['field']}: {x['reading'] or x['cause']}"
            + (" (necesaria)" if x["necesaria"] else "") for x in rows[-len(fields):]),
            flush=True)
    return rows


def summarize(rows: list[dict], fields: list[str]) -> dict:
    """Resumen por aparición, con el coste medio por relectura."""
    out = {}
    for field in fields:
        fr = [r for r in rows if r["field"] == field]
        need = [r for r in fr if r["aplicable"]]
        rec = [r for r in need if r["reading"]]
        present = [r for r in fr if r["actual"]]
        out[field] = {
            "documentos": len(fr),
            "necesarias": sum(r["necesaria"] for r in fr),
            "aplicables": len(need),   # necesarias con el anverso sobre el umbral
            "recuperadas": len(rec),
            "correctas": sum(r["correct"] is True for r in rec),
            "erroneas": [(r["id"], r["reading"], r["expected"]) for r in rec
                         if r["correct"] is False],
            "sin_recuperar_por_causa": dict(sorted(
                {c: sum(r["cause"] == c for r in need if not r["reading"])
                 for c in {r["cause"] for r in need if not r["reading"]}}.items())),
            "falsas_alarmas_autenticos": [r["id"] for r in need if r["falsa_alarma"]
                                          and r["role"] in AUTHENTIC_ROLES],
            "falsas_alarmas_otros": [r["id"] for r in need if r["falsa_alarma"]
                                     and r["role"] not in AUTHENTIC_ROLES],
            "detecciones": [r["id"] for r in need if r["deteccion"]],
            "coincidencias": [r["id"] for r in need if r["consecuencia"] == "coincide"],
            # Sobre todas las relecturas, necesarias o no.
            "control_lecturas_existentes": {
                "con_lectura": len(present),
                "relectura_discrepa": [(r["id"], r["actual"], r["reading"]) for r in present
                                       if r["discrepa_de_la_lectura"]],
            },
            "correccion_sobre_todas": {
                "con_valor": sum(r["reading"] is not None for r in fr),
                "correctas": sum(r["correct"] is True for r in fr),
            },
            "coste_ms_media": round(statistics.mean(r["duration_ms"] for r in fr), 1),
            "coste_ms_mediana": round(statistics.median(r["duration_ms"] for r in fr), 1),
        }
    return out


def _write(out_dir: Path, meta: dict, summary: dict, rows: list[dict]) -> None:
    """Escribe el CSV y el JSON."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = ["id", "set", "role", "field", "necesaria", "anverso_bajo_umbral", "aplicable",
            "actual", "pareja", "status", "cause", "reading", "expected", "correct",
            "consecuencia", "falsa_alarma", "deteccion", "discrepa_de_la_lectura",
            "duration_ms"]
    with (out_dir / CSV_NAME).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    (out_dir / JSON_NAME).write_text(
        json.dumps({"meta": meta, "resumen": summary, "documentos": rows},
                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--fields", default=",".join(FIELDS),
                        help=f"apariciones a sondear; disponibles: {', '.join(FIELDS)}")
    args = parser.parse_args()
    fields = [f for f in args.fields.split(",") if f]
    unknown = set(fields) - set(FIELDS)
    if unknown:
        sys.exit(f"apariciones desconocidas: {sorted(unknown)}")

    from src.contract import CONTRACT_VERSION
    from src.reread.redundancy_reread import REDUNDANCY_PARAMS, REDUNDANCY_REGIONS_REF

    docs = documentos()
    ocr = front_ocr(args.out_dir, docs)
    below = front_below(docs)
    rows = probe(docs, ocr, below, fields)
    summary = summarize(rows, fields)
    meta = {
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
        "head": git("rev-parse", "--short", "HEAD"),
        **decision_code_meta(BASELINE_TAG),
        "manifest_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
        "contract_version": CONTRACT_VERSION,
        "documents": len(docs),
        "regions_ref": {f: REDUNDANCY_REGIONS_REF[f] for f in fields},
        "params": {f: REDUNDANCY_PARAMS[f].model_dump() for f in fields},
    }
    _write(args.out_dir, meta, summary, rows)
    print("\n" + json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\nCSV: {args.out_dir / CSV_NAME}\nJSON: {args.out_dir / JSON_NAME}")


if __name__ == "__main__":
    main()
