"""Ejecuta el sistema A sobre los 100 pares de MIDV-2020 (anverso real 2.0 y reverso
sintético) y compara lo extraído con lo anotado, campo a campo.

Escribe en --out-dir:
  - midv_batch_summary.csv   una fila por documento, con la comparación campo a campo
  - midv_batch_report.md     el informe agregado
  - midv_results.json        cabecera (commit y comprobación del código del veredicto) y
                             detalle por documento: estado y causa de las 11
                             verificaciones, motivos, componentes del nombre y rama del
                             rescate de CROSS_NIF

El extractor del anverso está calibrado para el DNI 4.0 y estos son 2.0 (chip en el
anverso, foto a la derecha, etiquetas PRIMER APELLIDO / SEGUNDO APELLIDO / IDESP /
VÁLIDO HASTA). Se esperan fallos de extracción y casi todo inválido: los NIF de MIDV son
ficticios y casi ninguno pasa el módulo 23 (5 de los 100, por azar). Es una medición
del estado actual, no un objetivo de acierto.

Uso:
    python scripts/component_evaluation/run_midv_batch.py --out-dir results/<carpeta nueva>
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import traceback
from collections import Counter
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.data_generation.mrz_generator.parse_midv_annotations import (  # noqa: E402
    load_esp_id_annotations,
)
from scripts.system_evaluation.decision_code import (  # noqa: E402
    BASELINE_TAG,
    decision_code_meta,
    git,
)
from src.mrz.td1_parser import mrz_full_year  # noqa: E402
from src.normalization.text_cleaner import normalize_text  # noqa: E402

FRONT_DIR = Path("data/synthetic/MIDV2020/esp_id")
BACKS_DIR = Path("data/synthetic/MIDV2020/esp_id_backs")
CSV_NAME = "midv_batch_summary.csv"
REPORT_NAME = "midv_batch_report.md"
JSON_NAME = "midv_results.json"

CSV_FIELDS = [
    "doc_id", "veredicto", "score", "decision_mode", "score_mrz", "line1_source",
    "nif_extraido_anverso", "nif_anotado", "nif_match",
    "nombre_extraido", "nombre_anotado", "nombre_match",
    "apellidos_extraidos", "apellidos_anotados", "apellidos_match",
    "fecha_nac_extraida", "fecha_nac_match",
    "fecha_validez_extraida", "fecha_validez_match",
    "soporte_extraido", "soporte_match",
    "sexo_extraido", "sexo_match",
    "cross_nif_status", "cross_name_status", "cross_name_score",
    "cross_support_status", "cross_sex_status", "dates_ok",
    "verificaciones_fallidas", "reasons_codes",
]


def _norm(v) -> str:
    """Normaliza para comparación: mayúsculas, sin acentos, sin puntuación."""
    return normalize_text(str(v)) or "" if v not in (None, "") else ""


def _yymmdd_to_iso(yymmdd: str, kind: str) -> str:
    """YYMMDD anotado en ISO, con la regla de siglo del pipeline."""
    if not yymmdd or len(yymmdd) != 6:
        return ""
    year = mrz_full_year(int(yymmdd[0:2]), is_expiry=kind == "expiry")
    return f"{year}-{yymmdd[2:4]}-{yymmdd[4:6]}"


def _cross_status(a, b) -> str:
    """Estado de coincidencia simple entre dos valores comparables."""
    if not a or not b:
        return "not_comparable"
    return "match" if _norm(a) == _norm(b) else "mismatch"


def _detail(result: dict, doc_id: str) -> dict:
    """Detalle de un documento para el JSON: lo que el CSV no guarda."""
    from src.contract.legacy_adapter import adapt_verifications

    vr = result["validation_result"]
    steps = adapt_verifications(result)
    cross_nif = next(s for s in steps if s.step_id.value == "CROSS_NIF")
    name_mrz = result["validation"].get("cross_validation", {}).get("name_mrz", {})
    return {
        "doc_id": doc_id,
        "decision": vr.decision.value,
        "decision_mode": vr.decision_mode,
        "score": round(vr.score_documental, 4),
        "reason_codes": [r.code for r in vr.reasons],
        "verification_status": {
            s.step_id.value: [s.status.value, s.reason_code.value if s.reason_code else None]
            for s in steps
        },
        "cross_nif_rescue": getattr(cross_nif.evidence, "rescue_branch", None),
        "name_components": [
            {k: c.get(k) for k in ("component", "front_value", "mrz_value", "status", "score")}
            for c in name_mrz.get("components", [])
        ],
    }


def _process_one(pipeline, doc_id: str, ann: dict) -> tuple[dict, dict]:
    """Fila del CSV y detalle del JSON de un documento."""
    front_path = str(FRONT_DIR / f"{doc_id}.jpg")
    back_path = str(BACKS_DIR / doc_id / "back.jpg")

    result = pipeline.run(front_path, back_path)
    vr = result["validation_result"]
    ev = vr.evidence
    mrz = ev.mrz
    cross = result["validation"].get("cross_validation", {})
    front_fields = result["front"].get("fields", {})

    # --- Extracción del ANVERSO (OCR frontal, espacial-mejorada) ---
    nif_ext = front_fields.get("document_number")
    nombre_ext = front_fields.get("name")
    apellidos_ext = front_fields.get("surnames")
    soporte_ext = front_fields.get("support_number")
    sexo_ext = ev.sex.value if ev.sex else None  # sex_val = anverso en el pipeline
    fecha_nac_ext = ev.birth_date.value if ev.birth_date else None
    fecha_val_ext = ev.expiry_date.value if ev.expiry_date else None

    # --- Ground truth anotado (VIA) ---
    nif_ann = ann["nif"]
    nombre_ann = ann["given_name"]
    apellidos_ann = f"{ann['surname1']} {ann['surname2']}".strip()
    soporte_ann = ann["support_number"]
    sexo_ann = ann["sex"]
    nac_ann_iso = _yymmdd_to_iso(ann["birth_date"], "birth")
    val_ann_iso = _yymmdd_to_iso(ann["expiry_date"], "expiry")

    # --- Cross statuses ---
    cross_nif = cross.get("document_number", {}).get("status", "not_comparable")
    name_mrz = cross.get("name_mrz", {})
    cross_name = name_mrz.get("status", "not_comparable")
    cross_name_score = round(name_mrz.get("score", 0.0), 3)
    support_mrz = mrz.document_number if mrz else None
    cross_support = _cross_status(soporte_ext, support_mrz)
    sex_mrz = mrz.sex.value if mrz else None
    cross_sex = _cross_status(sexo_ext, sex_mrz)

    dates_ok = next(
        (v.passed is True for v in vr.verifications if v.code == "DATES"), False
    )

    verifs_failed = ";".join(v.code for v in vr.verifications if v.passed is False)
    reasons_codes = ";".join(r.code for r in vr.reasons)

    return {
        "doc_id": doc_id,
        "veredicto": vr.decision.value,
        "score": round(vr.score_documental * 100),
        "decision_mode": vr.decision_mode,
        "score_mrz": mrz.valid_score if mrz else 0,
        "line1_source": mrz.line1_source if mrz else "none",
        "nif_extraido_anverso": nif_ext or "",
        "nif_anotado": nif_ann,
        "nif_match": _norm(nif_ext) == _norm(nif_ann) and bool(nif_ext),
        "nombre_extraido": nombre_ext or "",
        "nombre_anotado": nombre_ann,
        "nombre_match": _norm(nombre_ext) == _norm(nombre_ann) and bool(nombre_ext),
        "apellidos_extraidos": apellidos_ext or "",
        "apellidos_anotados": apellidos_ann,
        "apellidos_match": _norm(apellidos_ext) == _norm(apellidos_ann) and bool(apellidos_ext),
        "fecha_nac_extraida": fecha_nac_ext or "",
        "fecha_nac_match": bool(fecha_nac_ext) and fecha_nac_ext == nac_ann_iso,
        "fecha_validez_extraida": fecha_val_ext or "",
        "fecha_validez_match": bool(fecha_val_ext) and fecha_val_ext == val_ann_iso,
        "soporte_extraido": soporte_ext or "",
        "soporte_match": _norm(soporte_ext) == _norm(soporte_ann) and bool(soporte_ext),
        "sexo_extraido": sexo_ext or "",
        "sexo_match": _norm(sexo_ext) == _norm(sexo_ann) and bool(sexo_ext),
        "cross_nif_status": cross_nif,
        "cross_name_status": cross_name,
        "cross_name_score": cross_name_score,
        "cross_support_status": cross_support,
        "cross_sex_status": cross_sex,
        "dates_ok": dates_ok,
        "verificaciones_fallidas": verifs_failed,
        "reasons_codes": reasons_codes,
    }, _detail(result, doc_id)


def run_batch(limit: int | None = None) -> tuple[list[dict], list[dict]]:
    """El sistema A sobre los documentos anotados, con un solo pipeline."""
    from src.pipeline.document_pipeline import DocumentPipeline

    annotations = load_esp_id_annotations()
    doc_ids = sorted(fn.replace(".jpg", "") for fn in annotations)
    if limit:
        doc_ids = doc_ids[:limit]

    print(f"Instanciando pipeline (PaddleOCR) - {len(doc_ids)} documentos...")
    pipeline = DocumentPipeline(ocr_engine="paddleocr")

    rows: list[dict] = []
    details: list[dict] = []
    t0 = time.time()
    for i, doc_id in enumerate(doc_ids, 1):
        ann = annotations[f"{doc_id}.jpg"]
        try:
            row, detail = _process_one(pipeline, doc_id, ann)
        except Exception as e:
            tb = traceback.format_exc().strip().splitlines()[-1]
            row = {f: "" for f in CSV_FIELDS}
            row.update({"doc_id": doc_id, "veredicto": "ERROR"})
            detail = {"doc_id": doc_id, "error": f"{e} | {tb}"}
            print(f"  [ERROR] {doc_id}: {e}")
        rows.append(row)
        details.append(detail)
        if i % 10 == 0 or i == len(doc_ids):
            elapsed = time.time() - t0
            print(f"  [{i:3d}/{len(doc_ids)}] {elapsed:.0f}s "
                  f"({elapsed/i:.1f}s/doc) - ultimo: {doc_id} -> {row['veredicto']}")

    return rows, details


def write_csv(rows: list[dict], path: Path) -> None:
    """Una fila por documento."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"\nCSV: {path}")


def write_json(meta: dict, details: list[dict], path: Path) -> None:
    """Cabecera y detalle por documento."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"meta": meta, "documentos": details}, indent=2,
                               ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"JSON: {path}")


def _pct(n: int, total: int) -> str:
    """Porcentaje sin decimales."""
    return f"{100 * n / total:.0f}%" if total else "0%"


def write_report(rows: list[dict], elapsed_total: float, path: Path,
                 meta: dict | None = None) -> None:
    """Informe agregado en Markdown."""
    total = len(rows)
    ok = [r for r in rows if r["veredicto"] != "ERROR"]
    n_ok = len(ok)

    lines: list[str] = []
    lines.append("# MIDV-2020 esp_id con el sistema base (configuración A)\n")
    if meta:
        semantic = meta.get("decision_code_semantic_changes_since_"
                            + BASELINE_TAG.replace("-", "_"))
        lines.append(f"Configuración A, commit `{meta.get('head')}`, generado el "
                     f"{meta.get('generated_at')}. Código del veredicto respecto de "
                     f"`{BASELINE_TAG}`: {'sin cambios' if semantic == [] else semantic}.\n")
    lines.append(f"Documentos procesados: **{total}** · errores: "
                 f"**{sum(1 for r in rows if r['veredicto'] == 'ERROR')}**\n")

    # 1. Veredictos
    ver = Counter(r["veredicto"] for r in rows)
    lines.append("## 1. Distribución de veredictos\n")
    lines.append("| Veredicto | N | % |")
    lines.append("|---|---|---|")
    for v, n in ver.most_common():
        lines.append(f"| {v} | {n} | {_pct(n, total)} |")
    lines.append("")

    # 2. Reason codes
    reasons = Counter()
    for r in ok:
        for c in filter(None, r["reasons_codes"].split(";")):
            reasons[c] += 1
    inval = [r for r in ok if r["veredicto"] == "invalido"]
    only_nif = [r for r in inval
                if "NIF_CHECKSUM_FAIL" in r["reasons_codes"]
                and not any(c in r["reasons_codes"] for c in
                            ("CROSS_DOCNUM_MISMATCH", "MRZ_NAME_MISMATCH",
                             "CROSS_SUPPORT_MISMATCH", "MRZ_MULTIPLE_CHECKDIGIT_FAIL"))]
    lines.append("## 2. Distribución de reason codes\n")
    lines.append("| Reason code | N |")
    lines.append("|---|---|")
    for c, n in reasons.most_common():
        lines.append(f"| {c} | {n} |")
    lines.append("")
    lines.append(f"INVÁLIDOs cuyo diagnóstico incluye `NIF_CHECKSUM_FAIL`: "
                 f"**{sum(1 for r in inval if 'NIF_CHECKSUM_FAIL' in r['reasons_codes'])}"
                 f"/{len(inval)}**.")
    lines.append(f"INVÁLIDOs explicables *solo* por NIF (sin otros mismatch de reason): "
                 f"**{len(only_nif)}/{len(inval)}** ({_pct(len(only_nif), len(inval))}).\n")

    # 3. MRZ
    mrz_scores = [r["score_mrz"] for r in ok]
    avg_mrz = sum(mrz_scores) / len(mrz_scores) if mrz_scores else 0
    perfect = sum(1 for r in ok if r["score_mrz"] == 100)
    lines.append("## 3. Calidad MRZ (generada)\n")
    lines.append(f"- score_mrz medio: **{avg_mrz:.1f}/100**")
    lines.append(f"- MRZ perfecta (score 100): **{perfect}/{n_ok}** ({_pct(perfect, n_ok)})\n")

    # 4. line1_source
    l1 = Counter(r["line1_source"] for r in ok)
    lines.append("## 4. Distribución de line1_source\n")
    lines.append("| line1_source | N | % |")
    lines.append("|---|---|---|")
    for s, n in l1.most_common():
        lines.append(f"| {s} | {n} | {_pct(n, n_ok)} |")
    lines.append("")

    # 5. Tasa de extracción por campo
    field_matches = [
        ("NIF (número)", "nif_match"),
        ("Soporte", "soporte_match"),
        ("Sexo", "sexo_match"),
        ("Fecha nacimiento", "fecha_nac_match"),
        ("Fecha validez", "fecha_validez_match"),
        ("Nombre", "nombre_match"),
        ("Apellidos", "apellidos_match"),
    ]
    rates = []
    for label, key in field_matches:
        n = sum(1 for r in ok if r[key] is True)
        rates.append((label, n, 100 * n / n_ok if n_ok else 0))
    rates.sort(key=lambda x: x[2], reverse=True)
    lines.append("## 5. Tasa de extracción por campo (anverso vs anotado)\n")
    lines.append("| Campo | Aciertos | Tasa |")
    lines.append("|---|---|---|")
    for label, n, pct in rates:
        lines.append(f"| {label} | {n}/{n_ok} | {pct:.0f}% |")
    lines.append("")

    # 6. Acierto de diagnóstico
    nif_fail_correct = sum(1 for r in inval if "NIF_CHECKSUM_FAIL" in r["reasons_codes"])
    cross_extra = sum(1 for r in inval
                      if any(c in r["reasons_codes"]
                             for c in ("CROSS_DOCNUM_MISMATCH", "MRZ_NAME_MISMATCH",
                                       "CROSS_SUPPORT_MISMATCH")))
    lines.append("## 6. Acierto de diagnóstico (INVÁLIDOs)\n")
    lines.append(f"- Con `NIF_CHECKSUM_FAIL` (diagnóstico correcto del NIF ficticio): "
                 f"**{nif_fail_correct}/{len(inval)}**")
    lines.append(f"- Con mismatch adicional por extracción/layout 2.0 "
                 f"(CROSS_* / MRZ_NAME): **{cross_extra}/{len(inval)}**")
    lines.append(f"- Explicables *solo* por NIF: **{len(only_nif)}/{len(inval)}**\n")

    # 7. Peores 5 — errores primero, luego menor score, luego menor score_mrz
    def _badness(r):
        """Errores primero, luego menor score y menor score_mrz."""
        return (r["veredicto"] != "ERROR", int(r["score"]), int(r["score_mrz"]))
    worst = sorted(rows, key=_badness)[:5]
    lines.append("## 7. Cinco documentos con peor resultado\n")
    lines.append("| doc | veredicto | score | score_mrz | L1 | verificaciones fallidas |")
    lines.append("|---|---|---|---|---|---|")
    for r in worst:
        lines.append(f"| {r['doc_id']} | {r['veredicto']} | {r['score']} | "
                     f"{r['score_mrz']} | {r['line1_source']} | {r['verificaciones_fallidas']} |")
    lines.append("")

    # 8. Tiempos
    lines.append("## 8. Rendimiento\n")
    lines.append(f"- Tiempo total: **{elapsed_total:.0f}s** ({elapsed_total/60:.1f} min)")
    lines.append(f"- Tiempo medio por documento: **{elapsed_total/total:.1f}s**\n")

    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Informe: {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True,
                        help="carpeta de salida (no la de un resultado versionado)")
    parser.add_argument("--limit", type=int, default=None,
                        help="Procesar solo los primeros N documentos (checkpoint).")
    parser.add_argument("--no-report", action="store_true",
                        help="No generar el informe .md (para el checkpoint de 10).")
    args = parser.parse_args()

    meta = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "head": git("rev-parse", "--short", "HEAD"),
        **decision_code_meta(BASELINE_TAG),
    }
    t0 = time.time()
    rows, details = run_batch(limit=args.limit)
    elapsed = time.time() - t0
    meta.update({"documents": len(rows), "seconds": round(elapsed, 1)})

    write_csv(rows, args.out_dir / CSV_NAME)
    write_json(meta, details, args.out_dir / JSON_NAME)
    if not args.no_report:
        write_report(rows, elapsed, args.out_dir / REPORT_NAME, meta)

    # Mini-resumen en consola
    ver = Counter(r["veredicto"] for r in rows)
    print("\nVeredictos:", dict(ver))
    nif_ok = sum(1 for r in rows if r.get("nif_match") is True)
    print(f"nif_match=True: {nif_ok}/{len(rows)}")
