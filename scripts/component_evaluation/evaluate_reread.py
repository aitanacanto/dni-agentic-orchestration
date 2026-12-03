"""Evalúa la relectura dirigida (FIELD_REREAD) de nombre, apellidos y sexo sobre el
conjunto degradado.

No ejecuta el pipeline completo: la relectura solo necesita la imagen del anverso y las
palabras de su primera lectura OCR. Esa lectura sale de DocumentPipeline.process_single
(el mismo código que usa el pipeline) y se guarda en <out-dir>/front_ocr.json para
reutilizarla.

Documentos objetivo: los que en results/54/A tienen CROSS_NAME (CROSS_SEX para el sexo)
en not_evaluable:FIELD_NOT_FOUND. El valor real sale del ground truth del caso base.

Métricas: 1) recuperación, 2) corrección (con la lista de errores),
3) estrategia de localización, 4) control sobre campos que sí se leyeron (la
relectura no debe dar una lectura distinta), 5) tiempo por relectura.

Uso:
    python scripts/component_evaluation/evaluate_reread.py --out-dir results/<carpeta>
    python scripts/component_evaluation/evaluate_reread.py --out-dir results/<carpeta> --sweep
Con --sweep prueba todas las configuraciones de CONFIGS.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import os  # noqa: E402
import warnings  # noqa: E402

warnings.filterwarnings("ignore")
os.environ.setdefault("PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT", "False")

import cv2  # noqa: E402

from src.contract.evidence import RereadParams  # noqa: E402

# La misma normalización con la que la relectura compara lecturas.
from src.normalization.text_cleaner import normalize_reading as norm  # noqa: E402

MANIFEST = Path("data/degraded/manifest.json")
BASELINE = Path("results/54/A/degraded_results.json")
OCR_CACHE = "front_ocr.json"
CSV_NAME = "reread_results.csv"
JSON_NAME = "reread_results.json"

# Campo de la relectura -> (campo en fields del pipeline, verificación que lo usa)
FIELDS = {
    "given_name": ("name", "CROSS_NAME"),
    "surnames": ("surnames", "CROSS_NAME"),
    "sex": ("sex", "CROSS_SEX"),
}
# Campo de la relectura -> nombre en fields_modified del ground truth.
GT_FIELD = {"given_name": "name", "surnames": "surnames", "sex": "sex"}
# Casos cuyo ground truth guarda el valor del espécimen de cada campo
# (original_value): el nombre en case_13, los apellidos en case_14, el sexo en case_17.
SPECIMEN_TRUTH_FROM = {"given_name": "case_13", "surnames": "case_14", "sex": "case_17"}

CONFIGS = {
    "recorte_tal_cual": RereadParams(upscale=1.0),
    "ampliar_x2": RereadParams(upscale=2.0),
    "ampliar_x3": RereadParams(upscale=3.0),
    "ampliar_x2_umbral_bajo": RereadParams(upscale=2.0, det_thresh=0.2, box_thresh=0.4),
    "ampliar_x2_canal": RereadParams(upscale=2.0, best_channel=True),
    "ampliar_x2_umbral_bajo_canal": RereadParams(upscale=2.0, det_thresh=0.2, box_thresh=0.4,
                                                 best_channel=True),
}


# ---------------------------------------------------------------------------
# Datos de partida
# ---------------------------------------------------------------------------

def front_ocr(out_dir: Path, docs: list[dict]) -> dict:
    """{id: {"words": [...], "fields": {name, surnames, sex}}} (con caché)."""
    path = out_dir / OCR_CACHE
    if path.exists():
        cache = json.loads(path.read_text(encoding="utf-8"))
        if all(d["id"] in cache for d in docs):
            return _with_front_sex(cache)
    from src.pipeline.document_pipeline import DocumentPipeline
    pipeline = DocumentPipeline(ocr_engine="paddleocr")
    cache = {}
    for i, d in enumerate(docs, 1):
        r = pipeline.process_single(d["front"], "front")
        cache[d["id"]] = {"words": r["words"],
                          "fields": {k: r["fields"].get(k) for k in ("name", "surnames", "sex")}}
        print(f"  OCR anverso [{i:2d}/{len(docs)}] {d['id']}", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    return _with_front_sex(cache)


def _with_front_sex(cache: dict) -> dict:
    """Añade el sexo del anverso, que no va en `fields`.

    El pipeline lo saca con extract_sex del texto limpio; aquí se repite igual a partir de
    las palabras guardadas, sin OCR.
    """
    from src.extraction.field_extractor import FieldExtractor
    from src.normalization.text_cleaner import clean_ocr_text
    extractor = FieldExtractor()
    for entry in cache.values():
        raw = " ".join(w["value"] for w in entry["words"])
        entry["fields"]["sex"] = extractor.extract_sex(clean_ocr_text(raw))
    return cache


def truths(docs: list[dict]) -> dict:
    """{id: {campo: valor real}} a partir del ground truth de cada caso base."""
    gts = {}
    for d in docs:
        p = Path(d["ground_truth"]["ground_truth"])
        gts[d["base_case"]] = json.loads(p.read_text(encoding="utf-8"))
    by_case = {c.split("_")[0] + "_" + c.split("_")[1][:2]: gt for c, gt in gts.items()}
    specimen = {f: by_case[c]["original_value"] for f, c in SPECIMEN_TRUTH_FROM.items()}
    out = {}
    for d in docs:
        gt = gts[d["base_case"]]
        modified = gt.get("fields_modified") or []
        out[d["id"]] = {f: (gt["modified_value"] if GT_FIELD[f] in modified else specimen[f])
                        for f in FIELDS}
    return out


def targets(docs: list[dict]) -> dict:
    """{campo: [ids]} con la verificación del campo en FIELD_NOT_FOUND en el sistema A."""
    base = {r["id"]: r for r in json.loads(BASELINE.read_text(encoding="utf-8"))["documentos"]}
    out = {}
    for field, (_, verif) in FIELDS.items():
        out[field] = [d["id"] for d in docs
                      if base[d["id"]]["verification_status"].get(verif) ==
                      "not_evaluable:FIELD_NOT_FOUND"]
    return out


# ---------------------------------------------------------------------------
# Evaluación de una configuración
# ---------------------------------------------------------------------------

def evaluate(params: RereadParams, docs: list[dict], ocr: dict, truth: dict, tgt: dict,
             fields: list[str], ocr_fn) -> dict:
    """Relee con una configuración los campos objetivo (recuperación) y los leídos (control)."""
    from src.extraction.field_extractor import FieldExtractor
    from src.reread.field_reread import FIELD_PARAMS, LABEL_RULES, read_field, reread_field

    recover, control = [], []
    for d in docs:
        words = ocr[d["id"]]["words"]
        image = None
        for field in fields:
            previous = ocr[d["id"]]["fields"].get(FIELDS[field][0])
            if d["id"] in tgt[field] and not previous:
                t0 = time.perf_counter()
                res = reread_field(field, d["front"], words, params=params, ocr_fn=ocr_fn)
                ms = (time.perf_counter() - t0) * 1000
                ev = res.evidence
                got = ev.obtained_text if ev else None
                recover.append({
                    "id": d["id"], "level": d["level"], "field": field,
                    "status": res.status.value,
                    "cause": res.reason_code.value if res.reason_code else None,
                    "strategy": ev.strategy if ev else None,
                    "anchors": list(ev.anchors) if ev else [],
                    "region": ev.region.model_dump() if ev else None,
                    "obtained": got, "readings": list(ev.readings) if ev else [],
                    "ocr_lines": list(ev.ocr_lines) if ev else [],
                    "truth": truth[d["id"]][field],
                    "correct": (norm(got) == norm(truth[d["id"]][field])) if got else None,
                    "ms": round(ms, 1),
                    "detail": res.detail if res.reason_code and
                              res.reason_code.value == "INTERNAL_ERROR" else None,
                })
            elif previous:
                # Control: la relectura sobre un campo que sí se leyó no debe dar
                # una lectura distinta. Se usa la lectura sin política (el paso se
                # niega a releer un campo leído).
                # Se hace dos veces: con la primera lectura tal cual (donde la
                # etiqueta suele estar: estrategia por etiqueta) y sin la etiqueta
                # que usa esa estrategia (fuerza la estrategia por posición).
                if image is None:
                    image = cv2.imread(d["front"])
                canonical, aliases = LABEL_RULES[field][0], LABEL_RULES[field][1]
                no_label = [w for w in words if not FieldExtractor.matches_label(
                    (w.get("value") or "").upper(), canonical, aliases)]
                for mode, ws in (("tal_cual", words), ("sin_etiqueta", no_label)):
                    t0 = time.perf_counter()
                    att = read_field(field, image, ws, params or FIELD_PARAMS[field], ocr_fn)
                    ms = (time.perf_counter() - t0) * 1000
                    readings = list(att.readings)
                    differ = [r for r in readings if norm(r) != norm(previous)]
                    control.append({
                        "id": d["id"], "level": d["level"], "field": field, "mode": mode,
                        "previous": previous, "readings": readings,
                        "strategy": att.localization.strategy if att.localization else None,
                        "discrepancy": bool(differ),
                        "previous_correct": norm(previous) == norm(truth[d["id"]][field]),
                        "ms": round(ms, 1),
                    })
    return {"recover": recover, "control": control}


def summarize(res: dict, fields: list[str]) -> dict:
    """Las cinco métricas de cada campo."""
    out = {}
    for field in fields:
        rec = [r for r in res["recover"] if r["field"] == field]
        ok = [r for r in rec if r["status"] == "passed"]
        right = [r for r in ok if r["correct"]]
        ctl = [c for c in res["control"] if c["field"] == field]
        by_level = {}
        for r in rec:
            s = by_level.setdefault(r["level"], {"n": 0, "recuperados": 0, "correctos": 0})
            s["n"] += 1
            s["recuperados"] += r["status"] == "passed"
            s["correctos"] += bool(r["correct"])
        out[field] = {
            "1_recuperacion": {"recuperados": len(ok), "de": len(rec)},
            "2_correccion": {
                "correctos": len(right), "de_recuperados": len(ok),
                "porcentaje": round(100 * len(right) / len(ok), 1) if ok else None,
                "errores": [(r["id"], r["obtained"], r["truth"]) for r in ok if not r["correct"]],
            },
            "no_recuperados": [(r["id"], r["cause"], r["readings"]) for r in rec
                               if r["status"] != "passed"],
            "3_estrategia": {s: sum(r["strategy"] == s for r in rec)
                             for s in ("etiqueta", "posicion", None)},
            "4_control": {
                mode: {
                    "campos_leidos": len(cm),
                    "con_lectura": sum(bool(c["readings"]) for c in cm),
                    "estrategia": {s: sum(c["strategy"] == s for c in cm)
                                   for s in ("etiqueta", "posicion", None)},
                    "discrepancias": [(c["id"], c["previous"], c["readings"])
                                      for c in cm if c["discrepancy"]],
                }
                for mode in ("tal_cual", "sin_etiqueta")
                for cm in [[c for c in ctl if c["mode"] == mode]]
            },
            "por_nivel": by_level,
        }
    ms = [r["ms"] for r in res["recover"]] + [c["ms"] for c in res["control"]]
    out["5_tiempo_ms_por_relectura"] = {
        "media": round(statistics.mean(ms), 1) if ms else None,
        "mediana": round(statistics.median(ms), 1) if ms else None,
        "max": round(max(ms), 1) if ms else None,
    }
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--sweep", action="store_true",
                        help="evalúa todas las configuraciones de CONFIGS")
    parser.add_argument("--fields", default="given_name,surnames,sex")
    args = parser.parse_args()
    fields = args.fields.split(",")

    docs = json.loads(MANIFEST.read_text(encoding="utf-8"))["documents"]
    ocr = front_ocr(args.out_dir, docs)
    truth = truths(docs)
    tgt = targets(docs)

    # Coherencia con la línea base: en los objetivo, el campo no está leído.
    incoherent = [(f, i, ocr[i]["fields"].get(FIELDS[f][0])) for f in fields for i in tgt[f]
                  if ocr[i]["fields"].get(FIELDS[f][0])]
    if incoherent:
        print(f"AVISO: objetivos con el campo leído en la primera lectura: {incoherent}")
    from src.reread.field_reread import FIELD_PARAMS, paddle_ocr_fn
    ocr_fn = paddle_ocr_fn()

    # None = los parámetros de cada campo (FIELD_PARAMS).
    configs = CONFIGS if args.sweep else {"elegida": None}
    results, summaries = {}, {}
    for name, params in configs.items():
        shown = (params.model_dump() if params
                 else {f: FIELD_PARAMS[f].model_dump() for f in fields})
        print(f"\n== {name}: {shown}", flush=True)
        res = evaluate(params, docs, ocr, truth, tgt, fields, ocr_fn)
        results[name], summaries[name] = res, summarize(res, fields)
        s = summaries[name]
        for f in fields:
            m = s[f]
            print(f"  {f:10s} recuperados {m['1_recuperacion']['recuperados']}/"
                  f"{m['1_recuperacion']['de']}  correctos {m['2_correccion']['correctos']}  "
                  f"errores {len(m['2_correccion']['errores'])}  "
                  "discrepancias control " + ", ".join(
                      f"{mode} {len(c['discrepancias'])}/{c['campos_leidos']}"
                      for mode, c in m["4_control"].items()), flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "meta": {"targets": {f: len(tgt[f]) for f in fields},
                 "incoherencias_con_degraded_A": incoherent,
                 "configs": {k: (v.model_dump() if v
                                 else {f: FIELD_PARAMS[f].model_dump() for f in fields})
                             for k, v in configs.items()}},
        "resumen": summaries, "detalle": results,
    }
    (args.out_dir / JSON_NAME).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                                          encoding="utf-8")
    rows = [{"config": name, "tipo": "recuperacion", **{k: (json.dumps(v, ensure_ascii=False)
            if isinstance(v, list | dict) else v) for k, v in r.items()}}
            for name, res in results.items() for r in res["recover"]]
    rows += [{"config": name, "tipo": "control", **{k: (json.dumps(v, ensure_ascii=False)
             if isinstance(v, list | dict) else v) for k, v in c.items()}}
             for name, res in results.items() for c in res["control"]]
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (args.out_dir / CSV_NAME).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"\nJSON: {args.out_dir / JSON_NAME}\nCSV: {args.out_dir / CSV_NAME}")


if __name__ == "__main__":
    main()
